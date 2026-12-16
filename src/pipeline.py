"""Весь расчёт: загрузка карты → граф → точки интереса → сценарии → метрики → потоки → графики → карта.

Для каждого участка в results/ появляются:
    <участок>_unit.json        — описание, базовые характеристики, пороги, итоги
    <участок>_mc.parquet       — все прогоны Монте-Карло (сценарий, p, повтор, метрики)
    <участок>_summary.parquet  — среднее и 95 % ДИ по повторам
    <участок>_thresholds.csv   — порог перколяции по сценариям
    <участок>_crit.parquet     — критичность каждой дороги
    <участок>_flows*.parquet   — потоки, критичность по потокам, потоки под сценариями
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import graph as gr
from . import mapviz, plots, poi
from .config import Unit, city_settings, p_values, path_of, scale_settings, scale_specs
from .criticality import compare_rankings, criticality, label, top_roads
from .flows import FlowModel, flow_criticality, flows_under_scenarios
from .metrics import measured_value, summarize, thresholds, value_at
from .network import Network
from .scenarios import removal_order
from .simulate import run_monte_carlo

log = logging.getLogger(__name__)

CITY_STAGES = ("download", "simulate", "criticality", "flows", "plots", "map", "sample")
ALL_STAGES = CITY_STAGES + ("compare",)


# --------------------------------------------------------------------------- участки

def load_city_context(cfg: dict, city: str, force_download: bool = False) -> dict:
    """Граф города (с запасом за границей), точки интереса, граница и множитель населения."""
    ccfg = cfg["cities"][city]
    data = path_of(cfg, "data")
    cache = path_of(cfg, "osm_cache")
    gr.configure_osm(cfg.get("osm"))
    s0 = city_settings(cfg, city)
    point = tuple(ccfg["point"]) if "point" in ccfg else None
    radius = ccfg.get("radius_m")
    osm = cfg.get("osm") or {}
    pbf_url = ccfg.get("pbf") if osm.get("source", "pbf") == "pbf" else None
    pbf_dir = path_of(cfg, "pbf") if "pbf" in cfg["paths"] else data / "pbf"
    # запас за границей, чтобы видеть объезды: максимум из буферов всех масштабов города
    specs = scale_specs(cfg, city)
    dl_buffer = max([float(scale_settings(cfg, city, sp).get("edge_buffer_m", 0)) for sp in specs.values()] + [0.0])
    G_raw, meta = gr.load_graph(city, place=ccfg.get("place"), point=point, radius=radius,
                                network_type=s0["network_type"], data_dir=data, cache_dir=cache,
                                force=force_download, pbf_url=pbf_url, pbf_dir=pbf_dir, buffer_m=dl_buffer)
    G_city = gr.prepare_graph(G_raw, city)
    G_city.graph["area_km2"] = meta["area_km2"]
    boundary = gr.load_boundary(city, data)
    pois_path = data / f"{city}_pois.parquet"
    pois_meta = data / f"{city}_pois.buffer"
    pois_stale = not pois_meta.exists() or float(pois_meta.read_text() or 0) < dl_buffer
    pbf_files = None
    if pbf_url and (force_download or pois_stale or not pois_path.exists()):
        from .osm_pbf import fetch_all

        pbf_files = fetch_all(pbf_url, pbf_dir, label=city)
    poly_dl = gr.buffer_polygon(boundary, dl_buffer) if boundary is not None else None
    pois = poi.load_pois(city, data, polygon=poly_dl, point=point,
                         radius=(radius + dl_buffer) if radius else None, cache_dir=cache,
                         force=force_download or pois_stale, pbf_file=pbf_files)
    pois_meta.write_text(str(dl_buffer))
    area = ({"center": point, "radius_m": radius} if point is not None else {"polygon": boundary})
    factor = poi.population_factor(pois, s0, ccfg.get("population_total"), **area)

    return {"G_city": G_city, "pois": pois, "boundary": boundary, "factor": factor, "area": area,
            "meta": meta, "specs": specs, "point": point, "radius": radius, "settings": s0}


def build_units(cfg: dict, city: str, force_download: bool = False, only_scales=None, ctx: dict | None = None):
    """Генератор (Unit, Network, points) для всех масштабов города."""
    ccfg = cfg["cities"][city]
    seed = int(cfg["seed"])
    if ccfg.get("kind") == "grid":
        s = city_settings(cfg, city)
        for L in ccfg["sizes"]:
            unit = Unit(city, f"L{L}", "grid", s, ccfg, grid_size=int(L))
            if only_scales and unit.scale not in only_scales and "grid" not in only_scales:
                continue
            G = gr.make_grid(int(L), float(ccfg.get("spacing_m", 100)))
            pts = poi.grid_pois(G, seed)
            yield unit, Network.build(G, pts, unit.id), pts
        return

    ctx = ctx or load_city_context(cfg, city, force_download)
    G_city, pois, boundary, factor = ctx["G_city"], ctx["pois"], ctx["boundary"], ctx["factor"]
    area, meta, specs, point, radius = ctx["area"], ctx["meta"], ctx["specs"], ctx["point"], ctx["radius"]

    for name, spec in specs.items():
        s = scale_settings(cfg, city, spec)
        buf = float(s.get("edge_buffer_m", 0))
        if "radius_m" in spec:
            r = float(spec["radius_m"])
            centers = spec.get("centers", "auto")
            if centers == "auto" or centers is None:
                homes = pois[(pois["category"] == "home").to_numpy() & poi.in_area(pois, **area)]
                hp = poi.estimate_population(homes, **{k: s["population"][k] for k in
                                             ("persons_per_flat", "m2_per_person", "living_ratio", "default_levels")})
                centers = gr.auto_centers(G_city, int(spec.get("n_centers", 1)), seed,
                                          points=homes[["lon", "lat"]].to_numpy(), weights=hp)
            items = [(f"{name}_{i + 1}", tuple(c), r) for i, c in enumerate(centers)]
        elif point is not None:
            items = [(name, point, float(radius))]
        else:
            items = [(name, None, None)]
        for scale, center, r in items:
            unit = Unit(city, scale, name, s, ccfg, center=center, radius_m=r)
            if only_scales and scale not in only_scales and name not in only_scales:
                continue
            if center is not None:
                G = gr.cut_circle(G_city, center, r, buf)
                where = {"center": center, "radius_m": r}
            else:
                G = gr.cut_polygon(G_city, boundary, buf, meta["area_km2"])
                where = {"polygon": boundary}
            node_inside = np.array([G.nodes[i]["inside"] for i in range(G.number_of_nodes())])
            pts = poi.attach(pois, gr.node_lonlat(G), s, factor, buffer_m=buf, node_inside=node_inside, **where)
            net = Network.build(G, pts, unit.id, area_km2=G.graph.get("area_km2"),
                                meta={"osm": meta})
            yield unit, net, pts


# --------------------------------------------------------------------------- один участок

def process_unit(cfg: dict, unit: Unit, net: Network, points: dict, stages, n_jobs: int):
    s = unit.settings
    res = path_of(cfg, "results")
    figs = path_of(cfg, "figures")
    seed = int(cfg["seed"])
    uid = unit.id
    t0 = time.time()
    net.set_closable((s.get("closures") or {}).get("exclude_highway", ()))
    log.info("=== %s: %d узлов, %d рёбер (из них перекрываемых %d), %.0f жителей", unit.title, net.n, net.m,
             net.n_closable, net.total_pop)

    stats = gr.base_stats(gr.inside_subgraph(net.G), net.area_km2)   # только внутренняя часть, без буфера
    stats.update({"closable_edges": net.n_closable, "buffer_nodes": int(net.n - net.n_inside),"population": round(net.total_pop), "home_nodes": int(len(net.home_nodes)),
                  **{f"poi_{t}": int(net.target_count[t].sum()) for t in net.targets}})
    bc = s["betweenness"]
    net.compute_betweenness(bc["weight"], bc["exact_max_nodes"], bc["samples"], seed, res / "cache")

    p_grid = p_values(s["p_grid"])
    if not net.n_closable:
        log.warning("%s: нет доступных для перекрытия дорог, сохраняем только исходное состояние", uid)
        p_grid = np.array([0.0])
    mc_path, ord_path = res / f"{uid}_mc.parquet", res / "cache" / f"{uid}_orders.npz"
    mc, orders = None, {}
    if "simulate" in stages or not net.n_closable:
        mc, orders = run_monte_carlo(net, s["scenarios"], p_grid, int(s["repeats"]) if net.n_closable else 1, seed, s["scenario_params"],
                                     s["poi"]["critical_types"], n_jobs)
        mc.to_parquet(mc_path, index=False)
        ord_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ord_path, **{str(k): v for k, v in orders.items()})
    elif mc_path.exists():
        mc = pd.read_parquet(mc_path)
        if ord_path.exists():
            z = np.load(ord_path)
            orders = {int(k): z[k] for k in z.files}

    summary = thr = None
    if mc is not None:
        summary = summarize(mc)
        summary.to_parquet(res / f"{uid}_summary.parquet", index=False)
        thr = thresholds(summary)
        thr.to_csv(res / f"{uid}_thresholds.csv", index=False)

    crit = None
    crit_path = res / f"{uid}_crit.parquet"
    if not net.n_closable and "criticality" in stages:
        pd.DataFrame({"edge": pd.Series(dtype=int), "score": pd.Series(dtype=float)}).to_parquet(
            crit_path, index=False)
    if s["criticality"]["enabled"] and net.n_closable and net.total_pop > 0 and net.targets:
        if "criticality" in stages:
            crit = criticality(net, s, mc, orders, n_jobs)
            crit.to_parquet(crit_path, index=False)
        elif crit_path.exists():
            crit = pd.read_parquet(crit_path)

    flows_df = fcrit = fscen = None
    fbase = {}
    fpath = res / f"{uid}_flows.parquet"
    flows_ok = s["flows"].get("enabled") and net.n_closable > 0 and len(net.home_nodes) > 0 and any(
        s["flows"]["attraction"].get(t, 0) > 0 for t in net.targets)
    if s["flows"].get("enabled") and not flows_ok:
        log.warning("%s: модель потоков пропущена — на участке нет доступных дорог, жителей или целей", uid)
    if flows_ok:
        if "flows" in stages:
            tf = time.time()
            model = FlowModel(net, s["flows"], seed)
            base = model.assign()
            flows_df = pd.DataFrame({"edge": np.arange(net.m), "flow": base["flow"], "vc": base["vc"],
                                     "capacity": net.capacity, "time_s": base["time"],
                                     "t0_s": net.travel_time})
            flows_df.to_parquet(fpath, index=False)
            fcrit = flow_criticality(model, base, int(s["flows"]["critical_top_k"]), n_jobs)
            fcrit.to_parquet(res / f"{uid}_flows_crit.parquet", index=False)
            fscen = flows_under_scenarios(model, s, seed, n_jobs)
            fscen.to_parquet(res / f"{uid}_flows_scen.parquet", index=False)
            fbase = {k: base[k] for k in ("vehicle_hours", "overloaded_share", "overloaded_km_share",
                                          "lost_trips", "iterations")}
            fbase["total_trips"] = model.total_trips
            fbase["zones"] = [int(len(model.O)), int(len(model.D))]
            log.info("%s: потоки за %.0f с", uid, time.time() - tf)
        elif fpath.exists():
            flows_df = pd.read_parquet(fpath)
            fc_p, fs_p = res / f"{uid}_flows_crit.parquet", res / f"{uid}_flows_scen.parquet"
            fcrit = pd.read_parquet(fc_p) if fc_p.exists() else None
            fscen = pd.read_parquet(fs_p) if fs_p.exists() else None

    info = _unit_info(cfg, unit, net, stats, summary, thr, crit, fcrit, fscen, fbase)
    old = res / f"{uid}_unit.json"
    if fbase == {} and old.exists():                  # не затираем итоги потоков, если их сейчас не считали
        info.setdefault("flows", json.loads(old.read_text(encoding="utf-8")).get("flows"))
    old.write_text(json.dumps(_finite(info), ensure_ascii=False, indent=2, default=_json, allow_nan=False), encoding="utf-8")

    if "plots" in stages and summary is not None:
        _plots(unit, net, summary, thr, crit, flows_df, fscen, points, figs, s, seed)

    if "map" in stages and unit.scale_kind != "grid":
        payload = mapviz.unit_payload(unit, net, crit, points, s, seed, thr, flows_df, stats,
                                      int(s["criticality"]["top_n"]))
        mapviz.write_unit(path_of(cfg, "map"), payload)
    log.info("=== %s готово за %.0f с", unit.title, time.time() - t0)
    return info


def _finite(value):
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _unit_info(cfg, unit, net, stats, summary, thr, crit, fcrit, fscen, fbase) -> dict:
    s = unit.settings
    cp = float(s["compare_p"])
    info = {
        "id": unit.id, "city": unit.city, "scale": unit.scale, "scale_kind": unit.scale_kind,
        "title": unit.title, "city_title": unit.city_cfg.get("title", unit.city),
        "city_type": unit.city_cfg.get("type", ""), "color": unit.city_cfg.get("color", "#666666"),
        "center": unit.center, "radius_m": unit.radius_m, "grid_size": unit.grid_size,
        "stats": stats, "osm": net.meta.get("osm", {}),
        "settings": {"repeats": s["repeats"], "p_grid": s["p_grid"], "scenarios": s["scenarios"],
                     "seed": cfg["seed"]},
        "compare_p": cp,
    }
    if not net.n_closable:
        info["excluded_reason"] = "Нет доступных для перекрытия дорог"
        info["settings"].update(repeats=1, p_grid={**s["p_grid"], "stop": 0.0, "start": 0.0})
    if thr is not None:
        info["thresholds"] = thr.to_dict("records")
        info["at_p"] = {k: {m: value_at(summary, m, k, cp) for m in ("S", "dL", "dT", "iso_any")}
                        for k in thr["scenario"]}
        if "iso_any" in set(summary["metric"]):
            # «скачкообразность» (H3): самый большой прирост доли отрезанных за один шаг p
            jumps = {}
            for k in thr["scenario"]:
                w = summary[(summary["metric"] == "iso_any") & (summary["scenario"] == k)].sort_values("p")
                jumps[k] = float(np.diff(w["mean"]).max()) if len(w) > 1 else float("nan")
            info["iso_max_step"] = jumps
    if crit is not None:
        ex = crit[crit["exact"]]
        exc = ex[~ex["last_mile"]]
        top = top_roads(crit, int(s["criticality"]["top_n"]))
        info["criticality"] = {
            "n_exact": int(len(ex)),
            "n_exact_core": int(len(exc)),
            "last_mile_edges": int(crit["last_mile"].sum()),
            "max_single_cut_people": float(exc["cut_people"].max()) if len(exc) else 0.0,
            "max_single_cut_share": float(exc["iso_any"].max()) if len(exc) else 0.0,
            "max_single_cut_share_incl_last_mile": float(ex["iso_any"].max()) if len(ex) else 0.0,
            "edges_cutting_anyone": int((exc["cut_people"] >= 1).sum()),
            "top": [{"rank": int(r["rank_core"]), "edge": int(r["edge"]), "name": label(r),
                     "highway": r["highway"], "osm_bridge": bool(r["bridge"]),
                     "graph_bridge": bool(r["graph_bridge"]), "cut_people": _f(r["cut_people"]),
                     "person_hours": _f(r["person_hours"]), "extra_min": _f(r["extra_min"])}
                    for _, r in top.iterrows()],
        }
        info["criticality"]["top_osm_bridge_share"] = float(np.mean([t["osm_bridge"] for t in info["criticality"]["top"]]))
        info["criticality"]["top_trunk_primary_share"] = float(np.mean(
            [str(t["highway"]).replace("_link", "") in ("motorway", "trunk", "primary") for t in info["criticality"]["top"]]))
    if fcrit is not None and crit is not None:
        info["flows_vs_connectivity"] = compare_rankings(crit, fcrit, int(s["flows"]["comparison_top_n"]))
    if fscen is not None:
        info["flows_at_p"] = {k: {
            "d_vehicle_hours_rel": float(measured_value(*_mean_by_p(fscen, k, "d_vehicle_hours_rel"), cp)),
            "overloaded_share": float(measured_value(*_mean_by_p(fscen, k, "overloaded_share"), cp)),
        } for k in fscen["scenario"].unique()}
    if fbase:
        info["flows"] = fbase
    return info


def _f(x):
    return None if x is None or not np.isfinite(x) else float(x)


def _mean_by_p(df, kind, col):
    g = df[df["scenario"] == kind].groupby("p")[col].mean()
    return g.index.to_numpy(), g.to_numpy()


def _plots(unit, net, summary, thr, crit, flows_df, fscen, points, figs, s, seed):
    uid, t = unit.id, unit.title
    suffix = "связность при перекрытиях" if net.n_closable else "нет доступных для перекрытия дорог"
    plots.percolation_curves(summary, thr, f"{t} · {suffix}", figs / f"{uid}_percolation.png")
    if "dT" in set(summary["metric"]):
        plots.metric_curves(summary, f"{t} · доступность при перекрытиях", figs / f"{uid}_metrics.png")
    if crit is not None:
        top1 = top_roads(crit, 1).iloc[0]
        plots.top_roads_bar(crit, f"{t}: самая критичная дорога — {label(top1)}", figs / f"{uid}_top20.png",
                            int(s["criticality"]["top_n"]), float(s["criticality"]["cut_penalty_hours"]))
        if net.coords is not None and unit.scale_kind != "grid":
            plots.static_map(net, crit, f"{t}: критичные дороги", figs / f"{uid}_map.png",
                             flow=None if flows_df is None else flows_df.sort_values("edge")["flow"].to_numpy(),
                             top_n=int(s["criticality"]["top_n"]), pois=points["targets"])
    elif net.total_pop == 0 and unit.scale_kind != "grid":
        plots.no_population(net, t, figs / f"{uid}_map.png", figs / f"{uid}_top20.png")
    if net.coords is not None and unit.scale_kind != "grid":
        kind = "random"
        order = removal_order(net, kind, seed, 0, s["scenario_params"])
        plots.collapse_animation(net, order, np.sort(summary.p.unique()), f"{t} · случайные отказы",
                                 figs / f"{uid}_collapse.gif")
    if fscen is not None:
        head = f"{t} · транспортные потоки в час пик"
        plots.flow_curves(fscen, head, figs / f"{uid}_flows.png")


# --------------------------------------------------------------------------- город целиком

def run_city(cfg: dict, city: str, stages=CITY_STAGES, n_jobs: int = -1, force_download: bool = False,
             only_scales=None):
    infos = []
    grid_summaries = {}
    if not stages:                          # например, только compare: город грузить не нужно
        return infos
    is_grid = cfg["cities"][city].get("kind") == "grid"
    ctx = None if is_grid else load_city_context(cfg, city, force_download)   # город грузится один раз
    unit_stages = tuple(x for x in stages if x != "sample")
    for unit, net, pts in (build_units(cfg, city, force_download, only_scales, ctx=ctx) if unit_stages else []):
        if unit_stages == ("download",):
            log.info("%s: %d узлов, %d рёбер", unit.id, net.n, net.m)
            continue
        info = process_unit(cfg, unit, net, pts, stages, n_jobs)
        infos.append(info)
        if unit.scale_kind == "grid":
            p = path_of(cfg, "results") / f"{unit.id}_summary.parquet"
            if p.exists():
                grid_summaries[unit.grid_size] = pd.read_parquet(p)
    if "sample" in stages and not is_grid and (cfg.get("sample") or {}).get("enabled"):
        from .sample import run_samples

        run_samples(cfg, city, ctx, n_jobs)
    if grid_summaries and "plots" in stages:
        peaks = plots.grid_validation(grid_summaries, path_of(cfg, "figures") / "grid_validation.png")
        (path_of(cfg, "results") / "grid_validation.json").write_text(
            json.dumps({"theory_pc": 0.5, "S2_peak": {str(k): v for k, v in peaks.items()}}, indent=2))
    return infos


def run(cfg: dict, cities, stages=ALL_STAGES, n_jobs: int = -1, force_download: bool = False, only_scales=None):
    stages = tuple(stages)
    t0 = time.time()
    for c in cities:
        run_city(cfg, c, tuple(x for x in stages if x in CITY_STAGES), n_jobs, force_download, only_scales)
    if "map" in stages:
        mapviz.build_index(path_of(cfg, "map"), list(cfg["cities"]))
    if "compare" in stages:
        from . import compare

        compare.run(cfg)
    log.info("всё готово за %.0f с", time.time() - t0)


def unit_files(cfg: dict) -> list[Path]:
    return sorted(path_of(cfg, "results").glob("*_unit.json"))
