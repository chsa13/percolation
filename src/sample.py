"""Выборка участков ОДНОГО размера: отвечает на главный вопрос «размер, планировка или плотность».

На масштабах «квартал / район / город» размер участка совпадает с масштабом, и влияние размера
не отделить от влияния структуры. Здесь в каждом городе берётся до N непересекающихся кругов
одного радиуса в жилых районах (центр — случайный дом, вероятность ∝ жителям), и для каждого
считаются устойчивость (R, p_c, отрезанные) и характеристики сети. Дальше — регрессия по всем
кругам всех городов (src/compare.py → samples_analysis).
"""
from __future__ import annotations

import logging
import time
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import graph as gr
from . import poi
from .config import p_values, path_of, scale_settings
from .geo import LocalProjection
from .metrics import find_threshold, summarize, value_at
from .network import Network
from .simulate import _workers, run_monte_carlo

log = logging.getLogger(__name__)

FEATURES = {
    "road_density_km_km2": "плотность дорог, км/км²",
    "node_density_km2": "перекрёстков на км²",
    "meshedness": "коэффициент ячеистости α",
    "mean_degree": "средняя степень перекрёстка",
    "dead_end_share": "доля тупиков",
    "oneway_share": "доля односторонних дорог",
    "graph_bridges_share": "доля мостов",
    "pop_density_km2": "жителей на км²",
}


def pick_centers(homes: pd.DataFrame, weights: np.ndarray, k: int, radius_m: float, seed: int,
                 tries: int = 5000) -> list[tuple[float, float]]:
    """До k центров (lat, lon) случайных домов (∝ жителям) так, чтобы круги не пересекались."""
    rng = np.random.default_rng(seed)
    lon, lat = homes["lon"].to_numpy(), homes["lat"].to_numpy()
    proj = LocalProjection.around(lon, lat)
    xy = proj.to_xy(lon, lat)
    p = weights / weights.sum()
    chosen: list[int] = []
    for i in rng.choice(len(xy), size=min(tries, 50 * k), p=p):
        if all(np.hypot(*(xy[i] - xy[j])) >= 2 * radius_m for j in chosen):
            chosen.append(int(i))
            if len(chosen) == k:
                break
    return [(float(lat[i]), float(lon[i])) for i in chosen]


def _sample_task(core, sid, settings, seed, n_jobs_inner=1):
    s = settings
    bc = s["betweenness"]
    core.compute_betweenness(bc["weight"], bc["exact_max_nodes"], bc["samples"], seed)
    sp = s["sample"]
    p_grid = p_values(s["p_grid"])
    mc, _ = run_monte_carlo(core, sp["scenarios"], p_grid, int(sp["repeats"]), seed, s["scenario_params"],
                            s["poi"]["critical_types"], n_jobs=n_jobs_inner, keep_orders_for=None)
    summ = summarize(mc)
    row = {"sample": sid, "p_steps": len(p_grid), "p_max": float(p_grid[-1])}
    for kind in sp["scenarios"]:
        S = summ[(summ["metric"] == "S") & (summ["scenario"] == kind)].sort_values("p")
        S2 = summ[(summ["metric"] == "S2") & (summ["scenario"] == kind)].sort_values("p")
        t = find_threshold(S["p"].to_numpy(), S["mean"].to_numpy(), S2["mean"].to_numpy())
        row[f"R_{kind}"] = t["R"]
        row[f"pc_{kind}"] = t["pc_half"]
        for met in ("dT", "iso_any"):
            if met in set(summ["metric"]):
                row[f"{met}_{kind}_p10"] = value_at(summ, met, kind, 0.1)
    return row


def run_samples(cfg: dict, city: str, ctx: dict, n_jobs: int = -1) -> pd.DataFrame:
    """Круги одного радиуса в городе: характеристики + устойчивость. Пишет results/samples_<город>.parquet."""
    ccfg = cfg["cities"][city]
    s = scale_settings(cfg, city, cfg.get("sample_scale", {}))
    sp = s["sample"]
    r, buf, k = float(sp["radius_m"]), float(sp["edge_buffer_m"]), int(sp["per_city"])
    seed = int(cfg["seed"])
    pois, area, G_city, factor = ctx["pois"], ctx["area"], ctx["G_city"], ctx["factor"]
    homes = pois[(pois["category"] == "home").to_numpy() & poi.in_area(pois, **area)]
    pp = s["population"]
    w = poi.estimate_population(homes, pp["persons_per_flat"], pp["m2_per_person"], pp["living_ratio"],
                                pp.get("default_levels"))
    centers = pick_centers(homes, w, k, r, seed + zlib.crc32(city.encode()) % 1000)   # воспроизводимо
    log.info("%s: выборка %d кругов r = %.0f м", city, len(centers), r)
    t0 = time.time()
    cores, feats = [], []
    for i, c in enumerate(centers):
        try:
            G = gr.cut_circle(G_city, c, r, buf)
        except ValueError:
            continue
        node_inside = np.array([G.nodes[j]["inside"] for j in range(G.number_of_nodes())])
        pts = poi.attach(pois, gr.node_lonlat(G), s, factor, center=c, radius_m=r, buffer_m=buf,
                         node_inside=node_inside)
        net = Network.build(G, pts, f"{city}__s{i + 1:02d}", area_km2=G.graph.get("area_km2"))
        net.set_closable((s.get("closures") or {}).get("exclude_highway", ()))
        if net.n_closable < int(sp["min_roads"]) or net.total_pop < float(sp["min_pop"]) or not net.targets:
            continue
        st = gr.base_stats(gr.inside_subgraph(G), net.area_km2)
        st.update({"sample": net.name, "city": city, "city_title": ccfg.get("title", city),
                   "city_type": ccfg.get("type", ""), "color": ccfg.get("color", "#888888"),
                   "lat": c[0], "lon": c[1],
                   "population": net.total_pop, "pop_density_km2": net.total_pop / net.area_km2,
                   "closable_edges": net.n_closable})
        feats.append(st)
        cores.append((net.core(), net.name))
    nw = _workers(n_jobs)
    rows = Parallel(n_jobs=min(nw, max(1, len(cores))), backend="loky")(
        delayed(_sample_task)(core, sid, s, seed) for core, sid in cores) if cores else []
    df = pd.DataFrame(feats).merge(pd.DataFrame(rows), on="sample") if rows else pd.DataFrame(feats)
    df.to_parquet(path_of(cfg, "results") / f"samples_{city}.parquet", index=False)
    log.info("%s: выборка посчитана за %.0f с (%d кругов)", city, time.time() - t0, len(df))
    return df
