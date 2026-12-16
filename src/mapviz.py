"""Интерактивная карта критичных дорог (deck.gl + MapLibre, тёмная подложка).

Структура (работает и с диска, и на GitHub Pages):
    report/map/index.html          — страница (копия src/templates/map.html)
    report/map/data/index.js       — список участков
    report/map/data/<участок>.js   — данные участка, грузятся по требованию

Слайдер p: для каждого сценария хранится порядок перекрытия рёбер (один представительный прогон),
браузер сам считает компоненты сильной связности на сетке эксперимента.
"""
from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .criticality import label
from .scenarios import KIND_RU, n_closed, removal_order

log = logging.getLogger(__name__)
TEMPLATE = Path(__file__).parent / "templates" / "map.html"


def _r(a, nd=5):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def _encode_paths(coords, tol_deg: float = 1e-5) -> dict:
    """Полилинии рёбер → компактный вид: упрощение (≈1 м), целые 1e-5°, разности по порядку.
    JS восстанавливает координаты накопленной суммой. Это в 3–4 раза меньше, чем [[lon, lat], …]."""
    import shapely

    lens = np.array([len(c) for c in coords])
    flat = np.array([xy for c in coords for xy in c], dtype=float)
    lines = shapely.linestrings(flat, indices=np.repeat(np.arange(len(coords)), lens))
    simp = shapely.simplify(lines, tol_deg, preserve_topology=False)
    xy, idx = shapely.get_coordinates(simp, return_index=True)
    q = np.round(xy * 1e5).astype(np.int64)
    return {"cnt": np.bincount(idx, minlength=len(coords)).tolist(),
            "dx": np.diff(q[:, 0], prepend=0).tolist(), "dy": np.diff(q[:, 1], prepend=0).tolist()}


def _dict_encode(values) -> tuple[list, list]:
    keys = list(dict.fromkeys(values))
    pos = {k: i for i, k in enumerate(keys)}
    return keys, [pos[v] for v in values]


def unit_payload(unit, net, crit: pd.DataFrame | None, points: dict, settings: dict, seed: int,
                 thr: pd.DataFrame | None = None, flows: pd.DataFrame | None = None,
                 stats: dict | None = None, top_n: int = 20) -> dict:
    """Данные участка для карты (формат 2: компактный, см. src/templates/map.html → decode())."""
    m = net.m
    p_max = float(settings["p_grid"]["stop"]) if net.n_closable else 0.0
    limit = n_closed(net, p_max)
    orders = {kind: removal_order(net, kind, seed, 0, settings["scenario_params"], limit=limit).tolist()
              for kind in settings["scenarios"]}

    inside = np.ones(net.n, bool) if net.inside is None else net.inside
    e_in = inside[net.edges[:, 0]] & inside[net.edges[:, 1]]
    closable = np.ones(m, bool) if net.closable is None else net.closable
    names, name_id = _dict_encode([label(r) for r in net.edge_attr.to_dict("records")])
    hws, hw_id = _dict_encode(net.edge_attr["highway"].astype(str).tolist())
    # класс дороги: 0 — сеть (в рейтинге), 1 — тупиковая улица, 2 — двор/жилая зона, 3 — буфер за границей
    cls = np.where(closable, 0, 2)
    e = {"u": net.edges[:, 0].tolist(), "v": net.edges[:, 1].tolist(), "names": names, "name": name_id,
         # направления: 1 — только u→v, 2 — только v→u, 3 — в обе стороны
         "dir": (net.fwd.astype(int) + 2 * net.bwd.astype(int)).tolist(),
         "hws": hws, "hw": hw_id, "bridge": np.flatnonzero(net.edge_attr["bridge"].to_numpy(bool)).tolist(),
         **_encode_paths(net.coords)}
    top = []
    if crit is not None:
        c = crit.sort_values("edge")
        cls[(~c["closable"]).to_numpy()] = 2
        cls[(c["last_mile"] & c["closable"]).to_numpy()] = 1
        core = cls == 0
        ival = lambda col, k=1: [int(round(x * k)) if (ok and np.isfinite(x)) else 0  # noqa: E731
                                 for x, ok in zip(c[col].to_numpy(float), core)]
        e.update({"crit": ival("crit", 1000), "rank": ival("rank_core"), "cut": ival("cut_people"),
                  "ph": ival("person_hours", 10), "xmin": ival("extra_min", 100),
                  "n_core": int(core.sum())})
        from .criticality import top_roads

        top = top_roads(c, top_n)["edge"].astype(int).tolist()
    cls[~e_in] = 3
    e["cls"] = cls.tolist()
    if flows is not None:
        f = flows.sort_values("edge")
        e.update({"flow": [int(round(x)) for x in f["flow"]], "vc": [int(round(100 * x)) for x in f["vc"]]})

    homes = points["homes"]
    if len(homes) > 15000:                        # большой город — агрегируем дома по перекрёсткам
        homes = homes.groupby("node", as_index=False)["pop"].sum()
        homes["lon"], homes["lat"] = net.node_lonlat[homes["node"], 0], net.node_lonlat[homes["node"], 1]
    pois = {t: {"lon": _r(df["lon"]), "lat": _r(df["lat"]), "node": df["node"].astype(int).tolist(),
                "name": df["name"].fillna("").astype(str).tolist()}
            for t, df in points["targets"].items() if t in ("school", "clinic") and len(df)}
    ll = net.node_lonlat[inside]
    return {
        "format": 3,
        "id": unit.id, "title": unit.title, "city": unit.city,
        "city_title": unit.city_cfg.get("title", unit.city), "scale": unit.scale,
        "n": net.n, "m": m, "mc": net.n_closable, "p_max": p_max, "p_step": settings["p_grid"]["step"],
        "inside": "".join("1" if x else "0" for x in inside),
        "bounds": [[float(ll[:, 0].min()), float(ll[:, 1].min())], [float(ll[:, 0].max()), float(ll[:, 1].max())]],
        "edges": e, "top": top,
        "orders": orders, "scenario_names": {k: KIND_RU[k] for k in orders},
        "homes": {"node": homes["node"].astype(int).tolist(), "pop": [int(round(x)) for x in homes["pop"]],
                  "lon": _r(homes["lon"]), "lat": _r(homes["lat"])},
        "pois": pois,
        "critical_types": [t for t in settings["poi"]["critical_types"] if t in pois],
        "thresholds": {} if thr is None else {r.scenario: (None if not np.isfinite(r.pc_half) else round(r.pc_half, 3))
                                              for r in thr.itertuples()},
        "stats": stats or {},
        "has_flows": flows is not None,
    }


def write_unit(map_dir: Path, payload: dict):
    d = Path(map_dir) / "data"
    d.mkdir(parents=True, exist_ok=True)
    js = (f"window.PERCOLATION_DATA = window.PERCOLATION_DATA || {{}};\n"
          f"window.PERCOLATION_DATA[{json.dumps(payload['id'])}] = "
          f"{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))};\n")
    (d / f"{payload['id']}.js").write_text(js, encoding="utf-8")
    meta = {k: payload[k] for k in ("id", "title", "city", "city_title", "scale", "n", "m", "mc", "has_flows")}
    (d / f"{payload['id']}.meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    log.info("карта: данные %s (%.1f МБ)", payload["id"], len(js) / 1e6)


def build_index(map_dir: Path, city_order: list[str] | None = None):
    """Собирает index.html и список участков из всего, что лежит в data/."""
    map_dir = Path(map_dir)
    d = map_dir / "data"
    d.mkdir(parents=True, exist_ok=True)
    metas = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.meta.json"))]
    order = {c: i for i, c in enumerate(city_order or [])}
    scale_rank = {"city": 0, "district": 1, "block": 2}
    metas.sort(key=lambda x: (order.get(x["city"], 99), scale_rank.get(x["scale"].split("_")[0], 9), x["scale"]))
    (d / "index.js").write_text("window.PERCOLATION_UNITS = " + json.dumps(metas, ensure_ascii=False) + ";\n",
                                encoding="utf-8")
    shutil.copyfile(TEMPLATE, map_dir / "index.html")
    log.info("карта: %s (%d участков)", map_dir / "index.html", len(metas))
    return map_dir / "index.html"
