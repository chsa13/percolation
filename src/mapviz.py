"""Интерактивная карта критичных дорог (deck.gl + MapLibre, тёмная подложка).

Структура (работает и с диска, и на GitHub Pages):
    report/map/index.html          — страница (копия src/templates/map.html)
    report/map/data/index.js       — список участков
    report/map/data/<участок>.js   — данные участка, грузятся по требованию

Слайдер p: для каждого сценария хранится порядок перекрытия рёбер (один представительный прогон),
браузер сам считает компоненты связности (union-find) — поэтому слайдер непрерывный.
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


def unit_payload(unit, net, crit: pd.DataFrame | None, points: dict, settings: dict, seed: int,
                 thr: pd.DataFrame | None = None, flows: pd.DataFrame | None = None,
                 stats: dict | None = None, top_n: int = 20) -> dict:
    m = net.m
    p_max = float(settings["p_grid"]["stop"])
    limit = n_closed(net, p_max)
    orders = {}
    for kind in settings["scenarios"]:
        order = removal_order(net, kind, seed, 0, settings["scenario_params"], limit=limit)
        pos = np.full(m, m, dtype=np.int64)
        pos[order] = np.arange(len(order))
        orders[kind] = pos.tolist()

    e = {
        "u": net.edges[:, 0].tolist(), "v": net.edges[:, 1].tolist(),
        "path": [[[round(x, 5), round(y, 5)] for x, y in c] for c in net.coords],
        "name": [label(r) for r in net.edge_attr.to_dict("records")],
        "hw": net.edge_attr["highway"].astype(str).tolist(),
        "bridge": net.edge_attr["bridge"].astype(int).tolist(),
        "len": _r(net.length, 0),
    }
    top = []
    if crit is not None:
        c = crit.sort_values("edge")
        e.update({"crit": _r(c["crit"], 3), "rank": c["rank"].astype(int).tolist(),
                  "cut": _r(c["cut_people"].fillna(-1), 0), "ph": _r(c["person_hours"].fillna(-1), 1),
                  "xmin": _r(c["extra_min"].fillna(-1), 2), "exact": c["exact"].astype(int).tolist(),
                  "lm": (c["last_mile"] | ~c["closable"]).astype(int).tolist(),
                  "yard": (~c["closable"]).astype(int).tolist(),
                  "rank_core": [int(x) if np.isfinite(x) else -1 for x in c["rank_core"]],
                  "n_core": int((~c["last_mile"]).sum())})
        from .criticality import top_roads

        top = top_roads(c, top_n)["edge"].astype(int).tolist()
    if flows is not None:
        f = flows.sort_values("edge")
        e.update({"flow": _r(f["flow"], 0), "vc": _r(f["vc"], 2)})

    homes = points["homes"]
    if len(homes) > 40000:                        # большой город — агрегируем по узлам
        homes = homes.groupby("node", as_index=False)["pop"].sum()
        homes["lon"], homes["lat"] = net.node_lonlat[homes["node"], 0], net.node_lonlat[homes["node"], 1]
    pois = {t: {"lon": _r(df["lon"]), "lat": _r(df["lat"]), "node": df["node"].astype(int).tolist(),
                "name": df["name"].fillna("").astype(str).tolist()}
            for t, df in points["targets"].items() if t in ("school", "clinic") and len(df)}
    ll = net.node_lonlat
    return {
        "id": unit.id, "title": unit.title, "city": unit.city,
        "city_title": unit.city_cfg.get("title", unit.city), "scale": unit.scale,
        "n": net.n, "m": m, "mc": net.n_closable, "p_max": p_max,
        "bounds": [[float(ll[:, 0].min()), float(ll[:, 1].min())], [float(ll[:, 0].max()), float(ll[:, 1].max())]],
        "edges": e, "top": top,
        "orders": orders, "scenario_names": {k: KIND_RU[k] for k in orders},
        "homes": {"node": homes["node"].astype(int).tolist(), "pop": _r(homes["pop"], 1),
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
