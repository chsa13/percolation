"""Этап 2. Важные точки: дома (источники) и цели (школы, вузы, поликлиники, магазины, офисы).

Каждая точка привязывается к ближайшему перекрёстку графа; население домов оценивается
по числу квартир или этажности × площади, затем (если задано) нормируется на население города.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .geo import LocalProjection, snap

log = logging.getLogger(__name__)

RES_BUILDINGS = ["residential", "apartments", "house", "detached", "semidetached_house",
                 "terrace", "dormitory", "bungalow", "cabin"]
AMENITY_CAT = {
    "school": "school", "kindergarten": "kindergarten",
    "university": "university", "college": "university",
    "clinic": "clinic", "hospital": "clinic", "doctors": "clinic",
}
OSM_TAGS = {
    "building": RES_BUILDINGS + ["yes"],          # building=yes — жилой, если стоит в жилой зоне
    "landuse": ["residential"],
    "amenity": list(AMENITY_CAT),
    "shop": True,
    "office": True,
}
CATEGORY_RU = {
    "home": "дом", "school": "школа", "kindergarten": "детсад", "university": "вуз",
    "clinic": "поликлиника/больница", "shop": "магазин", "office": "офис",
}


def load_pois(name: str, data_dir: str | Path = "data", polygon=None,
              point: tuple[float, float] | None = None, radius: float | None = None,
              cache_dir: str | Path | None = None, force: bool = False,
              pbf_file: str | Path | None = None) -> pd.DataFrame:
    """Скачивает точки интереса OSM в тех же границах, что и граф, и сохраняет в data/<name>_pois.parquet.

    Колонки: category, lon, lat, building, flats, levels, area_m2, name, osm_id.
    """
    from .graph import _ox

    path = Path(data_dir) / f"{name}_pois.parquet"
    if path.exists() and not force:
        log.info("точки %s: читаю %s", name, path)
        return pd.read_parquet(path)
    ox = _ox(Path(cache_dir) if cache_dir else None)
    log.info("точки %s: скачиваю OSM", name)
    from .progress import osm_progress

    if pbf_file is not None:
        from .osm_pbf import features_from_pbf_polygon

        if polygon is None:
            from .graph import _circle_polygon

            polygon = _circle_polygon(point[1], point[0], radius)
        gdf = features_from_pbf_polygon(pbf_file, polygon, OSM_TAGS)
    elif polygon is not None:
        with osm_progress("Точки интереса (дома, школы, магазины…)"):
            gdf = ox.features_from_polygon(polygon, OSM_TAGS)
    else:
        with osm_progress("Точки интереса (дома, школы, магазины…)"):
            gdf = ox.features_from_point(point, OSM_TAGS, dist=radius)
    df = classify(gdf)
    df.to_parquet(path, index=False)
    meta_path = Path(data_dir) / f"{name}.meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["pois_counts"] = df["category"].value_counts().to_dict()
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return df


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype("string").str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")


def classify(gdf) -> pd.DataFrame:
    """GeoDataFrame из OSM → таблица точек с категорией. Порядок: amenity → жилой дом → магазин → офис."""
    from .graph import _ox

    ox = _ox()
    gdf = gdf.reset_index()
    proj = ox.projection.project_gdf(gdf)
    area = proj.geometry.area.to_numpy()
    cent = proj.geometry.centroid.to_crs(epsg=4326)

    def col(c):
        return gdf[c] if c in gdf.columns else pd.Series([None] * len(gdf), index=gdf.index)

    cat = col("amenity").map(AMENITY_CAT)
    is_home = col("building").isin(RES_BUILDINGS)
    # building=yes считаем жилым, если его центр внутри landuse=residential (так размечена
    # большая часть многоэтажек в российских городах)
    zones = proj[(col("landuse") == "residential").to_numpy() & col("building").isna().to_numpy()
                 & proj.geometry.geom_type.isin(["Polygon", "MultiPolygon"]).to_numpy()]
    if len(zones):
        bare = (col("building") == "yes") & col("amenity").isna() & col("shop").isna() & col("office").isna()
        pts = proj.geometry.centroid[bare.to_numpy()]
        inside = zones.sindex.query(pts, predicate="within")[0]
        idx = pts.index[np.unique(inside)]
        is_home = is_home | gdf.index.isin(idx)
    cat = cat.where(cat.notna(), np.where(is_home, "home", None))
    cat = cat.where(cat.notna(), np.where(col("shop").notna(), "shop", None))
    cat = cat.where(cat.notna(), np.where(col("office").notna(), "office", None))
    df = pd.DataFrame({
        "category": cat,
        "lon": cent.x.to_numpy(),
        "lat": cent.y.to_numpy(),
        "building": col("building").astype("string"),
        "flats": _num(col("building:flats")),
        "levels": _num(col("building:levels")),
        "area_m2": area,
        "name": col("name").astype("string"),
        "osm_id": (col("element").astype(str) + "/" + col("id").astype(str)),
    })
    return df[df["category"].notna()].reset_index(drop=True)


def estimate_population(homes: pd.DataFrame, persons_per_flat: float = 2.3,
                        m2_per_person: float = 30, living_ratio: float = 0.7,
                        default_levels: dict | None = None, total: float | None = None) -> np.ndarray:
    """Жители каждого дома: квартиры × persons_per_flat, иначе площадь × этажи × living_ratio / m2_per_person.
    Если задан total (население города), веса нормируются на него."""
    default_levels = default_levels or {}
    levels = homes["levels"].to_numpy(dtype=float)
    fallback = homes["building"].map(lambda b: default_levels.get(str(b), 2)).to_numpy(dtype=float)
    levels = np.where(np.isfinite(levels) & (levels > 0), levels, fallback)
    area = homes["area_m2"].to_numpy(dtype=float)
    by_area = area * levels * living_ratio / m2_per_person
    by_area = np.where(area > 0, by_area, persons_per_flat)          # дом-точка без контура
    flats = homes["flats"].to_numpy(dtype=float)
    pop = np.where(np.isfinite(flats) & (flats > 0), flats * persons_per_flat, by_area)
    pop = np.maximum(pop, 1.0)
    if total:
        pop = pop * (float(total) / pop.sum())
    return pop


def population_factor(pois: pd.DataFrame, settings: dict, population_total: float | None,
                      center=None, radius_m=None, polygon=None) -> float:
    """Множитель, переводящий оценку по зданиям в население города (1, если оно не задано).
    Один множитель на весь город — плотность населения в участках-кругах не искажается.
    Считается только по домам внутри границы города (без запаса за ней)."""
    if not population_total:
        return 1.0
    homes = pois[(pois["category"] == "home").to_numpy() & in_area(pois, center, radius_m, polygon)]
    pp = settings["population"]
    raw = estimate_population(homes, pp["persons_per_flat"], pp["m2_per_person"],
                              pp["living_ratio"], pp.get("default_levels"))
    return float(population_total) / float(raw.sum()) if raw.sum() > 0 else 1.0


def in_area(df: pd.DataFrame, center=None, radius_m=None, polygon=None, buffer_m: float = 0.0) -> np.ndarray:
    """Маска точек внутри участка (круг center/radius_m или polygon), расширенного на buffer_m."""
    if center is not None:
        lat, lon = center
        cxy = LocalProjection(lon, lat).to_xy(df["lon"], df["lat"])
        return np.hypot(cxy[:, 0], cxy[:, 1]) <= radius_m + buffer_m
    if polygon is not None:
        import shapely

        from .graph import buffer_polygon

        return shapely.contains_xy(buffer_polygon(polygon, buffer_m), df["lon"].to_numpy(), df["lat"].to_numpy())
    return np.ones(len(df), dtype=bool)


def attach(pois: pd.DataFrame, node_lonlat: np.ndarray, settings: dict, pop_factor: float = 1.0,
           center: tuple[float, float] | None = None, radius_m: float | None = None,
           polygon=None, buffer_m: float = 0.0, node_inside: np.ndarray | None = None) -> dict:
    """Привязывает точки к ближайшим узлам участка.

    Возвращает {"homes": DataFrame(node, pop, lon, lat), "targets": {тип: DataFrame(node, lon, lat, name)}}.
    Жители — только внутри участка (круг center/radius_m или polygon) и привязываются только к внутренним
    перекрёсткам; школы, магазины и т. п. — и в полосе буфера: к ним можно ехать через границу.
    """
    proj = LocalProjection.around(node_lonlat[:, 0], node_lonlat[:, 1])
    node_xy = proj.to_xy(node_lonlat[:, 0], node_lonlat[:, 1])
    inside_pts = in_area(pois, center, radius_m, polygon)
    near_pts = in_area(pois, center, radius_m, polygon, buffer_m) if buffer_m else inside_pts
    max_d = settings["poi"]["snap_max_dist_m"]
    df = pois[near_pts]
    homes = pois[inside_pts & (pois["category"] == "home").to_numpy()].copy()
    pp = settings["population"]
    homes["pop"] = pop_factor * estimate_population(homes, pp["persons_per_flat"], pp["m2_per_person"],
                                                    pp["living_ratio"], pp.get("default_levels"))
    if node_inside is not None and not node_inside.all():
        idx = np.flatnonzero(node_inside)         # дом внутри — к внутреннему перекрёстку
        hn, _ = snap(node_xy[idx], proj.to_xy(homes["lon"], homes["lat"]), max_d)
        homes["node"] = np.where(hn >= 0, idx[np.maximum(hn, 0)], -1)
    else:
        homes["node"], _ = snap(node_xy, proj.to_xy(homes["lon"], homes["lat"]), max_d)
    homes = homes[homes["node"] >= 0]
    targets = {}
    for t in settings["poi"]["target_types"]:
        sub = df[df["category"] == t].copy()
        sub["node"], _ = snap(node_xy, proj.to_xy(sub["lon"], sub["lat"]), max_d)
        targets[t] = sub[sub["node"] >= 0][["node", "lon", "lat", "name"]].reset_index(drop=True)
    return {"homes": homes[["node", "pop", "lon", "lat"]].reset_index(drop=True), "targets": targets}


def grid_pois(G, seed: int = 0, target_types=("school", "kindergarten", "clinic", "shop", "office"),
              per_100_nodes: dict | None = None) -> dict:
    """Синтетические точки для решётки: в каждом узле дом на 100 жителей, цели — случайные узлы."""
    per = per_100_nodes or {"school": 1, "kindergarten": 1, "clinic": 0.25, "shop": 2, "office": 1}
    rng = np.random.default_rng(seed)
    n = G.number_of_nodes()
    ll = np.array([(G.nodes[i]["x"], G.nodes[i]["y"]) for i in range(n)])
    homes = pd.DataFrame({"node": np.arange(n), "pop": 100.0, "lon": ll[:, 0], "lat": ll[:, 1]})
    targets = {}
    for t in target_types:
        k = max(1, int(round(per.get(t, 1) * n / 100)))
        nodes = np.sort(rng.choice(n, size=k, replace=False))
        targets[t] = pd.DataFrame({"node": nodes, "lon": ll[nodes, 0], "lat": ll[nodes, 1], "name": t})
    return {"homes": homes, "targets": targets}
