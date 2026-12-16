"""Этап 1. Берём кусок города: загрузка графа из OSM, очистка, нарезка масштабов, характеристики.

Модель: дорога = ребро между перекрёстками (единица перекрытия: закрывается целиком, в обе стороны).
На ребре хранится, в какие стороны по нему можно ехать: fwd — от узла с меньшим номером к большему,
bwd — обратно. Односторонняя улица = только одно из направлений. Маршруты строятся по разрешённым
направлениям, а связность участка — сильная: из основной части можно и выехать, и вернуться.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import math
from pathlib import Path

import igraph as ig
import networkx as nx
import numpy as np
from scipy.cluster.vq import kmeans2

from .geo import LocalProjection
from .progress import osm_progress

log = logging.getLogger(__name__)


_OSM_SETTINGS: dict = {}


def configure_osm(osm_cfg: dict | None):
    """Адрес Overpass и ограничение частоты из config.yaml (секция osm)."""
    _OSM_SETTINGS.update(osm_cfg or {})
    urls = _OSM_SETTINGS.get("overpass_urls")
    if urls:
        import osmnx as ox

        ox.settings.overpass_url = urls[0]     # начинаем с первого сервера списка


def _ox(cache_dir: Path | None = None):
    import osmnx as ox

    urls = _OSM_SETTINGS.get("overpass_urls") or ([_OSM_SETTINGS["overpass_url"]] if "overpass_url" in _OSM_SETTINGS else [])
    if urls and ox.settings.overpass_url not in urls:
        ox.settings.overpass_url = urls[0]
    if "overpass_rate_limit" in _OSM_SETTINGS:
        ox.settings.overpass_rate_limit = bool(_OSM_SETTINGS["overpass_rate_limit"])

    ox.settings.log_console = False
    ox.settings.use_cache = True
    if cache_dir is not None:
        ox.settings.cache_folder = str(cache_dir)
    ox.settings.requests_timeout = 600
    return ox


# --------------------------------------------------------------------------- загрузка

def load_graph(name: str, place: str | None = None, point: tuple[float, float] | None = None,
               radius: float | None = None, network_type: str = "drive",
               data_dir: str | Path = "data", cache_dir: str | Path | None = None,
               force: bool = False, pbf_url: str | list | None = None, pbf_dir: str | Path | None = None,
               buffer_m: float = 0.0):
    """Скачивает дорожный граф OSM (по названию места или по точке+радиусу) и сохраняет в GraphML.

    Повторный вызов читает файл из data/, а не из интернета: результаты воспроизводятся,
    пока не удалён файл. Дата выгрузки пишется в data/<name>.meta.json.
    Если задан pbf_url — данные берутся из выгрузки региона (.osm.pbf, см. src/osm_pbf.py),
    а не из Overpass API: это в разы быстрее и не зависит от загрузки серверов. Можно дать список
    выгрузок (город + область вокруг него) — они объединяются.
    buffer_m — запас за границей: дороги снаружи нужны, чтобы видеть объезды (иначе граница
    обрезает дороги и окраины выглядят отрезанными — краевой эффект). Граница участка
    сохраняется в data/<name>_boundary.geojson без запаса.
    Возвращает (MultiDiGraph osmnx, meta).
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    gpath = data_dir / f"{name}.graphml.gz"     # сжатый GraphML: граф Петербурга без сжатия > 100 МБ
    mpath = data_dir / f"{name}.meta.json"
    ox = _ox(Path(cache_dir) if cache_dir else None)

    plain = data_dir / f"{name}.graphml"
    if plain.exists() and not gpath.exists():         # старый несжатый файл — сжимаем один раз
        _gzip_file(plain, gpath)
    if gpath.exists() and mpath.exists() and not force:
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        if float(meta.get("download_buffer_m", 0)) >= buffer_m:
            log.info("граф %s: читаю %s", name, gpath)
            return read_graphml_gz(gpath), meta
        log.info("граф %s: сохранён без запаса %.0f м за границей — собираю заново", name, buffer_m)

    if (place is None) == (point is None):
        raise ValueError("нужно задать ровно одно: place или point+radius")

    from shapely.geometry import mapping

    source = {"source": "overpass"}
    if place is not None:
        log.info("граф %s: скачиваю OSM для «%s»", name, place)
        with osm_progress("Граница города"):
            boundary = ox.geocode_to_gdf(place)
        poly = boundary.geometry.iloc[0]
        dl_poly = buffer_polygon(poly, buffer_m)
        if pbf_url:
            from . import osm_pbf

            pbfs = osm_pbf.fetch_all(pbf_url, pbf_dir or data_dir / "pbf", label=name)
            G = osm_pbf.graph_from_pbf_polygon(pbfs, dl_poly, network_type)
            source = osm_pbf.meta_for(pbf_url, pbfs)
        else:
            with osm_progress("Дороги"):
                G = ox.graph_from_polygon(dl_poly, network_type=network_type, simplify=True,
                                          retain_all=False, truncate_by_edge=True)
        area_km2 = float(ox.projection.project_gdf(boundary).area.iloc[0]) / 1e6
        query = {"place": place, "osm_display_name": str(boundary["display_name"].iloc[0])}
    else:
        if radius is None:
            raise ValueError("для point нужен radius")
        lat, lon = point
        log.info("граф %s: скачиваю OSM вокруг (%.5f, %.5f), r=%.0f м", name, lat, lon, radius)
        poly = _circle_polygon(lon, lat, radius)
        dl_poly = _circle_polygon(lon, lat, radius + buffer_m)
        if pbf_url:
            from . import osm_pbf

            pbfs = osm_pbf.fetch_all(pbf_url, pbf_dir or data_dir / "pbf", label=name)
            G = osm_pbf.graph_from_pbf_polygon(pbfs, dl_poly, network_type)
            source = osm_pbf.meta_for(pbf_url, pbfs)
        else:
            with osm_progress("Дороги"):
                G = ox.graph_from_point((lat, lon), dist=radius + buffer_m, dist_type="bbox",
                                        network_type=network_type, simplify=True, truncate_by_edge=True)
        area_km2 = math.pi * (radius / 1000) ** 2
        query = {"point": [lat, lon], "radius_m": radius}

    write_graphml_gz(G, gpath)
    (data_dir / f"{name}_boundary.geojson").write_text(json.dumps(mapping(poly)), encoding="utf-8")
    meta = {
        "name": name,
        "query": query,
        "network_type": network_type,
        "downloaded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "osmnx_version": ox.__version__,
        **({"overpass_url": ox.settings.overpass_url} if source["source"] == "overpass" else source),
        "area_km2": round(area_km2, 3),
        "download_buffer_m": buffer_m,
        "n_nodes_raw": G.number_of_nodes(),
        "n_edges_raw": G.number_of_edges(),
        "license": "© OpenStreetMap contributors, ODbL",
    }
    mpath.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return G, meta


def write_graphml_gz(G, path: Path):
    ox = _ox()
    tmp = Path(path).with_suffix("")                  # name.graphml
    ox.save_graphml(G, tmp)
    _gzip_file(tmp, Path(path))


def read_graphml_gz(path: Path):
    import gzip

    ox = _ox()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return ox.load_graphml(graphml_str=f.read())


def _gzip_file(src: Path, dst: Path):
    import gzip
    import shutil

    with open(src, "rb") as fi, gzip.open(dst, "wb", compresslevel=6) as fo:
        shutil.copyfileobj(fi, fo)
    src.unlink()


def load_boundary(name: str, data_dir: str | Path = "data"):
    from shapely.geometry import shape

    p = Path(data_dir) / f"{name}_boundary.geojson"
    return shape(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None


def _circle_polygon(lon: float, lat: float, radius: float, n: int = 128):
    from shapely.geometry import Polygon

    proj = LocalProjection(lon, lat)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xs, ys = proj.to_lonlat(np.column_stack((radius * np.cos(a), radius * np.sin(a))))
    return Polygon(zip(xs, ys))


# --------------------------------------------------------------------------- очистка

def _first(v):
    if isinstance(v, (list, tuple)):
        return v[0] if v else None
    return v


def _text(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, (list, tuple)):
        return "; ".join(dict.fromkeys(str(x) for x in v if x is not None))
    return str(v)


def _number(v) -> float:
    """'2' → 2, ['2','3'] → 3, '2;3' → 3, мусор → nan."""
    vals = v if isinstance(v, (list, tuple)) else str(v).replace(",", ";").split(";")
    out = []
    for x in vals:
        try:
            out.append(float(str(x).strip()))
        except ValueError:
            pass
    return max(out) if out else float("nan")


def _truthy(v) -> bool:
    """Тег вида bridge=yes. После упрощения osmnx склеивает участки и тег может стать списком
    ([nan, 'yes']) — тогда ребро считается мостом, если мост есть хотя бы на одном участке."""
    if isinstance(v, (list, tuple)):
        return any(_truthy(x) for x in v)
    return v not in (None, False, "no", "False", "false", "0") and not (isinstance(v, float) and math.isnan(v))


def prepare_graph(G_multi, name: str = "", hwy_speeds: dict | None = None) -> nx.Graph:
    """MultiDiGraph osmnx → граф дорог (ребро = дорога, на нём разрешённые направления fwd/bwd), крупнейшая сильно связная часть.

    На ребре: length (м), travel_time (с), speed_kph, highway, name, ref, lanes (число или nan),
    oneway, bridge, tunnel, coords — полилиния [(lon, lat), …] от узла u к узлу v.
    Узлы перенумерованы 0..N-1 в порядке OSM id (детерминированно), OSM id лежит в атрибуте osmid.
    """
    ox = _ox()
    G_multi = ox.routing.add_edge_speeds(G_multi, hwy_speeds=hwy_speeds)
    G_multi = ox.routing.add_edge_travel_times(G_multi)

    best: dict[tuple, tuple] = {}
    directions: set[tuple] = set()
    for u, v, d in G_multi.edges(data=True):
        if u == v:
            continue
        directions.add((u, v))
        key = (u, v) if u < v else (v, u)
        if key not in best or d["travel_time"] < best[key][2]["travel_time"]:
            best[key] = (u, v, d)

    H = nx.Graph()
    for a, b in best:
        for n in (a, b):
            if n not in H:
                nd = G_multi.nodes[n]
                H.add_node(n, x=float(nd["x"]), y=float(nd["y"]), osmid=int(n))
    for (a, b), (u, v, d) in best.items():
        if "geometry" in d and d["geometry"] is not None:
            coords = [(float(x), float(y)) for x, y in d["geometry"].coords]
            if u != a:                       # приводим полилинию к направлению a → b
                coords = coords[::-1]
        else:
            coords = [(H.nodes[a]["x"], H.nodes[a]["y"]), (H.nodes[b]["x"], H.nodes[b]["y"])]
        H.add_edge(
            a, b,
            length=float(d["length"]),
            travel_time=float(d["travel_time"]),
            speed_kph=float(d.get("speed_kph", float("nan"))),
            highway=str(_first(d.get("highway")) or "unclassified"),
            name=_text(d.get("name")),
            ref=_text(d.get("ref")),
            lanes=_number(d.get("lanes")) if d.get("lanes") is not None else float("nan"),
            oneway=not ((a, b) in directions and (b, a) in directions),
            fwd=(a, b) in directions,          # можно ехать a → b (a < b по номеру OSM)
            bwd=(b, a) in directions,          # можно ехать b → a
            bridge=_truthy(d.get("bridge")),
            tunnel=_truthy(d.get("tunnel")),
            coords=coords,
        )
    H = largest_component(H)
    H.graph.update({"crs": "epsg:4326", "name": name})
    return H


def arcs_digraph(G: nx.Graph) -> nx.DiGraph:
    """Ориентированный граф разрешённых направлений движения (без атрибутов fwd/bwd — в обе стороны)."""
    D = nx.DiGraph()
    D.add_nodes_from(G.nodes)
    for u, v, d in G.edges(data=True):
        a, b = (u, v) if G.nodes[u].get("osmid", u) <= G.nodes[v].get("osmid", v) else (v, u)
        if d.get("fwd", True):
            D.add_edge(a, b, **{k: d[k] for k in ("length", "travel_time") if k in d})
        if d.get("bwd", True):
            D.add_edge(b, a, **{k: d[k] for k in ("length", "travel_time") if k in d})
    return D


def largest_component(G: nx.Graph) -> nx.Graph:
    """Крупнейшая СИЛЬНО связная часть: учитывает односторонние улицы (из неё можно выехать и вернуться)."""
    if G.number_of_nodes() == 0:
        return G
    comp = max(nx.strongly_connected_components(arcs_digraph(G)), key=len)
    return relabel(G.subgraph(comp).copy())


def relabel(G: nx.Graph) -> nx.Graph:
    """Узлы → 0..N-1 в порядке osmid (или старой метки)."""
    order = sorted(G.nodes, key=lambda n: G.nodes[n].get("osmid", n))
    H = nx.relabel_nodes(G, {n: i for i, n in enumerate(order)}, copy=True)
    H.graph.update(G.graph)
    return H


def node_lonlat(G: nx.Graph) -> np.ndarray:
    return np.array([(G.nodes[i]["x"], G.nodes[i]["y"]) for i in range(G.number_of_nodes())])


# --------------------------------------------------------------------------- масштабы

def cut_circle(G: nx.Graph, center: tuple[float, float], radius_m: float, buffer_m: float = 0.0) -> nx.Graph:
    """Участок-круг (lat, lon, радиус) плюс полоса буфера шириной buffer_m.

    Узлы в буфере нужны только как объезды: у них атрибут inside=False, дороги там не перекрываются,
    жителей там не считаем, и в долю S они не входят. Берётся крупнейшая компонента всего графа."""
    lat, lon = center
    ll = node_lonlat(G)
    xy = LocalProjection(lon, lat).to_xy(ll[:, 0], ll[:, 1])
    d = np.hypot(xy[:, 0], xy[:, 1])
    H = _with_inside(G, np.flatnonzero(d <= radius_m + buffer_m), d <= radius_m)
    H.graph["area_km2"] = math.pi * (radius_m / 1000) ** 2
    H.graph["center"] = [lat, lon]
    H.graph["radius_m"] = radius_m
    H.graph["buffer_m"] = buffer_m
    return H


def cut_polygon(G: nx.Graph, polygon, buffer_m: float = 0.0, area_km2: float | None = None) -> nx.Graph:
    """То же для границы-полигона (город целиком): внутри — полигон, буфер — полоса buffer_m вокруг."""
    import shapely

    ll = node_lonlat(G)
    inside = shapely.contains_xy(polygon, ll[:, 0], ll[:, 1])
    near = shapely.contains_xy(buffer_polygon(polygon, buffer_m), ll[:, 0], ll[:, 1]) if buffer_m else inside
    H = _with_inside(G, np.flatnonzero(near | inside), inside)
    H.graph["area_km2"] = area_km2 or G.graph.get("area_km2")
    H.graph["buffer_m"] = buffer_m
    return H


def _with_inside(G: nx.Graph, keep: np.ndarray, inside_mask: np.ndarray) -> nx.Graph:
    S = G.subgraph(keep.tolist()).copy()
    for i in S.nodes:
        S.nodes[i]["inside"] = bool(inside_mask[i])
    H = largest_component(S)
    H.graph.update(G.graph)
    if not any(H.nodes[i]["inside"] for i in H.nodes):
        raise ValueError("внутри участка не осталось перекрёстков")
    return H


def buffer_polygon(polygon, buffer_m: float):
    """Полигон (lon/lat) с запасом buffer_m метров."""
    if not buffer_m:
        return polygon
    from shapely.ops import transform

    c = polygon.centroid
    proj = LocalProjection(c.x, c.y)
    fwd = lambda x, y, z=None: tuple(proj.to_xy(x, y).T)            # noqa: E731
    back = lambda x, y, z=None: proj.to_lonlat(np.column_stack((x, y)))   # noqa: E731
    return transform(back, transform(fwd, polygon).buffer(buffer_m))


def inside_subgraph(G: nx.Graph) -> nx.Graph:
    """Только внутренняя часть участка (для базовых характеристик: плотность, степень, мосты)."""
    nodes = [i for i in G.nodes if G.nodes[i].get("inside", True)]
    return G.subgraph(nodes).copy()


def auto_centers(G: nx.Graph, k: int, seed: int = 0, points: np.ndarray | None = None,
                 weights: np.ndarray | None = None) -> list[tuple[float, float]]:
    """k центров в разных частях города: взвешенный k-means.

    По умолчанию — по жилым домам с весом = жители (points = [(lon, lat)], weights = жители),
    чтобы круги попадали туда, где живут люди, а не на промзону с густой сетью проездов.
    Без points — по перекрёсткам графа. Возвращает [(lat, lon), …]."""
    if points is None or len(points) < k:
        points = node_lonlat(G)
        weights = None
    points = np.asarray(points, dtype=float)
    w = np.ones(len(points)) if weights is None else np.asarray(weights, dtype=float)
    proj = LocalProjection.around(points[:, 0], points[:, 1])
    xy = proj.to_xy(points[:, 0], points[:, 1])
    rng = np.random.default_rng(seed)
    # k-means++ инициализация с весами, затем взвешенный Ллойд
    cent = [xy[rng.choice(len(xy), p=w / w.sum())]]
    for _ in range(1, k):
        d2 = np.min([((xy - c) ** 2).sum(1) for c in cent], axis=0) * w
        cent.append(xy[rng.choice(len(xy), p=d2 / d2.sum())] if d2.sum() > 0 else xy[rng.integers(len(xy))])
    cent = np.array(cent)
    for _ in range(100):
        lab = np.argmin(((xy[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
        new = np.array([np.average(xy[lab == j], axis=0, weights=w[lab == j]) if (lab == j).any() else cent[j]
                        for j in range(k)])
        if np.allclose(new, cent, atol=0.5):
            break
        cent = new
    lon, lat = proj.to_lonlat(cent)
    return [(round(float(a), 6), round(float(b), 6)) for a, b in zip(lat, lon)]


# --------------------------------------------------------------------------- характеристики

def base_stats(G: nx.Graph, area_km2: float | None = None) -> dict:
    """Базовые характеристики участка (строка таблицы этапа 1)."""
    n, m = G.number_of_nodes(), G.number_of_edges()
    edges = np.array(list(G.edges()), dtype=np.int64).reshape(-1, 2)
    length_km = sum(d["length"] for *_, d in G.edges(data=True)) / 1000
    deg = np.bincount(edges.ravel(), minlength=n)
    g = ig.Graph(n=n, edges=edges.tolist())
    bridges = g.bridges()
    blen = sum(G.edges[tuple(edges[b])]["length"] for b in bridges) / 1000
    if area_km2 is None:
        area_km2 = G.graph.get("area_km2") or hull_area_km2(G)
    oneway = sum(1 for *_, d in G.edges(data=True) if not (d.get("fwd", True) and d.get("bwd", True)))
    return {
        "n_nodes": n,
        "n_edges": m,
        "oneway_share": round(oneway / m, 4) if m else float("nan"),
        "length_km": round(length_km, 3),
        "area_km2": round(float(area_km2), 4),
        "road_density_km_km2": round(length_km / area_km2, 3) if area_km2 else float("nan"),
        "node_density_km2": round(n / area_km2, 2) if area_km2 else float("nan"),
        "mean_degree": round(2 * m / n, 4) if n else float("nan"),
        "dead_end_share": round(float((deg == 1).mean()), 4) if n else float("nan"),
        # коэффициент ячеистости α = (m − n + 1)/(2n − 5): доля «лишних» рёбер = обходных путей
        "meshedness": round((m - n + 1) / (2 * n - 5), 4) if n > 2 else float("nan"),
        "cyclomatic": m - n + 1,
        "graph_bridges": len(bridges),
        "graph_bridges_share": round(len(bridges) / m, 4) if m else float("nan"),
        "graph_bridges_km": round(blen, 3),
        "osm_bridges": int(sum(1 for *_, d in G.edges(data=True) if d.get("bridge"))),
    }


def hull_area_km2(G: nx.Graph) -> float:
    from scipy.spatial import ConvexHull

    ll = node_lonlat(G)
    if len(ll) < 3:
        return float("nan")
    xy = LocalProjection.around(ll[:, 0], ll[:, 1]).to_xy(ll[:, 0], ll[:, 1])
    return float(ConvexHull(xy).volume) / 1e6


# --------------------------------------------------------------------------- эталонная решётка

def make_grid(L: int, spacing_m: float = 100.0, speed_kph: float = 40.0,
              lat0: float = 0.0, lon0: float = 0.0) -> nx.Graph:
    """Квадратная решётка L×L в том же формате, что и город (для проверки кода: порог связей 0,5)."""
    proj = LocalProjection(lon0, lat0)
    ij = np.array([(i, j) for i in range(L) for j in range(L)], dtype=float)
    lon, lat = proj.to_lonlat(ij[:, ::-1] * spacing_m)
    G = nx.Graph()
    for k in range(L * L):
        G.add_node(k, x=float(lon[k]), y=float(lat[k]), osmid=k)
    tt = spacing_m / (speed_kph / 3.6)
    for i in range(L):
        for j in range(L):
            a = i * L + j
            for b, nm in ((a + 1, f"улица {i + 1}"), (a + L, f"проезд {j + 1}")):
                if (nm.startswith("улица") and j + 1 < L) or (nm.startswith("проезд") and i + 1 < L):
                    G.add_edge(a, b, length=spacing_m, travel_time=tt, speed_kph=speed_kph,
                               highway="residential", name=nm, ref="", lanes=2.0, oneway=False,
                               bridge=False, tunnel=False,
                               coords=[(G.nodes[a]["x"], G.nodes[a]["y"]), (G.nodes[b]["x"], G.nodes[b]["y"])])
    G.graph.update({"crs": "epsg:4326", "name": f"grid{L}",
                    "area_km2": ((L - 1) * spacing_m / 1000) ** 2})
    return G
