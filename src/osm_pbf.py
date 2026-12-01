"""Загрузка OSM из готовой выгрузки региона (.osm.pbf) вместо Overpass API.

Overpass медленный не из-за канала, а потому что сервер минутами собирает ответ (и часто
отвечает 502/504). Выгрузка области — обычный файл с CDN: качается на полной скорости канала,
с известным размером (виден процент и оставшееся время), и кладётся в data/pbf/ один раз.

Дальше всё как у osmnx.graph_from_polygon / features_from_polygon:
  * те же фильтры дорог (`drive_service` и др.) — `osmnx._overpass._network_filter_matches`;
  * координаты узлов хранит C-индекс osmium, в Python попадают только дороги/здания в рамке города;
  * граф собирается `osmnx.graph._create_graph`, обрезается по границе, упрощается, крупнейшая компонента;
  * объекты (дома, школы…) собираются `osmnx.features._create_gdf`, включая мультиполигоны.
Поэтому граф и точки получаются такими же, как при загрузке через Overpass.
"""
from __future__ import annotations

import datetime as dt
import logging
import time
from pathlib import Path

import networkx as nx

from .progress import download_file

log = logging.getLogger(__name__)


def pbf_path(url: str, pbf_dir: Path) -> Path:
    return Path(pbf_dir) / url.rstrip("/").split("/")[-1]


def fetch_pbf(url: str, pbf_dir: str | Path, force: bool = False, label: str = "") -> Path:
    """Скачивает выгрузку региона (если её ещё нет) с прогрессом в консоли."""
    path = pbf_path(url, Path(pbf_dir))
    if path.exists() and not force:
        log.info("выгрузка %s уже есть (%.0f МБ)", path.name, path.stat().st_size / 1e6)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    download_file(url, path, label or path.name)
    return path


def fetch_all(urls, pbf_dir: str | Path, label: str = "", force: bool = False) -> list[Path]:
    """Одна ссылка или список (например, город + область вокруг него — для запаса за границей)."""
    urls = [urls] if isinstance(urls, str) else list(urls)
    return [fetch_pbf(u, pbf_dir, force=force, label=f"выгрузка OSM ({label}: {pbf_path(u, Path(pbf_dir)).name})")
            for u in urls]


def _files(pbf) -> list[str]:
    return [str(p) for p in (pbf if isinstance(pbf, (list, tuple)) else [pbf])]


def pbf_timestamp(path: Path) -> str | None:
    """Дата среза OSM, записанная в заголовке выгрузки."""
    import osmium

    try:
        h = osmium.io.Reader(str(path), osmium.osm.osm_entity_bits.NOTHING).header()
        ts = h.get("osmosis_replication_timestamp")
        return ts or None
    except Exception:  # noqa: BLE001
        return None


def _bbox(polygon, buffer_deg: float = 0.0):
    x0, y0, x1, y1 = polygon.bounds
    return x0 - buffer_deg, y0 - buffer_deg, x1 + buffer_deg, y1 + buffer_deg


def _way_coords(way):
    """[(ref, lon, lat)] узлов линии или None, если у какого-то узла нет координат (край выгрузки)."""
    out = []
    for n in way.nodes:
        loc = n.location
        if not loc.valid():
            return None
        out.append((n.ref, loc.lon, loc.lat))
    return out


def _touches(coords, bb) -> bool:
    x0, y0, x1, y1 = bb
    return any(x0 <= x <= x1 and y0 <= y <= y1 for _, x, y in coords)


class _Ticker:
    """Раз в 5 с пишет, сколько объектов просмотрено — чтобы было видно, что чтение идёт."""

    def __init__(self, label: str):
        self.label, self.t0, self.last, self.n = label, time.time(), time.time(), 0

    def tick(self, extra: str = ""):
        self.n += 1
        if self.n % 5000 == 0 and time.time() - self.last >= 5:
            self.last = time.time()
            log.info("%s: просмотрено %s объектов %s(%.0f с)", self.label, f"{self.n:,}".replace(",", " "),
                     extra, self.last - self.t0)


def graph_from_pbf_polygon(pbf: str | Path, polygon, network_type: str = "drive_service",
                           truncate_by_edge: bool = True) -> nx.MultiDiGraph:
    """Аналог osmnx.graph_from_polygon, но данные берутся из файла выгрузки."""
    import osmium
    from osmnx import _overpass, graph as oxgraph, projection, simplification, stats, truncate

    t0 = time.time()
    # как в osmnx: строим граф по полигону с буфером 500 м, упрощаем, потом режем по полигону
    poly_proj, crs = projection.project_geometry(polygon)
    poly_buff, _ = projection.project_geometry(poly_proj.buffer(500), crs=crs, to_latlong=True)
    bb = _bbox(poly_buff)

    ways, nodes = {}, {}
    tick = _Ticker("дороги из .pbf")
    for f in _files(pbf):                # несколько выгрузок: линия берётся из той, где она целая
        fp = (osmium.FileProcessor(f, osmium.osm.NODE | osmium.osm.WAY)
              .with_locations()
              .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
              .with_filter(osmium.filter.KeyFilter("highway")))
        for w in fp:
            tick.tick()
            if w.id in ways:
                continue
            tags = dict(w.tags)
            if not _overpass._network_filter_matches(network_type, tags):
                continue
            coords = _way_coords(w)
            if coords is None or len(coords) < 2 or not _touches(coords, bb):
                continue
            ways[w.id] = {"type": "way", "id": w.id, "nodes": [r for r, _, _ in coords], "tags": tags}
            for r, x, y in coords:
                nodes[r] = (x, y)
    ways = list(ways.values())
    if not ways:
        raise ValueError("в выгрузке нет дорог внутри границы — та ли область скачана?")
    elements = ways + [{"type": "node", "id": i, "lon": x, "lat": y, "tags": {}} for i, (x, y) in nodes.items()]
    log.info("дороги из .pbf: %d линий, %d узлов в рамке города (%.0f с)", len(ways), len(nodes), time.time() - t0)

    G = oxgraph._create_graph([{"elements": elements}], bidirectional=False)
    G = truncate.truncate_graph_polygon(G, poly_buff, truncate_by_edge=False)
    G = truncate.largest_component(G, strongly=False)
    G = simplification.simplify_graph(G)
    G = truncate.truncate_graph_polygon(G, polygon, truncate_by_edge=truncate_by_edge)
    G = truncate.largest_component(G, strongly=False)
    nx.set_node_attributes(G, values=stats.count_streets_per_node(G), name="street_count")
    return G


def _tags_match(tags: dict, query: dict) -> bool:
    for k, v in query.items():
        if k not in tags:
            continue
        if v is True or (isinstance(v, str) and tags[k] == v) or (isinstance(v, (list, tuple)) and tags[k] in v):
            return True
    return False


def features_from_pbf_polygon(pbf: str | Path, polygon, tags: dict):
    """Аналог osmnx.features_from_polygon по файлу выгрузки (точки, линии, мультиполигоны)."""
    import osmium
    from osmnx import features

    t0 = time.time()
    bb = _bbox(polygon, 0.002)
    keys = list(tags)
    elements, node_xy, rels, member_ids = [], {}, {}, set()
    seen_obj = set()
    tick = _Ticker("здания и точки из .pbf")
    for f in _files(pbf):
        fp = (osmium.FileProcessor(f)
              .with_locations()
              .with_filter(osmium.filter.KeyFilter(*keys)))
        for o in fp:
            tick.tick()
            t = dict(o.tags)
            if not _tags_match(t, tags):
                continue
            if o.is_node():
                x, y = o.location.lon, o.location.lat
                if ("n", o.id) not in seen_obj and bb[0] <= x <= bb[2] and bb[1] <= y <= bb[3]:
                    seen_obj.add(("n", o.id))
                    elements.append({"type": "node", "id": o.id, "lon": x, "lat": y, "tags": t})
            elif o.is_way():
                if ("w", o.id) in seen_obj:
                    continue
                coords = _way_coords(o)
                if coords is None or len(coords) < 2 or not _touches(coords, bb):
                    continue
                seen_obj.add(("w", o.id))
                elements.append({"type": "way", "id": o.id, "nodes": [r for r, _, _ in coords], "tags": t})
                node_xy.update({r: (x, y) for r, x, y in coords})
            elif o.is_relation() and t.get("type") == "multipolygon" and o.id not in rels:
                mem = [{"type": {"w": "way", "n": "node", "r": "relation"}[m.type], "ref": m.ref, "role": m.role}
                       for m in o.members]
                rels[o.id] = {"type": "relation", "id": o.id, "members": mem, "tags": t}
                member_ids.update(m["ref"] for m in mem if m["type"] == "way")
    rels = list(rels.values())

    if rels:      # вторым проходом достаём контуры мультиполигонов (у них самих тегов обычно нет)
        mways = {}
        for f in _files(pbf):
            fp2 = (osmium.FileProcessor(f, osmium.osm.NODE | osmium.osm.WAY)
                   .with_locations()
                   .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
                   .with_filter(osmium.filter.IdFilter(member_ids)))
            for w in fp2:
                coords = _way_coords(w)
                if coords is not None and w.id not in mways:
                    mways[w.id] = coords
        seen = {e["id"] for e in elements if e["type"] == "way"}
        for r in rels:
            ws = [mways[m["ref"]] for m in r["members"] if m["type"] == "way" and m["ref"] in mways]
            if not any(_touches(c, bb) for c in ws):
                continue
            elements.append(r)
            for m in r["members"]:
                if m["type"] == "way" and m["ref"] in mways and m["ref"] not in seen:
                    c = mways[m["ref"]]
                    elements.append({"type": "way", "id": m["ref"], "nodes": [x for x, _, _ in c], "tags": {}})
                    node_xy.update({x: (lo, la) for x, lo, la in c})
                    seen.add(m["ref"])
    tagged = {e["id"] for e in elements if e["type"] == "node"}
    elements += [{"type": "node", "id": i, "lon": x, "lat": y, "tags": {}} for i, (x, y) in node_xy.items()
                 if i not in tagged]
    log.info("здания и точки из .pbf: %d объектов (%.0f с)", sum(1 for e in elements if e.get("tags")),
             time.time() - t0)
    return features._create_gdf([{"elements": elements}], polygon, tags)


def meta_for(urls, paths) -> dict:
    urls = [urls] if isinstance(urls, str) else list(urls)
    paths = paths if isinstance(paths, (list, tuple)) else [paths]
    ts = [pbf_timestamp(p) for p in paths]
    return {"source": "pbf", "pbf_url": urls if len(urls) > 1 else urls[0],
            "pbf_file": [p.name for p in paths] if len(paths) > 1 else paths[0].name,
            "pbf_osm_timestamp": min([t for t in ts if t], default=None),
            "pbf_file_mtime_utc": dt.datetime.fromtimestamp(min(p.stat().st_mtime for p in paths), dt.timezone.utc)
            .isoformat(timespec="seconds")}
