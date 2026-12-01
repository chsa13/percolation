"""Загрузка из .osm.pbf: синтетический файл → граф (с фильтром drive_service) и объекты."""
import pytest

osmium = pytest.importorskip("osmium")

from shapely.geometry import box  # noqa: E402

from src.osm_pbf import features_from_pbf_polygon, graph_from_pbf_polygon  # noqa: E402
from src.poi import OSM_TAGS, classify  # noqa: E402


def make_pbf(path):
    """Сетка 4×4 улиц (шаг ~110 м) + парковка (должна отфильтроваться) + дом и школа."""
    nid = lambda i, j: 1000 + i * 10 + j  # noqa: E731
    with osmium.SimpleWriter(str(path)) as w:
        for i in range(4):
            for j in range(4):
                w.add_node(osmium.osm.mutable.Node(id=nid(i, j), location=(30.0 + 0.002 * j, 60.0 + 0.001 * i)))
        w.add_node(osmium.osm.mutable.Node(id=1, location=(30.0011, 60.0011), tags={"amenity": "school", "name": "Школа 1"}))
        house = [(30.0012, 60.0021), (30.0016, 60.0021), (30.0016, 60.0024), (30.0012, 60.0024)]
        for k, (x, y) in enumerate(house):
            w.add_node(osmium.osm.mutable.Node(id=50 + k, location=(x, y)))
        wid = 1
        for i in range(4):
            w.add_way(osmium.osm.mutable.Way(id=wid, nodes=[nid(i, j) for j in range(4)],
                                             tags={"highway": "residential", "name": f"улица {i}"}))
            wid += 1
        for j in range(4):
            w.add_way(osmium.osm.mutable.Way(id=wid, nodes=[nid(i, j) for i in range(4)],
                                             tags={"highway": "service"}))
            wid += 1
        w.add_way(osmium.osm.mutable.Way(id=99, nodes=[nid(0, 0), nid(3, 3)],
                                         tags={"highway": "service", "service": "parking_aisle"}))
        w.add_way(osmium.osm.mutable.Way(id=200, nodes=[50, 51, 52, 53, 50],
                                         tags={"building": "apartments", "building:levels": "5"}))


def test_graph_and_features_from_pbf(tmp_path):
    pbf = tmp_path / "t.osm.pbf"
    make_pbf(pbf)
    poly = box(29.99, 59.99, 30.02, 60.01)
    G = graph_from_pbf_polygon(pbf, poly, "drive_service")
    assert G.number_of_nodes() == 12                  # 16 узлов сетки минус 4 угла (степень 2 — не перекрёсток)
    assert not any(d.get("osmid") == 99 for *_, d in G.edges(data=True))   # парковка отфильтрована
    assert all("length" in d for *_, d in G.edges(data=True))
    df = classify(features_from_pbf_polygon(pbf, poly, OSM_TAGS))
    assert set(df["category"]) == {"home", "school"}
    assert df.loc[df["category"] == "home", "levels"].iloc[0] == 5


def test_pbf_clip_by_polygon(tmp_path):
    pbf = tmp_path / "t.osm.pbf"
    make_pbf(pbf)
    G = graph_from_pbf_polygon(pbf, box(29.999, 59.999, 30.0025, 60.0015), "drive_service", truncate_by_edge=False)
    assert 0 < G.number_of_nodes() < 12
