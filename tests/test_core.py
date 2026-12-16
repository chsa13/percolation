"""Санити-чеки: эталонная решётка, мост к острову, воспроизводимость сценариев, сверка метрик."""
import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src import graph as gr
from src import poi
from src.metrics import Evaluator, evaluate, find_threshold, summarize, thresholds
from src.network import Network
from src.scenarios import KINDS, n_remove, removal_order, scenario, scenario_graph
from src.simulate import run_monte_carlo


def grid_net(L=12, seed=0):
    G = gr.make_grid(L)
    pts = poi.grid_pois(G, seed)
    net = Network.build(G, pts, f"grid{L}")
    net.compute_betweenness()
    return net, pts


def island_net(island_targets=False, island_pop=10.0):
    """Две решётки 4×4, соединённые единственным мостом; школа и поликлиника на «материке»
    (и на острове, если island_targets)."""
    A = gr.make_grid(4)
    B = nx.relabel_nodes(gr.make_grid(4), lambda x: x + 16)
    for n in B.nodes:
        B.nodes[n]["x"] += 0.01
        B.nodes[n]["osmid"] = n
    G = nx.union(A, B)
    G.add_edge(3, 16, length=100.0, travel_time=9.0, speed_kph=40.0, highway="primary", name="Мост",
               ref="", lanes=2.0, oneway=False, bridge=True, tunnel=False,
               coords=[(G.nodes[3]["x"], G.nodes[3]["y"]), (G.nodes[16]["x"], G.nodes[16]["y"])])
    homes = pd.DataFrame({"node": list(range(32)), "pop": [10.0] * 16 + [island_pop] * 16, "lon": 0.0, "lat": 0.0})
    tnodes = [0, 31] if island_targets else [0]
    tg = {t: pd.DataFrame({"node": tnodes, "lon": 0.0, "lat": 0.0, "name": t}) for t in ("school", "clinic")}
    net = Network.build(G, {"homes": homes, "targets": tg}, "island")
    net.compute_betweenness()
    return net


def test_grid_threshold_near_half():
    net, _ = grid_net(40)
    p = np.round(np.arange(0.3, 0.71, 0.02), 3)
    df, _ = run_monte_carlo(net, ["random"], p, repeats=30, seed=1, n_jobs=1)
    thr = thresholds(summarize(df)).set_index("scenario").loc["random"]
    assert abs(thr["pc_peak"] - 0.5) <= 0.06
    assert abs(thr["pc_half"] - 0.5) <= 0.08


def test_single_bridge_cuts_island():
    net = island_net()
    bridge = int(np.flatnonzero(net.edge_attr["name"] == "Мост")[0])
    assert bridge in set(net.graph_bridges().tolist())
    r = Evaluator(net).evaluate([bridge])
    assert r["iso_any"] == pytest.approx(0.5)          # половина жителей на острове
    assert r["S"] == pytest.approx(0.5)
    assert r["cut_people"] == pytest.approx(160)


def test_island_with_own_school_is_still_cut_from_city():
    """Район со своей школой и поликлиникой, связанный с городом одной дорогой (Коммунар во Владимире):
    перекрытие дороги отрезает его жителей от главной части города."""
    net = island_net(island_targets=True, island_pop=5.0)
    bridge = int(np.flatnonzero(net.edge_attr["name"] == "Мост")[0])
    r = Evaluator(net).evaluate([bridge])
    assert r["iso_school"] == 0.0                         # школа рядом есть у всех
    assert r["cut_people"] == pytest.approx(80)           # но остров (16 × 5 жит.) отрезан от города
    assert r["iso_city"] == pytest.approx(80 / 240)
    pairs = {"homes": dict(zip(net.home_nodes.tolist(), net.home_pop.tolist())),
             "targets": {t: net.targets[t].tolist() for t in net.targets}}
    G2 = net.G.copy()
    G2.remove_edge(*net.edges[bridge])
    assert evaluate(net.G, G2, pairs)["iso_any"] == pytest.approx(r["iso_any"])


def test_scenarios_reproducible_and_nested():
    net, _ = grid_net(15)
    for kind in KINDS:
        a = removal_order(net, kind, seed=7, rep=3, limit=net.m // 2)
        b = removal_order(net, kind, seed=7, rep=3, limit=net.m // 2)
        assert np.array_equal(a, b), kind
        assert len(np.unique(a)) == len(a), kind
        s1 = scenario(net, kind, 0.1, seed=7, rep=3)
        s2 = scenario(net, kind, 0.2, seed=7, rep=3)
        assert len(s1) == n_remove(net.m, 0.1)
        assert set(s1) <= set(s2), kind
    assert not np.array_equal(removal_order(net, "random", 7, 0), removal_order(net, "random", 7, 1))


def test_repair_chunks_are_connected():
    net, _ = grid_net(15)
    order = removal_order(net, "repair", seed=1, params={"repair_chunk": [5, 5]}, limit=5)
    H = nx.Graph([tuple(net.edges[e]) for e in order])
    assert nx.is_connected(H)


def test_fast_metrics_match_networkx_reference():
    net, pts = grid_net(10)
    ev = Evaluator(net, ("school", "clinic"))
    removed = scenario(net, "random", 0.25, seed=3)
    fast = ev.evaluate(removed)
    pairs = {"homes": dict(zip(net.home_nodes.tolist(), net.home_pop.tolist())),
             "targets": {t: net.targets[t].tolist() for t in net.targets}}
    ref = evaluate(net.G, scenario_graph(net, "random", 0.25, seed=3), pairs)
    for k in ("S", "S2", "dL", "dT", "iso_city", "iso_any"):
        assert fast[k] == pytest.approx(ref[k], rel=1e-9, abs=1e-12), k


def test_threshold_helper():
    p = np.linspace(0, 1, 11)
    S = 1 - p
    S2 = np.exp(-((p - 0.6) ** 2) / 0.01)
    t = find_threshold(p, S, S2)
    assert t["pc_half"] == pytest.approx(0.6)  # S = 0,5 ещё не ниже порога
    assert t["pc_peak"] == pytest.approx(0.6)


def test_flows_conservation_and_bpr():
    from src.flows import FlowModel

    net, _ = grid_net(8)
    cfg = {"method": "incremental", "incremental_parts": 4, "fw_max_iter": 20, "fw_gap": 1e-3,
           "bpr_alpha": 0.15, "bpr_beta": 4, "trips_per_resident": 0.1, "gravity_beta_per_min": 0.1,
           "max_zones": 30, "attraction": {"office": 10, "shop": 3, "school": 5},
           "lanes_per_direction": {"default": 1}, "lane_capacity": {"default": 600}}
    m = FlowModel(net, cfg)
    r = m.assign()
    assert r["lost_trips"] == pytest.approx(0)
    assert np.all(r["time"] >= net.travel_time - 1e-9)
    fw = m.assign(method="frank_wolfe")
    assert fw["vehicle_hours"] <= r["vehicle_hours"] * 1.05     # равновесие не хуже инкрементальной


def test_bridge_tag_survives_simplification():
    from src.graph import _truthy

    assert _truthy([float("nan"), "yes"])
    assert _truthy("viaduct")
    assert not _truthy([float("nan"), "no"])
    assert not _truthy(None)


def test_yards_are_never_closed():
    """Дворовые проезды (service) остаются в графе, но ни один сценарий их не перекрывает."""
    net, _ = grid_net(15)
    hw = net.edge_attr["highway"].to_numpy().copy()
    hw[::3] = "service"
    net.edge_attr["highway"] = hw
    net.set_closable(["service", "living_street"])
    yard = set(np.flatnonzero(hw == "service").tolist())
    for kind in KINDS:
        removed = scenario(net, kind, 0.5, seed=1)
        assert len(removed) == n_remove(net.n_closable, 0.5), kind
        assert not (set(removed.tolist()) & yard), kind


def test_buffer_ring_is_detour_only():
    """Полоса буфера за границей: в долю S не входит, не перекрывается, но даёт объезд."""
    G = gr.make_grid(10)
    center = (G.nodes[55]["y"], G.nodes[55]["x"])
    H = gr.cut_circle(G, center, 250, buffer_m=300)          # внутри — круг 250 м, вокруг 300 м буфера
    pts = poi.grid_pois(H, 0)
    net = Network.build(H, pts, "buf")
    net.compute_betweenness()
    net.set_closable([])
    assert 0 < net.n_inside < net.n
    assert not net.closable[~(net.inside[net.edges[:, 0]] & net.inside[net.edges[:, 1]])].any()
    r0 = Evaluator(net).evaluate([])
    assert r0["S"] == pytest.approx(1.0)                      # S считается по внутренним узлам
    for kind in KINDS:
        rem = scenario(net, kind, 0.5, seed=2)
        assert net.closable[rem].all(), kind                   # в буфере ничего не перекрывается


def test_one_way_street_forces_detour():
    """Кольцо 0-1-2-3-0, улица 0→1 односторонняя: из 1 в 0 напрямую нельзя, только в объезд."""
    G = nx.Graph()
    for i in range(4):
        G.add_node(i, x=0.001 * i, y=0.0, osmid=i)
    for u, v in ((0, 1), (1, 2), (2, 3), (0, 3)):
        G.add_edge(u, v, length=100.0, travel_time=10.0, highway="residential", name=f"{u}-{v}",
                   coords=[(0.001 * u, 0.0), (0.001 * v, 0.0)])
    G.edges[0, 1]["fwd"], G.edges[0, 1]["bwd"] = True, False          # только 0 → 1
    homes = pd.DataFrame({"node": [1], "pop": [100.0], "lon": 0.0, "lat": 0.0})
    tg = {t: pd.DataFrame({"node": [0], "lon": [0.0], "lat": [0.0], "name": [t]}) for t in ("school", "clinic")}
    net = Network.build(G, {"homes": homes, "targets": tg}, "oneway")
    ev = Evaluator(net)
    assert ev.base[("school", "length")][0] == pytest.approx(300.0)   # 1 → 2 → 3 → 0
    # перекрыли объезд 2-3: из 1 до школы не доехать (въехать в 1 можно, выехать — нет)
    road = int(np.flatnonzero(net.edge_attr["name"] == "2-3")[0])
    r = ev.evaluate([road])
    assert r["iso_school"] == pytest.approx(1.0)
    pairs = {"homes": {1: 100.0}, "targets": {"school": [0], "clinic": [0]}}
    G2 = G.copy()
    G2.remove_edge(2, 3)
    assert evaluate(G, G2, pairs)["iso_school"] == pytest.approx(1.0)


def test_no_eligible_roads_keeps_exclusions():
    net, _ = grid_net(5)
    net.edge_attr["highway"] = "service"
    net.set_closable()
    assert net.n_closable == 0
    for kind in KINDS:
        assert not len(scenario(net, kind, .5, seed=2))
    t = find_threshold([0.], [1.], [0.])
    assert np.isnan(t["pc_half"]) and np.isnan(t["R"])
