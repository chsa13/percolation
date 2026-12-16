"""Повторить парное сравнение из рукописи команды с текущим определением R."""
from pathlib import Path
import sys
import gc
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src import graph, scenarios
from src.config import load_config, p_values, scale_settings
from src.network import Network


def evaluate(G, row, cfg):
    settings = scale_settings(cfg, row.city, cfg.get("sample_scale", {}))
    sp = settings["sample"]
    sub = graph.cut_circle(G, (row.lat, row.lon), sp["radius_m"], sp["edge_buffer_m"])
    points = {"homes": pd.DataFrame(columns=["node", "pop"]), "targets": {}}
    net = Network.build(sub, points, row.sample)
    net.set_closable(settings["closures"]["exclude_highway"])
    assert net.n_closable == row.closable_edges and net.n_inside == row.n_nodes
    grid = p_values(settings["p_grid"])
    values = np.empty((sp["repeats"], len(grid), 2))
    for rep in range(sp["repeats"]):
        order = scenarios.removal_order(net, "random", cfg["seed"], rep)
        for i, p in enumerate(grid):
            kept = net.kept_arcs(order[:scenarios.n_closed(net, p)])
            g = net.g.subgraph_edges(kept.tolist(), delete_vertices=False)
            for j, mode in enumerate(("strong", "weak")):
                labels = np.asarray(g.connected_components(mode=mode).membership)
                values[rep, i, j] = np.bincount(labels[net.inside]).max() / net.n_inside
    assert np.all(values[..., 1] >= values[..., 0])
    strong, weak = values.mean(axis=0).mean(axis=0)
    np.testing.assert_allclose(strong, row.R_random, rtol=0, atol=1e-12)
    return dict(sample=row.sample, strong=strong, weak=weak)


def main():
    cfg = load_config(ROOT / "config.yaml")
    samples = pd.read_csv(ROOT / "results/samples.csv")
    records = []
    for city, group in samples.groupby("city"):
        print(city, len(group), flush=True)
        G = graph.prepare_graph(graph.read_graphml_gz(ROOT / f"data/{city}.graphml.gz"), city)
        records.extend(evaluate(G, row, cfg) for row in group.itertuples())
        del G
        gc.collect()
    pd.DataFrame(records).to_csv(HERE / "connectivity.csv", index=False)


if __name__ == "__main__":
    main()
