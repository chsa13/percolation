"""Этап 3. Перекрываем дороги: пять сценариев отказов.

Каждый сценарий задаётся «порядком перекрытия» — перестановкой рёбер. Перекрытие доли p —
это первые round(p·m) рёбер порядка. Поэтому при одном seed множества вложены (что закрыто
при p=0,1, закрыто и при p=0,2): кривые гладкие, а слайдер на карте работает без пересчёта.

    random    — случайные отказы: все рёбра равновероятны
    accidents — аварии: вероятность ∝ загруженности (betweenness), выборка без возвращения
    repair    — ремонт: связные куски по 3–5 соседних рёбер (участок улицы)
    weather   — погода: всё в круге радиуса r вокруг случайной точки, круги до набора доли p
    targeted  — целевая атака: по убыванию betweenness (детерминированно)
"""
from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

KINDS = ("random", "accidents", "repair", "weather", "targeted")
KIND_RU = {
    "random": "Случайные отказы",
    "accidents": "Аварии (∝ загрузке)",
    "repair": "Ремонт (участки улиц)",
    "weather": "Погода (локальная зона)",
    "targeted": "Целевая атака",
}
DETERMINISTIC = {"targeted"}
DEFAULT_PARAMS = {"repair_chunk": [3, 5], "weather_radius_m": 300, "accidents_eps": 0.01}


def rng_for(seed: int, kind: str, rep: int) -> np.random.Generator:
    """Независимый генератор для (seed, сценарий, повтор): результат не зависит от числа процессов."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), KINDS.index(kind), int(rep)]))


def n_remove(m: int, p: float) -> int:
    return int(round(p * m))


def n_closed(net, p: float) -> int:
    """Сколько дорог перекрыто при доле p (доля — от перекрываемых дорог, без дворовых проездов)."""
    return n_remove(net.n_closable, p)


def removal_order(net, kind: str, seed: int, rep: int = 0, params: dict | None = None,
                  limit: int | None = None) -> np.ndarray:
    """Порядок перекрытия рёбер (int-массив id рёбер). Участвуют только перекрываемые дороги
    (net.closable); limit — сколько первых рёбер нужно (по умолчанию все перекрываемые)."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    ids = net.closable_ids
    m = len(ids)
    limit = m if limit is None else min(int(limit), m)
    rng = rng_for(seed, kind, rep)

    if kind == "random":
        return ids[rng.permutation(m)][:limit]

    if kind in ("accidents", "targeted"):
        if net.betweenness is None:
            raise ValueError("нужна net.compute_betweenness()")
        b = net.betweenness.astype(float)[ids]
        if kind == "targeted":
            tie = rng.random(m)                      # ничьи разбиваем случайно, но воспроизводимо
            return ids[np.lexsort((tie, -b))][:limit]
        w = b + params["accidents_eps"] * max(b.mean(), 1e-12)
        # Efraimidis–Spirakis: ключ log(u)/w, первые k по убыванию = взвешенная выборка без возвращения
        keys = np.log(rng.random(m)) / w
        return ids[np.argsort(-keys, kind="stable")][:limit]

    if kind == "repair":
        lo, hi = params["repair_chunk"]
        return _repair_order(net, rng, int(lo), int(hi), limit)

    if kind == "weather":
        return _weather_order(net, rng, float(params["weather_radius_m"]), limit)

    raise ValueError(f"неизвестный сценарий {kind!r}; есть: {KINDS}")


def _repair_order(net, rng, lo: int, hi: int, limit: int) -> np.ndarray:
    inc = net.incidence
    # неперекрываемые рёбра (дворовые проезды) сразу помечаем «занятыми»: ремонт по ним не идёт
    removed = np.ones(net.m, dtype=bool)
    removed[net.closable_ids] = False
    order: list[int] = []
    perm = net.closable_ids[rng.permutation(net.n_closable)]   # кандидаты на «начало ремонта»
    pi = 0
    while len(order) < limit:
        while removed[perm[pi]]:
            pi += 1
        e = int(perm[pi])
        size = int(rng.integers(lo, hi + 1))
        chunk = [e]
        removed[e] = True
        ends = list(net.edges[e])               # продолжаем кусок с любого из его концов
        while len(chunk) < size:
            cand = []
            for node in ends:
                for f in inc[node]:
                    if not removed[f]:
                        cand.append((int(f), int(node)))
            if not cand:
                break
            f, via = cand[int(rng.integers(len(cand)))]
            removed[f] = True
            chunk.append(f)
            u, v = net.edges[f]
            ends.append(int(v if u == via else u))
        order.extend(chunk)
    return np.array(order[:limit], dtype=np.int64)


def _weather_order(net, rng, radius: float, limit: int) -> np.ndarray:
    ids = net.closable_ids
    tree = cKDTree(net.edge_mid_xy[ids])
    removed = np.zeros(net.m, dtype=bool)
    order: list[int] = []
    while len(order) < limit:
        c = net.edge_mid_xy[ids[int(rng.integers(len(ids)))]]   # центр зоны — середина случайной дороги
        idx = ids[np.array(tree.query_ball_point(c, r=radius), dtype=np.int64)]
        idx = idx[~removed[idx]]
        if len(idx) == 0:
            continue
        d = np.hypot(*(net.edge_mid_xy[idx] - c).T)
        idx = idx[np.argsort(d, kind="stable")]              # от центра к краю: последний круг может быть неполным
        removed[idx] = True
        order.extend(idx.tolist())
    return np.array(order[:limit], dtype=np.int64)


def scenario(net, kind: str, p: float, seed: int, rep: int = 0, params: dict | None = None) -> np.ndarray:
    """id перекрытых рёбер при доле p (функция scenario(G, kind, p, seed) из плана)."""
    k = n_closed(net, p)
    return removal_order(net, kind, seed, rep, params, limit=k)[:k]


def scenario_graph(net, kind: str, p: float, seed: int, rep: int = 0, params: dict | None = None) -> nx.Graph:
    """То же, но возвращает networkx-граф с удалёнными рёбрами (для ноутбуков и проверок)."""
    if net.G is None:
        raise ValueError("у облегчённой копии сети нет networkx-графа")
    H = net.G.copy()
    H.remove_edges_from(map(tuple, net.edges[scenario(net, kind, p, seed, rep, params)]))
    return H
