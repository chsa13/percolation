"""Быстрое представление участка для расчётов: массивы рёбер + igraph.

networkx удобен для подготовки, но кратчайшие пути и компоненты в Монте-Карло считаем в igraph (C).
Network.core() — облегчённая копия без networkx-графа, её отправляем в параллельные процессы.
"""
from __future__ import annotations

import copy
import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import igraph as ig
import networkx as nx
import numpy as np
import pandas as pd

from .geo import LocalProjection

log = logging.getLogger(__name__)


@dataclass
class Network:
    name: str
    n: int
    m: int
    edges: np.ndarray                 # (m, 2) индексы узлов, u < v
    length: np.ndarray                # м
    travel_time: np.ndarray           # с, свободный поток
    node_lonlat: np.ndarray           # (n, 2)
    proj: LocalProjection
    node_xy: np.ndarray               # (n, 2) метры
    edge_mid_xy: np.ndarray           # (m, 2) середины рёбер
    g: ig.Graph                       # ОРИЕНТИРОВАННЫЙ: дуги = разрешённые направления движения (es['eid'] = дорога)
    g_aug: dict[str, ig.Graph]        # тип цели → g + виртуальная вершина n и дуги «цель → n» веса 0
    virt: dict[str, int]              # тип цели → виртуальная вершина (всегда n; у каждого типа свой граф,
                                      # иначе пути «телепортировались» бы через цели другого типа)
    virtual_eids: dict[str, np.ndarray]  # тип → id виртуальных дуг в g_aug[тип] (идут после реальных)
    gu: ig.Graph                      # неориентированный граф дорог (мосты графа, тупики)
    arc_road: np.ndarray              # (A,) дуга → дорога; перекрытие дороги убирает все её дуги
    fwd: np.ndarray                   # (m,) можно ехать u → v (u < v)
    bwd: np.ndarray                   # (m,) можно ехать v → u
    home_nodes: np.ndarray            # узлы с жителями (уникальные)
    home_pop: np.ndarray              # жители в узле
    targets: dict[str, np.ndarray]    # тип → узлы с целями (уникальные)
    target_count: dict[str, np.ndarray]  # тип → число целей в узле
    edge_attr: pd.DataFrame           # name, highway, lanes, oneway, bridge, …
    coords: list | None               # полилинии рёбер [(lon, lat), …]
    area_km2: float
    G: nx.Graph | None = None
    meta: dict = field(default_factory=dict)
    betweenness: np.ndarray | None = None
    capacity: np.ndarray | None = None
    closable: np.ndarray | None = None  # какие рёбра можно перекрывать (не дворовые проезды, не буфер)
    inside: np.ndarray | None = None    # узлы внутри участка (False — полоса буфера за границей)
    _incidence: list | None = None

    # ------------------------------------------------------------------ сборка
    @classmethod
    def build(cls, G: nx.Graph, points: dict, name: str = "", area_km2: float | None = None,
              meta: dict | None = None) -> "Network":
        """G — подготовленный граф (узлы 0..N-1), points — результат poi.attach / poi.grid_pois."""
        n = G.number_of_nodes()
        edata = sorted(((min(u, v), max(u, v), d) for u, v, d in G.edges(data=True)),
                       key=lambda t: (t[0], t[1]))
        m = len(edata)
        edges = np.array([(u, v) for u, v, _ in edata], dtype=np.int64).reshape(-1, 2)
        length = np.array([d["length"] for *_, d in edata], dtype=float)
        tt = np.array([d["travel_time"] for *_, d in edata], dtype=float)
        ll = np.array([(G.nodes[i]["x"], G.nodes[i]["y"]) for i in range(n)], dtype=float)
        proj = LocalProjection.around(ll[:, 0], ll[:, 1])
        xy = proj.to_xy(ll[:, 0], ll[:, 1])
        coords = [d.get("coords") or [tuple(ll[u]), tuple(ll[v])] for u, v, d in edata]
        mid = np.array([_polyline_mid(c) for c in coords]) if m else np.zeros((0, 2))
        mid_xy = proj.to_xy(mid[:, 0], mid[:, 1]) if m else np.zeros((0, 2))
        attr = pd.DataFrame({
            k: [d.get(k, default) for *_, d in edata]
            for k, default in (("name", ""), ("highway", "unclassified"), ("ref", ""),
                               ("lanes", float("nan")), ("oneway", False), ("bridge", False),
                               ("tunnel", False), ("speed_kph", float("nan")))
        })

        attr["near_name"] = _near_names(edges, attr["name"].tolist(), n)

        homes = points["homes"].groupby("node", as_index=False)["pop"].sum()
        home_nodes = homes["node"].to_numpy(dtype=np.int64)
        home_pop = homes["pop"].to_numpy(dtype=float)
        targets, tcount = {}, {}
        for t, df in points["targets"].items():
            if len(df) == 0:
                continue
            vc = df["node"].value_counts().sort_index()
            targets[t] = vc.index.to_numpy(dtype=np.int64)
            tcount[t] = vc.to_numpy(dtype=float)

        # направления движения: без атрибутов (решётка) — в обе стороны
        fwd = np.array([bool(d.get("fwd", True)) for *_, d in edata], dtype=bool)
        bwd = np.array([bool(d.get("bwd", True)) for *_, d in edata], dtype=bool)
        both = ~fwd & ~bwd                         # на всякий случай: дорога без направлений = двусторонняя
        fwd |= both
        bwd |= both
        arcs = [(int(u), int(v)) for (u, v), f in zip(edges, fwd) if f] + \
               [(int(v), int(u)) for (u, v), b in zip(edges, bwd) if b]
        arc_road = np.concatenate([np.flatnonzero(fwd), np.flatnonzero(bwd)]).astype(np.int64)
        A = len(arcs)
        g = ig.Graph(n=n, edges=arcs, directed=True)
        g.es["length"] = length[arc_road].tolist()
        g.es["travel_time"] = tt[arc_road].tolist()
        g.es["eid"] = arc_road.tolist()
        g.es["aid"] = list(range(A))
        gu = ig.Graph(n=n, edges=edges.tolist())

        g_aug, virt, veids = {}, {}, {}
        for t, tn in targets.items():
            vedges = [(int(x), n) for x in tn]      # цель → виртуальная вершина: Дейкстра «к ближайшей цели»
            ga = ig.Graph(n=n + 1, edges=arcs + vedges, directed=True)
            ga.es["length"] = length[arc_road].tolist() + [0.0] * len(vedges)
            ga.es["travel_time"] = tt[arc_road].tolist() + [0.0] * len(vedges)
            g_aug[t], virt[t], veids[t] = ga, n, np.arange(A, A + len(vedges))

        inside = np.array([bool(G.nodes[i].get("inside", True)) for i in range(n)])
        return cls(name=name, n=n, m=m, edges=edges, length=length, travel_time=tt, inside=inside,
                   node_lonlat=ll, proj=proj, node_xy=xy, edge_mid_xy=mid_xy, g=g, g_aug=g_aug,
                   gu=gu, arc_road=arc_road, fwd=fwd, bwd=bwd,
                   virt=virt, virtual_eids=veids,
                   home_nodes=home_nodes, home_pop=home_pop, targets=targets, target_count=tcount,
                   edge_attr=attr, coords=coords,
                   area_km2=float(area_km2 or G.graph.get("area_km2") or float("nan")),
                   G=G, meta=meta or {})

    def set_closable(self, exclude_highway=("service", "living_street")) -> np.ndarray:
        """Перекрываемые дороги: внутри участка (оба конца не в буфере), кроме дворовых проездов и жилых зон."""
        hw = self.edge_attr["highway"].astype(str).str.replace("_link", "", regex=False)
        self.closable = ~hw.isin(list(exclude_highway or ())).to_numpy()
        if self.inside is not None:
            self.closable &= self.inside[self.edges[:, 0]] & self.inside[self.edges[:, 1]]
        if not self.closable.any():               # на всякий случай: участок из одних проездов
            self.closable[:] = True
        return self.closable

    @property
    def closable_ids(self) -> np.ndarray:
        if self.closable is None:
            return np.arange(self.m)
        return np.flatnonzero(self.closable)

    @property
    def n_closable(self) -> int:
        return self.m if self.closable is None else int(self.closable.sum())

    def core(self) -> "Network":
        """Копия без тяжёлых полей (networkx-граф, полилинии) — для параллельных процессов."""
        c = copy.copy(self)
        c.G = None
        c.coords = None
        return c

    # ------------------------------------------------------------------ производные
    @property
    def n_inside(self) -> int:
        return self.n if self.inside is None else int(self.inside.sum())

    @property
    def total_pop(self) -> float:
        return float(self.home_pop.sum())

    @property
    def incidence(self) -> list[np.ndarray]:
        """Узел → id инцидентных рёбер."""
        if self._incidence is None:
            inc = [[] for _ in range(self.n)]
            for e, (u, v) in enumerate(self.edges):
                inc[u].append(e)
                inc[v].append(e)
            self._incidence = [np.array(x, dtype=np.int64) for x in inc]
        return self._incidence

    def graph_bridges(self) -> np.ndarray:
        return np.array(sorted(self.gu.bridges()), dtype=np.int64)

    def kept_arcs(self, removed) -> np.ndarray:
        """id дуг, оставшихся после перекрытия дорог removed."""
        keep = np.ones(self.m, dtype=bool)
        if len(removed):
            keep[np.asarray(removed, dtype=np.int64)] = False
        return np.flatnonzero(keep[self.arc_road])

    def fingerprint(self) -> str:
        h = hashlib.sha1()
        h.update(self.edges.tobytes())
        h.update(np.round(self.travel_time, 3).tobytes())
        h.update(self.arc_road.tobytes())
        return h.hexdigest()[:12]

    def compute_betweenness(self, weight: str = "travel_time", exact_max_nodes: int = 6000,
                            samples: int = 600, seed: int = 0, cache_dir: Path | None = None) -> np.ndarray:
        """Загруженность дороги = сумма betweenness её дуг (кратчайшие пути по времени, с учётом
        одностороннего движения). Для больших графов — по выборке источников, затем домножаем
        на n/samples. Кэшируется в results/cache."""
        cache = None
        if cache_dir is not None:
            cache = Path(cache_dir) / f"{self.name}_btw_{self.fingerprint()}_{weight}_{samples}.npy"
            if cache.exists():
                self.betweenness = np.load(cache)
                return self.betweenness
        if self.n <= exact_max_nodes:
            ba = np.array(self.g.edge_betweenness(directed=True, weights=weight), dtype=float)
        else:
            rng = np.random.default_rng(seed)
            src = rng.choice(self.n, size=min(samples, self.n), replace=False).tolist()
            log.info("%s: betweenness по выборке %d источников", self.name, len(src))
            ba = np.array(self.g.edge_betweenness(directed=True, weights=weight, sources=src),
                          dtype=float) * self.n / len(src)
        b = np.bincount(self.arc_road, weights=ba, minlength=self.m)
        self.betweenness = b
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, b)
        return b


def _polyline_mid(coords) -> tuple[float, float]:
    """Точка посередине полилинии (по длине)."""
    c = np.asarray(coords, dtype=float)
    if len(c) == 1:
        return tuple(c[0])
    seg = np.hypot(*(np.diff(c, axis=0) * [np.cos(np.radians(c[:, 1].mean())), 1]).T)
    if seg.sum() == 0:
        return tuple(c[0])
    cum = np.concatenate(([0], np.cumsum(seg)))
    half = cum[-1] / 2
    i = min(int(np.searchsorted(cum, half)) - 1, len(seg) - 1)
    i = max(i, 0)
    t = (half - cum[i]) / seg[i] if seg[i] else 0
    return tuple(c[i] + t * (c[i + 1] - c[i]))


def _near_names(edges: np.ndarray, names: list[str], n: int, hops: int = 3) -> list[str]:
    """Для безымянного ребра — название ближайшей (по числу перекрёстков) улицы с названием."""
    inc = [[] for _ in range(n)]
    for e, (u, v) in enumerate(edges):
        inc[u].append(e)
        inc[v].append(e)
    out = []
    for e, (u, v) in enumerate(edges):
        if names[e]:
            out.append("")
            continue
        seen, frontier, found = {int(u), int(v)}, [int(u), int(v)], ""
        for _ in range(hops):
            cand = [names[f] for x in frontier for f in inc[x] if names[f]]
            if cand:
                found = max(set(cand), key=cand.count)
                break
            nxt = []
            for x in frontier:
                for f in inc[x]:
                    for y in edges[f]:
                        if int(y) not in seen:
                            seen.add(int(y))
                            nxt.append(int(y))
            frontier = nxt
        out.append(found)
    return out
