"""Этап 4. Считаем последствия: метрики перколяции и доступности.

Все метрики взвешены жителями. «Пара» = дом → ближайшая цель данного типа. После перекрытия
житель идёт к ближайшей ДОСТУПНОЙ цели того же типа (если ближайшая школа отрезана, а другая
доступна — он не отрезан, но путь вырос). Недостижимые пары в рост пути не входят,
а считаются отдельно как отрезанные.

  ΔL(p) = Σ w_i d'_i / Σ w_i d_i − 1          по парам, достижимым после перекрытия (длина)
  ΔT(p) — то же по времени в пути (travel_time)
  I(p)  = Σ w_i [d'_i = ∞] / Σ w_i             доля отрезанных жителей (по типу и «хоть от одной опорной»)
  Отрезанным считается и житель, оказавшийся вне «главной части города» — куска сети, где живёт
  больше всего людей (там же центр). Иначе район со своей школой и поликлиникой, связанный с городом
  одной дорогой, при её перекрытии выглядел бы неотрезанным.
  S(p), S2(p) — доли узлов в крупнейшей и второй компонентах; порог p_c по S < 0,5 и по пику S2.
  Считаются только по перекрёсткам внутри участка: узлы полосы буфера за границей нужны лишь
  как объезды (иначе граница обрезает дороги и окраины выглядят отрезанными).
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

WEIGHTS = ("length", "travel_time")


def main_component(membership: np.ndarray, home_nodes, pop, target_nodes=()) -> int:
    """Главная часть города = кусок с наибольшим населением; при равенстве — где больше опорных
    точек (школ, поликлиник), затем где больше перекрёстков. Правило не зависит от нумерации кусков."""
    memb = np.asarray(membership)
    k = int(memb.max()) + 1
    score = np.bincount(memb[np.asarray(home_nodes, dtype=np.int64)], weights=pop, minlength=k)
    for tn in target_nodes:
        score = score + 1e-3 * np.bincount(memb[np.asarray(tn, dtype=np.int64)], minlength=k)
    score = score + 1e-9 * np.bincount(memb, minlength=k)
    return int(np.argmax(score))


class Evaluator:
    """Быстрый подсчёт метрик для множества перекрытых рёбер (igraph, Дейкстра от виртуального
    источника «все цели типа t» — одна Дейкстра на тип и вес)."""

    def __init__(self, net, critical_types=("school", "clinic"), base: dict | None = None):
        self.net = net
        self.types = list(net.targets)
        self.critical = [t for t in critical_types if t in net.targets]
        self.pop = net.home_pop
        self.total = float(self.pop.sum())
        self.base = base if base is not None else self._distances(net.g_aug)

    def _distances(self, ga: dict) -> dict:
        out = {}
        tgt = self.net.home_nodes.tolist()
        for t in self.types:
            for w in WEIGHTS:
                # mode="in": расстояние ОТ каждого дома ДО виртуальной вершины = до ближайшей цели (по направлениям)
                out[(t, w)] = np.array(ga[t].distances(source=[self.net.virt[t]], target=tgt, weights=w,
                                                       mode="in")[0])
        return out

    def graphs(self, removed):
        """(граф реальных рёбер, {тип: расширенный граф}) после перекрытия."""
        kept = self.net.kept_arcs(removed).tolist()
        gr = self.net.g.subgraph_edges(kept, delete_vertices=False)
        ga = {t: self.net.g_aug[t].subgraph_edges(kept + self.net.virtual_eids[t].tolist(), delete_vertices=False)
              for t in self.types}
        return gr, ga

    def evaluate(self, removed) -> dict:
        net = self.net
        gr, ga = self.graphs(removed)
        comps = gr.connected_components(mode="strong")     # куски, внутри которых можно и доехать, и вернуться
        memb = np.asarray(comps.membership)
        ins = memb if net.inside is None else memb[net.inside]
        sizes = np.sort(np.bincount(ins))[::-1]
        sizes = sizes[sizes > 0]
        n_in = len(ins)
        row = {
            "S": sizes[0] / n_in,
            "S2": (sizes[1] / n_in) if len(sizes) > 1 else 0.0,
            "n_comp": int(len(sizes)),
        }
        if not self.types or self.total == 0:
            return row
        dist = self._distances(ga)
        num = {w: 0.0 for w in WEIGHTS}
        den = {w: 0.0 for w in WEIGHTS}
        cut_city = self._off_main(memb)
        cut_any = cut_city.copy()
        extra_s = 0.0          # Σ w·Δt, с
        affected_w = 0.0       # Σ w по поездкам, ставшим дольше
        affected_home = np.zeros(len(self.pop), dtype=bool)
        for t in self.types:
            for w in WEIGHTS:
                d0, d1 = self.base[(t, w)], dist[(t, w)]
                ok = np.isfinite(d1) & np.isfinite(d0)
                n_ = float(self.pop[ok] @ d1[ok])
                d_ = float(self.pop[ok] @ d0[ok])
                num[w] += n_
                den[w] += d_
                key = "dL" if w == "length" else "dT"
                row[f"{key}_{t}"] = n_ / d_ - 1 if d_ > 0 else 0.0
                if w == "travel_time":
                    delta = np.where(ok, d1 - d0, 0.0)
                    hit = delta > 1.0
                    extra_s += float(self.pop @ delta)
                    affected_w += float(self.pop[hit].sum())
                    affected_home |= hit
            cut = ~np.isfinite(dist[(t, "length")])
            row[f"iso_{t}"] = float(self.pop[cut].sum()) / self.total
            if t in self.critical:
                cut_any |= cut
        row["dL"] = num["length"] / den["length"] - 1 if den["length"] > 0 else 0.0
        row["dT"] = num["travel_time"] / den["travel_time"] - 1 if den["travel_time"] > 0 else 0.0
        row["iso_city"] = float(self.pop[cut_city].sum()) / self.total
        row["iso_any"] = float(self.pop[cut_any].sum()) / self.total
        row["cut_people"] = float(self.pop[cut_any].sum())
        row["person_hours"] = extra_s / 3600            # +человеко-часов (по одной поездке к каждому типу цели)
        row["affected_people"] = float(self.pop[affected_home].sum())
        row["extra_min"] = extra_s / affected_w / 60 if affected_w > 0 else 0.0   # мин на «задетую» поездку
        return row

    def _off_main(self, membership: np.ndarray) -> np.ndarray:
        """Маска домов вне главной части города (компоненты с наибольшим числом жителей)."""
        comp = membership[self.net.home_nodes]
        if not len(comp):
            return np.zeros(0, dtype=bool)
        return comp != main_component(membership, self.net.home_nodes, self.pop,
                                      [self.net.targets[t] for t in self.critical])

    def cut_homes(self, removed) -> np.ndarray:
        """Маска домов (по net.home_nodes), отрезанных от главной части города или хотя бы от одной опорной точки."""
        gr, ga = self.graphs(removed)
        dist = self._distances(ga)
        cut = self._off_main(np.asarray(gr.connected_components(mode="strong").membership))
        for t in self.critical:
            cut |= ~np.isfinite(dist[(t, "length")])
        return cut


def evaluate(G_before: nx.Graph, G_after: nx.Graph, pairs: dict, critical_types=("school", "clinic")) -> dict:
    """Эталонная (медленная, networkx) реализация тех же метрик — для проверки быстрой версии
    и для работы с графами напрямую в ноутбуках.

    pairs = {"homes": {узел: жители}, "targets": {тип: [узлы]}}.
    """
    homes = pairs["homes"]
    pop = np.array(list(homes.values()), dtype=float)
    nodes = list(homes)
    from .graph import arcs_digraph

    D0, D1 = arcs_digraph(G_before), arcs_digraph(G_after)
    inside = {x for x in G_before.nodes if G_before.nodes[x].get("inside", True)}
    comps = sorted((len(c & inside) for c in nx.strongly_connected_components(D1)), reverse=True)
    comps = [c for c in comps if c > 0]
    n = len(inside)
    row = {"S": comps[0] / n, "S2": comps[1] / n if len(comps) > 1 else 0.0, "n_comp": len(comps)}
    num = {w: 0.0 for w in WEIGHTS}
    den = {w: 0.0 for w in WEIGHTS}
    comp_of = {x: i for i, c in enumerate(nx.strongly_connected_components(D1)) for x in c}
    ci = np.array([comp_of[x] for x in nodes])
    memb = np.array([comp_of[x] for x in range(n_all)]) if (n_all := G_before.number_of_nodes()) else ci
    crit_nodes = [tn for t, tn in pairs["targets"].items() if t in critical_types and len(tn)]
    main = main_component(memb, nodes, pop, crit_nodes) if len(ci) else 0
    cut_city = ci != main
    cut_any = cut_city.copy()
    for t, tnodes in pairs["targets"].items():
        if not len(tnodes):
            continue
        for w in WEIGHTS:
            # путь дом → цель по направлениям = путь цель → дом по развёрнутому графу
            before = nx.multi_source_dijkstra_path_length(D0.reverse(copy=False), set(tnodes), weight=w)
            after = nx.multi_source_dijkstra_path_length(D1.reverse(copy=False), set(tnodes), weight=w)
            d0 = np.array([before.get(x, np.inf) for x in nodes])
            d1 = np.array([after.get(x, np.inf) for x in nodes])
            ok = np.isfinite(d0) & np.isfinite(d1)
            num[w] += pop[ok] @ d1[ok]
            den[w] += pop[ok] @ d0[ok]
            if w == "length":
                cut = ~np.isfinite(d1)
                row[f"iso_{t}"] = pop[cut].sum() / pop.sum()
                if t in critical_types:
                    cut_any |= cut
    row["dL"] = num["length"] / den["length"] - 1
    row["dT"] = num["travel_time"] / den["travel_time"] - 1
    row["iso_city"] = pop[cut_city].sum() / pop.sum()
    row["iso_any"] = pop[cut_any].sum() / pop.sum()
    return row


# --------------------------------------------------------------------------- статистика

METRICS = ("S", "S2", "dL", "dT", "iso_any")


def summarize(df: pd.DataFrame, by=("scenario", "p"), metrics=None) -> pd.DataFrame:
    """Среднее и 95 % доверительный интервал (нормальное приближение) по повторам."""
    metrics = [c for c in (metrics or df.columns) if c not in (*by, "rep") and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(list(by))[metrics]
    mean, std, cnt = g.mean(), g.std(ddof=1).fillna(0.0), g.count()
    half = 1.96 * std / np.sqrt(cnt.clip(lower=1))
    out = []
    for c in metrics:
        part = pd.DataFrame({"metric": c, "mean": mean[c], "lo": mean[c] - half[c],
                             "hi": mean[c] + half[c], "n": cnt[c]})
        out.append(part.reset_index())
    return pd.concat(out, ignore_index=True)


def wide(summary: pd.DataFrame, metric: str) -> pd.DataFrame:
    return summary[summary["metric"] == metric].sort_values(["scenario", "p"])


def find_threshold(p: np.ndarray, S: np.ndarray, S2: np.ndarray) -> dict:
    """Порог перколяции двумя способами:
    pc_half — где средний S впервые падает ниже 0,5 (линейная интерполяция);
    pc_peak — где максимален средний размер второй компоненты (классический признак перехода)."""
    p, S, S2 = map(np.asarray, (p, S, S2))
    pc_half = float("nan")
    below = np.flatnonzero(S < 0.5)
    if len(below):
        i = below[0]
        if i == 0:
            pc_half = float(p[0])
        else:
            pc_half = float(p[i - 1] + (S[i - 1] - 0.5) * (p[i] - p[i - 1]) / (S[i - 1] - S[i]))
    j = int(np.argmax(S2))
    pc_peak = float(p[j]) if S2[j] > 0 else float("nan")
    # интегральная устойчивость R = средний S на интервале p (Schneider et al., PNAS 2011)
    auc = float(np.trapezoid(S, p) / (p[-1] - p[0])) if len(p) > 1 else float("nan")
    return {"pc_half": pc_half, "pc_peak": pc_peak, "pc_peak_reliable": bool(0 < j < len(p) - 1),
            "R": auc}


def thresholds(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for kind in summary["scenario"].unique():
        s = wide(summary[summary["scenario"] == kind], "S")
        s2 = wide(summary[summary["scenario"] == kind], "S2")
        rows.append({"scenario": kind, **find_threshold(s["p"].to_numpy(), s["mean"].to_numpy(),
                                                        s2["mean"].to_numpy())})
    return pd.DataFrame(rows)


def value_at(summary: pd.DataFrame, metric: str, scenario: str, p: float) -> float:
    s = summary[(summary["metric"] == metric) & (summary["scenario"] == scenario)].sort_values("p")
    if s.empty:
        return float("nan")
    return float(np.interp(p, s["p"], s["mean"]))


# --------------------------------------------------------------------------- бутстреп

def _thresholds_vec(p: np.ndarray, S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """pc_half и R для каждой строки S (B × len(p)) — векторно."""
    below = S < 0.5
    has = below.any(axis=1)
    i = np.where(has, below.argmax(axis=1), 0)
    i0 = np.maximum(i - 1, 0)
    rows = np.arange(len(S))
    s0, s1 = S[rows, i0], S[rows, i]
    frac = np.divide(s0 - 0.5, s0 - s1, out=np.zeros_like(s0), where=(s0 - s1) != 0)
    pc = np.where(i == 0, p[0], p[i0] + frac * (p[i] - p[i0]))
    pc = np.where(has, pc, np.nan)
    R = np.trapezoid(S, p, axis=1) / (p[-1] - p[0])
    return pc, R


def bootstrap_thresholds(mc: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """95 % бутстреп-интервалы порога pc_half и устойчивости R: повторы Монте-Карло выбираются
    с возвращением, кривая S(p) усредняется заново. Для детерминированного сценария (целевая атака)
    интервал вырождается в точку. Возвращает scenario, pc, pc_lo, pc_hi, R, R_lo, R_hi, n_reps
    и сами выборки (столбцы pc_boot, R_boot — для сравнения участков)."""
    rng = np.random.default_rng(seed)
    out = []
    for kind, g in mc.groupby("scenario"):
        W = g.pivot_table(index="rep", columns="p", values="S")
        p = W.columns.to_numpy(dtype=float)
        A = W.to_numpy()
        n = len(A)
        idx = rng.integers(0, n, size=(n_boot, n))
        Sb = A[idx].mean(axis=1)
        pc_b, R_b = _thresholds_vec(p, Sb)
        pc0, R0 = _thresholds_vec(p, A.mean(axis=0, keepdims=True))
        q = lambda x, a: float(np.nanpercentile(x, a)) if np.isfinite(x).any() else float("nan")  # noqa: E731
        out.append({"scenario": kind, "pc": float(pc0[0]), "pc_lo": q(pc_b, 2.5), "pc_hi": q(pc_b, 97.5),
                    "R": float(R0[0]), "R_lo": q(R_b, 2.5), "R_hi": q(R_b, 97.5), "n_reps": n,
                    "pc_boot": pc_b, "R_boot": R_b})
    return pd.DataFrame(out)


def diff_ci(a: np.ndarray, b: np.ndarray, seed: int = 0) -> dict:
    """Разница двух независимых бутстреп-выборок: среднее, 95 % интервал и доля, где a > b."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a) or not len(b):
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_greater": float("nan")}
    d = rng.permutation(a)[: min(len(a), len(b))] - rng.permutation(b)[: min(len(a), len(b))]
    return {"diff": float(np.mean(d)), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
            "p_greater": float((d > 0).mean())}
