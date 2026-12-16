"""Критичность дорог: насколько одиночное перекрытие ребра ухудшает метрики 1–3.

Балл ребра = +человеко-часы в пути + cut_penalty_hours × отрезанные жители.
Небольшой граф — считаем одиночное перекрытие каждого ребра точно. Большой — точно только для
топ-K рёбер по betweenness и мостов; остальным — приближение по Монте-Карло: насколько
прогоны случайных отказов, где ребро было перекрыто, хуже средних при том же p.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .metrics import Evaluator
from .scenarios import n_closed
from .simulate import _workers

log = logging.getLogger(__name__)


def _single(core, base, critical, edge_ids):
    ev = Evaluator(core, critical, base=base)
    out = []
    for e in edge_ids:
        r = ev.evaluate([int(e)])
        out.append({"edge": int(e), "cut_people": r.get("cut_people", 0.0), "iso_any": r.get("iso_any", 0.0),
                    "person_hours": r.get("person_hours", 0.0), "extra_min": r.get("extra_min", 0.0),
                    "affected_people": r.get("affected_people", 0.0), "dL": r.get("dL", 0.0),
                    "dT": r.get("dT", 0.0), "S": r["S"]})
    return out


def single_edge_impacts(net, edge_ids, critical_types=("school", "clinic"), n_jobs: int = -1) -> pd.DataFrame:
    core = net.core()
    base = Evaluator(core, critical_types).base
    edge_ids = np.asarray(edge_ids, dtype=np.int64)
    nw = _workers(n_jobs)
    chunks = [c for c in np.array_split(edge_ids, max(1, min(len(edge_ids), nw * 4))) if len(c)]
    if nw > 1 and len(edge_ids) > 200:
        parts = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_single)(core, base, critical_types, c) for c in chunks)
    else:
        parts = [_single(core, base, critical_types, c) for c in chunks]
    return pd.DataFrame([r for p in parts for r in p])


def mc_edge_scores(net, mc: pd.DataFrame, orders: dict, p_max: float, penalty: float) -> np.ndarray:
    """Приближённая критичность по прогонам случайных отказов: средний z-балл исхода прогонов,
    в которых ребро было перекрыто (z считается внутри каждого p)."""
    df = mc[(mc["scenario"] == "random") & (mc["p"] > 0) & (mc["p"] <= p_max + 1e-9)].copy()
    if df.empty or not orders:
        return np.full(net.m, np.nan)
    df["y"] = df.get("person_hours", 0.0) + penalty * df.get("cut_people", 0.0)
    g = df.groupby("p")["y"]
    df["z"] = (df["y"] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    df["z"] = df["z"].fillna(0.0)
    s = np.zeros(net.m)
    c = np.zeros(net.m)
    for rep, p, z in df[["rep", "p", "z"]].itertuples(index=False):
        if rep not in orders:
            continue
        idx = orders[rep][: n_closed(net, p)]
        s[idx] += z
        c[idx] += 1
    with np.errstate(invalid="ignore"):
        return np.where(c > 0, s / c, np.nan)


def criticality(net, settings: dict, mc: pd.DataFrame | None = None, orders: dict | None = None,
                n_jobs: int = -1) -> pd.DataFrame:
    """Таблица по всем рёбрам: влияние одиночного перекрытия, балл, ранг (1 = самое критичное), crit ∈ [0, 1]."""
    cc = settings["criticality"]
    critical = settings["poi"]["critical_types"]
    penalty = float(cc["cut_penalty_hours"])
    if net.betweenness is None:
        raise ValueError("нужна net.compute_betweenness()")
    bridges = net.graph_bridges()
    ids = net.closable_ids                          # дворовые проезды в рейтинг не входят
    if len(ids) <= cc["exact_max_edges"]:
        exact = ids
    else:
        top = ids[np.argsort(-net.betweenness[ids], kind="stable")[: cc["top_k"]]]
        exact = np.union1d(top, np.intersect1d(bridges, ids))
    log.info("%s: точная критичность для %d из %d перекрываемых дорог (всего рёбер %d)",
             net.name, len(exact), len(ids), net.m)
    ex = single_edge_impacts(net, exact, critical, n_jobs)

    df = pd.DataFrame({"edge": np.arange(net.m)})
    df = df.merge(ex, on="edge", how="left")
    df["exact"] = df["cut_people"].notna()
    df["score"] = df["person_hours"] + penalty * df["cut_people"]
    if (~df["exact"]).any():
        approx = mc_edge_scores(net, mc, orders or {}, cc["approx_p_max"], penalty) if mc is not None else \
            np.full(net.m, np.nan)
        df["mc_score"] = approx
    else:
        df["mc_score"] = np.nan
    # ранжирование: сначала точно посчитанные по баллу, затем остальные по MC-оценке
    df["_k1"] = np.where(df["exact"], df["score"], -np.inf)
    df["_k2"] = df["mc_score"].fillna(-np.inf)
    df = df.sort_values(["exact", "_k1", "_k2", "edge"], ascending=[False, False, False, True])
    df["rank"] = np.arange(1, len(df) + 1)
    # «последняя миля»: рёбра вне 2-ядра графа — тупиковые подъезды и деревья проездов.
    # Их перекрытие отрезает только дома в тупике; узкие места сети ищем среди остальных.
    core = np.array(net.gu.coreness()) >= 2
    df["last_mile"] = ~(core[net.edges[df["edge"].to_numpy(), 0]] & core[net.edges[df["edge"].to_numpy(), 1]])
    closable = np.ones(net.m, bool) if net.closable is None else net.closable
    df["closable"] = closable[df["edge"].to_numpy()]
    rc = np.full(len(df), np.nan)
    sel = (~df["last_mile"] & df["closable"]).to_numpy()
    rc[sel] = np.arange(1, sel.sum() + 1)             # df уже отсортирован по рангу
    df["rank_core"] = rc
    df = df.drop(columns=["_k1", "_k2"]).sort_values("edge").reset_index(drop=True)

    # цвет на карте: логарифм балла для точных; для приближённых — доля от минимального точного
    sc = df["score"].fillna(0.0).clip(lower=0)
    crit = np.log1p(sc) / np.log1p(sc.max()) if sc.max() > 0 else sc * 0
    if (~df["exact"]).any():
        floor = crit[df["exact"]].min() if df["exact"].any() else 0.0
        r = df.loc[~df["exact"], "rank"]
        crit[~df["exact"]] = floor * (1 - (r - r.min()) / max(r.max() - r.min(), 1))
    df["crit"] = np.where(df["closable"], crit.astype(float), 0.0)
    df["betweenness"] = net.betweenness
    df["graph_bridge"] = np.isin(df["edge"], bridges)
    for c in ("name", "near_name", "highway", "ref", "lanes", "bridge", "tunnel"):
        df[c] = net.edge_attr[c].to_numpy()
    df["length"] = net.length
    df["u"], df["v"] = net.edges[:, 0], net.edges[:, 1]
    return df


def top_roads(crit: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Топ-n критичных дорог сети (без тупиковых подъездов «последней мили»)."""
    if "rank_core" in crit:
        return crit[crit["rank_core"].notna()].sort_values("rank_core").head(n)
    return crit.sort_values("rank").head(n)


def label(row) -> str:
    """Подпись дороги: название, иначе номер трассы, иначе тип."""
    if isinstance(row.get("name"), str) and row["name"]:
        return row["name"]
    if isinstance(row.get("ref"), str) and row["ref"]:
        return row["ref"]
    kind = {"service": "проезд", "living_street": "жилая зона", "residential": "улица",
            "unclassified": "дорога"}.get(str(row.get("highway", "")).replace("_link", ""), "дорога")
    near = row.get("near_name")
    if isinstance(near, str) and near:
        return f"{near} — {kind}"                 # «улица Строителей — проезд»
    return f"{kind} без названия"


def compare_rankings(crit: pd.DataFrame, flows: pd.DataFrame, k: int) -> dict | None:
    """H5. Одинаковые кандидаты, точные оценки, одинаковая длина списков.

    При равных баллах порядок в топе определяет идентификатор ребра.
    Для корреляции Спирмена равные баллы получают средние ранги.
    """
    from scipy.stats import hypergeom, spearmanr

    eligible = crit[crit["exact"] & crit["closable"] & ~crit["last_mile"]]
    common = eligible[["edge", "score"]].merge(flows[["edge", "flow_score"]], on="edge", validate="1:1")
    common = common.dropna().sort_values("edge")
    n = len(common)
    if k < 1 or k >= n:
        return None
    a = common.nlargest(k, "score")["edge"].tolist()
    b = common.nlargest(k, "flow_score")["edge"].tolist()
    overlap = len(set(a) & set(b))
    x = np.arange(k + 1)
    expected_j = hypergeom.pmf(x, n, k, k) @ (x / (2 * k - x))
    rho = None
    if common.score.nunique() > 1 and common.flow_score.nunique() > 1:
        rho = float(spearmanr(common.score, common.flow_score).statistic)
    return {"top_n": k, "candidates": n, "overlap": overlap, "jaccard": overlap / (2 * k - overlap),
            "spearman": rho, "expected_overlap": k * k / n, "expected_jaccard": float(expected_j),
            "access_top": a, "flow_top": b}
