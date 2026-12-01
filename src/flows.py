"""Пропускная способность и перегрузка объездов: модель потоков утреннего часа пик.

Ёмкость дороги  C = полосы × ёмкость полосы (тег lanes, иначе по типу дороги).
Спрос           дом → цель, гравитационная модель: поездок из дома ∝ жителям,
                доля к цели j ∝ притягательность_j · exp(−β · время_ij).
Время           BPR: t = t0 · (1 + α (V/C)^β), α = 0,15, β = 4.
Распределение   инкрементальная загрузка (спрос делим на части, после каждой пересчитываем время)
                или равновесие Вардропа методом Франка–Вульфа.

Расчёт идёт по дугам (направлениям движения, с учётом односторонних улиц): у двусторонней дороги
ёмкость делится поровну между направлениями. На дорогу в результатах: поток = сумма направлений,
загрузка V/C = худшее из направлений.
Дома и цели укрупняются до max_zones зон (k-means), чтобы расчёт шёл секунды, а не часы.
"""
from __future__ import annotations

import logging
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.vq import kmeans2

from .scenarios import n_closed, removal_order
from .simulate import _workers

log = logging.getLogger(__name__)


def add_capacity(net, fcfg: dict) -> np.ndarray:
    hw = net.edge_attr["highway"].astype(str).str.replace("_link", "", regex=False)
    lpd = fcfg["lanes_per_direction"]
    lcap = fcfg["lane_capacity"]
    per_dir = hw.map(lambda h: lpd.get(h, lpd["default"])).to_numpy(dtype=float)
    oneway = net.edge_attr["oneway"].to_numpy(dtype=bool)
    tag = net.edge_attr["lanes"].to_numpy(dtype=float)
    lanes = np.where(np.isfinite(tag) & (tag > 0), tag, per_dir * np.where(oneway, 1, 2))
    cap = lanes * hw.map(lambda h: lcap.get(h, lcap["default"])).to_numpy(dtype=float)
    net.capacity = np.maximum(cap, 1.0)
    net.edge_attr["lanes_used"] = lanes
    return net.capacity


def _zones(nodes: np.ndarray, weight: np.ndarray, xy: np.ndarray, k: int, seed: int):
    """Укрупнение точек до k зон: узел зоны — ближайшая к центру тяжести точка."""
    if len(nodes) <= k:
        return nodes.copy(), weight.copy()
    _, lab = kmeans2(xy, k, seed=seed, minit="++")
    zn, zw = [], []
    for c in np.unique(lab):
        sel = lab == c
        w = weight[sel]
        cen = (xy[sel] * w[:, None]).sum(0) / w.sum()
        i = np.argmin(np.hypot(*(xy[sel] - cen).T))
        zn.append(nodes[sel][i])
        zw.append(w.sum())
    zn, zw = np.array(zn), np.array(zw)
    u, inv = np.unique(zn, return_inverse=True)       # две зоны могли попасть в один узел
    return u, np.bincount(inv, weights=zw)


class FlowModel:
    def __init__(self, net, fcfg: dict, seed: int = 0):
        self.net = net
        self.cfg = fcfg
        if net.capacity is None:
            add_capacity(net, fcfg)
        ndir = np.bincount(net.arc_road, minlength=net.m)          # 1 — односторонняя, 2 — двусторонняя
        self.C = net.capacity[net.arc_road] / ndir[net.arc_road]  # ёмкость направления
        self.t0 = net.travel_time[net.arc_road]
        self.A = len(net.arc_road)
        self.alpha, self.beta = float(fcfg["bpr_alpha"]), float(fcfg["bpr_beta"])
        k = int(fcfg["max_zones"])
        # источники: дома
        self.O, pop = _zones(net.home_nodes, net.home_pop, net.node_xy[net.home_nodes], k, seed)
        trips = pop * float(fcfg["trips_per_resident"])
        # цели: сумма притягательностей всех целей в узле
        attr = {}
        for t, nodes in net.targets.items():
            a = float(fcfg["attraction"].get(t, 0))
            for nd, c in zip(nodes, net.target_count[t]):
                attr[int(nd)] = attr.get(int(nd), 0.0) + a * c
        dn = np.array([n for n, a in attr.items() if a > 0], dtype=np.int64)
        da = np.array([attr[n] for n in dn])
        self.D, A = _zones(dn, da, net.node_xy[dn], k, seed + 1) if len(dn) else (dn, da)
        # гравитационная модель по времени свободного потока
        T = np.array(net.g.distances(source=self.O.tolist(), target=self.D.tolist(), weights="travel_time"))
        P = A[None, :] * np.exp(-float(fcfg["gravity_beta_per_min"]) * T / 60)
        P[~np.isfinite(T)] = 0
        P[self.O[:, None] == self.D[None, :]] = 0          # внутризонные поездки сеть не грузят
        rs = P.sum(1, keepdims=True)
        self.od = np.divide(trips[:, None] * P, rs, out=np.zeros_like(P), where=rs > 0)
        self.total_trips = float(self.od.sum())

    # ------------------------------------------------------------------ BPR
    def times(self, x):
        return self.t0 * (1 + self.alpha * (x / self.C) ** self.beta)

    def _beckmann(self, x):
        return float(np.sum(self.t0 * (x + self.alpha * self.C / (self.beta + 1) * (x / self.C) ** (self.beta + 1))))

    # ------------------------------------------------------------------ all-or-nothing
    def _aon(self, t, kept, od):
        """Всё-или-ничего по дугам: kept — id оставшихся дуг, t — время на каждой дуге."""
        g = self.net.g.subgraph_edges(kept.tolist(), delete_vertices=False)
        emap = np.asarray(g.es["aid"], dtype=np.int64)
        w = t[emap].tolist()
        x = np.zeros(self.A)
        lost = 0.0
        dl = self.D.tolist()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i, o in enumerate(self.O.tolist()):
                row = od[i]
                if not row.any():
                    continue
                paths = g.get_shortest_paths(o, to=dl, weights=w, output="epath")
                for j, path in enumerate(paths):
                    q = row[j]
                    if q <= 0:
                        continue
                    if path:
                        x[emap[path]] += q
                    elif o != dl[j]:
                        lost += q
        return x, lost

    def assign(self, removed=(), method: str | None = None) -> dict:
        method = method or self.cfg["method"]
        keep = np.ones(self.net.m, dtype=bool)
        if len(removed):
            keep[np.asarray(removed, dtype=np.int64)] = False
        kept = np.flatnonzero(keep[self.net.arc_road])
        if method == "incremental":
            parts = int(self.cfg["incremental_parts"])
            x = np.zeros(self.A)
            lost = 0.0
            for _ in range(parts):
                y, l_ = self._aon(self.times(x), kept, self.od / parts)
                x += y
                lost += l_
            it, gap = parts, float("nan")
        elif method == "frank_wolfe":
            x, lost = self._aon(self.t0, kept, self.od)
            gap = 1.0
            it = 0
            for it in range(1, int(self.cfg["fw_max_iter"]) + 1):
                t = self.times(x)
                y, _ = self._aon(t, kept, self.od)
                tx = float(t @ x)
                gap = (tx - float(t @ y)) / tx if tx > 0 else 0.0
                if gap < float(self.cfg["fw_gap"]):
                    break
                d = y - x
                lo, hi = 0.0, 1.0
                for _ in range(30):                     # бисекция по производной функции Бекмана
                    a = (lo + hi) / 2
                    if float(self.times(x + a * d) @ d) > 0:
                        hi = a
                    else:
                        lo = a
                x = x + (lo + hi) / 2 * d
        else:
            raise ValueError(method)
        t = self.times(x)
        ar = self.net.arc_road
        vc_arc = x / self.C
        flow = np.bincount(ar, weights=x, minlength=self.net.m)           # на дорогу: оба направления
        vc = np.zeros(self.net.m)
        np.maximum.at(vc, ar, vc_arc)                                     # худшее направление
        tt = np.full(self.net.m, np.nan)
        np.fmin.at(tt, ar, t)                                             # время по дороге (быстрее из направлений)
        used = keep
        return {
            "flow": flow, "time": tt, "vc": vc,
            "vehicle_hours": float(x @ t) / 3600,
            "overloaded_share": float((vc[used] > 1).mean()) if used.any() else 0.0,
            "overloaded_km_share": float(self.net.length[used][vc[used] > 1].sum() / self.net.length[used].sum())
            if used.any() else 0.0,
            "lost_trips": float(lost), "lost_share": float(lost / self.total_trips) if self.total_trips else 0.0,
            "iterations": it, "gap": gap,
        }


def flow_criticality(model: FlowModel, base: dict, k: int, n_jobs: int = -1) -> pd.DataFrame:
    """Перекрытие каждого из k самых загруженных рёбер: на сколько растут машино-часы.
    Отрезанные поездки штрафуем: каждая = время самой долгой поездки в базовом состоянии × 2."""
    f = base["flow"] if model.net.closable is None else np.where(model.net.closable, base["flow"], -1.0)
    cand = np.argsort(-f, kind="stable")[:k]          # только перекрываемые дороги
    nw = _workers(n_jobs)
    if nw > 1 and len(cand) > 4:
        lm = _light(model)
        res = Parallel(n_jobs=min(nw, len(cand)), backend="loky")(delayed(lm.assign)([int(e)]) for e in cand)
    else:
        res = [model.assign([int(e)]) for e in cand]
    rows = []
    for e, r in zip(cand, res):
        rows.append({"edge": int(e), "base_flow": float(base["flow"][e]), "base_vc": float(base["vc"][e]),
                     "d_vehicle_hours": r["vehicle_hours"] - base["vehicle_hours"],
                     "lost_trips": r["lost_trips"],
                     "d_overloaded_share": r["overloaded_share"] - base["overloaded_share"]})
    df = pd.DataFrame(rows)
    df["flow_score"] = df["d_vehicle_hours"] + df["lost_trips"] * 1.0     # потерянная поездка ≈ 1 машино-час
    df["flow_rank"] = df["flow_score"].rank(ascending=False, method="first").astype(int)
    return df.sort_values("flow_rank").reset_index(drop=True)


def _scen_task(model, kind, rep, p_list, seed, params):
    order = removal_order(model.net, kind, seed, rep, params, limit=n_closed(model.net, max(p_list)))
    out = []
    for p in p_list:
        r = model.assign(order[:n_closed(model.net, p)])
        out.append({"scenario": kind, "p": float(p), "rep": rep,
                    **{k: r[k] for k in ("vehicle_hours", "overloaded_share", "overloaded_km_share",
                                         "lost_trips", "lost_share")}})
    return out


def flows_under_scenarios(model: FlowModel, settings: dict, seed: int, n_jobs: int = -1) -> pd.DataFrame:
    fc = settings["flows"]
    p_list = [float(p) for p in fc["scenario_p"]]
    jobs = []
    for kind in fc["scenarios"]:
        reps = 1 if kind == "targeted" else int(fc["scenario_repeats"])
        for rep in range(reps):
            jobs.append((kind, rep))
    t0 = time.time()
    core_model = _light(model)
    if _workers(n_jobs) > 1:
        parts = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_scen_task)(core_model, k, r, p_list, seed, settings["scenario_params"]) for k, r in jobs)
    else:
        parts = [_scen_task(core_model, k, r, p_list, seed, settings["scenario_params"]) for k, r in jobs]
    df = pd.DataFrame([x for p in parts for x in p])
    # машино-часы на одну СОСТОЯВШУЮСЯ поездку: иначе отрезанные поездки «уменьшают пробки»
    done = (model.total_trips - df["lost_trips"]).clip(lower=1e-9)
    df["hours_per_trip"] = df["vehicle_hours"] / done
    base = df[df["p"] == 0]["hours_per_trip"].mean()
    df["d_vehicle_hours_rel"] = df["hours_per_trip"] / base - 1
    log.info("%s: потоки под сценариями, %d расчётов за %.0f с", model.net.name, len(df), time.time() - t0)
    return df


def _light(model: FlowModel) -> FlowModel:
    import copy

    m = copy.copy(model)
    m.net = model.net.core()
    return m
