"""Монте-Карло: сценарии × p × повторы, параллельно (joblib). Результат — таблица прогонов (parquet)."""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .metrics import Evaluator
from .scenarios import DETERMINISTIC, n_remove, removal_order

log = logging.getLogger(__name__)


def _task(core, base, critical, kind, reps, p_grid, seed, params, limit, keep_orders):
    ev = Evaluator(core, critical, base=base)
    rows, orders = [], {}
    for r in reps:
        order = removal_order(core, kind, seed, r, params, limit=limit)
        for p in p_grid:
            res = ev.evaluate(order[:n_remove(core.m, p)])
            rows.append({"scenario": kind, "p": float(p), "rep": int(r), **res})
        if keep_orders:
            orders[int(r)] = order.astype(np.int32)
    return rows, orders


def run_monte_carlo(net, scenarios, p_grid, repeats: int, seed: int, params: dict | None = None,
                    critical_types=("school", "clinic"), n_jobs: int = -1,
                    keep_orders_for: str | None = "random") -> tuple[pd.DataFrame, dict]:
    """Прогоняет все сценарии. Возвращает (таблица: scenario, p, rep, метрики…; {rep: порядок} для keep_orders_for).

    Повтор r сценария k всегда использует один и тот же генератор (seed, k, r), поэтому
    результат не зависит от числа процессов и порядка выполнения.
    """
    p_grid = np.asarray(p_grid, dtype=float)
    limit = n_remove(net.m, float(p_grid.max()))
    core = net.core()
    base = Evaluator(core, critical_types).base
    jobs = []
    n_workers = _workers(n_jobs)
    for kind in scenarios:
        reps = [0] if kind in DETERMINISTIC else list(range(repeats))
        n_chunks = max(1, min(len(reps), n_workers * 2))
        for chunk in np.array_split(np.array(reps), n_chunks):
            if len(chunk):
                jobs.append(delayed(_task)(core, base, critical_types, kind, chunk.tolist(), p_grid,
                                           seed, params, limit, kind == keep_orders_for))
    t0 = time.time()
    out = Parallel(n_jobs=n_jobs, backend="loky")(jobs) if n_workers > 1 else [j[0](*j[1], **j[2]) for j in jobs]
    rows = [r for rs, _ in out for r in rs]
    orders = {k: v for _, o in out for k, v in o.items()}
    df = pd.DataFrame(rows).sort_values(["scenario", "rep", "p"]).reset_index(drop=True)
    log.info("%s: %d прогонов за %.1f с", net.name, len(df), time.time() - t0)
    return df, orders


def _workers(n_jobs: int) -> int:
    import os

    if n_jobs in (-1, None):
        return os.cpu_count() or 1
    return max(1, int(n_jobs))
