#!/usr/bin/env python
"""Запуск всего расчёта одной командой.

    python run.py                          # все города с enabled: true в config.yaml
    python run.py --city kirishi           # один город
    python run.py --city kirishi --scale district_1 --stages simulate,plots
    python run.py --city vladimir --repeats 20 --quick
    python run.py --stages map,compare     # только пересобрать карту и сравнение
"""
from __future__ import annotations

import argparse
import logging
import sys

from src.config import enabled_cities, load_config
from src.pipeline import ALL_STAGES, run


def main(argv=None):
    ap = argparse.ArgumentParser(description="Критичные дороги города (перколяция)")
    ap.add_argument("--config", default=None, help="путь к config.yaml")
    ap.add_argument("--city", action="append", help="город из config.yaml (можно несколько раз); по умолчанию все включённые")
    ap.add_argument("--scale", action="append", help="только эти масштабы/участки (block, district_1, city, L50 …)")
    ap.add_argument("--stages", default=",".join(ALL_STAGES), help=f"этапы через запятую: {','.join(ALL_STAGES)}")
    ap.add_argument("--repeats", type=int, help="переопределить число повторов Монте-Карло")
    ap.add_argument("--quick", action="store_true", help="быстрый прогон для отладки: 10 повторов, шаг p 0,05")
    ap.add_argument("--jobs", type=int, default=None, help="число процессов (по умолчанию из конфига)")
    ap.add_argument("--force-download", action="store_true", help="перекачать OSM, даже если файлы есть в data/")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname).1s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("matplotlib", "PIL", "urllib3", "fiona", "pyogrio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = load_config(a.config)
    if a.repeats or a.quick:
        cfg["repeats"] = a.repeats or 10
        for c in cfg["cities"].values():
            c.pop("repeats", None)
            for s in (c.get("scales") or {}).values():
                if isinstance(s, dict):
                    s.pop("repeats", None)
    if a.quick:
        cfg["p_grid"]["step"] = 0.05
        cfg["flows"]["scenario_repeats"] = 3
        for c in cfg["cities"].values():
            if "p_grid" in c:
                c["p_grid"]["step"] = 0.05
    cities = a.city or enabled_cities(cfg)
    unknown = [c for c in cities if c not in cfg["cities"]]
    if unknown:
        ap.error(f"нет в config.yaml: {unknown}; есть: {list(cfg['cities'])}")
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    bad = [s for s in stages if s not in ALL_STAGES]
    if bad:
        ap.error(f"неизвестные этапы {bad}; есть: {ALL_STAGES}")
    run(cfg, cities, stages, a.jobs if a.jobs is not None else cfg.get("n_jobs", -1), a.force_download, a.scale)
    return 0


if __name__ == "__main__":
    sys.exit(main())
