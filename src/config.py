"""Чтение config.yaml и разворачивание городов в «участки» (город × масштаб × центр)."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

# ключи, которые можно переопределять на уровне города и масштаба
OVERRIDABLE = (
    "p_grid", "repeats", "scenarios", "scenario_params", "poi", "population",
    "betweenness", "criticality", "flows", "compare_p", "network_type", "closures",
    "edge_buffer_m", "sample",
)


def deep_merge(base: dict, over: dict | None) -> dict:
    """Рекурсивно накладывает over на base (base не меняется)."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["_root"] = str(path.resolve().parent)
    return cfg


def path_of(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"][key])
    if not p.is_absolute():
        p = Path(cfg["_root"]) / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def p_values(p_grid: dict) -> np.ndarray:
    start, stop, step = p_grid["start"], p_grid["stop"], p_grid["step"]
    n = int(round((stop - start) / step)) + 1
    return np.round(start + step * np.arange(n), 6)


@dataclass
class Unit:
    """Один участок для расчёта: город + масштаб (+ номер центра)."""

    city: str
    scale: str                  # block_1, district_2, city, L50 …
    scale_kind: str             # block | district | city | grid
    settings: dict              # слитые настройки (глобальные ← город ← масштаб)
    city_cfg: dict
    center: tuple[float, float] | None = None   # (lat, lon) или None = весь город
    radius_m: float | None = None
    grid_size: int | None = None
    extra: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.city}__{self.scale}"

    @property
    def title(self) -> str:
        names = {"block": "квартал", "district": "район", "city": "город"}
        if self.scale_kind == "grid":
            return f"Решётка {self.grid_size}×{self.grid_size}"
        base = self.city_cfg.get("title", self.city)
        kind = names.get(self.scale_kind, self.scale_kind)
        if self.scale_kind == "city":
            return f"{base}, круг {self.radius_m / 1000:g} км" if self.radius_m else f"{base}, граница OSM"
        num = self.scale.split("_")[1] if "_" in self.scale else ""
        return f"{base}, {kind}{' ' + num if num else ''}"


def city_settings(cfg: dict, city: str) -> dict:
    ccfg = cfg["cities"][city]
    glob = {k: cfg[k] for k in OVERRIDABLE if k in cfg}
    return deep_merge(glob, {k: ccfg[k] for k in OVERRIDABLE if k in ccfg})


def enabled_cities(cfg: dict) -> list[str]:
    return [c for c, v in cfg["cities"].items() if v.get("enabled", True)]


def scale_specs(cfg: dict, city: str) -> dict[str, dict]:
    """Масштабы города: умолчания ← переопределения города. None = масштаб выключен."""
    ccfg = cfg["cities"][city]
    specs = copy.deepcopy(cfg.get("default_scales", {}))
    for name, over in (ccfg.get("scales") or {}).items():
        if over is None:
            specs.pop(name, None)
        else:
            specs[name] = deep_merge(specs.get(name, {}), over)
    return specs


def scale_settings(cfg: dict, city: str, spec: dict) -> dict:
    return deep_merge(city_settings(cfg, city), {k: spec[k] for k in OVERRIDABLE if k in spec})
