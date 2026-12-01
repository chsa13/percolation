"""Геометрия: локальная проекция в метры и привязка точек к ближайшему узлу."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

R_EARTH = 6_371_008.8


class LocalProjection:
    """Равнопромежуточная проекция вокруг (lon0, lat0), координаты в метрах.

    На масштабе города (до ~50 км) ошибка меньше 0,5 % — для перколяции этого достаточно,
    и не нужны pyproj/UTM.
    """

    def __init__(self, lon0: float, lat0: float):
        self.lon0, self.lat0 = float(lon0), float(lat0)
        self.ky = np.pi / 180 * R_EARTH
        self.kx = self.ky * np.cos(np.radians(self.lat0))

    @classmethod
    def around(cls, lon, lat) -> "LocalProjection":
        return cls(float(np.mean(lon)), float(np.mean(lat)))

    def to_xy(self, lon, lat) -> np.ndarray:
        lon = np.asarray(lon, dtype=float)
        lat = np.asarray(lat, dtype=float)
        return np.column_stack(((lon - self.lon0) * self.kx, (lat - self.lat0) * self.ky))

    def to_lonlat(self, xy) -> tuple[np.ndarray, np.ndarray]:
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        return xy[:, 0] / self.kx + self.lon0, xy[:, 1] / self.ky + self.lat0

    def to_dict(self) -> dict:
        return {"lon0": self.lon0, "lat0": self.lat0}


def haversine_m(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


def snap(node_xy: np.ndarray, pts_xy: np.ndarray, max_dist: float) -> tuple[np.ndarray, np.ndarray]:
    """Ближайший узел для каждой точки; -1, если дальше max_dist метров."""
    if len(pts_xy) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    dist, idx = cKDTree(node_xy).query(pts_xy, k=1)
    idx = np.where(dist <= max_dist, idx, -1)
    return idx.astype(np.int64), dist
