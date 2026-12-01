"""Графики и статичные карты. Правила: подписанные оси с единицами, доверительные интервалы,
один цвет = один сценарий (или один город) во всех графиках, заголовок формулирует вывод."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from .metrics import wide  # noqa: E402
from .scenarios import KIND_RU  # noqa: E402

log = logging.getLogger(__name__)

# Категориальная палитра (фиксированный порядок, проверена на дальтонизм — см. README)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SCEN_COLOR = {k: PALETTE[i] for i, k in enumerate(("random", "accidents", "repair", "weather", "targeted"))}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DARK_BG = "#0e1117"
SIZE_RAMP = ["#84b9f3", "#257de0", "#0f4a96"]       # порядковая шкала (размеры решётки)

METRIC_RU = {
    "S": ("Доля узлов в крупнейшей компоненте S", "доля"),
    "S2": ("Вторая по размеру компонента S₂", "доля узлов"),
    "dL": ("Рост среднего пути ΔL", "%"),
    "dT": ("Рост времени в пути ΔT", "%"),
    "iso_any": ("Отрезанные жители (от города, школы или поликлиники)", "% жителей"),
}


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.family": "DejaVu Sans", "font.size": 10,
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "legend.frameon": False, "lines.linewidth": 2,
    })


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info("рисунок %s", path)
    return path


def _band(ax, s: pd.DataFrame, color, label, scale=1.0, end_label=False):
    s = s.sort_values("p")
    ax.fill_between(s["p"], s["lo"] * scale, s["hi"] * scale, color=color, alpha=0.18, linewidth=0)
    ax.plot(s["p"], s["mean"] * scale, color=color, label=label)
    if end_label and len(s):
        ax.annotate(label.split(" (")[0], (s["p"].iloc[-1], s["mean"].iloc[-1] * scale), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, color=TEXT2, va="center")


# --------------------------------------------------------------------------- один участок

def percolation_curves(summary: pd.DataFrame, thr: pd.DataFrame, title: str, path):
    """S(p) и S₂(p) по сценариям, пороги отмечены."""
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for kind in summary["scenario"].unique():
        c = SCEN_COLOR.get(kind, TEXT2)
        _band(axes[0], wide(summary[summary["scenario"] == kind], "S"), c, KIND_RU.get(kind, kind))
        _band(axes[1], wide(summary[summary["scenario"] == kind], "S2"), c, KIND_RU.get(kind, kind))
        row = thr[thr["scenario"] == kind]
        if len(row) and np.isfinite(row["pc_half"].iloc[0]):
            axes[0].plot(row["pc_half"].iloc[0], 0.5, "o", ms=8, color=c, mec="white", mew=2, zorder=5)
    axes[0].axhline(0.5, color=TEXT2, lw=1, ls=":")
    axes[0].set(xlabel="Доля перекрытых дорог p", ylabel="S, доля узлов", ylim=(0, 1.02),
                title="Крупнейшая компонента (точка — порог S = 0,5)")
    axes[1].set(xlabel="Доля перекрытых дорог p", ylabel="S₂, доля узлов",
                title="Вторая компонента (пик — переход)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.tight_layout()
    return _save(fig, path)


def metric_curves(summary: pd.DataFrame, title: str, path, metrics=("dL", "dT", "iso_any")):
    setup()
    metrics = [m for m in metrics if m in set(summary["metric"])]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.2), squeeze=False)
    for ax, met in zip(axes[0], metrics):
        for kind in summary["scenario"].unique():
            _band(ax, wide(summary[summary["scenario"] == kind], met), SCEN_COLOR.get(kind, TEXT2),
                  KIND_RU.get(kind, kind), scale=100)
        name, unit = METRIC_RU[met]
        ax.set(xlabel="Доля перекрытых дорог p", ylabel=unit, title=name)
    axes[0][0].legend(loc="upper left", fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.tight_layout()
    return _save(fig, path)


def top_roads_bar(crit: pd.DataFrame, title: str, path, n: int = 20, penalty: float = 1.0):
    """Составная полоса: + человеко-часы в пути и отрезанные жители × penalty ч (= балл, по которому ранг)."""
    from .criticality import label, top_roads

    setup()
    top = top_roads(crit, n).iloc[::-1]
    rk = "rank_core" if "rank_core" in top else "rank"
    labels = [f"{int(r[rk])}. {label(r)[:42]}" for _, r in top.iterrows()]
    ph = top["person_hours"].fillna(0).to_numpy()
    cut = penalty * top["cut_people"].fillna(0).to_numpy()
    fig, ax = plt.subplots(figsize=(9.5, 0.34 * len(top) + 1.6))
    ax.barh(labels, ph, color=PALETTE[0], height=0.62, label="рост времени в пути, человеко-часы")
    ax.barh(labels, cut, left=ph + np.where(cut > 0, ph.max() * 0.004, 0), color=PALETTE[1], height=0.62,
            label=f"отрезанные жители × {penalty:g} ч")
    for i, (_, r) in enumerate(top.iterrows()):
        txt = f"{ph[i]:.0f} ч"
        if cut[i] > 0:
            txt += f" + отрезано {r['cut_people']:.0f} чел."
        if r.get("bridge"):
            txt += " · мост"
        ax.annotate(txt, (ph[i] + cut[i], i), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8, color=TEXT2)
    ax.set(xlabel="Балл критичности при перекрытии одной дороги (человеко-часы)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8, colors=TEXT)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0, (ph + cut).max() * 1.25)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout()
    return _save(fig, path)


def _segments(net):
    return [np.asarray(c) for c in net.coords]


def static_map(net, crit: pd.DataFrame, title: str, path, flow: np.ndarray | None = None, top_n: int = 20,
               pois: dict | None = None):
    """Тёмная карта: цвет = критичность (inferno), толщина = поток (если есть), топ подписан."""
    setup()
    segs = _segments(net)
    c = crit.sort_values("edge")["crit"].to_numpy()
    if flow is not None and flow.max() > 0:
        lw = 0.4 + 3.2 * np.sqrt(flow / flow.max())
    else:
        lw = 0.5 + 1.6 * c
    cs = crit.sort_values("edge")
    lm = cs["last_mile"].to_numpy() if "last_mile" in cs else np.zeros(len(c), bool)
    if "closable" in cs:
        lm = lm | ~cs["closable"].to_numpy()
    fig, ax = plt.subplots(figsize=(10, 10), facecolor=DARK_BG)
    ax.set_facecolor(DARK_BG)
    ax.add_collection(LineCollection([segs[i] for i in np.flatnonzero(lm)], colors="#3a3f4b", linewidths=0.5))
    order = np.flatnonzero(~lm)[np.argsort(c[~lm])]
    lc = LineCollection([segs[i] for i in order], cmap="inferno", linewidths=lw[order], capstyle="round")
    lc.set_array(0.08 + 0.92 * c[order])
    lc.set_clim(0, 1)
    ax.add_collection(lc)
    if pois:
        for t, mk, col in (("school", "s", "#7fdbff"), ("clinic", "P", "#7CFC9A")):
            if t in pois and len(pois[t]):
                ax.scatter(pois[t]["lon"], pois[t]["lat"], marker=mk, s=22, color=col, edgecolor=DARK_BG,
                           linewidth=0.6, zorder=4, label={"school": "школы", "clinic": "поликлиники"}[t])
    from .criticality import top_roads

    top = top_roads(crit, top_n)
    rk = "rank_core" if "rank_core" in top else "rank"
    for _, r in top.iterrows():
        s = segs[int(r["edge"])]
        mid = s[len(s) // 2] if len(s) > 2 else s.mean(0)
        ax.annotate(str(int(r[rk])), mid, color="white", fontsize=7, fontweight="bold", ha="center",
                    va="center", bbox=dict(boxstyle="circle,pad=0.2", fc="#000000aa", ec="#fcffa4", lw=0.8),
                    zorder=6)
    ll = net.node_lonlat
    ax.set_xlim(ll[:, 0].min(), ll[:, 0].max())
    ax.set_ylim(ll[:, 1].min(), ll[:, 1].max())
    ax.set_aspect(1 / np.cos(np.radians(ll[:, 1].mean())))
    ax.axis("off")
    cb = fig.colorbar(lc, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("критичность дороги", color="#cccccc")
    cb.ax.yaxis.set_tick_params(color="#cccccc")
    plt.setp(cb.ax.get_yticklabels(), color="#cccccc")
    ax.plot([], [], color="#3a3f4b", lw=1.5, label="дворовые проезды и тупики (не перекрываются)")
    if True:
        leg = ax.legend(loc="lower left", fontsize=8, labelcolor="#dddddd")
        leg.get_frame().set_alpha(0)
    ax.set_title(title, color="white", loc="left", fontsize=13)
    ax.text(1, -0.01, "© OpenStreetMap contributors", transform=ax.transAxes, ha="right", va="top",
            color="#777777", fontsize=7)
    return _save(fig, path)


def collapse_animation(net, order: np.ndarray, p_max: float, title: str, path, frames: int = 40, fps: int = 4):
    """GIF «как город разваливается при росте p»: крупнейшая компонента светлая, остальные — цветные,
    перекрытые дороги тёмно-красные."""
    import igraph as ig
    from matplotlib.animation import FuncAnimation, PillowWriter

    setup()
    segs = _segments(net)
    m = net.m
    mc = net.n_closable
    ps = np.linspace(0, p_max, frames)
    pal = np.array(matplotlib.colors.to_rgba_array(PALETTE[1:] * 4))
    fig, ax = plt.subplots(figsize=(7, 7), facecolor=DARK_BG)
    ax.set_facecolor(DARK_BG)
    lc = LineCollection(segs, linewidths=1.0, capstyle="round")
    ax.add_collection(lc)
    ll = net.node_lonlat
    ax.set_xlim(ll[:, 0].min(), ll[:, 0].max())
    ax.set_ylim(ll[:, 1].min(), ll[:, 1].max())
    ax.set_aspect(1 / np.cos(np.radians(ll[:, 1].mean())))
    ax.axis("off")
    txt = ax.set_title("", color="white", loc="left", fontsize=11)

    def frame(i):
        k = int(round(ps[i] * mc))
        keep = np.ones(m, dtype=bool)
        keep[order[:k]] = False
        g = ig.Graph(n=net.n, edges=net.edges[keep].tolist())
        memb = np.array(g.connected_components().membership)
        sizes = np.bincount(memb)
        rank = np.argsort(np.argsort(-sizes))
        er = rank[memb[net.edges[:, 0]]]
        col = np.where(er[:, None] == 0, matplotlib.colors.to_rgba("#e8e8e8"), pal[(er - 1) % len(pal)])
        col[~keep] = matplotlib.colors.to_rgba("#5a1a1a")
        lc.set_color(col)
        lc.set_linewidth(np.where(keep, 1.0, 0.5))
        txt.set_text(f"{title}\nперекрыто p = {ps[i]:.2f} · в крупнейшем куске {sizes.max() / net.n:.0%} перекрёстков")
        return lc, txt

    anim = FuncAnimation(fig, frame, frames=frames, blit=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=fps), savefig_kwargs={"facecolor": DARK_BG})
    plt.close(fig)
    log.info("анимация %s", path)
    return path


def flow_curves(df: pd.DataFrame, title: str, path):
    from .metrics import summarize

    setup()
    s = summarize(df, metrics=["d_vehicle_hours_rel", "overloaded_share", "lost_share"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (met, name, unit) in zip(axes, (
            ("d_vehicle_hours_rel", "Рост времени одной поездки (час пик)", "% к норме"),
            ("overloaded_share", "Перегруженные дороги (V/C > 1)", "% дорог"),
            ("lost_share", "Поездки без пути", "% поездок"))):
        for kind in s["scenario"].unique():
            _band(ax, wide(s[s["scenario"] == kind], met), SCEN_COLOR.get(kind, TEXT2), KIND_RU.get(kind, kind),
                  scale=100)
        ax.set(xlabel="Доля перекрытых дорог p", ylabel=unit, title=name)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.tight_layout()
    return _save(fig, path)


# --------------------------------------------------------------------------- решётка

def grid_validation(summaries: dict[int, pd.DataFrame], path):
    """Эталон: на решётке пик S₂ должен быть около p = 0,5 и становиться острее с ростом L."""
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    peaks = {}
    for (L, s), col in zip(sorted(summaries.items()), SIZE_RAMP):
        r = s[s["scenario"] == "random"]
        _band(axes[0], wide(r, "S"), col, f"{L}×{L}", end_label=False)
        w2 = wide(r, "S2")
        _band(axes[1], w2, col, f"{L}×{L}", end_label=False)
        peaks[L] = float(w2["p"].iloc[int(np.argmax(w2["mean"].to_numpy()))])
    for ax in axes:
        ax.axvline(0.5, color=TEXT2, ls=":", lw=1)
        ax.set_xlabel("Доля перекрытых связей p")
    axes[0].set(ylabel="S, доля узлов", title="Крупнейшая компонента")
    axes[1].set(ylabel="S₂, доля узлов", title="Вторая компонента; теория: переход при p = 0,5")
    axes[0].legend(loc="lower left")
    pk = ", ".join(f"{L}×{L}: {p:.2f}" for L, p in peaks.items())
    fig.suptitle(f"Код воспроизводит порог решётки: пик S₂ при p ≈ {pk}", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=TEXT)
    fig.tight_layout()
    _save(fig, path)
    return peaks
