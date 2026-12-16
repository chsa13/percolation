"""Векторные рисунки для статьи. Все значения берутся из расчётных таблиц."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "results"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
ink, secondary, gray = "black", "#666666", "#888888"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10.5, "axes.labelcolor": ink,
                     "axes.titleweight": "bold", "axes.titlesize": 11.5, "text.color": ink,
                     "xtick.color": ink, "ytick.color": ink, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False,
                     "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True,
                     "grid.color": "#DDDDDD", "grid.linewidth": .8, "legend.frameon": False})
units = pd.read_csv(RES / "units.csv")
cities = units.query("scale_kind == 'city'").sort_values("n_nodes").copy()
cities["name"] = cities.city_title.str.replace(" (Эшампле)", "", regex=False)
styles = [("random", "Случайный выбор", ink, "o"), ("targeted", "По центральности", secondary, "D")]


def save(fig, name):
    fig.savefig(OUT / (name+".pdf"), bbox_inches="tight", pad_inches=.04,
                metadata={"CreationDate": None})
    plt.close(fig)


def legend(fig, items, y, line=False):
    handles = [Line2D([], [], color=c, ls="--" if m == "D" else "-", lw=2 if line else 0, marker=m, ms=6, label=l)
               for _, l, c, m in items]
    fig.legend(handles=handles, loc="lower center", ncols=2, bbox_to_anchor=(.5, y),
               columnspacing=2, handlelength=1.6 if line else .9, handletextpad=.6)


def curves():
    fig, axes = plt.subplots(1, 2, figsize=(7.55, 2.85), sharey=True)
    fig.subplots_adjust(wspace=.12, left=.08, right=.985, bottom=.22, top=.86)
    for ax, city, label in zip(axes, ["yaroslavl", "barcelona"], ["Ярославль", "Барселона · Эшампле"]):
        d = pd.read_parquet(RES / f"{city}__city_mc.parquet")
        ax.set_title(label, pad=9)
        ax.grid(axis="y")
        ax.axhline(50, color=gray, ls=(0, (4, 3)), lw=1.15)
        for k, _, color, marker in styles:
            s = d[d.scenario == k].groupby("p").S.mean()*100
            x = s.index.to_numpy()*100
            j = np.flatnonzero(s < 50)[0]
            ax.step(x, s, where="post", lw=2.1, color=color, ls="--" if marker == "D" else "-")
            ax.plot(x[j], s.iloc[j], marker, color=color, ms=6, mec="white", mew=.7)
            ax.vlines(x[j], 0, s.iloc[j], lw=1, color=color, ls=":")
            ax.text(x[j], -13, f"{x[j]:.0f} %", ha="center", color=ink, weight="bold", fontsize=10)
        ax.set(ylim=(-1, 102), xlim=(-.5, 50.5), xticks=[0, 10, 20, 30, 40, 50],
               yticks=[0, 25, 50, 75, 100])
        ax.tick_params(axis="x", labelsize=9, pad=2)
        for t in ax.get_xticklabels():
            t.set_y(-.12)
    axes[0].set_ylabel("Связность S, %")
    fig.text(.53, -.022, "Доля перекрытых дорог, %", ha="center")
    legend(fig, styles, .99, True)
    save(fig, "curves")


def thresholds():
    scenarios = ["targeted", "accidents", "random", "repair", "weather"]
    data = cities[["pc_half_"+k for k in scenarios]].to_numpy()*100
    palette = LinearSegmentedColormap.from_list("pc", ["#F5F5F5", "#B3B3B3", "#151515"])
    fig, ax = plt.subplots(figsize=(7.4, 2.93))
    ax.imshow(data, cmap=palette, aspect="auto", vmin=6, vmax=46)
    ax.set_xticks(range(5), ["Целевое", "Аварии", "Случайное", "Ремонт", "Погода"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(7), cities.name)
    ax.tick_params(pad=6)
    for i, j in np.ndindex(data.shape):
        ax.text(j, i, f"{data[i,j]:.0f}", ha="center", va="center", weight="bold",
                color=ink if data[i,j] < 33 else "white")
    ax.hlines(np.arange(.5, 6), -.5, 4.5, color="white", lw=2)
    ax.vlines(np.arange(.5, 4), -.5, 6.5, color="white", lw=2)
    save(fig, "thresholds")


def trips():
    fig, axes = plt.subplots(1, 2, figsize=(7.55, 3.05), sharey=True)
    fig.subplots_adjust(left=.215, right=.985, wspace=.135)
    for ax, metric, title, end in zip(axes, ["iso_any", "dT"], ["Изоляция, %", "Рост времени, %"], [80, 60]):
        y = np.arange(len(cities))
        ax.grid(axis="x")
        ax.hlines(y, 0, end, color="#EFEFEF", lw=1)
        ax.plot([100*cities[metric+"_at_random"], 100*cities[metric+"_at_targeted"]], [y-.07, y+.07], color=gray, lw=1.7)
        for shift, (k, _, c, marker) in zip([-.07, .07], styles):
            ax.scatter(cities[metric+"_at_"+k]*100, y+shift, marker=marker, s=48 if k=="random" else 31,
                       color=c, zorder=3, edgecolor="white", lw=.65)
        ax.set(xlim=(-2, end+1), xticks=np.arange(0, end+1, 20), yticks=y, yticklabels=cities.name)
        ax.set_title(title, pad=10)
    axes[0].invert_yaxis()
    legend(fig, styles, .995)
    save(fig, "trips")


def coefficients():
    df = pd.read_csv(HERE / "coefficients.csv")
    fig, ax = plt.subplots(figsize=(7.5, 2.4))
    fig.subplots_adjust(left=.33, right=.98)
    ax.axvline(0, color=gray, lw=1.2)
    ax.grid(axis="x")
    items = [("strong", "Сильная связность", ink, "o"), ("weak", "Слабая связность", secondary, "D")]
    for offset, (kind, _, c, m) in zip([.14, -.14], items):
        d = df[df.kind == kind]
        ax.errorbar(d.beta, np.arange(3)+offset, xerr=[d.beta-d.lo, d.hi-d.beta],
                    color=c, lw=2, fmt=m, ms=6, capsize=3)
    ticks = np.arange(-1.5, 1.51, .5)
    ax.set(yticks=[0, 1, 2], yticklabels=["Плотность дорог", "Ячеистость", "Доля односторонних\nдорог"],
           xlim=(-1.55, 1.52), ylim=(-.45, 2.45), xticks=ticks,
           xticklabels=[f"{t:g}".replace(".", ",").replace("-", "−") for t in ticks],
           xlabel="Стандартизованный коэффициент")
    legend(fig, items, .93)
    save(fig, "coefficients")


def overlap():
    df = pd.read_csv(RES / "h5_rankings.csv")
    df = df.merge(units[["id", "city_title"]], on="id")
    fig, ax = plt.subplots(figsize=(7.45, 3.45))
    fig.subplots_adjust(left=.245, right=.98)
    labels = []
    for y, row in enumerate(cities.itertuples()):
        d = df[df.city_title == row.city_title]
        labels.append(row.name)
        for k, offset, c, m in [("district_1", .29, ink, "o"), ("district_2", -.29, secondary, "D"),
                                ("__city", 0, ink, "s")]:
            x = d.loc[d.id.str.endswith(k), "flows_overlap"]
            if len(x):
                ax.scatter(x, [y+offset], color=c, marker=m, s=46, zorder=3)
    ax.axvline(10/3, ls="--", color=gray, lw=1.4)
    ax.grid(axis="x")
    ax.hlines(range(7), 0, 10, lw=1, color="#EAEAEA")
    ax.set(yticks=range(7), yticklabels=labels, xlim=(-.1, 10.1), ylim=(-.5, 6.5),
           xticks=range(11), xlabel="Общих дорог в двух десятках")
    ax.invert_yaxis()
    fig.legend(handles=[Line2D([], [], marker=m, color=c, ls="", ms=6, label=l)
                        for m, c, l in [("o", ink, "Район 1"), ("D", secondary, "Район 2"), ("s", ink, "Город")]]
               + [Line2D([], [], color=gray, ls="--", label="Случайный выбор")],
               loc="lower center", ncols=4, handlelength=1, columnspacing=1.4, bbox_to_anchor=(.5,.9))
    save(fig, "overlap")


if __name__ == "__main__":
    curves()
    thresholds()
    trips()
    coefficients()
    overlap()
