"""Этап 5. Сравниваем города и проверяем гипотезы H1–H5 по всем посчитанным участкам.

Выход: results/units.csv (по строке на участок), results/hypotheses.md (числа + предварительный
вердикт) и графики сравнения в results/figures/compare_*.png.
Вердикты формулируются автоматически по простым правилам — перед отчётом их нужно перечитать глазами.
"""
from __future__ import annotations

import json
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import plots
from .config import path_of
from .scenarios import KIND_RU

log = logging.getLogger(__name__)


def load_units(cfg: dict) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(path_of(cfg, "results").glob("*_unit.json"))]


def units_table(units: list[dict]) -> pd.DataFrame:
    rows = []
    for u in units:
        r = {"id": u["id"], "city": u["city"], "city_title": u["city_title"], "scale": u["scale"],
             "scale_kind": u["scale_kind"], "title": u["title"], "color": u["color"], **u["stats"]}
        for t in u.get("thresholds", []):
            k = t["scenario"]
            r[f"pc_half_{k}"] = t["pc_half"]
            r[f"pc_peak_{k}"] = t["pc_peak"]
            r[f"R_{k}"] = t["R"]
        for k, d in u.get("at_p", {}).items():
            for m, v in d.items():
                r[f"{m}_at_{k}"] = v
        for k, v in u.get("iso_max_step", {}).items():
            r[f"iso_step_{k}"] = v
        c = u.get("criticality") or {}
        for key in ("max_single_cut_share", "max_single_cut_people", "edges_cutting_anyone",
                    "top_osm_bridge_share", "top_trunk_primary_share"):
            if key in c:
                r[key] = c[key]
        fv = u.get("flows_vs_connectivity")
        if fv:
            r["flows_jaccard"] = fv["jaccard"]
            r["flows_overlap"] = fv["overlap"]
        for k, d in (u.get("flows_at_p") or {}).items():
            r[f"vh_rel_at_{k}"] = d["d_vehicle_hours_rel"]
        rows.append(r)
    return pd.DataFrame(rows)


def _real(df):
    return df[df["scale_kind"] != "grid"]


# --------------------------------------------------------------------------- гипотезы

def h1(df) -> dict:
    d = _real(df).dropna(subset=["pc_half_random", "pc_half_targeted"])
    if d.empty:
        return {"verdict": "нет данных", "text": "Нет участков с обоими сценариями."}
    ok = (d["pc_half_random"] > d["pc_half_targeted"])
    ratio = (d["pc_half_random"] / d["pc_half_targeted"]).median()
    v = "подтвердилась" if ok.all() else ("частично" if ok.mean() >= 0.5 else "не подтвердилась")
    text = (f"Порог при случайных отказах выше, чем при целевой атаке, в {ok.sum()} из {len(d)} реальных "
            f"участков; медианное отношение p_c(случайные)/p_c(целевая) = {ratio:.2f}.")
    g = df[df["scale_kind"] == "grid"].dropna(subset=["pc_half_random", "pc_half_targeted"])
    if len(g):
        text += (f" Для сравнения, на решётке без «хабов» целевая атака по betweenness слабее случайной "
                 f"(p_c {g['pc_half_targeted'].median():.2f} против {g['pc_half_random'].median():.2f}): "
                 f"уязвимость к целевым отказам — свойство неоднородной сети, а не любой.")
    return {"verdict": v, "text": text}


def h2(df) -> dict:
    d = _real(df)
    sp, ms = d[d["city"] == "spb"], d[d["city"] == "moscow"]
    if sp.empty or ms.empty:
        return {"verdict": "нет данных", "text": "Нужны посчитанные Москва и Санкт-Петербург (включите их в config.yaml)."}
    lines, wins, total = [], 0, 0
    for sk in sorted(set(sp["scale_kind"]) & set(ms["scale_kind"])):
        a, b = sp[sp["scale_kind"] == sk], ms[ms["scale_kind"] == sk]
        ra, rb = a["pc_half_random"].mean(), b["pc_half_random"].mean()
        ca, cb = a.get("max_single_cut_share", pd.Series(dtype=float)).mean(), \
            b.get("max_single_cut_share", pd.Series(dtype=float)).mean()
        total += 1
        wins += int(ra > rb and ca > cb)
        lines.append(f"{sk}: p_c случайные СПб {ra:.2f} vs Москва {rb:.2f}; худшее одиночное перекрытие "
                     f"отрезает СПб {ca:.1%} vs Москва {cb:.1%}")
    v = "подтвердилась" if wins == total else ("частично" if wins else "не подтвердилась")
    return {"verdict": v, "text": "; ".join(lines) + "."}


def h3(df) -> dict:
    d = _real(df)
    d = d[d["scale_kind"] == "city"].dropna(subset=["iso_step_random"]) if "iso_step_random" in d else d.iloc[0:0]
    if len(d) < 2:
        return {"verdict": "нет данных", "text": "Нужно ≥ 2 города на масштабе «весь город»."}
    d = d.sort_values("n_nodes")
    small = d.iloc[0]
    rest = d.iloc[1:]
    jump_small = small["iso_step_random"]
    cut_small = small.get("max_single_cut_share", np.nan)
    v = "подтвердилась" if (jump_small > rest["iso_step_random"].max() and
                            cut_small >= rest.get("max_single_cut_share", pd.Series([0])).max()) else \
        ("частично" if jump_small > rest["iso_step_random"].median() else "не подтвердилась")
    return {"verdict": v, "text": f"Самый маленький город — {small['city_title']}: наибольший прирост доли отрезанных "
                                  f"за шаг p = {jump_small:.1%}, одно перекрытие отрезает до {cut_small:.1%} жителей; "
                                  f"у остальных максимум за шаг {rest['iso_step_random'].max():.1%}."}


def h4(df) -> tuple[dict, pd.DataFrame]:
    d = _real(df).dropna(subset=["R_random"])
    feats = {"area_km2": "размер участка (км²)", "n_nodes": "число перекрёстков",
             "road_density_km_km2": "плотность дорог", "meshedness": "мешеность (обходные пути)",
             "mean_degree": "средняя степень узла", "graph_bridges_share": "доля мостов графа"}
    rows = []
    for target, tname in (("R_random", "устойчивость R (случайные)"), ("dT_at_random", "рост времени ΔT")):
        if target not in d or d[target].notna().sum() < 4:
            continue
        for f, fname in feats.items():
            x = d[[f, target]].dropna()
            if len(x) >= 4 and x[f].nunique() > 1:
                rho, pv = spearmanr(x[f], x[target])
                rows.append({"target": target, "target_ru": tname, "feature": f, "feature_ru": fname,
                             "rho": rho, "p_value": pv, "n": len(x)})
    corr = pd.DataFrame(rows)
    if corr.empty:
        return {"verdict": "нет данных", "text": "Нужно ≥ 4 реальных участка с разными характеристиками."}, corr
    r = corr[corr["target"] == "R_random"].set_index("feature")["rho"].abs()
    size = max(r.get("area_km2", 0), r.get("n_nodes", 0))
    struct = max(r.get("road_density_km_km2", 0), r.get("meshedness", 0))
    v = "подтвердилась" if struct > size + 0.1 else ("частично" if struct >= size else "не подтвердилась")
    return {"verdict": v, "text": f"|ρ| Спирмена с устойчивостью R: структура (плотность/мешеность) {struct:.2f}, "
                                  f"размер участка {size:.2f} (n = {int(corr['n'].max())})."}, corr


def h5(df) -> dict:
    d = df.dropna(subset=["flows_jaccard"]) if "flows_jaccard" in df else df.iloc[0:0]
    if d.empty:
        return {"verdict": "нет данных", "text": "Нет участков с моделью потоков."}
    j = d["flows_jaccard"].mean()
    v = "подтвердилась" if j < 0.5 else "не подтвердилась"
    parts = ", ".join(f"{r.title}: {int(r.flows_overlap)} из 20" for r in d.itertuples())
    return {"verdict": v, "text": f"Совпадение топов «по связности» и «по потокам»: {parts}; средний индекс Жаккара {j:.2f}."}


# --------------------------------------------------------------------------- графики

def fig_thresholds(df, path):
    plots.setup()
    d = df.sort_values(["city", "scale"])
    kinds = [k for k in ("random", "accidents", "repair", "weather", "targeted") if f"pc_half_{k}" in d]
    if not kinds or d.empty:
        return
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(d) * len(kinds) / 2.5), 4.6))
    w = 0.8 / len(kinds)
    x = np.arange(len(d))
    for i, k in enumerate(kinds):
        ax.bar(x + i * w - 0.4 + w / 2, d[f"pc_half_{k}"], width=w * 0.9, color=plots.SCEN_COLOR[k], label=KIND_RU[k])
    ax.set_xticks(x, d["title"], rotation=30, ha="right", fontsize=8)
    ax.set(ylabel="Порог p_c (S < 0,5)", title="")
    ax.legend(fontsize=8, ncols=len(kinds), loc="upper left", bbox_to_anchor=(0, 1.12))
    best = d.loc[d["pc_half_random"].idxmax()] if "pc_half_random" in d and d["pc_half_random"].notna().any() else None
    head = "Порог распада по участкам и сценариям"
    if best is not None:
        head = f"Дольше всех держится {best['title']} (p_c ≈ {best['pc_half_random']:.2f} при случайных отказах)"
    fig.suptitle(head, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    plots._save(fig, path)


def fig_scatter(df, path):
    d = _real(df).dropna(subset=["R_random"])
    if len(d) < 2:
        return
    plots.setup()
    feats = [("road_density_km_km2", "Плотность дорог, км/км²"), ("meshedness", "Мешеность α"),
             ("mean_degree", "Средняя степень узла"), ("area_km2", "Площадь участка, км²")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    for ax, (f, name) in zip(axes, feats):
        for city, g in d.groupby("city"):
            ax.scatter(g[f], g["R_random"], s=46, color=g["color"].iloc[0], edgecolor="white", linewidth=1.5,
                       label=g["city_title"].iloc[0], zorder=3)
            for _, r in g.iterrows():
                ax.annotate(r["scale"], (r[f], r["R_random"]), xytext=(4, 3), textcoords="offset points",
                            fontsize=7, color=plots.TEXT2)
        if f == "area_km2":
            ax.set_xscale("log")
        x = d[[f, "R_random"]].dropna()
        rho = spearmanr(x[f], x["R_random"])[0] if len(x) >= 3 and x[f].nunique() > 1 else np.nan
        ax.set(xlabel=name, title=f"ρ Спирмена = {rho:.2f}" if np.isfinite(rho) else "")
    axes[0].set_ylabel("Устойчивость R = средний S при p ∈ [0; p_max]")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Что объясняет устойчивость: структура сети или размер участка", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    plots._save(fig, path)


def fig_curves_by_city(cfg, units, metric, scale_kind, path, scenario="random"):
    """Одна кривая на город (цвет города), один масштаб, один сценарий."""
    from .metrics import wide

    res = path_of(cfg, "results")
    sel = [u for u in units if u["scale_kind"] == scale_kind]
    if len(sel) < 2:
        return
    plots.setup()
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for u in sel:
        p = res / f"{u['id']}_summary.parquet"
        if not p.exists():
            continue
        s = pd.read_parquet(p)
        s = wide(s[s["scenario"] == scenario], metric)
        if s.empty:
            continue
        sc = 1 if metric in ("S", "S2") else 100
        plots._band(ax, s, u["color"], u["title"], scale=sc)
    name, unit = plots.METRIC_RU[metric]
    ax.set(xlabel="Доля перекрытых дорог p", ylabel=unit, title=f"{name} · {KIND_RU[scenario].lower()}")
    ax.legend(fontsize=8)
    plots._save(fig, path)


# --------------------------------------------------------------------------- запуск

def run(cfg: dict):
    units = load_units(cfg)
    if not units:
        log.warning("нет посчитанных участков")
        return
    res, figs = path_of(cfg, "results"), path_of(cfg, "figures")
    df = units_table(units)
    df.to_csv(res / "units.csv", index=False)
    hyp = {"H1": h1(df), "H2": h2(df), "H3": h3(df)}
    hyp["H4"], corr = h4(df)
    hyp["H5"] = h5(df)
    if not corr.empty:
        corr.to_csv(res / "h4_correlations.csv", index=False)

    fig_thresholds(df, figs / "compare_thresholds.png")
    fig_scatter(df, figs / "compare_scatter.png")
    for sk in ("block", "district", "city"):
        for met in ("S", "dT", "iso_any"):
            fig_curves_by_city(cfg, units, met, sk, figs / f"compare_{sk}_{met}.png")

    names = {
        "H1": "Случайные отказы сеть переносит лучше целевых — порог при случайных выше",
        "H2": "Сетка (СПб) устойчивее радиально-кольцевой (Москва) к случайным отказам, но уязвимее в узких местах",
        "H3": "В малом городе одно перекрытие может отрезать целый район: доля отрезанных растёт скачком",
        "H4": "Плотность дорог и число обходных путей объясняют устойчивость лучше, чем размер участка",
        "H5": "Топ критичных дорог «по потокам» заметно отличается от топа «по связности»",
    }
    lines = ["# Проверка гипотез (сгенерировано автоматически — перечитать перед отчётом)", "",
             f"Участков посчитано: {len(df)} ({', '.join(sorted(df['city_title'].unique()))}).", ""]
    for h, txt in names.items():
        lines += [f"## {h}. {txt}", "", f"**Предварительный вердикт: {hyp[h]['verdict']}.** {hyp[h]['text']}", ""]
    lines += ["## Таблица участков", "",
              _md(df[[c for c in ("title", "n_nodes", "n_edges", "area_km2", "road_density_km_km2", "mean_degree",
                                  "meshedness", "graph_bridges_share", "population", "pc_half_random",
                                  "pc_peak_random", "pc_half_targeted", "R_random", "dT_at_random",
                                  "iso_any_at_random") if c in df]]), ""]
    (res / "hypotheses.md").write_text("\n".join(lines), encoding="utf-8")
    (res / "hypotheses.json").write_text(json.dumps(hyp, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("сравнение: %s", res / "hypotheses.md")
    return hyp


def _md(df: pd.DataFrame) -> str:
    def f(v):
        if isinstance(v, float):
            return "—" if not np.isfinite(v) else (f"{v:.3f}" if abs(v) < 10 else f"{v:,.0f}".replace(",", " "))
        return str(v)
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])
