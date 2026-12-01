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


# --------------------------------------------------------------------------- значимость (бутстреп)

def thresholds_ci(cfg: dict, units: list[dict], n_boot: int = 2000) -> tuple[pd.DataFrame, dict]:
    """95 % интервалы p_c и R для всех участков + бутстреп-выборки для сравнений."""
    from .metrics import bootstrap_thresholds

    res = path_of(cfg, "results")
    rows, boots = [], {}
    for u in units:
        p = res / f"{u['id']}_mc.parquet"
        if not p.exists():
            continue
        b = bootstrap_thresholds(pd.read_parquet(p), n_boot, int(cfg["seed"]))
        for r in b.itertuples():
            boots[(u["id"], r.scenario)] = (r.pc_boot, r.R_boot)
        b = b.drop(columns=["pc_boot", "R_boot"])
        b.insert(0, "id", u["id"])
        b.insert(1, "title", u["title"])
        b.insert(2, "city", u["city"])
        b.insert(3, "scale_kind", u["scale_kind"])
        rows.append(b)
    df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    df.to_csv(res / "thresholds_ci.csv", index=False)
    return df, boots


def significance(ci: pd.DataFrame, boots: dict) -> dict:
    """Проверки, на которых держатся вердикты H1 и H2."""
    from .metrics import diff_ci

    out = {}
    real = ci[ci["scale_kind"] != "grid"]
    # H1: порог при случайных отказах выше целевой атаки, и это не шум?
    sig = tot = 0
    for uid, g in real.groupby("id"):
        g = g.set_index("scenario")
        if {"random", "targeted"} <= set(g.index) and np.isfinite(g.loc["targeted", "pc"]) \
                and np.isfinite(g.loc["random", "pc_lo"]):
            tot += 1
            sig += int(g.loc["random", "pc_lo"] > g.loc["targeted", "pc"])
    out["h1_random_above_targeted_significant"] = (sig, tot)
    # H2: Петербург против Москвы на каждом масштабе (средний по участкам масштаба p_c и R)
    h2 = {}
    for sk in ("block", "district", "city"):
        a = [boots[(i, "random")] for i in real[(real.city == "spb") & (real.scale_kind == sk)]["id"].unique()
             if (i, "random") in boots]
        b = [boots[(i, "random")] for i in real[(real.city == "moscow") & (real.scale_kind == sk)]["id"].unique()
             if (i, "random") in boots]
        if a and b:
            h2[sk] = {"pc": diff_ci(np.nanmean([x[0] for x in a], axis=0), np.nanmean([x[0] for x in b], axis=0)),
                      "R": diff_ci(np.nanmean([x[1] for x in a], axis=0), np.nanmean([x[1] for x in b], axis=0))}
    out["h2_spb_minus_moscow"] = h2
    return out


# --------------------------------------------------------------------------- выборка кругов одного размера

def samples_analysis(cfg: dict, n_boot: int = 2000) -> dict | None:
    """Регрессия устойчивости R по характеристикам сети для кругов одного размера во всех городах."""
    from .sample import FEATURES

    res, figs = path_of(cfg, "results"), path_of(cfg, "figures")
    files = sorted(res.glob("samples_*.parquet"))
    if not files:
        return None
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    d = d.dropna(subset=["R_random"])
    d.to_csv(res / "samples.csv", index=False)
    if len(d) < 10:
        return {"n": len(d)}
    d["log_pop_density"] = np.log10(d["pop_density_km2"].clip(lower=1))
    reg_feats = ["road_density_km_km2", "meshedness", "oneway_share", "graph_bridges_share", "log_pop_density"]
    names = {**FEATURES, "log_pop_density": "lg плотности населения"}
    y = d["R_random"].to_numpy()
    X = d[reg_feats].to_numpy(float)
    Z = (X - X.mean(0)) / X.std(0)
    ys = (y - y.mean()) / y.std()

    def ols(Zm, yv):
        A = np.column_stack([np.ones(len(Zm)), Zm])
        coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
        pred = A @ coef
        r2 = 1 - ((yv - pred) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
        return coef[1:], r2

    beta, r2_feat = ols(Z, ys)
    rng = np.random.default_rng(int(cfg["seed"]))
    B = np.array([ols(Z[i], ys[i])[0] for i in (rng.integers(0, len(d), len(d)) for _ in range(n_boot))])
    coef = pd.DataFrame({"feature": reg_feats, "name": [names[f] for f in reg_feats], "beta": beta,
                         "lo": np.percentile(B, 2.5, axis=0), "hi": np.percentile(B, 97.5, axis=0)})
    coef.to_csv(res / "samples_regression.csv", index=False)
    # вклад «города» (тип планировки, история, рельеф): R² признаков, R² города, R² вместе
    D = pd.get_dummies(d["city"], drop_first=True).to_numpy(float)
    _, r2_city = ols(D, ys) if D.shape[1] else (None, 0.0)
    _, r2_both = ols(np.column_stack([Z, D]), ys) if D.shape[1] else (None, r2_feat)
    spear = pd.DataFrame([{"feature": f, "name": names.get(f, f),
                           "rho": spearmanr(d[f], d["R_random"])[0]}
                          for f in list(FEATURES) if f in d and d[f].nunique() > 1])
    spear.to_csv(res / "samples_spearman.csv", index=False)
    by_city = d.groupby("city_title")["R_random"].agg(["mean", "std", "count"]).reset_index()
    d["color"] = d["city"].map(lambda c: cfg["cities"].get(c, {}).get("color", "#888888"))   # цвет города — из конфига
    fig_samples(d, coef, by_city, figs)
    return {"n": int(len(d)), "n_cities": int(d["city"].nunique()), "r2_features": float(r2_feat),
            "r2_city": float(r2_city), "r2_both": float(r2_both), "coef": coef.to_dict("records"),
            "spearman": spear.to_dict("records"), "by_city": by_city.to_dict("records")}


def fig_samples(d: pd.DataFrame, coef: pd.DataFrame, by_city: pd.DataFrame, figs):
    plots.setup()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    c = coef.sort_values("beta")
    yy = np.arange(len(c))
    ax.axvline(0, color=plots.TEXT2, lw=1)
    ax.hlines(yy, c["lo"], c["hi"], color=plots.PALETTE[0], lw=2)
    ax.plot(c["beta"], yy, "o", color=plots.PALETTE[0], ms=8, mec="white", mew=1.5)
    ax.set_yticks(yy, c["name"])
    ax.set(xlabel="стандартизованный коэффициент (95 % бутстреп-интервал)", title="Что влияет на устойчивость R")
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    top = coef.iloc[coef["beta"].abs().argmax()]
    for city, g in d.groupby("city"):
        col = g["color"].iloc[0] if "color" in g else None
        ax.scatter(g[top["feature"]] if top["feature"] in g else g["road_density_km_km2"], g["R_random"], s=36,
                   label=g["city_title"].iloc[0], edgecolor="white", linewidth=1, color=col, zorder=3)
    ax.set(xlabel=top["name"], ylabel="устойчивость R (случайные отказы)",
           title=f"Круги радиусом 750 м: {len(d)} участков в {d['city'].nunique()} городах")
    ax.legend(fontsize=8, loc="best")
    fig.suptitle(f"При одинаковом размере сильнее всего влияет {top['name']}", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    plots._save(fig, figs / "samples_regression.png")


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

    ci, boots = thresholds_ci(cfg, units)
    sig = significance(ci, boots) if len(ci) else {}
    samp = samples_analysis(cfg)
    (res / "significance.json").write_text(json.dumps({"significance": sig, "samples": samp}, ensure_ascii=False,
                                                      indent=2, default=float), encoding="utf-8")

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
    lines += ["## Значимость (бутстреп по повторам Монте-Карло, 95 % интервалы)", ""]
    if sig:
        s1, t1 = sig["h1_random_above_targeted_significant"]
        lines += [f"- H1: порог при случайных отказах значимо выше целевой атаки в {s1} из {t1} участков.", ""]
        for sk, v in sig["h2_spb_minus_moscow"].items():
            p_ = v["pc"]
            verdict = "значимо" if (p_["lo"] > 0 or p_["hi"] < 0) else "незначимо"
            lines.append(f"- H2, {sk}: p_c(СПб) − p_c(Москва) = {p_['diff']:+.3f} [{p_['lo']:+.3f}; {p_['hi']:+.3f}] — {verdict}.")
        lines += ["", "Интервалы для всех участков: `results/thresholds_ci.csv`.", ""]
    if samp and "coef" in samp:
        lines += ["## Главный вопрос: круги одного размера (r = 750 м)", "",
                  f"{samp['n']} кругов в {samp['n_cities']} городах. Доля разброса устойчивости R, которую объясняют "
                  f"характеристики сети: R² = {samp['r2_features']:.2f}; принадлежность к городу: R² = {samp['r2_city']:.2f}; "
                  f"вместе: R² = {samp['r2_both']:.2f}.", "",
                  "| Признак | Коэффициент (стандартизованный) | 95 % интервал |", "|---|---|---|"]
        for r in sorted(samp["coef"], key=lambda r: -abs(r["beta"])):
            lines.append(f"| {r['name']} | {r['beta']:+.2f} | [{r['lo']:+.2f}; {r['hi']:+.2f}] |")
        lines += ["", "Средняя устойчивость R по городам:", "", "| Город | R | разброс (σ) | кругов |", "|---|---|---|---|"]
        for r in sorted(samp["by_city"], key=lambda r: -r["mean"]):
            lines.append(f"| {r['city_title']} | {r['mean']:.3f} | {r['std']:.3f} | {r['count']} |")
        lines.append("")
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
