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
        if r.get("population") == 0:
            c = {}
        for key in ("n_exact_core", "max_single_cut_share", "max_single_cut_people", "edges_cutting_anyone",
                    "top_osm_bridge_share", "top_trunk_primary_share"):
            if key in c:
                r[key] = c[key]
        fv = u.get("flows_vs_connectivity")
        if fv and "candidates" in fv:
            r.update({f"flows_{key}": val for key, val in fv.items() if not isinstance(val, list)})
        for k, d in (u.get("flows_at_p") or {}).items():
            r[f"vh_rel_at_{k}"] = d["d_vehicle_hours_rel"]
        rows.append(r)
    return pd.DataFrame(rows)


def _real(df):
    return df[df["scale_kind"] != "grid"]


# --------------------------------------------------------------------------- гипотезы

def h1(df) -> dict:
    real = _real(df)
    if "closable_edges" in real:
        real = real[real.closable_edges > 0]
    metrics = ["pc_half_random", "pc_half_targeted"]
    d = real.reindex(columns=metrics).dropna()
    if d.empty:
        return {"verdict": "нет данных", "text": "Нет участков с двумя измеренными порогами."}
    diff = d.pc_half_random - d.pc_half_targeted
    wins = int((diff > 0).sum())
    v = "подтвердилась" if wins == len(d) else ("частично" if wins > len(d)/2 else "не подтвердилась")
    return {"verdict": v, "text": (
        f"Из {len(real)} участков оба порога достигнуты на {len(d)}. При случайных отказах порог выше "
        f"на {wins}, ниже на {(diff < 0).sum()}, совпадает на {(diff == 0).sum()}. "
        "Вывод относится только к участкам с обоими порогами.")}


SCALES = {"block": "Кварталы", "district": "Районы", "city": "Городские территории"}


def h2(df) -> dict:
    lines, wins = [], 0
    for sk, name in SCALES.items():
        d = df[df.scale_kind == sk].reindex(columns=["city", "pc_half_random", "max_single_cut_share"]).dropna()
        means = d.groupby("city").mean()
        if not {"spb", "moscow"} <= set(means.index):
            continue
        a, b = means.loc["spb"], means.loc["moscow"]
        wins += int(a.pc_half_random > b.pc_half_random and a.max_single_cut_share > b.max_single_cut_share)
        lines.append(f"{name} — {a.pc_half_random:.1%} против {b.pc_half_random:.1%} по порогу, "
                     f"{a.max_single_cut_share:.2%} против {b.max_single_cut_share:.2%} по изоляции.")
    if not lines:
        return {"verdict": "нет данных", "text": "Нет сопоставимых участков Петербурга и Москвы."}
    v = "подтвердилась" if wins == len(lines) else ("частично" if wins else "не подтвердилась")
    return {"verdict": v, "text": "Первым указан Петербург. " + " ".join(lines)}


def h3(df) -> dict:
    """Сравнения независимы. Участок с минимумом узлов выбираем до проверки пропусков."""
    d = df[df.scale_kind == "city"].sort_values("n_nodes")
    results = {}
    for key, col, label, unit in [
        ("H3a", "max_single_cut_share", "максимальная доля изолированных", "%"),
        ("H3b", "iso_step_random", "наибольший прирост доли изолированных", " п. п."),
    ]:
        if len(d) < 2 or d.n_nodes.iloc[0] == d.n_nodes.iloc[1] or col not in d or d[col].isna().any():
            results[key] = {"verdict": "нет данных", "text": "Нужны полные данные и единственный минимум по числу узлов."}
            continue
        small = d.iloc[0]
        other = d.iloc[1:].nlargest(1, col).iloc[0]
        results[key] = {
            "verdict": "подтвердилась" if small[col] > other[col] else "не подтвердилась",
            "text": f"{small.city_title} ({small.n_nodes} узлов) — {label} {100*small[col]:.2f}{unit.rstrip('.')}. "
                    f"Максимум среди остальных территорий — {100*other[col]:.2f}{unit} ({other.city_title})."}
    return results


def h4(df) -> tuple[dict, pd.DataFrame]:
    d = _real(df).dropna(subset=["R_random"])
    feats = {"area_km2": "размер участка (км²)", "n_nodes": "число перекрёстков",
             "road_density_km_km2": "плотность дорог", "meshedness": "коэффициент ячеистости α",
             "mean_degree": "средняя степень узла", "graph_bridges_share": "доля мостов"}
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
    if not {"area_km2", "n_nodes", "road_density_km_km2", "meshedness"} <= set(r.dropna().index):
        return {"verdict": "нет данных", "text": "Для сравнения нужны четыре изменяющихся признака."}, corr
    size = max(r.get("area_km2", 0), r.get("n_nodes", 0))
    struct = max(r.get("road_density_km_km2", 0), r.get("meshedness", 0))
    v = "подтвердилась" if struct > size else "не подтвердилась"
    return {"verdict": v, "text": f"|ρ| Спирмена с устойчивостью R: максимум для плотности и ячеистости {struct:.2f}, "
                                  f"максимум для площади и числа узлов {size:.2f} (n = {len(d)})."}, corr


def ranking_sensitivity(res, rankings: pd.DataFrame, lengths: list[int]) -> pd.DataFrame:
    """Повторяем H5 на тех же дорогах при разной длине списков."""
    from .criticality import compare_rankings

    rows = []
    for uid in rankings.id:
        a, b = res / f"{uid}_crit.parquet", res / f"{uid}_flows_crit.parquet"
        if not (a.exists() and b.exists()):
            continue
        crit, flows = pd.read_parquet(a), pd.read_parquet(b)
        for k in lengths:
            result = compare_rankings(crit, flows, k)
            if result:
                rows.append({"id": uid, **{c: v for c, v in result.items() if not isinstance(v, list)}})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).groupby("top_n", as_index=False).agg(
        units=("id", "size"), overlap=("overlap", "mean"), expected_overlap=("expected_overlap", "mean"),
        jaccard=("jaccard", "mean"), expected_jaccard=("expected_jaccard", "mean"))


def h5(df) -> dict:
    d = df.dropna(subset=["flows_jaccard"]) if "flows_jaccard" in df else df.iloc[0:0]
    if d.empty:
        return {"verdict": "нет данных", "text": "Нет участков с моделью потоков."}
    j = d["flows_jaccard"].mean()
    v = "подтвердилась" if j < 0.5 else "не подтвердилась"
    return {"verdict": v, "text": (
        f"На {len(d)} участках в среднем совпадают {d.flows_overlap.mean():.2f} дорог "
        f"(случайный ориентир {d.flows_expected_overlap.mean():.2f}). Средний индекс Жаккара {j:.3f} "
        f"при случайном ориентире {d.flows_expected_jaccard.mean():.3f}. "
        f"Медиана корреляции Спирмена по всем кандидатам {d.flows_spearman.median():.3f}. "
        "Критерий описательный. Разные списки могут заметно пересекаться.")}


# --------------------------------------------------------------------------- графики

def fig_thresholds(df, path):
    plots.setup()
    d = df[df.scale_kind == "city"].sort_values("city")
    kinds = [k for k in ("random", "accidents", "repair", "weather", "targeted") if f"pc_half_{k}" in d]
    if not kinds or d.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 5.2))
    w = 0.8 / len(kinds)
    x = np.arange(len(d))
    for i, k in enumerate(kinds):
        ax.bar(x + i * w - 0.4 + w / 2, d[f"pc_half_{k}"], width=w * 0.9, color=plots.SCEN_COLOR[k], label=KIND_RU[k])
    ax.set_xticks(x, d["city_title"].str.replace(" (", "\n(", regex=False), fontsize=9)
    ax.set(ylabel="Порог распада, доля дорог", title="")
    ax.legend(fontsize=8, ncols=len(kinds), loc="upper left", bbox_to_anchor=(0, 1.12))
    fig.suptitle("Городские территории · первый шаг, когда в крупнейшей компоненте меньше половины узлов",
                 x=0.04, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    plots._save(fig, path)


def fig_scatter(df, path):
    d = _real(df).dropna(subset=["R_random"])
    if len(d) < 2:
        return
    plots.setup()
    feats = [("road_density_km_km2", "Плотность дорог, км/км²"), ("meshedness", "Коэффициент ячеистости α"),
             ("n_nodes", "Число узлов"), ("area_km2", "Площадь участка, км²")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    for ax, (f, name) in zip(axes, feats):
        for city, g in d.groupby("city"):
            ax.scatter(g[f], g["R_random"], s=46, color=g["color"].iloc[0], edgecolor="white", linewidth=1.5,
                       label=g["city_title"].iloc[0], zorder=3)
        if f in ("area_km2", "n_nodes"):
            ax.set_xscale("log")
        x = d[[f, "R_random"]].dropna()
        rho = spearmanr(x[f], x["R_random"])[0] if len(x) >= 3 and x[f].nunique() > 1 else np.nan
        ax.set(xlabel=name, title=f"ρ Спирмена = {rho:.2f}" if np.isfinite(rho) else "")
    axes[0].set_ylabel("Устойчивость R")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=7, fontsize=9)
    fig.suptitle("Связь устойчивости с устройством и размером сети · случайные отказы", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    plots._save(fig, path)


def fig_curves_by_city(cfg, units, metric, scale_kind, path, scenario="random"):
    """Одна кривая на город (цвет города), один масштаб, один сценарий."""
    from .metrics import wide

    res = path_of(cfg, "results")
    sel = [u for u in units if u["scale_kind"] == scale_kind and not u.get("excluded_reason")]
    if len(sel) < 2:
        return
    plots.setup()
    cities = sorted({u["city"] for u in sel})
    cols = min(3, len(cities))
    rows = (len(cities) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.5*cols, 2.85*rows + 0.6),
                             sharex=True, sharey=True, squeeze=False)
    for ax, city in zip(axes.flat, cities):
        members = [u for u in sel if u["city"] == city]
        for i, u in enumerate(members):
            path_s = res / f"{u['id']}_summary.parquet"
            if not path_s.exists():
                continue
            s = pd.read_parquet(path_s)
            s = wide(s[s["scenario"] == scenario], metric)
            if s.empty:
                continue
            label = u["title"].split(", ")[-1]
            plots._band(ax, s, plots.PALETTE[i % len(plots.PALETTE)], label,
                        scale=1 if metric in ("S", "S2") else 100)
        ax.set_title(members[0]["city_title"])
        if metric == "S":
            ax.axhline(.5, color=plots.TEXT2, ls=":", lw=1)
        if ax.get_legend_handles_labels()[1]:
            ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(cities):]:
        ax.remove()
    name, unit = plots.METRIC_RU[metric]
    fig.supylabel(unit)
    fig.supxlabel("Доля перекрытых дорог p")
    fig.suptitle(f"{SCALES[scale_kind]} · {name} · {KIND_RU[scenario].lower()}", fontweight="bold")
    fig.tight_layout()
    plots._save(fig, path)


# --------------------------------------------------------------------------- значимость (бутстреп)

def thresholds_ci(cfg: dict, units: list[dict], n_boot: int = 2000) -> tuple[pd.DataFrame, dict]:
    """95 % интервалы p_c и R для всех участков + бутстреп-выборки для сравнений."""
    from .metrics import bootstrap_thresholds

    res = path_of(cfg, "results")
    rows, boots = [], {}
    for u in units:
        p = res / f"{u['id']}_mc.parquet"
        if not p.exists() or u.get("excluded_reason"):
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
                and np.isfinite(g.loc["random", "pc"]):
            tot += 1
            sig += int(g.loc["random", "pc_lo"] > g.loc["targeted", "pc"])
    out["h1_random_above_targeted_significant"] = (sig, tot)
    # H2: Петербург против Москвы на каждом масштабе (средний по участкам масштаба p_c и R)
    h2 = {}
    for sk in ("block", "district", "city"):
        subset = real[(real.scenario == "random") & (real.scale_kind == sk) & real.pc.notna()]
        a = [boots[(i, "random")] for i in subset[subset.city == "spb"]["id"].unique()
             if (i, "random") in boots]
        b = [boots[(i, "random")] for i in subset[subset.city == "moscow"]["id"].unique()
             if (i, "random") in boots]
        if a and b:
            h2[sk] = {"pc": diff_ci(np.mean([x[0] for x in a], axis=0), np.mean([x[0] for x in b], axis=0)),
                      "R": diff_ci(np.mean([x[1] for x in a], axis=0), np.mean([x[1] for x in b], axis=0))}
            for metric in ("pc", "R"):
                means = subset.groupby("city")[metric].mean()
                h2[sk][metric]["diff"] = float(means["spb"] - means["moscow"])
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
    reg_feats = ["road_density_km_km2", "meshedness", "oneway_share"]
    names = FEATURES
    y = d["R_random"].to_numpy()
    X = d[reg_feats].to_numpy(float)
    if (X.std(0) == 0).any() or y.std() == 0:
        log.warning("регрессия недоступна, один из показателей постоянен")
        return {"n": len(d)}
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
    # Проверка чувствительности к исключению каждого города.
    sensitivity = []
    for city in sorted(d.city.unique()):
        mask = d.city.to_numpy() != city
        xi, yi = X[mask], y[mask]
        if len(yi) <= len(reg_feats) or yi.std() == 0 or (xi.std(0) == 0).any():
            continue
        bi, score = ols((xi - xi.mean(0)) / xi.std(0), (yi - yi.mean()) / yi.std())
        sensitivity.append({"excluded_city": city, "n": len(yi), "R2": score, **dict(zip(reg_feats, bi))})
    if sensitivity:
        pd.DataFrame(sensitivity).to_csv(res / "samples_leave_one_city_out.csv", index=False)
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
    fig_samples(d, coef, cfg["sample"]["radius_m"], figs)
    return {"radius_m": cfg["sample"]["radius_m"], "n": int(len(d)), "n_cities": int(d["city"].nunique()), "r2_features": float(r2_feat),
            "r2_city": float(r2_city), "r2_both": float(r2_both), "coef": coef.to_dict("records"),
            "spearman": spear.to_dict("records"), "by_city": by_city.to_dict("records")}


def fig_samples(d: pd.DataFrame, coef: pd.DataFrame, radius_m: float, figs):
    plots.setup()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    c = coef.sort_values("beta")
    yy = np.arange(len(c))
    ax.axvline(0, color=plots.TEXT2, lw=1)
    ax.hlines(yy, c["lo"], c["hi"], color=plots.PALETTE[0], lw=2)
    ax.plot(c["beta"], yy, "o", color=plots.PALETTE[0], ms=8, mec="white", mew=1.5)
    ax.set_yticks(yy, c["name"])
    ax.set(xlabel="стандартизованный коэффициент (95 % бутстреп-интервал)", title="Связь с устойчивостью R")
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    top = coef.iloc[coef["beta"].abs().argmax()]
    for city, g in d.groupby("city"):
        col = g["color"].iloc[0] if "color" in g else None
        ax.scatter(g[top["feature"]] if top["feature"] in g else g["road_density_km_km2"], g["R_random"], s=36,
                   label=g["city_title"].iloc[0], edgecolor="white", linewidth=1, color=col, zorder=3)
    ax.set(xlabel=top["name"], ylabel="устойчивость R (случайные отказы)",
           title=f"Круги радиусом {radius_m:g} м · {len(d)} участков в {d['city'].nunique()} городах")
    ax.legend(fontsize=8, loc="best")
    fig.suptitle(f"Наибольший по модулю коэффициент у признака «{top['name']}»", x=0.01, ha="left",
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
    hyp = {"H1": h1(df), "H2": h2(df), **h3(df)}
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

    from .reporting import markdown

    plots.discrete_example(figs / "discrete_example.png")
    sensitivity = pd.DataFrame()
    if "flows_candidates" in df:
        rankings = df.dropna(subset=["flows_candidates"])
        plots.rank_overlap(rankings, figs / "h5_overlap.png")
        sensitivity = ranking_sensitivity(res, rankings, cfg["flows"].get("comparison_lengths", []))
        if not sensitivity.empty:
            sensitivity.to_csv(res / "h5_sensitivity.csv", index=False)
        rankings[["id", "title", *[c for c in df if c.startswith("flows_")]]].to_csv(
            res / "h5_rankings.csv", index=False)
    (res / "hypotheses.md").write_text(markdown(df, hyp, sig, samp, SCALES, sensitivity), encoding="utf-8")
    (res / "hypotheses.json").write_text(json.dumps(hyp, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("сравнение: %s", res / "hypotheses.md")
    return hyp
