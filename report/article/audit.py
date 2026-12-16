"""Сверка с отдельными прогонами и повторная оценка моделей для статьи."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "results"
FEATURES = ["road_density_km_km2", "meshedness", "oneway_share"]


def check_runs():
    rows = groups = 0
    access = []
    units = pd.read_csv(RES / "units.csv").set_index("id")
    for uid, unit in units.iterrows():
        mc = pd.read_parquet(RES / f"{uid}_mc.parquet")
        thresholds = pd.read_csv(RES / f"{uid}_thresholds.csv").set_index("scenario")
        rows += len(mc)
        for scenario, table in mc.groupby("scenario"):
            groups += 1
            curve = table.groupby("p").mean(numeric_only=True)
            pc = curve.index[curve.S < .5].min()
            R = curve.S.mean() if len(curve) > 1 else np.nan
            peak = curve.S2.idxmax() if curve.S2.max() > 0 else np.nan
            actual = [pc, R, peak]
            np.testing.assert_allclose(actual, thresholds.loc[scenario, ["pc_half", "R", "pc_peak"]].to_numpy(float),
                                       rtol=0, atol=1e-12, equal_nan=True)
            for key, x in zip(["pc_half", "R", "pc_peak"], actual):
                np.testing.assert_allclose(unit[f"{key}_{scenario}"], x, rtol=0, atol=1e-12)
            if unit.scale_kind != "grid" and len(curve) > 1:
                for key in ["iso_any", "dT", "S", "dL"]:
                    np.testing.assert_allclose(unit[f"{key}_at_{scenario}"], curve.loc[.1, key], atol=1e-12, rtol=0)
            if unit.scale_kind == "city" and scenario in ("random", "targeted"):
                step = table.loc[table.p == .1]
                assert len(step) == table.rep.nunique()
                np.testing.assert_allclose(step.iso_any, step.iso_city, atol=1e-12, rtol=0)
                means = step[["iso_city", "iso_school", "iso_clinic", "dT"]].mean()
                access.append({"city": unit.city, "scenario": scenario, **(100 * means)})
    print(len(units), "файлов,", rows, "строк,", groups, "сочетаний")
    d = units.query("scale_kind != 'grid' and closable_edges > 0")
    diff = d.pc_half_random - d.pc_half_targeted
    print("H1 (+, −, =, пропуск)", (diff > 0).sum(), (diff < 0).sum(), (diff == 0).sum(), diff.isna().sum())
    # Когда достигнут только один порог, известен порядок, но не разность порогов.
    r, t = d.pc_half_random.notna(), d.pc_half_targeted.notna()
    print("H1 с учётом одностороннего достижения (+, −, =, неизвестно)",
          ((diff > 0) | (~r & t)).sum(), ((diff < 0) | (r & ~t)).sum(),
          (diff == 0).sum(), (~r & ~t).sum())
    assert len(access) == 14
    print("Городские территории при p = 0,10, %")
    print(pd.DataFrame(access).round(2).to_string(index=False))
    print("R выше при случайных отказах", (d.R_random > d.R_targeted).sum(), "из", len(d))
    ranks = pd.read_csv(RES / "h5_rankings.csv")
    np.testing.assert_allclose(ranks.flows_jaccard, ranks.flows_overlap/(2*ranks.flows_top_n-ranks.flows_overlap))
    print("H5", ranks.flows_overlap.mean(), ranks.flows_jaccard.mean(), ranks.flows_spearman.median())


def regress():
    samples = pd.read_csv(RES / "samples.csv")
    d = samples.merge(pd.read_csv(HERE / "connectivity.csv"), on="sample", validate="1:1")
    assert len(samples) == len(d) == 128
    np.testing.assert_allclose(d.strong, d.R_random, atol=1e-12, rtol=0)
    print("Ячеистость и R (Спирмен)", d.meshedness.corr(d.strong, method="spearman"))
    print("Ячеистость и одностороннее движение (Пирсон)", d.meshedness.corr(d.oneway_share))
    X = d[FEATURES].to_numpy()
    X = np.column_stack([np.ones(len(X)), (X-X.mean(0))/X.std(0)])
    Y = d[["strong", "weak"]].to_numpy()
    Z = (Y-Y.mean(0))/Y.std(0)
    beta = np.linalg.lstsq(X, Z, rcond=None)[0]
    r2 = 1 - ((Z-X@beta)**2).mean(0)
    rng = np.random.default_rng(42)
    boot = np.array([np.linalg.lstsq(X[i], Z[i], rcond=None)[0][1:]
                     for i in rng.integers(0, len(d), size=(2000, len(d)))])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    records = []
    for j, kind in enumerate(["strong", "weak"]):
        for k, feature in enumerate(FEATURES):
            records.append(dict(kind=kind, mean=Y[:, j].mean(), R2=r2[j], feature=feature,
                                beta=beta[k+1, j], lo=lo[k, j], hi=hi[k, j]))
    out = pd.DataFrame(records)
    fields = ["beta", "lo", "hi"]
    np.testing.assert_allclose(out.iloc[:3][fields], pd.read_csv(RES / "samples_regression.csv")[fields],
                               atol=1e-12, rtol=0)
    print(out.to_string(index=False))
    out.to_csv(HERE / "coefficients.csv", index=False)


if __name__ == "__main__":
    check_runs()
    regress()
