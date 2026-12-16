"""Проверки дискретных оценок и правил отбора участков для гипотез."""
import numpy as np
import pandas as pd
import pytest

from src.compare import h1, h3, h5, significance
from src.criticality import compare_rankings
from src.metrics import bootstrap_thresholds, find_threshold, summarize, thresholds, value_at


def test_discrete_estimates_and_bootstrap():
    mc = pd.DataFrame({"p": [0., .1, .2, .3], "S": [1., .5, .4, .4],
                       "S2": [0., .2, .2, .1], "scenario": "targeted", "rep": 0})
    summary = summarize(mc)
    t = thresholds(summary).iloc[0]
    assert t.pc_half == .2
    assert t.pc_peak == .1
    assert t.R == pytest.approx(.575)
    assert np.isnan(value_at(summary, "S", "targeted", .15))
    assert value_at(summary, "S", "targeted", .1 + .2) == .4
    b = bootstrap_thresholds(mc, n_boot=10).iloc[0]
    assert b.pc == b.pc_lo == b.pc_hi == t.pc_half
    assert np.allclose(b.R_boot, t.R)
    assert np.isnan(find_threshold([0, .1], [1, .5], [0, .1])["pc_half"])


def test_h1_missing_point_estimate_excluded_even_with_bootstrap_lower_bound():
    d = pd.DataFrame({"scale_kind": ["block", "block", "grid"], "pc_half_random": [np.nan, .20, .5],
                      "pc_half_targeted": [.1, .15, .55]})
    assert h1(d)["verdict"] == "подтвердилась"
    ci = pd.DataFrame({"scale_kind": ["block"]*4, "city": "x", "id": ["a", "a", "b", "b"],
                       "scenario": ["random", "targeted"] * 2, "pc": [np.nan, .1, .20, .15],
                       "pc_lo": [.18, .1, .18, .15]})
    assert significance(ci, {})["h1_random_above_targeted_significant"] == (1, 1)


def test_h3_separate_tests_and_city_scale():
    d = pd.DataFrame({"scale_kind": ["city", "city", "block"], "n_nodes": [200, 150, 15],
                      "city_title": ["А", "Б", "В"], "iso_step_random": [.5, .1, .2],
                      "max_single_cut_share": [.01, .02, .03]})
    assert h3(d)["H3a"]["verdict"] == "подтвердилась"
    assert h3(d)["H3b"]["verdict"] == "не подтвердилась"
    assert h3(d.drop(columns="max_single_cut_share"))["H3a"]["verdict"] == "нет данных"


def test_h5_exact_shared_candidates_and_random_baseline():
    crit = pd.DataFrame({"edge": range(8), "score": range(8), "last_mile": False,
                         "exact": True, "closable": True})
    crit.loc[6, "exact"] = False
    crit.loc[5, "last_mile"] = True
    crit.loc[4, "closable"] = False
    flows = pd.DataFrame({"edge": range(7), "flow_score": [0, 3, 1, 2, 4, 5, 6]})
    r = compare_rankings(crit, flows, 2)
    assert r["candidates"] == 4
    assert r["access_top"] == [3, 2] and r["flow_top"] == [1, 3]
    assert r["overlap"] == r["expected_overlap"] == 1
    assert r["jaccard"] == pytest.approx(1/3)
    assert r["expected_jaccard"] == pytest.approx((4/3 + 1)/6)
    assert r["spearman"] == pytest.approx(.4)
    assert compare_rankings(crit, flows, 3)["overlap"] >= 2
    assert compare_rankings(crit, flows, 4) is None
    d = pd.DataFrame([{f"flows_{k}": v for k, v in r.items()}])
    assert h5(d)["verdict"] == "подтвердилась"
    d["flows_jaccard"] = .5
    assert h5(d)["verdict"] == "не подтвердилась"


def test_censored_threshold_is_not_estimated_from_successful_repeats_only():
    mc = pd.DataFrame({"p": [0., .5]*2, "S": [1., .4, 1., .6],
                       "scenario": "random", "rep": [0, 0, 1, 1]})
    b = bootstrap_thresholds(mc, n_boot=100).iloc[0]
    assert 0 < b.pc_reached_fraction < 1
    assert np.isnan([b.pc, b.pc_lo, b.pc_hi]).all()
