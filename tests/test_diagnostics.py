import types
import numpy as np
import pandas as pd
import pytest
from linearmodels.panel import PanelOLS, RandomEffects
import statsmodels.api as sm

from src.diagnostics import (
    compute_correlations,
    compute_descriptives,
    compute_vif,
    run_hausman_test,
    run_mundlak_test,
    should_split_pillars,
)


def test_vif_flags_collinear_pillars_above_threshold() -> None:
    rng = np.random.default_rng(42)
    n = 120
    base = rng.normal(60, 10, n)
    df = pd.DataFrame({
        "env": base + rng.normal(0, 0.3, n),
        "soc": base + rng.normal(0, 0.3, n),
        "gov": rng.normal(55, 8, n),
        "firm_size": rng.normal(22, 1.5, n),
        "leverage": rng.uniform(0.1, 0.5, n),
    })
    vif_df = compute_vif(df, ["env", "soc", "gov", "firm_size", "leverage"])
    assert should_split_pillars(vif_df, threshold=5.0) is True

    desc = compute_descriptives(df, ["env", "gov"])
    assert list(desc.index) == ["env", "gov"]
    assert desc.loc["env", "count"] == n
    assert list(desc.columns) == [
        "count", "mean", "std", "min", "p25", "median", "p75", "max"
    ]
    assert desc.loc["env", "min"] <= desc.loc["env", "p25"] <= desc.loc["env", "median"]
    assert desc.loc["env", "median"] <= desc.loc["env", "p75"] <= desc.loc["env", "max"]


def test_vif_below_threshold_and_correlations() -> None:
    rng = np.random.default_rng(123)
    n = 150
    df = pd.DataFrame({
        "env": rng.normal(50, 10, n),
        "soc": rng.normal(60, 10, n),
        "gov": rng.normal(55, 10, n),
        "firm_size": rng.normal(22, 1.5, n),
        "leverage": rng.uniform(0.1, 0.5, n),
    })
    vif_df = compute_vif(df, ["env", "soc", "gov", "firm_size", "leverage"])
    assert should_split_pillars(vif_df, threshold=5.0) is False
    assert (vif_df["vif"] < 5.0).all()

    pearson = compute_correlations(df, ["env", "soc", "gov"], method="pearson")
    spearman = compute_correlations(df, ["env", "soc", "gov"], method="spearman")
    assert pearson.shape == (3, 3)
    assert spearman.shape == (3, 3)
    assert np.allclose(np.diag(pearson.values), 1.0)
    assert np.allclose(np.diag(spearman.values), 1.0)


def test_mundlak_test_returns_valid_p_value() -> None:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(30):
        alpha = rng.normal(0, 2)
        for t in range(2019, 2024):
            x = alpha + rng.normal(0, 1)
            y = 2.0 * x + alpha + rng.normal(0, 0.5)
            rows.append({
                "ric": f"F{i}",
                "year": t,
                "roa": y,
                "esg": x,
                "firm_size": 20.0 + i * 0.1,
            })
    df = pd.DataFrame(rows)
    res = run_mundlak_test(df, "roa", ["esg", "firm_size"])
    assert 0.0 <= res["p_value"] <= 1.0
    assert res["recommended"] in ("FE", "RE")
    assert res["status"] == "ok"
    assert res["recommended"] == "FE"


def test_hausman_test_classical_and_fallbacks() -> None:
    rng = np.random.default_rng(99)
    rows = []
    for i in range(40):
        alpha = rng.normal(0, 2.5)
        for t in range(2019, 2025):
            x1 = rng.normal(0, 1.0)
            x2 = rng.normal(0, 1.0)
            y = 1.5 * x1 - 0.8 * x2 + alpha + rng.normal(0, 0.4)
            rows.append({"ric": f"F{i}", "year": t, "roa": y, "esg": x1, "leverage": x2})

    panel = pd.DataFrame(rows).set_index(["ric", "year"])
    exog = sm.add_constant(panel[["esg", "leverage"]])
    fe_res = PanelOLS(panel["roa"], panel[["esg", "leverage"]], entity_effects=True).fit()
    re_res = RandomEffects(panel["roa"], exog).fit()

    hausman = run_hausman_test(fe_res, re_res)
    assert hausman["status"] == "ok"
    assert hausman["df"] == 2
    assert hausman["statistic"] >= 0.0
    assert 0.0 <= hausman["p_value"] <= 1.0
    assert hausman["recommended"] == "RE"

    # PD difference matrix with large coefficient divergence -> FE
    fe_reject = types.SimpleNamespace(
        params=pd.Series({"esg": 2.0, "leverage": -0.5}),
        cov=pd.DataFrame(
            [[0.05, 0.0], [0.0, 0.05]],
            index=["esg", "leverage"],
            columns=["esg", "leverage"],
        ),
    )
    re_reject = types.SimpleNamespace(
        params=pd.Series({"const": 0.1, "esg": 1.0, "leverage": -0.5}),
        cov=pd.DataFrame(
            [[0.1, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]],
            index=["const", "esg", "leverage"],
            columns=["const", "esg", "leverage"],
        ),
    )
    hausman_fe = run_hausman_test(fe_reject, re_reject)
    assert hausman_fe["status"] == "ok"
    assert hausman_fe["p_value"] < 0.05
    assert hausman_fe["recommended"] == "FE"

    # Non-positive-definite V_FE - V_RE triggers MUNDLAK fallback
    fake_fe = types.SimpleNamespace(
        params=pd.Series({"esg": 1.0, "leverage": 0.5}),
        cov=pd.DataFrame(
            [[0.01, 0.0], [0.0, 0.01]],
            index=["esg", "leverage"],
            columns=["esg", "leverage"],
        ),
    )
    fake_re = types.SimpleNamespace(
        params=pd.Series({"const": 0.2, "esg": 1.2, "leverage": 0.4}),
        cov=pd.DataFrame(
            [[0.1, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.05]],
            index=["const", "esg", "leverage"],
            columns=["const", "esg", "leverage"],
        ),
    )
    non_pd = run_hausman_test(fake_fe, fake_re)
    assert non_pd["status"] == "non_pd_cov"
    assert non_pd["recommended"] == "MUNDLAK"
    assert np.isnan(non_pd["p_value"])

    # No common slope variables
    empty_fe = types.SimpleNamespace(
        params=pd.Series({"const": 1.0}),
        cov=pd.DataFrame([[0.1]], index=["const"], columns=["const"]),
    )
    no_common = run_hausman_test(empty_fe, fake_re)
    assert no_common["status"] == "no_common_vars"
    assert no_common["df"] == 0
    assert no_common["recommended"] == "FE"


def test_diagnostics_handles_empty_and_zero_variance_edge_cases() -> None:
    empty_df = pd.DataFrame(columns=["ric", "year", "roa", "esg", "env", "soc", "gov"])

    desc_empty = compute_descriptives(empty_df, ["esg", "roa"])
    assert list(desc_empty.index) == ["esg", "roa"]
    assert desc_empty.loc["esg", "count"] == 0
    assert np.isnan(desc_empty.loc["esg", "mean"])

    desc_no_vars = compute_descriptives(empty_df, [])
    assert desc_no_vars.empty

    corr_empty = compute_correlations(empty_df, ["esg", "roa"])
    assert corr_empty.shape == (2, 2)
    assert corr_empty.isna().all().all()

    vif_empty = compute_vif(empty_df, ["env", "soc", "gov"])
    assert list(vif_empty["variable"]) == ["env", "soc", "gov"]
    assert vif_empty["vif"].isna().all()
    assert should_split_pillars(vif_empty) is False

    # Zero-variance predictor alongside normal predictors
    rng = np.random.default_rng(5)
    df_zv = pd.DataFrame({
        "env": np.full(30, 50.0),
        "soc": rng.normal(60, 5, 30),
        "gov": rng.normal(55, 5, 30),
    })
    vif_zv = compute_vif(df_zv, ["env", "soc", "gov"])
    assert list(vif_zv["variable"]) == ["env", "soc", "gov"]
    assert np.isnan(vif_zv.set_index("variable").loc["env", "vif"])
    assert np.isfinite(vif_zv.set_index("variable").loc["soc", "vif"])
    assert should_split_pillars(vif_zv, threshold=5.0) is False

    mundlak_empty = run_mundlak_test(empty_df, "roa", ["esg"])
    assert mundlak_empty["status"] == "empty"
    assert mundlak_empty["recommended"] == "FE"

    # Single entity -> no varying means across entities
    single_entity = pd.DataFrame({
        "ric": ["F1", "F1", "F1"],
        "year": [2019, 2020, 2021],
        "roa": [1.0, 2.0, 3.0],
        "esg": [50.0, 52.0, 54.0],
    })
    mundlak_single = run_mundlak_test(single_entity, "roa", ["esg"])
    assert mundlak_single["status"] == "no_varying_means"
    assert mundlak_single["recommended"] == "RE"


def test_mundlak_test_handles_rank_deficient_and_zero_cov() -> None:
    # Case 1: Exact linear relationship -> zero residuals -> v_m has rank 0
    rng = np.random.default_rng(1)
    rows = []
    for i in range(6):
        for yr in range(2019, 2024):
            rows.append({"ric": f"F{i}", "year": yr, "esg": rng.normal()})
    df_zero = pd.DataFrame(rows)
    df_zero["mean_esg"] = df_zero.groupby("ric")["esg"].transform("mean")
    df_zero["roa"] = 1.5 * df_zero["esg"] + 3.0 * df_zero["mean_esg"]

    res_zero = run_mundlak_test(df_zero, "roa", ["esg"])
    assert res_zero["status"] == "rank_deficient"
    assert res_zero["df"] == 0
    assert np.isnan(res_zero["statistic"])
    assert np.isnan(res_zero["p_value"])
    assert res_zero["recommended"] == "FE"

    # Case 2: 4 firms, 2 predictors where 2 clusters have zero residual -> rank(v_m) == 1 < 2
    rows2 = []
    for i in range(4):
        for yr in range(2019, 2025):
            rows2.append({
                "ric": f"G{i}",
                "year": yr,
                "x1": rng.normal(),
                "x2": rng.normal(),
            })
    df_part = pd.DataFrame(rows2)
    for col in ("x1", "x2"):
        df_part[f"m_{col}"] = df_part.groupby("ric")[col].transform("mean")
    exog_part = sm.add_constant(df_part[["x1", "x2", "m_x1", "m_x2"]], has_constant="add")
    yr_d = pd.get_dummies(df_part["year"], drop_first=True, dtype=float).to_numpy()
    X_full = np.hstack([exog_part.to_numpy(), yr_d])
    mask_23 = df_part["ric"].isin(["G2", "G3"]).to_numpy()
    _, _, vt = np.linalg.svd(X_full[mask_23].T, full_matrices=True)
    y_part = 1.0 * df_part["x1"] + 2.0 * df_part["m_x1"]
    y_part.loc[mask_23] += vt[-1]
    df_part["roa"] = y_part

    res_part = run_mundlak_test(df_part, "roa", ["x1", "x2"])
    assert res_part["df"] == 1
    assert res_part["status"] == "rank_deficient"
    assert np.isfinite(res_part["statistic"])
    assert 0.0 <= res_part["p_value"] <= 1.0
