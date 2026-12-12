import warnings
import numpy as np
import pandas as pd
from src.panel import PanelBundle
from src.robustness import run_robustness_suite


def _synthetic_panel(n_firms: int = 24) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows = []
    sectors = ["Financials", "Industrials", "Technology"]
    for i in range(n_firms):
        sec = sectors[i % len(sectors)]
        fe_i = rng.normal(0, 1.5)
        for yr in range(2019, 2024):
            esg = 50.0 + 0.5 * i + rng.normal(0, 5.0)
            env = esg + rng.normal(0, 1.0)
            soc = esg + rng.normal(0, 1.0)
            gov = 60.0 + rng.normal(0, 6.0)
            size = 22.0 + 0.05 * i
            lev = 0.25 + rng.uniform(-0.05, 0.05)
            age = float(yr - (1990 + i % 15))
            growth = rng.normal(0.05, 0.08)
            roa = 2.0 + 0.12 * esg + 0.4 * size - 1.5 * lev + fe_i + rng.normal(0, 1.0)
            roe = 4.0 + 0.20 * esg + 0.6 * size + 2.0 * lev + fe_i + rng.normal(0, 1.5)
            ret = 5.0 + 0.10 * esg + rng.normal(0, 4.0)
            rows.append({
                "ric": f"F{i}.L",
                "company_name": f"Firm {i}",
                "year": yr,
                "esg": esg,
                "env": env,
                "soc": soc,
                "gov": gov,
                "roa": roa,
                "roe": roe,
                "stock_return": ret,
                "firm_size": size,
                "leverage": lev,
                "firm_age": age,
                "revenue_growth": growth,
                "trbc_sector": sec,
                "is_financial": sec == "Financials",
            })
    return pd.DataFrame(rows)


def _make_bundle(n_strict: int = 20, n_ever: int = 24) -> PanelBundle:
    strict = _synthetic_panel(n_strict).sort_values(["ric", "year"]).copy()
    strict["esg_lag1"] = strict.groupby("ric")["esg"].shift(1)
    for col in ("roa", "roe", "stock_return", "leverage", "revenue_growth"):
        strict[f"{col}_raw"] = strict[col]

    ever = _synthetic_panel(n_ever).sort_values(["ric", "year"]).copy()
    ever["esg_lag1"] = ever.groupby("ric")["esg"].shift(1)
    for col in ("roa", "roe", "stock_return", "leverage", "revenue_growth"):
        ever[f"{col}_raw"] = ever[col]

    return PanelBundle(strict_panel=strict, ever_member_panel=ever)


def test_robustness_suite_runs_all_five_checks() -> None:
    df = _synthetic_panel(20)
    df = df.sort_values(["ric", "year"]).copy()
    df["esg_lag1"] = df.groupby("ric")["esg"].shift(1)
    for col in ("roa", "roe", "stock_return", "leverage", "revenue_growth"):
        df[f"{col}_raw"] = df[col]
    bundle = PanelBundle(strict_panel=df, ever_member_panel=df)
    res = run_robustness_suite(bundle)
    assert set(res["check_name"]) == {
        "lagged_esg_full",
        "lagged_esg_2020_2023",
        "ever_members",
        "non_financials_only",
        "unwinsorized_raw",
    }


def test_robustness_checks_use_expected_samples_and_columns() -> None:
    bundle = _make_bundle(n_strict=20, n_ever=27)
    # Differentiate raw vs winsorized roa to ensure unwinsorized_raw uses *_raw
    strict = bundle.strict_panel.copy()
    strict["roa_raw"] = strict["roa"] * 1.5
    bundle = PanelBundle(strict_panel=strict, ever_member_panel=bundle.ever_member_panel)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = run_robustness_suite(bundle)

    model_warnings = [
        w for w in caught
        if "linearmodels" in str(w.filename).lower() or "absorbed" in str(w.message).lower()
    ]
    assert model_warnings == [], f"Unexpected warnings: {[str(w.message) for w in model_warnings]}"

    # Lagged ESG checks report esg_lag1 variable
    for chk in ("lagged_esg_full", "lagged_esg_2020_2023"):
        sub = res[res["check_name"] == chk]
        assert "esg_lag1" in set(sub["variable"])
        assert "esg" not in set(sub["variable"])

    # Ever-members uses expanded 27-firm panel (27 * 5 = 135 obs) vs strict (20 * 5 = 100 obs)
    ever_roa = res[(res["check_name"] == "ever_members") & (res["dep_var"] == "roa") & (res["estimator"] == "FE")]
    assert int(ever_roa["n_obs"].iloc[0]) == 27 * 5

    # Non-financials excludes Financials (20 firms -> 7 Financials, 13 Non-Financials -> 13 * 5 = 65 obs)
    nonfin_roa = res[
        (res["check_name"] == "non_financials_only") & (res["dep_var"] == "roa") & (res["estimator"] == "FE")
    ]
    assert int(nonfin_roa["n_obs"].iloc[0]) == 13 * 5

    # Unwinsorized raw uses *_raw, so its ROA coefficient on ESG differs from ever_members/strict
    raw_esg_coef = res[
        (res["check_name"] == "unwinsorized_raw")
        & (res["dep_var"] == "roa")
        & (res["estimator"] == "FE")
        & (res["variable"] == "esg")
    ]["coef"].iloc[0]
    non_raw_bundle = _make_bundle(n_strict=20, n_ever=20)
    non_raw_res = run_robustness_suite(non_raw_bundle)
    base_esg_coef = non_raw_res[
        (non_raw_res["check_name"] == "ever_members")
        & (non_raw_res["dep_var"] == "roa")
        & (non_raw_res["estimator"] == "FE")
        & (non_raw_res["variable"] == "esg")
    ]["coef"].iloc[0]
    assert abs(raw_esg_coef - 1.5 * base_esg_coef) < 1e-6


def test_robustness_handles_re_none_gracefully() -> None:
    # With 12 firms total, non_financials_only has 8 firms (< parameters+1 for RE with year+sector dummies)
    bundle = _make_bundle(n_strict=12, n_ever=12)
    res = run_robustness_suite(bundle)
    nonfin = res[res["check_name"] == "non_financials_only"]
    assert not nonfin.empty
    assert "FE" in set(nonfin["estimator"])
