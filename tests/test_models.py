import warnings
import numpy as np
import pandas as pd
import pytest

from src.models import (
    BASE_CONTROLS,
    fit_fe_and_re,
    run_pillar_models,
    run_primary_models,
    run_sector_models,
)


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


def test_primary_pillar_and_sector_models_produce_tidy_tables() -> None:
    df = _synthetic_panel(24)
    primary = run_primary_models(df)
    assert set(primary.keys()) == {"coefficients", "spec_tests"}
    assert set(primary["coefficients"]["dep_var"]) == {"roa", "roe", "stock_return"}
    assert set(primary["spec_tests"]["dep_var"]) == {"roa", "roe", "stock_return"}
    assert set(primary["spec_tests"]["selected_estimator"]).issubset({"FE", "RE"})

    vif_df, pillar_df = run_pillar_models(df, vif_threshold=5.0)
    assert not vif_df.empty
    assert set(pillar_df["pillar"]).issuperset({"env", "soc", "gov"})

    sector_out = run_sector_models(df, min_sector_firms=10)
    assert set(sector_out.keys()) == {"fin_vs_nonfin", "sector_interactions", "sector_splits"}
    assert set(sector_out["fin_vs_nonfin"]["group"]) == {"Financials", "Non-Financials"}


def test_fit_fe_and_re_drops_firm_age_in_fe_and_keeps_in_re() -> None:
    df = _synthetic_panel(18)
    res = fit_fe_and_re(df, "roa", ["esg"] + BASE_CONTROLS, include_sector_dummies=True)
    assert "firm_age" not in res["fe"].params.index
    assert "firm_age" in res["re"].params.index
    assert "esg" in res["fe"].params.index
    assert "esg" in res["re"].params.index
    assert res["selected"] in {"FE", "RE"}


def test_pillar_models_enforce_vif_threshold_split_vs_joint() -> None:
    df_high_vif = _synthetic_panel(24)
    vif_high, pillar_high = run_pillar_models(df_high_vif, vif_threshold=5.0)
    assert (vif_high.set_index("variable").loc[["env", "soc"], "vif"] > 5.0).all()
    assert pillar_high["vif_split_triggered"].all()
    assert "pillar_joint" not in set(pillar_high["model"])

    # Independent E/S/G pillars -> VIF <= 5 -> joint model is also estimated
    rng = np.random.default_rng(456)
    df_low_vif = df_high_vif.copy()
    n = len(df_low_vif)
    df_low_vif["env"] = rng.normal(50.0, 10.0, n)
    df_low_vif["soc"] = rng.normal(55.0, 10.0, n)
    df_low_vif["gov"] = rng.normal(60.0, 10.0, n)

    vif_low, pillar_low = run_pillar_models(df_low_vif, vif_threshold=5.0)
    assert (vif_low.set_index("variable").loc[["env", "soc", "gov"], "vif"] <= 5.0).all()
    assert not pillar_low["vif_split_triggered"].any()
    assert "pillar_joint" in set(pillar_low["model"])
    assert "joint" in set(pillar_low["pillar"])


def test_sector_models_interactions_splits_and_small_sector_edge_cases() -> None:
    df = _synthetic_panel(24)
    # Add a tiny sector with only 2 firms (< 3 firms, 10 obs) and a small sector with 4 firms (< 10 firms, 20 obs)
    extra_rows = []
    rng = np.random.default_rng(789)
    for idx, (sec, n_sec_firms) in enumerate([("Energy", 2), ("Utilities", 4)]):
        for f in range(n_sec_firms):
            for yr in range(2019, 2024):
                esg = 45.0 + 2.0 * f + rng.normal(0, 3.0)
                extra_rows.append({
                    "ric": f"EXTRA_{idx}_{f}.L",
                    "company_name": f"Extra {sec} {f}",
                    "year": yr,
                    "esg": esg,
                    "env": esg + rng.normal(0, 1.0),
                    "soc": esg + rng.normal(0, 1.0),
                    "gov": 55.0 + rng.normal(0, 4.0),
                    "roa": 3.0 + 0.1 * esg + rng.normal(0, 1.0),
                    "roe": 6.0 + 0.15 * esg + rng.normal(0, 1.5),
                    "stock_return": 4.0 + 0.08 * esg + rng.normal(0, 3.0),
                    "firm_size": 21.0 + 0.1 * f,
                    "leverage": 0.3 + rng.uniform(-0.04, 0.04),
                    "firm_age": float(yr - (1995 + f)),
                    "revenue_growth": rng.normal(0.03, 0.05),
                    "trbc_sector": sec,
                    "is_financial": False,
                })
    df_ext = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sector_out = run_sector_models(df_ext, min_sector_firms=10)

    # Ensure no linearmodels AbsorbingEffectWarning or rank/runtime warnings leak
    model_warnings = [
        w for w in caught
        if "linearmodels" in str(w.filename).lower() or "absorbed" in str(w.message).lower()
    ]
    assert model_warnings == [], f"Unexpected warnings: {[str(w.message) for w in model_warnings]}"

    inter_vars = set(sector_out["sector_interactions"]["variable"])
    assert any(v.startswith("esg_x_sec_") for v in inter_vars)

    splits = sector_out["sector_splits"]
    assert not splits.empty
    # Energy (2 firms) should be skipped cleanly; Utilities (4 firms) should run with low_n_warning=True
    assert "Energy" not in set(splits["sector"])
    assert "Utilities" in set(splits["sector"])
    util_rows = splits[splits["sector"] == "Utilities"]
    assert util_rows["low_n_warning"].all()
    assert (util_rows["n_firms"] == 4).all()


def test_fit_fe_and_re_handles_insufficient_entities_for_re_gracefully() -> None:
    df = _synthetic_panel(12)
    tiny_sub = df[df["trbc_sector"] == "Financials"].copy()  # 4 firms
    assert tiny_sub["ric"].nunique() == 4

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = fit_fe_and_re(tiny_sub, "roa", ["esg"] + BASE_CONTROLS, include_sector_dummies=False)

    assert res["fe"] is not None
    assert res["re"] is None
    assert res["hausman"]["status"] == "insufficient_entities_for_re"
    assert res["selected"] == "FE"
    model_warnings = [
        w for w in caught
        if "linearmodels" in str(w.filename).lower() or "absorbed" in str(w.message).lower()
    ]
    assert model_warnings == []
