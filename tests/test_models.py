import warnings
import numpy as np
import pandas as pd
import pytest
from linearmodels.panel import PanelOLS, RandomEffects
from linearmodels.panel.utility import AbsorbingEffectWarning

from src.diagnostics import run_hausman_test
from src.models import (
    BASE_CONTROLS,
    _build_constant_exog,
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
    joint_rows = pillar_low[pillar_low["model"] == "pillar_joint"]
    assert set(joint_rows["estimator"]) == {"FE", "RE"}
    for est in ("FE", "RE"):
        assert {"env", "soc", "gov"}.issubset(
            set(joint_rows.loc[joint_rows["estimator"] == est, "variable"])
        )


def test_sector_models_interactions_splits_and_small_sector_edge_cases() -> None:
    df = _synthetic_panel(24)
    # Add tiny/small sectors: Energy (2 firms, skipped), Real Estate (4 firms < 5, skipped),
    # and Utilities (5 firms >= 5 and < 10 -> runs with low_n_warning=True)
    extra_rows = []
    rng = np.random.default_rng(789)
    for idx, (sec, n_sec_firms) in enumerate([("Energy", 2), ("Real Estate", 4), ("Utilities", 5)]):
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
    # Energy (2 firms) and Real Estate (4 firms < 5) should be skipped cleanly;
    # Utilities (5 firms) should run with low_n_warning=True
    assert "Energy" not in set(splits["sector"])
    assert "Real Estate" not in set(splits["sector"])
    assert "Utilities" in set(splits["sector"])
    util_rows = splits[splits["sector"] == "Utilities"]
    assert util_rows["low_n_warning"].all()
    assert (util_rows["n_firms"] == 5).all()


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


def test_fit_fe_and_re_uses_unadjusted_hausman_and_prefers_mundlak() -> None:
    rng = np.random.default_rng(3)
    rows = []
    for i in range(30):
        alpha = rng.normal(0, 1.0)
        firm_scale = 5.0 if i < 5 else 0.3
        u_prev = 0.0
        for yr in range(2019, 2024):
            x = rng.normal(0, 1.0) + (0.2 * yr if i < 10 else 0.0)
            u = 0.85 * u_prev + rng.normal(0, firm_scale)
            u_prev = u
            rows.append({
                "ric": f"F{i}",
                "year": yr,
                "roa": 1.0 * x + alpha + u,
                "esg": x,
                "trbc_sector": "Industrials" if i % 2 == 0 else "Technology",
            })
    df = pd.DataFrame(rows)
    res = fit_fe_and_re(df, "roa", ["esg"], include_sector_dummies=False)

    panel = df.set_index(["ric", "year"])
    yr_d = pd.get_dummies(panel.index.get_level_values("year"), prefix="yr", drop_first=True, dtype=float)
    yr_d.index = panel.index
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AbsorbingEffectWarning)
        fe_unadj = PanelOLS(
            panel["roa"], _build_constant_exog(panel, ["esg"]), entity_effects=True, time_effects=True, drop_absorbed=True
        ).fit(cov_type="unadjusted")
        fe_clus = PanelOLS(
            panel["roa"], _build_constant_exog(panel, ["esg"]), entity_effects=True, time_effects=True, drop_absorbed=True
        ).fit(cov_type="clustered", cluster_entity=True)
    re_design = pd.concat([panel[["esg"]], yr_d], axis=1)
    re_exog = _build_constant_exog(re_design, list(re_design.columns))
    re_unadj = RandomEffects(panel["roa"], re_exog).fit(cov_type="unadjusted")
    re_clus = RandomEffects(panel["roa"], re_exog).fit(cov_type="clustered", cluster_entity=True)
    expected_hausman = run_hausman_test(fe_unadj, re_unadj)

    assert res["hausman"]["status"] == "ok"
    assert res["hausman"]["statistic"] == pytest.approx(expected_hausman["statistic"])
    assert res["hausman"]["p_value"] == pytest.approx(expected_hausman["p_value"])
    assert res["hausman"]["recommended"] == "FE"

    assert res["mundlak"]["status"] == "ok"
    assert res["mundlak"]["recommended"] == "RE"
    assert res["selected"] == "RE"

    # Returned models must keep firm-clustered SEs (distinct from unadjusted SEs)
    assert res["fe"].std_errors["esg"] == pytest.approx(fe_clus.std_errors["esg"])
    assert res["re"].std_errors["esg"] == pytest.approx(re_clus.std_errors["esg"])
    assert not np.isclose(res["fe"].std_errors["esg"], fe_unadj.std_errors["esg"])


def test_sector_models_skips_degenerate_duplicate_firm_sector_and_tracks_eff_n() -> None:
    df = _synthetic_panel(24)
    rng = np.random.default_rng(101)
    extra_rows = []

    # 3-firm Energy sector where 2 RICs share identical consolidated ESG/financials (Shell dual-line overlap)
    shell_base = []
    for yr in range(2019, 2024):
        esg = 88.0 + rng.normal(0, 1.5)
        shell_base.append({
            "year": yr, "esg": esg, "env": esg, "soc": esg, "gov": 85.0,
            "roa": 4.0 + 0.1 * esg + rng.normal(0, 0.5),
            "roe": 10.0 + 0.2 * esg + rng.normal(0, 1.0),
            "stock_return": 5.0 + rng.normal(0, 5.0),
            "firm_size": 26.7, "leverage": 0.22,
            "firm_age": float(yr - 1907), "revenue_growth": rng.normal(0.05, 0.2),
        })
    for r in shell_base:
        for ric in ("RDSb.L^A22", "SHEL.L"):
            if ric == "RDSb.L^A22" and r["year"] > 2021:
                continue
            extra_rows.append({
                "ric": ric, "company_name": "Shell plc", **r,
                "trbc_sector": "Energy", "is_financial": False,
            })
        extra_rows.append({
            "ric": "BP.L", "company_name": "BP plc",
            "year": r["year"], "esg": 87.0 + rng.normal(0, 1.0), "env": 87.0, "soc": 87.0, "gov": 85.0,
            "roa": 3.0 + rng.normal(0, 2.0), "roe": 8.0 + rng.normal(0, 4.0),
            "stock_return": 2.0 + rng.normal(0, 6.0),
            "firm_size": 26.3, "leverage": 0.25,
            "firm_age": float(r["year"] - 1909), "revenue_growth": rng.normal(0.04, 0.2),
            "trbc_sector": "Energy", "is_financial": False,
        })

    # 5-firm DegenerateClone sector where 4 firms have identical data (rank collapse -> std_err ~ 0)
    for f in range(5):
        src_idx = 0 if f < 4 else 1
        for yr in range(2019, 2024):
            val = 50.0 + src_idx * 5.0 + (yr - 2019) * 0.5
            extra_rows.append({
                "ric": f"CLONE_{f}.L", "company_name": f"Clone {f}", "year": yr,
                "esg": val, "env": val, "soc": val, "gov": val,
                "roa": 2.0 + 0.1 * val, "roe": 5.0 + 0.2 * val, "stock_return": 4.0 + 0.1 * val,
                "firm_size": 21.0 + src_idx, "leverage": 0.2 + 0.01 * (yr - 2019),
                "firm_age": float(yr - 2000), "revenue_growth": 0.03 + 0.01 * (yr - 2019),
                "trbc_sector": "DegenerateClone", "is_financial": False,
            })

    # 6-firm PartialMissing sector where 2 firms have NaN roe (4 effective firms for roe -> skipped; 6 for roa -> runs)
    for f in range(6):
        for yr in range(2019, 2024):
            esg = 55.0 + f + rng.normal(0, 3.0)
            extra_rows.append({
                "ric": f"PART_{f}.L", "company_name": f"Part {f}", "year": yr,
                "esg": esg, "env": esg, "soc": esg, "gov": 55.0,
                "roa": 3.0 + 0.1 * esg + rng.normal(0, 1.0),
                "roe": np.nan if f < 2 else (6.0 + 0.2 * esg + rng.normal(0, 1.5)),
                "stock_return": 4.0 + 0.08 * esg + rng.normal(0, 2.5),
                "firm_size": 22.0 + 0.1 * f, "leverage": 0.25 + rng.uniform(-0.03, 0.03),
                "firm_age": float(yr - 1998), "revenue_growth": rng.normal(0.04, 0.05),
                "trbc_sector": "PartialMissing", "is_financial": False,
            })

    df_all = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)
    splits = run_sector_models(df_all, min_sector_firms=10)["sector_splits"]

    assert "Energy" not in set(splits["sector"])
    assert "DegenerateClone" not in set(splits["sector"])
    assert (splits["std_err"] > 1e-8).all()
    assert np.isfinite(splits[["coef", "std_err", "p_value"]]).all().all()

    pm_rows = splits[splits["sector"] == "PartialMissing"]
    assert set(pm_rows["dep_var"]) == {"roa", "stock_return"}
    assert (pm_rows["n_firms"] == 6).all()
    assert pm_rows["low_n_warning"].all()


def test_sector_models_handles_na_in_is_financial() -> None:
    df = _synthetic_panel(24)
    df["is_financial"] = df["is_financial"].astype(object)
    df.loc[df["ric"] == "F1.L", "is_financial"] = None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = run_sector_models(df, min_sector_firms=10)

    future_warns = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert future_warns == []
    assert set(out["fin_vs_nonfin"]["group"]) == {"Financials", "Non-Financials"}
