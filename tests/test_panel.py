import numpy as np
import pandas as pd
import pytest
from src.ingest import FIRM_YEAR_COLUMNS, IngestedData
from src.panel import WINSOR_COLS, PanelBundle, _winsorize_series, build_panels


def test_panel_computes_lags_and_negative_rev_growth_before_membership_filter() -> None:
    membership = pd.DataFrame([
        {"ric": "F1.L", "company_name": "F1", "year": 2020},
        {"ric": "F2.L", "company_name": "F2", "year": 2019},
        {"ric": "F2.L", "company_name": "F2", "year": 2020},
    ])
    firm_years = pd.DataFrame([
        # F1 joined FTSE 100 in 2020, but 2019 data exists for lag and growth
        {
            "ric": "F1.L", "company_name": "F1", "year": 2019,
            "esg": 60.0, "env": 50.0, "soc": 60.0, "gov": 70.0,
            "roa": 5.0, "roe": 10.0, "total_assets": 1000.0, "total_debt": 200.0,
            "revenue": -100.0, "stock_return": 10.0,
            "trbc_sector": "Financials", "founded_year": 2000.0, "source": "merged",
        },
        {
            "ric": "F1.L", "company_name": "F1", "year": 2020,
            "esg": 65.0, "env": 55.0, "soc": 65.0, "gov": 75.0,
            "roa": 6.0, "roe": 12.0, "total_assets": 1200.0, "total_debt": 300.0,
            "revenue": 50.0, "stock_return": 15.0,
            "trbc_sector": "Financials", "founded_year": 2000.0, "source": "merged",
        },
        # F2 member in 2019 & 2020
        {
            "ric": "F2.L", "company_name": "F2", "year": 2019,
            "esg": 70.0, "env": 70.0, "soc": 70.0, "gov": 70.0,
            "roa": 8.0, "roe": 16.0, "total_assets": 2000.0, "total_debt": 400.0,
            "revenue": 500.0, "stock_return": 20.0,
            "trbc_sector": "Industrials", "founded_year": 1990.0, "source": "merged",
        },
        {
            "ric": "F2.L", "company_name": "F2", "year": 2020,
            "esg": 72.0, "env": 72.0, "soc": 72.0, "gov": 72.0,
            "roa": 9.0, "roe": 18.0, "total_assets": 2200.0, "total_debt": 440.0,
            "revenue": 550.0, "stock_return": 25.0,
            "trbc_sector": "Industrials", "founded_year": 1990.0, "source": "merged",
        },
    ])
    bundle = build_panels(
        IngestedData(membership=membership, firm_years=firm_years, audit_log=pd.DataFrame()),
        sample_years=[2019, 2020],
        winsor_lower=0.0,
        winsor_upper=1.0,
    )
    assert isinstance(bundle, PanelBundle)
    assert len(bundle.strict_panel) == 3
    assert len(bundle.ever_member_panel) == 4

    f1_2020 = bundle.strict_panel.query("ric == 'F1.L' and year == 2020").iloc[0]
    assert f1_2020["esg_lag1"] == pytest.approx(60.0)
    assert f1_2020["env_lag1"] == pytest.approx(50.0)
    assert f1_2020["soc_lag1"] == pytest.approx(60.0)
    assert f1_2020["gov_lag1"] == pytest.approx(70.0)
    # (-100 -> +50): (50 - (-100)) / abs(-100) = +1.50
    assert f1_2020["revenue_growth"] == pytest.approx(1.50)
    assert f1_2020["firm_size"] == pytest.approx(np.log(1200.0))
    assert f1_2020["leverage"] == pytest.approx(0.25)
    assert f1_2020["firm_age"] == pytest.approx(20.0)
    assert bool(f1_2020["is_financial"]) is True

    f2_2020 = bundle.strict_panel.query("ric == 'F2.L' and year == 2020").iloc[0]
    assert bool(f2_2020["is_financial"]) is False


def test_panel_winsorization_clips_and_preserves_raw_backups() -> None:
    # 10 firms in 2020 with one extreme outlier on roa, roe, stock_return, leverage, revenue_growth
    membership = pd.DataFrame([
        {"ric": f"F{i}.L", "company_name": f"F{i}", "year": 2020}
        for i in range(10)
    ])
    rows = []
    for i in range(10):
        rows.append({
            "ric": f"F{i}.L", "company_name": f"F{i}", "year": 2019,
            "esg": 50.0, "env": 50.0, "soc": 50.0, "gov": 50.0,
            "roa": 5.0, "roe": 10.0, "total_assets": 100.0, "total_debt": 20.0,
            "revenue": 100.0, "stock_return": 5.0,
            "trbc_sector": "Industrials", "founded_year": 2000.0, "source": "merged",
        })
        is_outlier = i == 9
        rows.append({
            "ric": f"F{i}.L", "company_name": f"F{i}", "year": 2020,
            "esg": 55.0, "env": 55.0, "soc": 55.0, "gov": 55.0,
            "roa": 500.0 if is_outlier else float(i + 1),
            "roe": 900.0 if is_outlier else float((i + 1) * 2),
            "total_assets": 100.0,
            "total_debt": 5000.0 if is_outlier else float((i + 1) * 10),
            "revenue": 10000.0 if is_outlier else float(100 + i),
            "stock_return": 800.0 if is_outlier else float(i * 3),
            "trbc_sector": "Industrials", "founded_year": 2000.0, "source": "merged",
        })

    bundle = build_panels(
        IngestedData(membership=membership, firm_years=pd.DataFrame(rows), audit_log=pd.DataFrame()),
        sample_years=[2020],
        winsor_lower=0.10,
        winsor_upper=0.90,
    )
    strict = bundle.strict_panel
    for col in WINSOR_COLS:
        assert f"{col}_raw" in strict.columns
        assert strict[col].max() < strict[f"{col}_raw"].max()
        assert strict[f"{col}_raw"].max() > strict[f"{col}_raw"].median()

    outlier_row = strict.query("ric == 'F9.L'").iloc[0]
    assert outlier_row["roa_raw"] == pytest.approx(500.0)
    assert outlier_row["roa"] < 500.0
    assert outlier_row["leverage_raw"] == pytest.approx(50.0)
    assert outlier_row["leverage"] < 50.0


def test_panel_handles_non_consecutive_years_zero_assets_zero_rev_and_negative_age() -> None:
    membership = pd.DataFrame([
        {"ric": "G1.L", "company_name": "G1", "year": 2019},
        {"ric": "G1.L", "company_name": "G1", "year": 2021},
        {"ric": "G2.L", "company_name": "G2", "year": 2020},
    ])
    firm_years = pd.DataFrame([
        # Non-consecutive gap: 2019 -> 2021 (no 2020), founded after 2019
        {
            "ric": "G1.L", "company_name": "G1", "year": 2019,
            "esg": 40.0, "env": 40.0, "soc": 40.0, "gov": 40.0,
            "roa": 4.0, "roe": 8.0, "total_assets": 0.0, "total_debt": 50.0,
            "revenue": 0.0, "stock_return": 2.0,
            "trbc_sector": "Technology", "founded_year": 2020.0, "source": "merged",
        },
        {
            "ric": "G1.L", "company_name": "G1", "year": 2021,
            "esg": 45.0, "env": 45.0, "soc": 45.0, "gov": 45.0,
            "roa": 5.0, "roe": 9.0, "total_assets": -10.0, "total_debt": 50.0,
            "revenue": 100.0, "stock_return": 3.0,
            "trbc_sector": "Technology", "founded_year": 2020.0, "source": "merged",
        },
        # Consecutive years for G2 where 2019 revenue == 0 -> revenue_growth must be NaN
        {
            "ric": "G2.L", "company_name": "G2", "year": 2019,
            "esg": 50.0, "env": 50.0, "soc": 50.0, "gov": 50.0,
            "roa": 6.0, "roe": 12.0, "total_assets": 500.0, "total_debt": 100.0,
            "revenue": 0.0, "stock_return": 4.0,
            "trbc_sector": "Energy", "founded_year": np.nan, "source": "merged",
        },
        {
            "ric": "G2.L", "company_name": "G2", "year": 2020,
            "esg": 52.0, "env": 52.0, "soc": 52.0, "gov": 52.0,
            "roa": 7.0, "roe": 14.0, "total_assets": 600.0, "total_debt": 120.0,
            "revenue": 250.0, "stock_return": 6.0,
            "trbc_sector": "Energy", "founded_year": np.nan, "source": "merged",
        },
    ])
    bundle = build_panels(
        IngestedData(membership=membership, firm_years=firm_years, audit_log=pd.DataFrame()),
        sample_years=[2019, 2020, 2021],
        winsor_lower=0.0,
        winsor_upper=1.0,
    )
    g1_2019 = bundle.strict_panel.query("ric == 'G1.L' and year == 2019").iloc[0]
    assert np.isnan(g1_2019["firm_size"])
    assert np.isnan(g1_2019["leverage"])
    assert np.isnan(g1_2019["firm_age"])

    g1_2021 = bundle.strict_panel.query("ric == 'G1.L' and year == 2021").iloc[0]
    assert np.isnan(g1_2021["esg_lag1"])
    assert np.isnan(g1_2021["revenue_growth"])
    assert np.isnan(g1_2021["firm_size"])
    assert np.isnan(g1_2021["leverage"])
    assert g1_2021["firm_age"] == pytest.approx(1.0)

    g2_2020 = bundle.strict_panel.query("ric == 'G2.L' and year == 2020").iloc[0]
    assert g2_2020["esg_lag1"] == pytest.approx(50.0)
    assert np.isnan(g2_2020["revenue_growth"])
    assert np.isnan(g2_2020["firm_age"])


def test_panel_handles_empty_inputs() -> None:
    empty_membership = pd.DataFrame(columns=["ric", "company_name", "year"])
    empty_firm_years = pd.DataFrame(columns=FIRM_YEAR_COLUMNS)
    bundle = build_panels(
        IngestedData(membership=empty_membership, firm_years=empty_firm_years, audit_log=pd.DataFrame()),
        sample_years=[2019, 2020],
    )
    assert bundle.strict_panel.empty
    assert bundle.ever_member_panel.empty
    for col in WINSOR_COLS:
        assert f"{col}_raw" in bundle.strict_panel.columns


def test_winsorize_series_coerces_object_dtype() -> None:
    s = pd.Series([1.0, None, "500.0", "bad", 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype=object)
    res = _winsorize_series(s, 0.1, 0.9)
    assert pd.api.types.is_numeric_dtype(res)
    assert res.max() < 500.0
    assert np.isnan(res.iloc[1])
    assert np.isnan(res.iloc[3])

    # Verify build_panels also handles object-dtype outcome columns cleanly
    membership = pd.DataFrame([{"ric": f"F{i}.L", "company_name": f"F{i}", "year": 2020} for i in range(10)])
    rows = []
    for i in range(10):
        rows.append({
            "ric": f"F{i}.L", "company_name": f"F{i}", "year": 2020,
            "esg": 50.0 + i, "env": 50.0, "soc": 50.0, "gov": 50.0,
            "roa": "500.0" if i == 9 else float(i + 1),
            "roe": None if i == 0 else float((i + 1) * 2),
            "total_assets": 100.0, "total_debt": 20.0, "revenue": 100.0,
            "stock_return": float(i),
            "trbc_sector": "Industrials", "founded_year": 2000.0, "source": "merged",
        })
    fy_df = pd.DataFrame(rows)
    fy_df["roa"] = fy_df["roa"].astype(object)
    fy_df["roe"] = fy_df["roe"].astype(object)
    bundle = build_panels(
        IngestedData(membership=membership, firm_years=fy_df, audit_log=pd.DataFrame()),
        sample_years=[2020],
        winsor_lower=0.1,
        winsor_upper=0.9,
    )
    assert pd.api.types.is_numeric_dtype(bundle.strict_panel["roa"])
    assert bundle.strict_panel["roa"].max() < 500.0
