from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.csrhub import CSRHubResult, run_optional_csrhub_check


def _synthetic_panel(n_firms: int = 15, n_years: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows = []
    sectors = ["Financials", "Industrials", "Technology"]
    for i in range(n_firms):
        sec = sectors[i % len(sectors)]
        fe_i = rng.normal(0, 1.5)
        for yr in range(2019, 2019 + n_years):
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


def test_csrhub_skips_cleanly_when_absent(tmp_path: Path) -> None:
    df = _synthetic_panel(12)
    (tmp_path / "unrelated.csv").write_text("ric,year,csrhub_esg\n", encoding="utf-8")
    (tmp_path / "csrhub.txt").write_text("ignored", encoding="utf-8")

    res = run_optional_csrhub_check(df, tmp_path)
    assert isinstance(res, CSRHubResult)
    assert res.status == "skipped_no_file"
    assert res.concordance.empty
    assert res.regressions.empty

    missing_dir_res = run_optional_csrhub_check(df, tmp_path / "does_not_exist")
    assert missing_dir_res.status == "skipped_no_file"
    assert missing_dir_res.concordance.empty
    assert missing_dir_res.regressions.empty


def test_csrhub_runs_concordance_and_regressions_when_present(tmp_path: Path) -> None:
    df = _synthetic_panel(15)
    csrhub_df = df[["ric", "year"]].copy()
    csrhub_df["csrhub_esg"] = df["esg"] * 0.9 + 5.0
    csrhub_df.to_csv(tmp_path / "csrhub.csv", index=False)

    res = run_optional_csrhub_check(df, tmp_path)
    assert res.status == "completed"
    assert res.concordance.loc[0, "file"] == "csrhub.csv"
    assert res.concordance.loc[0, "n_matched"] == len(df)
    assert res.concordance.loc[0, "pearson_r"] > 0.99
    assert res.concordance.loc[0, "spearman_rho"] > 0.99
    assert not res.regressions.empty
    assert set(res.regressions["dep_var"]) == {"roa", "roe", "stock_return"}
    assert {"FE", "RE"}.issubset(set(res.regressions["estimator"]))
    assert "csrhub_esg" in set(res.regressions["variable"])


def test_csrhub_supports_xlsx_and_column_normalization(tmp_path: Path) -> None:
    df = _synthetic_panel(15)
    csrhub_df = pd.DataFrame({
        " RIC ": df["ric"],
        "Year": df["year"],
        "CSRHub ESG": df["esg"] * 0.85 + 7.5,
    })
    csrhub_df.to_excel(tmp_path / "csrhub.xlsx", index=False)

    res = run_optional_csrhub_check(df, tmp_path)
    assert res.status == "completed"
    assert res.concordance.loc[0, "file"] == "csrhub.xlsx"
    assert res.concordance.loc[0, "pearson_r"] > 0.99
    assert not res.regressions.empty


def test_csrhub_raises_on_missing_required_columns(tmp_path: Path) -> None:
    df = _synthetic_panel(12)
    pd.DataFrame({"ric": ["F0.L"], "year": [2019]}).to_csv(
        tmp_path / "csrhub.csv", index=False
    )

    with pytest.raises(ValueError, match="csrhub_esg"):
        run_optional_csrhub_check(df, tmp_path)


def test_csrhub_handles_insufficient_overlap_cleanly(tmp_path: Path) -> None:
    df = _synthetic_panel(12)
    pd.DataFrame({
        "ric": ["F0.L"],
        "year": [2019],
        "csrhub_esg": [55.0],
    }).to_csv(tmp_path / "csrhub.csv", index=False)

    res = run_optional_csrhub_check(df, tmp_path)
    assert res.status == "insufficient_overlap"
    assert res.concordance.loc[0, "n_matched"] == 1
    assert np.isnan(res.concordance.loc[0, "pearson_r"])
    assert np.isnan(res.concordance.loc[0, "spearman_rho"])
    assert res.regressions.empty


def test_csrhub_handles_re_none_gracefully(tmp_path: Path) -> None:
    # With only 3 firms, RE with sector + year dummies lacks between-entity degrees of freedom (re is None),
    # while FE still estimates cleanly.
    df = _synthetic_panel(3, n_years=5)
    csrhub_df = df[["ric", "year"]].copy()
    csrhub_df["csrhub_esg"] = df["esg"] * 0.9 + 5.0
    csrhub_df.to_csv(tmp_path / "csrhub.csv", index=False)

    res = run_optional_csrhub_check(df, tmp_path)
    assert res.status == "completed"
    assert res.concordance.loc[0, "pearson_r"] > 0.99
    assert not res.regressions.empty
    assert set(res.regressions["estimator"]) == {"FE"}


def test_csrhub_deduplicates_duplicate_ric_year_rows(tmp_path: Path) -> None:
    df = _synthetic_panel(15)
    csrhub_df = df[["ric", "year"]].copy()
    csrhub_df["csrhub_esg"] = df["esg"] * 0.9 + 5.0

    # Prepend a NaN duplicate for F0.L 2019 and append a conflicting duplicate for F0.L 2019 & F1.L 2020
    dup_nan = pd.DataFrame([{"ric": "F0.L", "year": 2019, "csrhub_esg": np.nan}])
    dup_conflict = csrhub_df.iloc[:3].copy()
    dup_conflict["csrhub_esg"] = 999.0
    combined = pd.concat([dup_nan, csrhub_df, dup_conflict], ignore_index=True)
    combined.to_csv(tmp_path / "csrhub.csv", index=False)

    res = run_optional_csrhub_check(df, tmp_path)
    assert res.status == "completed"
    assert res.concordance.loc[0, "n_matched"] == len(df)
    assert res.concordance.loc[0, "pearson_r"] > 0.99
    assert not res.regressions.empty


def test_csrhub_returns_constant_scores_early(tmp_path: Path) -> None:
    df = _synthetic_panel(15)
    csrhub_df = df[["ric", "year"]].copy()
    csrhub_df["csrhub_esg"] = 50.0
    csrhub_df.to_csv(tmp_path / "csrhub.csv", index=False)

    res = run_optional_csrhub_check(df, tmp_path)
    assert res.status == "constant_scores"
    assert res.concordance.loc[0, "n_matched"] == len(df)
    assert np.isnan(res.concordance.loc[0, "pearson_r"])
    assert res.regressions.empty
