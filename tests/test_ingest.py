from pathlib import Path
import warnings
import numpy as np
import openpyxl
import pandas as pd
import pytest
from src.ingest import _to_float, load_and_harmonize


def _build_synthetic_workbook(path: Path) -> None:
    wb = openpyxl.Workbook()

    ws1 = wb.active
    ws1.title = "HISTORICAL MEMBERSHIP"
    ws1.append(["RIC", "Company name", "Year"])
    ws1.append(["FIRM1.L", "Firm One", 2019])
    ws1.append(["FIRM2.L", "Firm Two", 2019])

    ws2 = wb.create_sheet("FTSE100 ESG MERGED DATA")
    row1 = ["Identifier (RIC)", "Company Name", "ESG Score\n(FY0)"] + [""] * 224
    row2 = [None, None, None] + [""] * 224
    row3 = [None, None, None] + [""] * 224
    # Populate paired FY_abs + Value blocks matching exact sheet layout
    # ESG: FY_abs 11..18, val 27..34; ENV: 35..42 / 51..58; SOC: 59..66 / 75..82
    # GOV: 83..90 / 99..106; ROA: 107..114 / 123..130; ROE: 131..138 / 147..154
    # ASSETS: 163..170 / 179..186; DEBT: 195..202 / 211..218; REV: 219..226
    ws2.append(row1)
    ws2.append(row2)
    ws2.append(row3)

    r = [None] * 227
    r[0] = "FIRM1.L"
    r[1] = "Firm One"
    # Simulate FY2026 end so FY-7 is FY2019 (shifted relative to FY2025 firms)
    fys = [f"FY{y}" for y in range(2019, 2027)]
    for abs_start, val_start, base_val in [
        (11, 27, 70.0),   # ESG
        (35, 51, 65.0),   # ENV
        (59, 75, 72.0),   # SOC
        (83, 99, 74.0),   # GOV
        (107, 123, 0.08), # ROA decimal -> 8.0%
        (131, 147, 0.15), # ROE decimal -> 15.0%
        (163, 179, 1e9),  # Assets
        (195, 211, 2e8),  # Debt
    ]:
        for k, fy in enumerate(fys):
            r[abs_start + k] = fy
            r[val_start + k] = base_val
    for k in range(8):
        r[219 + k] = 5e8 + k * 1e7
    ws2.append(r)

    ws3 = wb.create_sheet("FTSE100 REMAINING VARIABLES")
    ws3.append([
        "Identifier (RIC)", "Company Name",
        "Total Return\n(2018-12-31:2019-12-31)",
        "Total Return\n(2019-12-31:2020-12-31)",
        "Total Return\n(2020-12-31:2021-12-31)",
        "Total Return\n(2021-12-31:2022-12-31)",
        "Total Return\n(2022-12-31:2023-12-31)",
        "TRBC Economic Sector Name",
        "Organization Founded Year",
    ])
    ws3.append(["FIRM1.L", "Firm One", 0.25, 0.10, 0.05, -0.02, 0.12, "Industrials", "1990"])

    ws4 = wb.create_sheet("MISSING COMPANY DATA")
    ws4.append([
        "RIC", "COMPANY NAME",
        "ESG 2019", "ESG 2020", "ESG2021", "ESG 2022", "ESG 2023",
        "ENV 2019", "ENVIR 2020", "ENVIR 2021", "ENVIR 2022", "ENVIRON 2023",
        "ROA 2019", "ROA 2020", "ROA 2021", "ROA 2022", "ROA 2023",
        "ROE 2019", "ROE 2020", "ROE 2021", "ROE 2022", "ROE 2023",
        "TOTAL ASSETS 2019", "TOTAL ASSETS 2020", "TOTAL ASSETS 2021", "TOTAL ASSETS 2022", "TOTAL ASSETS 2023",
        "TOTAL DEBT 2019", "TOTAL DEBT 2020", "TOTAL DEBT 2021", "TOTAL DEBT 2022", "TOTAL DEBT 2023",
        "TOTAL REVENUE 2018", "TOTAL REVENUE 2019", "TOTAL REVENUE 2020", "TOTAL REVENUE 2021", "TOTAL REVENUE 2022", "TOTAL REVENUE 2023",
        "STOCK RETURN 2019", "STOCK RETURN 2020", "STOCK RETURN 2021", "STOCK RETURN 2022", "STOCK RETURN 2023",
        "INDUSTRY SECTOR", "FOUNDED YEAR",
        "SOCIAL 2019", "SOCIAL 2020", "SOCIAL 2021", "SOCIAL 2022", "SOCIAL 2023",
        "GOVERNANCE 2019", "GOVERNANCE 2020", "GOVERNANCE 2021", "GOVERNANCE 2022", "GOVERNANCE 2023",
    ])
    # Duplicate FIRM1.L row (must be dropped in favor of MERGED) + FIRM2.L in pct points
    ws4.append(["FIRM1.L", "Firm One", 99.0] + ["NULL"] * 52)
    ws4.append([
        "FIRM2.L", "Firm Two",
        60.0, "NULL", "NULL", "NULL", "NULL",
        55.0, "NULL", "NULL", "NULL", "NULL",
        6.4, "NULL", "NULL", "NULL", "NULL",
        14.33, "NULL", "NULL", "NULL", "NULL",
        1e9, "NULL", "NULL", "NULL", "NULL",
        2e8, "NULL", "NULL", "NULL", "NULL",
        4e8, 4.4e8, "NULL", "NULL", "NULL", "NULL",
        30.5, "NULL", "NULL", "NULL", "NULL",
        "Financials", 2001,
        58.0, "NULL", "NULL", "NULL", "NULL",
        62.0, "NULL", "NULL", "NULL", "NULL",
    ])
    wb.save(path)


def test_load_and_harmonize_aligns_fy_and_scales_units(tmp_path: Path) -> None:
    xlsx = tmp_path / "sample.xlsx"
    _build_synthetic_workbook(xlsx)
    data = load_and_harmonize(xlsx, years=[2018, 2019, 2020, 2021, 2022, 2023])

    f1_2019 = data.firm_years.query("ric == 'FIRM1.L' and year == 2019").iloc[0]
    assert f1_2019["esg"] == pytest.approx(70.0)
    assert f1_2019["roa"] == pytest.approx(8.0)
    assert f1_2019["roe"] == pytest.approx(15.0)
    assert f1_2019["stock_return"] == pytest.approx(25.0)
    assert f1_2019["source"] == "merged"

    f2_2019 = data.firm_years.query("ric == 'FIRM2.L' and year == 2019").iloc[0]
    assert f2_2019["roa"] == pytest.approx(6.4)
    assert f2_2019["stock_return"] == pytest.approx(30.5)
    assert f2_2019["trbc_sector"] == "Financials"
    assert f2_2019["source"] == "missing_sheet"

    f2_2018 = data.firm_years.query("ric == 'FIRM2.L' and year == 2018").iloc[0]
    assert f2_2018["revenue"] == pytest.approx(4e8)
    assert pd.isna(f2_2018["esg"])


def test_load_and_harmonize_deduplicates_and_logs_audit(tmp_path: Path) -> None:
    xlsx = tmp_path / "sample.xlsx"
    _build_synthetic_workbook(xlsx)
    data = load_and_harmonize(xlsx, years=[2018, 2019, 2020, 2021, 2022, 2023])

    # FIRM1.L appears in both MERGED and MISSING_SHEET; only MERGED rows should be kept
    f1_rows = data.firm_years[data.firm_years["ric"] == "FIRM1.L"]
    assert len(f1_rows) == 6
    assert set(f1_rows["source"]) == {"merged"}

    # Audit log must record the deduplication
    dedup = data.audit_log[data.audit_log["issue"] == "duplicate_ric_in_missing_sheet"]
    assert len(dedup) == 1
    assert dedup.iloc[0]["ric"] == "FIRM1.L"
    assert dedup.iloc[0]["action"] == "deduplicated_kept_merged_sheet"


def test_load_and_harmonize_raises_on_missing_required_sheet(tmp_path: Path) -> None:
    xlsx = tmp_path / "bad.xlsx"
    wb = openpyxl.Workbook()
    wb.active.title = "HISTORICAL MEMBERSHIP"
    wb.save(xlsx)

    with pytest.raises(ValueError, match="Workbook missing required sheets"):
        load_and_harmonize(xlsx)


def test_load_and_harmonize_handles_short_rows_and_all_missing_merged(tmp_path: Path) -> None:
    xlsx = tmp_path / "short.xlsx"
    _build_synthetic_workbook(xlsx)
    wb = openpyxl.load_workbook(xlsx)
    # Add a short/truncated row in MERGED with all metrics missing, and an empty trailing row
    ws2 = wb["FTSE100 ESG MERGED DATA"]
    ws2.append(["FIRM3.L", "Firm Three"])
    ws2.append([])
    wb.save(xlsx)
    wb.close()

    data = load_and_harmonize(xlsx, years=[2019])
    assert "FIRM3.L" in set(data.firm_years["ric"])
    missing_audit = data.audit_log[
        (data.audit_log["ric"] == "FIRM3.L")
        & (data.audit_log["issue"] == "all_esg_and_financials_missing_in_merged")
    ]
    assert len(missing_audit) == 1


def test_to_float_rejects_bool_and_non_finite() -> None:
    assert np.isnan(_to_float(True))
    assert np.isnan(_to_float(False))
    assert np.isnan(_to_float(np.bool_(True)))
    assert np.isnan(_to_float(np.inf))
    assert np.isnan(_to_float(-np.inf))
    assert np.isnan(_to_float("inf"))
    assert np.isnan(_to_float("-inf"))
    assert _to_float("42.5") == pytest.approx(42.5)


def test_load_and_harmonize_empty_missing_sheet_emits_no_warning(tmp_path: Path) -> None:
    xlsx = tmp_path / "empty_missing.xlsx"
    _build_synthetic_workbook(xlsx)
    wb = openpyxl.load_workbook(xlsx)
    ws_missing = wb["MISSING COMPANY DATA"]
    ws_missing.delete_rows(2, ws_missing.max_row)
    wb.save(xlsx)
    wb.close()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        data = load_and_harmonize(xlsx, years=[2019, 2020])

    future_warns = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert future_warns == []
    assert not data.firm_years.empty
