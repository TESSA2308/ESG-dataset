from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict, List, Tuple
import numpy as np
import openpyxl
import pandas as pd


REQUIRED_SHEETS = {
    "HISTORICAL MEMBERSHIP",
    "FTSE100 ESG MERGED DATA",
    "FTSE100 REMAINING VARIABLES",
    "MISSING COMPANY DATA",
}

FIRM_YEAR_COLUMNS = [
    "ric",
    "company_name",
    "year",
    "esg",
    "env",
    "soc",
    "gov",
    "roa",
    "roe",
    "total_assets",
    "total_debt",
    "revenue",
    "stock_return",
    "trbc_sector",
    "founded_year",
    "source",
]

AUDIT_COLUMNS = ["ric", "company_name", "issue", "action"]

# Exact 8-FY column blocks in FTSE100 ESG MERGED DATA: (fy_abs_start, value_start)
MERGED_BLOCKS: Dict[str, Tuple[int, int]] = {
    "esg": (11, 27),
    "env": (35, 51),
    "soc": (59, 75),
    "gov": (83, 99),
    "roa": (107, 123),
    "roe": (131, 147),
    "total_assets": (163, 179),
    "total_debt": (195, 211),
}
REVENUE_VALUE_START = 219
REVENUE_FY_ABS_FALLBACK_START = 163  # Shares FY window with Total Assets

_MISSING_SENTINELS = {"", "NULL", "NA", "NAN"}


@dataclass(frozen=True)
class IngestedData:
    """Normalized long-format tables extracted from the Excel workbook."""

    membership: pd.DataFrame
    firm_years: pd.DataFrame
    audit_log: pd.DataFrame


def _cell(row: Tuple[Any, ...], idx: int) -> Any:
    return row[idx] if idx < len(row) else None


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return None if s.upper() in _MISSING_SENTINELS else s


def _to_float(val: Any) -> float:
    if val is None or isinstance(val, (bool, np.bool_)):
        return np.nan
    if isinstance(val, str) and val.strip().upper() in _MISSING_SENTINELS:
        return np.nan
    try:
        num = float(val)
    except (TypeError, ValueError):
        return np.nan
    return num if np.isfinite(num) else np.nan


def _parse_fy(val: Any) -> int | None:
    if val is None:
        return None
    match = re.search(r"(20\d{2})", str(val))
    return int(match.group(1)) if match else None


def _parse_membership(ws: Any) -> pd.DataFrame:
    rows_iter = ws.iter_rows(values_only=True)
    next(rows_iter, None)  # skip header
    records = []
    for r in rows_iter:
        ric = _clean_str(_cell(r, 0))
        name = _clean_str(_cell(r, 1)) or ""
        year_val = _to_float(_cell(r, 2))
        if ric and not np.isnan(year_val):
            records.append({
                "ric": ric,
                "company_name": name,
                "year": int(year_val),
            })
    if not records:
        return pd.DataFrame(columns=["ric", "company_name", "year"])
    return pd.DataFrame(records).drop_duplicates(subset=["ric", "year"]).reset_index(drop=True)


def _parse_remaining(ws: Any) -> Dict[str, Dict[str, Any]]:
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return {}
    header = rows[0]
    ret_cols: Dict[int, int] = {}
    for idx, col_name in enumerate(header):
        if col_name and "Total Return" in str(col_name):
            match = re.findall(r"(20\d{2})-\d{2}-\d{2}", str(col_name))
            if match:
                ret_cols[int(match[-1])] = idx

    out: Dict[str, Dict[str, Any]] = {}
    for r in rows[1:]:
        ric = _clean_str(_cell(r, 0))
        if not ric:
            continue
        returns = {yr: _to_float(_cell(r, idx)) * 100.0 for yr, idx in ret_cols.items()}
        out[ric] = {
            "company_name": _clean_str(_cell(r, 1)) or "",
            "trbc_sector": _clean_str(_cell(r, 7)),
            "founded_year": _to_float(_cell(r, 8)),
            "returns": returns,
        }
    return out


def _parse_merged(
    ws: Any, remaining: Dict[str, Dict[str, Any]], target_years: List[int]
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    rows = list(ws.iter_rows(values_only=True))
    if len(rows) <= 3:
        return pd.DataFrame(columns=FIRM_YEAR_COLUMNS), []

    records: List[Dict[str, Any]] = []
    audit: List[Dict[str, Any]] = []

    for r in rows[3:]:
        ric = _clean_str(_cell(r, 0))
        if not ric:
            continue
        name = _clean_str(_cell(r, 1)) or ""
        rem = remaining.get(ric, {})

        # Build {metric: {year: value}} using paired Financial Period Absolute columns
        per_metric: Dict[str, Dict[int, float]] = {m: {} for m in MERGED_BLOCKS}
        for metric, (abs_start, val_start) in MERGED_BLOCKS.items():
            for offset in range(8):
                yr = _parse_fy(_cell(r, abs_start + offset))
                if yr is not None:
                    val = _to_float(_cell(r, val_start + offset))
                    if metric in ("roa", "roe") and not np.isnan(val):
                        val *= 100.0
                    per_metric[metric][yr] = val

        # Revenue aligns with Total Assets FY window
        rev_map: Dict[int, float] = {}
        for offset in range(8):
            yr = _parse_fy(_cell(r, REVENUE_FY_ABS_FALLBACK_START + offset))
            if yr is not None:
                rev_map[yr] = _to_float(_cell(r, REVENUE_VALUE_START + offset))
        per_metric["revenue"] = rev_map

        if all(all(np.isnan(val) for val in v.values()) for v in per_metric.values()):
            audit.append({
                "ric": ric,
                "company_name": name,
                "issue": "all_esg_and_financials_missing_in_merged",
                "action": "kept_only_remaining_metadata_drops_from_regressions",
            })

        for yr in target_years:
            records.append({
                "ric": ric,
                "company_name": name,
                "year": yr,
                "esg": per_metric["esg"].get(yr, np.nan),
                "env": per_metric["env"].get(yr, np.nan),
                "soc": per_metric["soc"].get(yr, np.nan),
                "gov": per_metric["gov"].get(yr, np.nan),
                "roa": per_metric["roa"].get(yr, np.nan),
                "roe": per_metric["roe"].get(yr, np.nan),
                "total_assets": per_metric["total_assets"].get(yr, np.nan),
                "total_debt": per_metric["total_debt"].get(yr, np.nan),
                "revenue": per_metric["revenue"].get(yr, np.nan),
                "stock_return": rem.get("returns", {}).get(yr, np.nan),
                "trbc_sector": rem.get("trbc_sector"),
                "founded_year": rem.get("founded_year", np.nan),
                "source": "merged",
            })
    return pd.DataFrame(records, columns=FIRM_YEAR_COLUMNS), audit


def _normalize_missing_header(col: Any) -> Tuple[str | None, int | None]:
    if col is None:
        return None, None
    s = re.sub(r"\s+", " ", str(col).strip().upper())
    if s in ("RIC", "COMPANY NAME", "INDUSTRY SECTOR", "FOUNDED YEAR"):
        return s, None
    m = re.match(
        r"^(ESG|ENV|ENVIR|ENVIRON|ROA|ROE|TOTAL ASSETS|TOTAL DEBT|TOTAL REVENUE|STOCK RETURN|SOCIAL|GOVERNANCE)\s*(\d{4})$",
        s,
    )
    if not m:
        return None, None
    prefix, yr = m.group(1), int(m.group(2))
    mapping = {
        "ESG": "esg",
        "ENV": "env",
        "ENVIR": "env",
        "ENVIRON": "env",
        "ROA": "roa",
        "ROE": "roe",
        "TOTAL ASSETS": "total_assets",
        "TOTAL DEBT": "total_debt",
        "TOTAL REVENUE": "revenue",
        "STOCK RETURN": "stock_return",
        "SOCIAL": "soc",
        "GOVERNANCE": "gov",
    }
    return mapping[prefix], yr


def _parse_missing_sheet(
    ws: Any, existing_rics: set[str], target_years: List[int]
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return pd.DataFrame(columns=FIRM_YEAR_COLUMNS), []

    headers = [_normalize_missing_header(c) for c in rows[0]]
    records: List[Dict[str, Any]] = []
    audit: List[Dict[str, Any]] = []

    for r in rows[1:]:
        ric = _clean_str(_cell(r, 0))
        if not ric:
            continue
        name = _clean_str(_cell(r, 1)) or ""
        if ric in existing_rics:
            audit.append({
                "ric": ric,
                "company_name": name,
                "issue": "duplicate_ric_in_missing_sheet",
                "action": "deduplicated_kept_merged_sheet",
            })
            continue

        by_metric: Dict[str, Dict[int, float]] = {
            k: {}
            for k in (
                "esg",
                "env",
                "soc",
                "gov",
                "roa",
                "roe",
                "total_assets",
                "total_debt",
                "revenue",
                "stock_return",
            )
        }
        sector = None
        founded = np.nan
        for idx, (key, yr) in enumerate(headers):
            if key is None or idx >= len(r):
                continue
            if key == "INDUSTRY SECTOR":
                sector = _clean_str(r[idx])
            elif key == "FOUNDED YEAR":
                founded = _to_float(r[idx])
            elif yr is not None and key in by_metric:
                by_metric[key][yr] = _to_float(r[idx])

        for yr in target_years:
            records.append({
                "ric": ric,
                "company_name": name,
                "year": yr,
                "esg": by_metric["esg"].get(yr, np.nan),
                "env": by_metric["env"].get(yr, np.nan),
                "soc": by_metric["soc"].get(yr, np.nan),
                "gov": by_metric["gov"].get(yr, np.nan),
                "roa": by_metric["roa"].get(yr, np.nan),
                "roe": by_metric["roe"].get(yr, np.nan),
                "total_assets": by_metric["total_assets"].get(yr, np.nan),
                "total_debt": by_metric["total_debt"].get(yr, np.nan),
                "revenue": by_metric["revenue"].get(yr, np.nan),
                "stock_return": by_metric["stock_return"].get(yr, np.nan),
                "trbc_sector": sector,
                "founded_year": founded,
                "source": "missing_sheet",
            })
    return pd.DataFrame(records, columns=FIRM_YEAR_COLUMNS), audit


def load_and_harmonize(
    excel_path: Path, years: List[int] | None = None
) -> IngestedData:
    """Load, align fiscal periods, harmonize units to percentage points, and deduplicate."""
    target_years = list(years) if years is not None else [2018, 2019, 2020, 2021, 2022, 2023]
    wb = openpyxl.load_workbook(excel_path, read_only=True, data_only=True)
    try:
        missing_sheets = REQUIRED_SHEETS - set(wb.sheetnames)
        if missing_sheets:
            raise ValueError(f"Workbook missing required sheets: {sorted(missing_sheets)}")

        membership = _parse_membership(wb["HISTORICAL MEMBERSHIP"])
        remaining = _parse_remaining(wb["FTSE100 REMAINING VARIABLES"])
        merged_df, audit_merged = _parse_merged(
            wb["FTSE100 ESG MERGED DATA"], remaining, target_years
        )
        existing_rics = set(merged_df["ric"].unique())
        missing_df, audit_missing = _parse_missing_sheet(
            wb["MISSING COMPANY DATA"], existing_rics, target_years
        )
    finally:
        wb.close()

    frames = [df for df in (merged_df, missing_df) if not df.empty]
    firm_years = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=FIRM_YEAR_COLUMNS)
    )
    if not firm_years.empty:
        firm_years = firm_years.sort_values(["ric", "year"]).reset_index(drop=True)
    audit_log = pd.DataFrame(audit_merged + audit_missing, columns=AUDIT_COLUMNS)
    return IngestedData(membership=membership, firm_years=firm_years, audit_log=audit_log)
