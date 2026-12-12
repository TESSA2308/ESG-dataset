from typing import Dict, List
import pandas as pd
from src.models import BASE_CONTROLS, _extract_coef_rows, fit_fe_and_re
from src.panel import PanelBundle


def _run_check(
    df: pd.DataFrame, check_name: str, esg_col: str = "esg"
) -> List[Dict]:
    """Run FE and RE regressions across all three dependent variables for one robustness check."""
    if df.empty:
        return []
    rows: List[Dict] = []
    exog_vars = [esg_col] + BASE_CONTROLS
    for dep in ("roa", "roe", "stock_return"):
        needed = ["ric", "year", dep, "trbc_sector"] + exog_vars
        sub_clean = df[needed].dropna()
        if len(sub_clean) < 12 or sub_clean["ric"].nunique() < 3:
            continue
        fitted = fit_fe_and_re(sub_clean, dep, exog_vars, include_sector_dummies=True)
        rows.extend(_extract_coef_rows(fitted["fe"], check_name, dep, "FE", {"check_name": check_name}))
        if fitted["re"] is not None:
            rows.extend(_extract_coef_rows(fitted["re"], check_name, dep, "RE", {"check_name": check_name}))
    return rows


def run_robustness_suite(bundle: PanelBundle) -> pd.DataFrame:
    """Run lagged ESG, ever-member, non-financials, and un-winsorized checks."""
    strict = bundle.strict_panel
    all_rows: List[Dict] = []

    all_rows.extend(_run_check(strict, "lagged_esg_full", esg_col="esg_lag1"))
    all_rows.extend(_run_check(strict[strict["year"] >= 2020], "lagged_esg_2020_2023", esg_col="esg_lag1"))
    all_rows.extend(_run_check(bundle.ever_member_panel, "ever_members", esg_col="esg"))
    fin_mask = strict["is_financial"].astype("boolean").fillna(False).astype(bool)
    all_rows.extend(_run_check(strict[~fin_mask], "non_financials_only", esg_col="esg"))

    raw_df = strict.copy()
    for col in ("roa", "roe", "stock_return", "leverage", "revenue_growth"):
        raw_df[col] = raw_df[f"{col}_raw"]
    all_rows.extend(_run_check(raw_df, "unwinsorized_raw", esg_col="esg"))

    return pd.DataFrame(all_rows)
