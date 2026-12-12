from dataclasses import dataclass
from typing import List
import numpy as np
import pandas as pd
from src.ingest import IngestedData


WINSOR_COLS = ["roa", "roe", "stock_return", "leverage", "revenue_growth"]


@dataclass(frozen=True)
class PanelBundle:
    """Strict FTSE 100 constituent panel and Ever-Member sensitivity panel."""

    strict_panel: pd.DataFrame
    ever_member_panel: pd.DataFrame


def _winsorize_series(s: pd.Series, lower: float, upper: float) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    valid = s.dropna()
    if valid.empty or (lower <= 0.0 and upper >= 1.0):
        return s.copy()
    lo_val = valid.quantile(lower)
    hi_val = valid.quantile(upper)
    return s.clip(lower=lo_val, upper=hi_val)


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["ric", "year"]).copy()

    assets = pd.to_numeric(out["total_assets"], errors="coerce")
    debt = pd.to_numeric(out["total_debt"], errors="coerce")
    pos_assets = assets > 0

    out["firm_size"] = np.nan
    out.loc[pos_assets, "firm_size"] = np.log(assets.loc[pos_assets])

    out["leverage"] = np.nan
    out.loc[pos_assets, "leverage"] = debt.loc[pos_assets] / assets.loc[pos_assets]

    founded = pd.to_numeric(out["founded_year"], errors="coerce")
    years = pd.to_numeric(out["year"], errors="coerce")
    out["firm_age"] = np.where(founded.notna(), years - founded, np.nan)
    out.loc[out["firm_age"] < 0, "firm_age"] = np.nan

    grp = out.groupby("ric", sort=False)
    prev_rev = pd.to_numeric(grp["revenue"].shift(1), errors="coerce")
    curr_rev = pd.to_numeric(out["revenue"], errors="coerce")
    prev_yr = pd.to_numeric(grp["year"].shift(1), errors="coerce")
    consecutive = (years - prev_yr) == 1

    valid_growth = consecutive & prev_rev.notna() & (prev_rev.abs() > 0) & curr_rev.notna()
    out["revenue_growth"] = np.nan
    out.loc[valid_growth, "revenue_growth"] = (
        curr_rev.loc[valid_growth] - prev_rev.loc[valid_growth]
    ) / prev_rev.loc[valid_growth].abs()

    for col in ("esg", "env", "soc", "gov"):
        lag_val = pd.to_numeric(grp[col].shift(1), errors="coerce")
        out[f"{col}_lag1"] = np.where(consecutive, lag_val, np.nan)

    out["is_financial"] = out["trbc_sector"] == "Financials"
    return out


def _apply_winsorization(df: pd.DataFrame, lower: float, upper: float) -> pd.DataFrame:
    out = df.copy()
    for col in WINSOR_COLS:
        numeric_col = pd.to_numeric(out[col], errors="coerce")
        out[f"{col}_raw"] = numeric_col
        out[col] = _winsorize_series(numeric_col, lower, upper)
    return out


def build_panels(
    data: IngestedData,
    sample_years: List[int],
    winsor_lower: float = 0.01,
    winsor_upper: float = 0.99,
) -> PanelBundle:
    """Construct analysis-ready strict and ever-member panels."""
    enriched = _prepare_features(data.firm_years)
    in_window = enriched[enriched["year"].isin(sample_years)].copy()

    ever_rics = set(data.membership["ric"].unique())
    ever_member = in_window[in_window["ric"].isin(ever_rics)].copy()
    ever_member = _apply_winsorization(ever_member, winsor_lower, winsor_upper)

    mem_keys = data.membership[["ric", "year"]].drop_duplicates()
    strict = in_window.merge(mem_keys, on=["ric", "year"], how="inner")
    strict = _apply_winsorization(strict, winsor_lower, winsor_upper)

    return PanelBundle(
        strict_panel=strict.sort_values(["ric", "year"]).reset_index(drop=True),
        ever_member_panel=ever_member.sort_values(["ric", "year"]).reset_index(drop=True),
    )
