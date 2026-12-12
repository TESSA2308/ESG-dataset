from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
from scipy import stats

from src.models import BASE_CONTROLS, _extract_coef_rows, fit_fe_and_re


@dataclass(frozen=True)
class CSRHubResult:
    """Result of optional CSRHub cross-provider validation."""

    status: str
    concordance: pd.DataFrame
    regressions: pd.DataFrame


def _load_csrhub_file(path: Path) -> pd.DataFrame:
    """Load and normalize a CSRHub CSV or Excel file to (ric, year, csrhub_esg)."""
    df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    required = {"ric", "year", "csrhub_esg"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"CSRHub file {path.name} must contain columns {sorted(required)}")

    out = df[["ric", "year", "csrhub_esg"]].copy()
    out["year"] = pd.to_numeric(out["year"], errors="coerce")
    out = out.dropna(subset=["ric", "year"]).copy()
    out["ric"] = out["ric"].astype(str).str.strip()
    out = out[out["ric"] != ""].copy()
    out["year"] = out["year"].astype(int)
    out["csrhub_esg"] = pd.to_numeric(out["csrhub_esg"], errors="coerce")
    out = out.dropna(subset=["csrhub_esg"]).copy()
    out = out.drop_duplicates(subset=["ric", "year"], keep="first").reset_index(drop=True)
    return out[["ric", "year", "csrhub_esg"]]


def _compute_concordance(valid: pd.DataFrame, filename: str) -> pd.DataFrame:
    """Compute Pearson and Spearman concordance stats between Refinitiv ESG and CSRHub ESG."""
    n_matched = int(len(valid))
    if (
        n_matched < 2
        or valid["esg"].nunique() < 2
        or valid["csrhub_esg"].nunique() < 2
    ):
        pearson_r = pearson_p = spearman_r = spearman_p = np.nan
    else:
        pearson_r, pearson_p = stats.pearsonr(valid["esg"], valid["csrhub_esg"])
        spearman_r, spearman_p = stats.spearmanr(valid["esg"], valid["csrhub_esg"])

    return pd.DataFrame([{
        "file": filename,
        "n_matched": n_matched,
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_rho": float(spearman_r),
        "spearman_p": float(spearman_p),
    }])


def run_optional_csrhub_check(
    panel: pd.DataFrame, external_dir: Path, pattern: str = "csrhub.*"
) -> CSRHubResult:
    """Skip cleanly if no CSRHub file exists; otherwise run concordance and RQ1/RQ2 checks."""
    external_path = Path(external_dir)
    matches = sorted(
        p for p in external_path.glob(pattern)
        if p.is_file() and p.suffix.lower() in (".csv", ".xlsx", ".xls")
    )
    if not matches:
        return CSRHubResult(
            status="skipped_no_file",
            concordance=pd.DataFrame(),
            regressions=pd.DataFrame(),
        )

    target_file = matches[0]
    ext_df = _load_csrhub_file(target_file)
    merged = panel.merge(ext_df, on=["ric", "year"], how="inner")
    valid = merged[["esg", "csrhub_esg"]].dropna()
    concordance = _compute_concordance(valid, target_file.name)

    if len(valid) < 2:
        return CSRHubResult(
            status="insufficient_overlap",
            concordance=concordance,
            regressions=pd.DataFrame(),
        )

    if valid["csrhub_esg"].nunique() < 2:
        return CSRHubResult(
            status="constant_scores",
            concordance=concordance,
            regressions=pd.DataFrame(),
        )

    exog_vars = ["csrhub_esg"] + BASE_CONTROLS
    reg_rows: List[Dict] = []
    for dep in ("roa", "roe", "stock_return"):
        needed = ["ric", "year", dep, "trbc_sector"] + exog_vars
        sub_clean = merged[needed].dropna()
        if len(sub_clean) < 12 or sub_clean["ric"].nunique() < 3:
            continue
        fitted = fit_fe_and_re(sub_clean, dep, exog_vars, include_sector_dummies=True)
        reg_rows.extend(_extract_coef_rows(fitted["fe"], "csrhub_crosscheck", dep, "FE"))
        if fitted["re"] is not None:
            reg_rows.extend(_extract_coef_rows(fitted["re"], "csrhub_crosscheck", dep, "RE"))

    return CSRHubResult(
        status="completed",
        concordance=concordance,
        regressions=pd.DataFrame(reg_rows),
    )
