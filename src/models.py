import warnings
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import PanelOLS, RandomEffects
from linearmodels.panel.utility import AbsorbingEffectWarning
from src.diagnostics import (
    compute_vif,
    run_hausman_test,
    run_mundlak_test,
    should_split_pillars,
)


BASE_CONTROLS = ["firm_size", "leverage", "firm_age", "revenue_growth"]


def _drop_collinear_columns(exog: pd.DataFrame) -> pd.DataFrame:
    """Retain full-rank columns in priority order, dropping zero-variance or collinear ones."""
    if exog.empty:
        return exog

    keep: List[str] = []
    q_cols: List[np.ndarray] = []

    for col in exog.columns:
        vec = exog[col].to_numpy(dtype=float)
        if not np.all(np.isfinite(vec)):
            continue
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            continue
        if col != "const" and float(np.std(vec)) <= 1e-12:
            continue

        resid = vec.copy()
        for q in q_cols:
            resid = resid - float(np.dot(q, resid)) * q
        resid_norm = float(np.linalg.norm(resid))
        if resid_norm > 1e-8 * max(1.0, norm):
            keep.append(col)
            q_cols.append(resid / resid_norm)

    return exog[keep]


def _build_constant_exog(frame: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Build design matrix with leading 'const' column and full column rank."""
    if cols:
        exog = sm.add_constant(frame[cols].astype(float), has_constant="add")
    else:
        exog = pd.DataFrame({"const": np.ones(len(frame), dtype=float)}, index=frame.index)
    return _drop_collinear_columns(exog)


def _fit_fe(
    panel: pd.DataFrame, dep_var: str, fe_vars: List[str], clustered: bool = True
):
    """Fit Entity + Time Fixed Effects (firm-clustered by default), suppressing expected absorption warnings."""
    exog_fe = _build_constant_exog(panel, fe_vars)
    fit_kw = (
        {"cov_type": "clustered", "cluster_entity": True}
        if clustered
        else {"cov_type": "unadjusted"}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AbsorbingEffectWarning)
        return PanelOLS(
            panel[dep_var], exog_fe, entity_effects=True, time_effects=True, drop_absorbed=True
        ).fit(**fit_kw)


def _fit_re(
    panel: pd.DataFrame,
    dep_var: str,
    exog_vars: List[str],
    include_sector_dummies: bool = True,
    clustered: bool = True,
):
    """Fit Time-FE Random Effects; return None if between-df is insufficient."""
    re_frame = panel[exog_vars].copy()
    if include_sector_dummies and "trbc_sector" in panel.columns and panel["trbc_sector"].nunique() > 1:
        sec_dummies = pd.get_dummies(panel["trbc_sector"], prefix="sec", drop_first=True, dtype=float)
        re_frame = pd.concat([re_frame, sec_dummies], axis=1)
    yr_dummies = pd.get_dummies(panel.index.get_level_values("year"), prefix="yr", drop_first=True, dtype=float)
    yr_dummies.index = panel.index
    re_design = pd.concat([re_frame, yr_dummies], axis=1)
    exog_re = _build_constant_exog(re_design, list(re_design.columns))
    fit_kw = (
        {"cov_type": "clustered", "cluster_entity": True}
        if clustered
        else {"cov_type": "unadjusted"}
    )
    try:
        return RandomEffects(panel[dep_var], exog_re).fit(**fit_kw)
    except ValueError:
        return None


def _extract_coef_rows(
    res: Optional[object],
    model_label: str,
    dep_var: str,
    estimator: str,
    extra: Dict | None = None,
) -> List[Dict]:
    if res is None:
        return []
    rows = []
    for var in res.params.index:
        if var == "const":
            continue
        row = {
            "model": model_label,
            "dep_var": dep_var,
            "estimator": estimator,
            "variable": var,
            "coef": float(res.params[var]),
            "std_err": float(res.std_errors[var]),
            "t_stat": float(res.tstats[var]),
            "p_value": float(res.pvalues[var]),
            "n_obs": int(res.nobs),
            "r2_within": float(getattr(res, "rsquared_within", np.nan)),
            "r2_overall": float(getattr(res, "rsquared_overall", np.nan)),
        }
        if extra:
            row.update(extra)
        rows.append(row)
    return rows


def fit_fe_and_re(
    df: pd.DataFrame, dep_var: str, exog_vars: List[str], include_sector_dummies: bool = True
) -> Dict:
    """Fit Entity+Time FE and Time-FE Random Effects with firm-clustered SEs."""
    needed = ["ric", "year", dep_var] + exog_vars + (["trbc_sector"] if include_sector_dummies else [])
    clean = df[needed].dropna().copy()
    panel = clean.set_index(["ric", "year"])

    # FE drops firm_age when Year FE is active (perfect collinearity with entity + year FE)
    fe_vars = [v for v in exog_vars if v != "firm_age"]
    fe_res = _fit_fe(panel, dep_var, fe_vars)
    re_res = _fit_re(panel, dep_var, exog_vars, include_sector_dummies=include_sector_dummies)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AbsorbingEffectWarning)
        try:
            mundlak = run_mundlak_test(clean, dep_var, fe_vars)
        except ValueError:
            mundlak = {
                "statistic": np.nan,
                "df": 0,
                "p_value": np.nan,
                "recommended": "FE",
                "status": "rank_deficient",
            }

    if re_res is None:
        hausman: Dict[str, float | str] = {
            "statistic": np.nan,
            "df": 0,
            "p_value": np.nan,
            "recommended": "FE",
            "status": "insufficient_entities_for_re",
        }
        selected = "FE"
    else:
        # Classical Hausman (1978) requires unadjusted/homoskedastic covariances where RE is efficient under H0
        fe_unadj = _fit_fe(panel, dep_var, fe_vars, clustered=False)
        re_unadj = _fit_re(
            panel,
            dep_var,
            exog_vars,
            include_sector_dummies=include_sector_dummies,
            clustered=False,
        )
        if re_unadj is None:
            hausman = {
                "statistic": np.nan,
                "df": 0,
                "p_value": np.nan,
                "recommended": "FE",
                "status": "insufficient_entities_for_re",
            }
        else:
            hausman = run_hausman_test(fe_unadj, re_unadj)

        # Under firm-clustered SEs, cluster-robust Mundlak is the primary selection criterion
        if mundlak["status"] == "ok":
            selected = str(mundlak["recommended"])
        elif hausman["status"] == "ok":
            selected = str(hausman["recommended"])
        elif mundlak["recommended"] in ("FE", "RE"):
            selected = str(mundlak["recommended"])
        else:
            selected = "FE"

    return {
        "fe": fe_res,
        "re": re_res,
        "hausman": hausman,
        "mundlak": mundlak,
        "selected": selected,
    }


def run_primary_models(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Estimate RQ1 (ROA, ROE) and RQ2 (stock_return) FE & RE panel models."""
    coef_rows: List[Dict] = []
    spec_rows: List[Dict] = []
    exog_vars = ["esg"] + BASE_CONTROLS

    for dep in ("roa", "roe", "stock_return"):
        fitted = fit_fe_and_re(df, dep, exog_vars, include_sector_dummies=True)
        coef_rows.extend(_extract_coef_rows(fitted["fe"], "primary", dep, "FE"))
        coef_rows.extend(_extract_coef_rows(fitted["re"], "primary", dep, "RE"))
        spec_rows.append({
            "dep_var": dep,
            "hausman_stat": fitted["hausman"]["statistic"],
            "hausman_p": fitted["hausman"]["p_value"],
            "hausman_status": fitted["hausman"]["status"],
            "mundlak_stat": fitted["mundlak"]["statistic"],
            "mundlak_p": fitted["mundlak"]["p_value"],
            "selected_estimator": fitted["selected"],
        })
    return {
        "coefficients": pd.DataFrame(coef_rows),
        "spec_tests": pd.DataFrame(spec_rows),
    }


def run_pillar_models(
    df: pd.DataFrame, vif_threshold: float = 5.0
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Check E/S/G VIF; run separate per-pillar models (and joint model if VIF <= threshold)."""
    vif_df = compute_vif(df, ["env", "soc", "gov"] + BASE_CONTROLS)
    split_mode = should_split_pillars(vif_df, threshold=vif_threshold)

    coef_rows: List[Dict] = []
    for dep in ("roa", "roe", "stock_return"):
        for pillar in ("env", "soc", "gov"):
            fitted = fit_fe_and_re(df, dep, [pillar] + BASE_CONTROLS, include_sector_dummies=True)
            coef_rows.extend(
                _extract_coef_rows(
                    fitted["fe"], "pillar_separate", dep, "FE",
                    {"pillar": pillar, "vif_split_triggered": split_mode},
                )
            )
            coef_rows.extend(
                _extract_coef_rows(
                    fitted["re"], "pillar_separate", dep, "RE",
                    {"pillar": pillar, "vif_split_triggered": split_mode},
                )
            )
        if not split_mode:
            fitted_joint = fit_fe_and_re(df, dep, ["env", "soc", "gov"] + BASE_CONTROLS, include_sector_dummies=True)
            coef_rows.extend(
                _extract_coef_rows(
                    fitted_joint["fe"], "pillar_joint", dep, "FE",
                    {"pillar": "joint", "vif_split_triggered": split_mode},
                )
            )
            if fitted_joint["re"] is not None:
                coef_rows.extend(
                    _extract_coef_rows(
                        fitted_joint["re"], "pillar_joint", dep, "RE",
                        {"pillar": "joint", "vif_split_triggered": split_mode},
                    )
                )
    return vif_df, pd.DataFrame(coef_rows)


def run_sector_models(
    df: pd.DataFrame, min_sector_firms: int = 10
) -> Dict[str, pd.DataFrame]:
    """Run H3 Financials vs Non-Financials, ESG x Sector interactions, and split-samples."""
    fin_rows: List[Dict] = []
    fin_mask = df["is_financial"].astype("boolean").fillna(False).astype(bool)
    for label, sub in [("Financials", df[fin_mask]), ("Non-Financials", df[~fin_mask])]:
        for dep in ("roa", "roe", "stock_return"):
            sub_clean = sub[["ric", "year", dep, "esg"] + BASE_CONTROLS].dropna()
            if len(sub_clean) < 12 or sub_clean["ric"].nunique() < 3:
                continue
            fitted = fit_fe_and_re(sub_clean, dep, ["esg"] + BASE_CONTROLS, include_sector_dummies=False)
            fin_rows.extend(_extract_coef_rows(fitted["fe"], "fin_split", dep, "FE", {"group": label}))
            fin_rows.extend(_extract_coef_rows(fitted["re"], "fin_split", dep, "RE", {"group": label}))

    # Interaction model using Random Effects (retains sector main effects + ESG x Sector)
    inter_rows: List[Dict] = []
    for dep in ("roa", "roe", "stock_return"):
        needed = ["ric", "year", dep, "esg", "trbc_sector"] + BASE_CONTROLS
        clean = df[needed].dropna().copy()
        if len(clean) < 12 or clean["ric"].nunique() < 3:
            continue
        sec_dummies = pd.get_dummies(clean["trbc_sector"], prefix="sec", drop_first=True, dtype=float)
        inter_terms = pd.DataFrame(
            {f"esg_x_{c}": clean["esg"] * sec_dummies[c] for c in sec_dummies.columns},
            index=clean.index,
        )
        yr_dummies = pd.get_dummies(clean["year"], prefix="yr", drop_first=True, dtype=float)
        design = pd.concat(
            [clean[["ric", "year", dep, "esg"] + BASE_CONTROLS], sec_dummies, inter_terms, yr_dummies],
            axis=1,
        ).set_index(["ric", "year"])
        exog_cols = [c for c in design.columns if c != dep]
        exog = _build_constant_exog(design, exog_cols)
        try:
            re_res = RandomEffects(design[dep], exog).fit(cov_type="clustered", cluster_entity=True)
        except ValueError:
            continue
        inter_rows.extend(_extract_coef_rows(re_res, "sector_interaction", dep, "RE"))

    # Per-sector split-sample regressions (FE only; RE often lacks between-df in small sectors)
    split_rows: List[Dict] = []
    fe_vars = [v for v in ["esg"] + BASE_CONTROLS if v != "firm_age"]
    for sec, sub in df.groupby("trbc_sector"):
        for dep in ("roa", "roe", "stock_return"):
            sub_clean = sub[["ric", "year", dep, "esg"] + BASE_CONTROLS].dropna()
            n_eff_firms = int(sub_clean["ric"].nunique())
            if len(sub_clean) < 12 or n_eff_firms < 5:
                continue
            low_n_flag = n_eff_firms < min_sector_firms
            try:
                fe_res = _fit_fe(sub_clean.set_index(["ric", "year"]), dep, fe_vars)
            except ValueError:
                continue
            if (
                getattr(fe_res, "df_resid", 0) < 5
                or not np.all(np.isfinite(fe_res.std_errors))
                or bool((fe_res.std_errors <= 1e-10).any())
            ):
                continue
            split_rows.extend(
                _extract_coef_rows(
                    fe_res, "sector_split", dep, "FE",
                    {"sector": sec, "n_firms": n_eff_firms, "low_n_warning": low_n_flag},
                )
            )

    return {
        "fin_vs_nonfin": pd.DataFrame(fin_rows),
        "sector_interactions": pd.DataFrame(inter_rows),
        "sector_splits": pd.DataFrame(split_rows),
    }