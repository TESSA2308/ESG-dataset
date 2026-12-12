from typing import Dict, List
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from linearmodels.panel import PanelOLS


_DESC_COLUMNS = ["count", "mean", "std", "min", "p25", "median", "p75", "max"]


def compute_descriptives(df: pd.DataFrame, vars_list: List[str]) -> pd.DataFrame:
    """Compute N, mean, std, min, p25, median, p75, max for selected variables."""
    if not vars_list:
        empty = pd.DataFrame(columns=["variable", *_DESC_COLUMNS])
        return empty.set_index("variable")

    rows = []
    for col in vars_list:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            rows.append({
                "variable": col,
                "count": 0,
                "mean": np.nan,
                "std": np.nan,
                "min": np.nan,
                "p25": np.nan,
                "median": np.nan,
                "p75": np.nan,
                "max": np.nan,
            })
        else:
            rows.append({
                "variable": col,
                "count": int(s.count()),
                "mean": float(s.mean()),
                "std": float(s.std()),
                "min": float(s.min()),
                "p25": float(s.quantile(0.25)),
                "median": float(s.median()),
                "p75": float(s.quantile(0.75)),
                "max": float(s.max()),
            })
    return pd.DataFrame(rows).set_index("variable")


def compute_correlations(
    df: pd.DataFrame, vars_list: List[str], method: str = "pearson"
) -> pd.DataFrame:
    """Compute pairwise correlation matrix."""
    if not vars_list:
        return pd.DataFrame()
    return df[vars_list].corr(method=method)


def compute_vif(df: pd.DataFrame, predictors: List[str]) -> pd.DataFrame:
    """Compute Variance Inflation Factor for a set of predictors."""
    if not predictors:
        return pd.DataFrame(columns=["variable", "vif"])

    clean = df[predictors].dropna().astype(float)
    if len(clean) < 2:
        return pd.DataFrame(
            [{"variable": col, "vif": np.nan} for col in predictors],
            columns=["variable", "vif"],
        )

    varying = [col for col in predictors if clean[col].std(ddof=0) > 1e-12]
    vif_map: Dict[str, float] = {col: np.nan for col in predictors}

    if varying:
        X = sm.add_constant(clean[varying], has_constant="add")
        with np.errstate(divide="ignore", invalid="ignore"):
            for i, col in enumerate(X.columns):
                if col == "const":
                    continue
                vif_map[col] = float(variance_inflation_factor(X.values, i))

    return pd.DataFrame(
        [{"variable": col, "vif": vif_map[col]} for col in predictors],
        columns=["variable", "vif"],
    )


def should_split_pillars(vif_df: pd.DataFrame, threshold: float = 5.0) -> bool:
    """Return True if any E, S, or G pillar VIF exceeds threshold."""
    if vif_df.empty or "variable" not in vif_df.columns or "vif" not in vif_df.columns:
        return False
    pillar_rows = vif_df[vif_df["variable"].isin(["env", "soc", "gov"])]
    return bool((pillar_rows["vif"] > threshold).any())


def run_hausman_test(fe_res, re_res) -> Dict[str, float | str]:
    """Classical Hausman (1978) test comparing common FE and RE slope coefficients."""
    common = [
        c for c in fe_res.params.index
        if c in re_res.params.index and c not in ("const", "Intercept")
    ]
    if not common:
        return {
            "statistic": np.nan,
            "df": 0,
            "p_value": np.nan,
            "recommended": "FE",
            "status": "no_common_vars",
        }

    b_fe = fe_res.params[common]
    b_re = re_res.params[common]
    diff = (b_fe - b_re).to_numpy(dtype=float)
    v_diff = (fe_res.cov.loc[common, common] - re_res.cov.loc[common, common]).to_numpy(dtype=float)
    v_diff = 0.5 * (v_diff + v_diff.T)

    if not np.all(np.isfinite(diff)) or not np.all(np.isfinite(v_diff)):
        return {
            "statistic": np.nan,
            "df": len(common),
            "p_value": np.nan,
            "recommended": "MUNDLAK",
            "status": "non_pd_cov",
        }

    try:
        eigvals = np.linalg.eigvalsh(v_diff)
        if np.any(eigvals <= 1e-10):
            return {
                "statistic": np.nan,
                "df": len(common),
                "p_value": np.nan,
                "recommended": "MUNDLAK",
                "status": "non_pd_cov",
            }
        stat = float(max(0.0, float(diff.T @ np.linalg.inv(v_diff) @ diff)))
        p_val = float(stats.chi2.sf(stat, df=len(common)))
        return {
            "statistic": stat,
            "df": len(common),
            "p_value": p_val,
            "recommended": "FE" if p_val < 0.05 else "RE",
            "status": "ok",
        }
    except np.linalg.LinAlgError:
        return {
            "statistic": np.nan,
            "df": len(common),
            "p_value": np.nan,
            "recommended": "MUNDLAK",
            "status": "singular",
        }


def run_mundlak_test(
    df: pd.DataFrame, dep_var: str, exog_vars: List[str]
) -> Dict[str, float | str]:
    """Cluster-robust Mundlak (1978) auxiliary regression test for FE vs RE."""
    if not exog_vars:
        return {
            "statistic": np.nan,
            "df": 0,
            "p_value": np.nan,
            "recommended": "RE",
            "status": "no_varying_means",
        }

    cols = ["ric", "year", dep_var] + list(exog_vars)
    clean = df[cols].dropna().copy()
    if clean.empty:
        return {
            "statistic": np.nan,
            "df": 0,
            "p_value": np.nan,
            "recommended": "FE",
            "status": "empty",
        }

    active_exog = [col for col in exog_vars if clean[col].std() > 1e-10]
    if not active_exog:
        return {
            "statistic": np.nan,
            "df": 0,
            "p_value": np.nan,
            "recommended": "RE",
            "status": "no_varying_means",
        }

    means_cols = []
    for col in active_exog:
        m_col = f"mean_{col}"
        clean[m_col] = clean.groupby("ric")[col].transform("mean")
        within_std = (clean[col] - clean[m_col]).std()
        between_std = clean[m_col].std()
        if (
            pd.notna(within_std)
            and within_std > 1e-10
            and pd.notna(between_std)
            and between_std > 1e-10
        ):
            means_cols.append(m_col)

    if not means_cols:
        return {
            "statistic": np.nan,
            "df": 0,
            "p_value": np.nan,
            "recommended": "RE",
            "status": "no_varying_means",
        }

    panel = clean.set_index(["ric", "year"])
    exog = sm.add_constant(panel[active_exog + means_cols], has_constant="add")
    res = PanelOLS(
        panel[dep_var],
        exog,
        entity_effects=False,
        time_effects=True,
        drop_absorbed=True,
    ).fit(cov_type="clustered", cluster_entity=True)

    present_means = [m for m in means_cols if m in res.params.index]
    if not present_means:
        return {
            "statistic": np.nan,
            "df": 0,
            "p_value": np.nan,
            "recommended": "RE",
            "status": "no_varying_means",
        }

    b_m = res.params[present_means].to_numpy(dtype=float)
    v_m = res.cov.loc[present_means, present_means].to_numpy(dtype=float)
    if not np.all(np.isfinite(b_m)) or not np.all(np.isfinite(v_m)):
        return {
            "statistic": np.nan,
            "df": len(present_means),
            "p_value": np.nan,
            "recommended": "FE",
            "status": "singular",
        }

    v_m = 0.5 * (v_m + v_m.T)
    rank = int(np.linalg.matrix_rank(v_m))
    if rank == 0 or float(np.max(np.abs(v_m))) <= 1e-14:
        return {
            "statistic": np.nan,
            "df": 0,
            "p_value": np.nan,
            "recommended": "FE",
            "status": "rank_deficient",
        }

    stat = float(max(0.0, float(b_m.T @ np.linalg.pinv(v_m) @ b_m)))
    p_val = float(stats.chi2.sf(stat, df=rank))
    status = "rank_deficient" if rank < len(present_means) else "ok"
    return {
        "statistic": stat,
        "df": rank,
        "p_value": p_val,
        "recommended": "FE" if p_val < 0.05 else "RE",
        "status": status,
    }
