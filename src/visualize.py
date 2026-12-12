from pathlib import Path
from typing import List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _annotate_empty(ax: plt.Axes, message: str) -> None:
    """Display a centered placeholder message when plot inputs are empty or all-NaN."""
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=ax.transAxes,
        color="dimgray",
    )


def _save_figure(fig: plt.Figure, out_path: Path) -> Path:
    """Apply tight layout, save high-DPI PNG, close figure, and return path."""
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def generate_figures(
    panel: pd.DataFrame,
    corr_df: pd.DataFrame,
    primary_coefs: pd.DataFrame,
    pillar_coefs: pd.DataFrame,
    figures_dir: Path,
) -> List[Path]:
    """Generate dissertation-ready diagnostic and regression figures."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")
    saved: List[Path] = []

    # 1. ESG distribution by TRBC Sector
    fig, ax = plt.subplots(figsize=(10, 5))
    if not panel.empty and {"trbc_sector", "esg"}.issubset(panel.columns):
        sector_df = panel[["trbc_sector", "esg"]].dropna().copy()
    else:
        sector_df = pd.DataFrame(columns=["trbc_sector", "esg"])

    if not sector_df.empty:
        order = (
            sector_df.groupby("trbc_sector", observed=True)["esg"]
            .median()
            .sort_values(ascending=False)
            .index.tolist()
        )
        sns.boxplot(data=sector_df, x="trbc_sector", y="esg", order=order, ax=ax)
        ax.tick_params(axis="x", rotation=30)
    else:
        _annotate_empty(ax, "No sector ESG data available")

    ax.set_title("FTSE 100 ESG Score Distribution by TRBC Sector (2019–2023)")
    ax.set_xlabel("TRBC Economic Sector")
    ax.set_ylabel("ESG Score (0–100)")
    saved.append(_save_figure(fig, out_dir / "esg_distribution_by_sector.png"))

    # 2. Correlation heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    if not corr_df.empty and corr_df.notna().any().any():
        sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    else:
        _annotate_empty(ax, "No correlation data available")
    ax.set_title("Pearson Correlation Matrix")
    saved.append(_save_figure(fig, out_dir / "correlation_heatmap.png"))

    # 3. Annual mean ESG vs ROA / Stock Return trends
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    trend_cols = [c for c in ("esg", "roa", "stock_return") if c in panel.columns]
    if not panel.empty and "year" in panel.columns and trend_cols:
        yearly = (
            panel.dropna(subset=["year"])
            .groupby("year", as_index=False)[trend_cols]
            .mean()
            .sort_values("year")
        )
    else:
        yearly = pd.DataFrame()

    if "roa" in yearly.columns and yearly["roa"].notna().any():
        roa_df = yearly.dropna(subset=["roa"])
        axes[0].plot(roa_df["year"], roa_df["roa"], marker="o", label="Mean ROA (%)")
    else:
        _annotate_empty(axes[0], "No ROA trend data available")
    axes[0].set_title("Mean ROA Over Time (2019–2023)")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("ROA (%)")

    if "stock_return" in yearly.columns and yearly["stock_return"].notna().any():
        ret_df = yearly.dropna(subset=["stock_return"])
        axes[1].plot(
            ret_df["year"],
            ret_df["stock_return"],
            marker="s",
            color="tab:green",
            label="Mean Stock Return (%)",
        )
    else:
        _annotate_empty(axes[1], "No stock return trend data available")
    axes[1].set_title("Mean Annual Stock Return Over Time (2019–2023)")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Total Return (%)")
    saved.append(_save_figure(fig, out_dir / "esg_vs_cfp_trends.png"))

    # 4. E/S/G Pillar FE coefficients comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    required_cols = {"estimator", "variable", "dep_var", "coef"}
    if not pillar_coefs.empty and required_cols.issubset(pillar_coefs.columns):
        sub = (
            pillar_coefs[
                (pillar_coefs["estimator"] == "FE")
                & (pillar_coefs["variable"].isin(["env", "soc", "gov"]))
            ]
            .dropna(subset=["dep_var", "variable", "coef"])
            .copy()
        )
        if "model" in sub.columns and (sub["model"] == "pillar_separate").any():
            sub = sub[sub["model"] == "pillar_separate"].copy()
    else:
        sub = pd.DataFrame()

    if not sub.empty:
        sns.barplot(data=sub, x="dep_var", y="coef", hue="variable", errorbar=None, ax=ax)
        ax.legend(title="Pillar")
    else:
        _annotate_empty(ax, "No FE pillar coefficients available")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Fixed-Effects Pillar Coefficients Across Accounting & Market Outcomes")
    ax.set_xlabel("Dependent Variable")
    ax.set_ylabel("Coefficient (pp per 1-point pillar increase)")
    saved.append(_save_figure(fig, out_dir / "pillar_coefficients.png"))

    return saved
