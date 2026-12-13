from pathlib import Path
from typing import List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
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


def _plot_trend_with_esg(
    ax: plt.Axes,
    yearly: pd.DataFrame,
    y_col: str,
    y_label: str,
    title: str,
    line_label: str,
    color: str,
    marker: str,
) -> None:
    """Plot a CFP outcome mean on the left y-axis alongside mean ESG on a twin right y-axis."""
    has_y = y_col in yearly.columns and yearly[y_col].notna().any()
    has_esg = "esg" in yearly.columns and yearly["esg"].notna().any()

    if has_y:
        y_df = yearly.dropna(subset=[y_col])
        ax.plot(y_df["year"], y_df[y_col], marker=marker, color=color, label=line_label)

    ax_esg = ax.twinx()
    ax_esg.grid(False)
    if has_esg:
        esg_df = yearly.dropna(subset=["esg"])
        ax_esg.plot(
            esg_df["year"],
            esg_df["esg"],
            marker="^",
            linestyle="--",
            color="tab:orange",
            label="Mean ESG Score",
        )
        ax_esg.set_ylabel("Mean ESG Score (0–100)")
    else:
        ax_esg.set_yticks([])

    if not has_y and not has_esg:
        _annotate_empty(ax, f"No {y_col.upper()} or ESG trend data available")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_esg.get_legend_handles_labels()
    if h1 or h2:
        ax_esg.legend(h1 + h2, l1 + l2, loc="best", frameon=True)

    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.set_title(title)
    ax.set_xlabel("Year")
    ax.set_ylabel(y_label)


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
        groups = [sector_df.loc[sector_df["trbc_sector"] == sec, "esg"].to_numpy() for sec in order]
        bp = ax.boxplot(groups, positions=range(len(order)), patch_artist=True)
        for patch in bp["boxes"]:
            patch.set_facecolor("#4C72B0")
            patch.set_alpha(0.75)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=30, ha="right")
    else:
        _annotate_empty(ax, "No sector ESG data available")

    ax.set_title("FTSE 100 ESG Score Distribution by TRBC Sector (2019–2023)")
    ax.set_xlabel("TRBC Economic Sector")
    ax.set_ylabel("ESG Score (0–100)")
    saved.append(_save_figure(fig, out_dir / "esg_distribution_by_sector.png"))

    # 2. Correlation heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    if not corr_df.empty and corr_df.notna().any().any():
        vals = corr_df.to_numpy(dtype=float)
        im = ax.imshow(vals, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        labels = [str(c) for c in corr_df.columns]
        row_labels = [str(r) for r in corr_df.index]
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels)
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                if pd.notna(v):
                    txt_color = "white" if abs(v) > 0.55 else "black"
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=txt_color, fontsize=8)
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

    _plot_trend_with_esg(
        axes[0],
        yearly,
        y_col="roa",
        y_label="ROA (%)",
        title="Mean ESG vs. ROA Over Time (2019–2023)",
        line_label="Mean ROA (%)",
        color="tab:blue",
        marker="o",
    )
    _plot_trend_with_esg(
        axes[1],
        yearly,
        y_col="stock_return",
        y_label="Total Return (%)",
        title="Mean ESG vs. Stock Return Over Time (2019–2023)",
        line_label="Mean Stock Return (%)",
        color="tab:green",
        marker="s",
    )
    saved.append(_save_figure(fig, out_dir / "esg_vs_cfp_trends.png"))

    # 4. Overall ESG & E/S/G Pillar FE coefficients comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    required_cols = {"estimator", "variable", "dep_var", "coef"}
    coef_frames: List[pd.DataFrame] = []
    if not primary_coefs.empty and required_cols.issubset(primary_coefs.columns):
        esg_sub = (
            primary_coefs[
                (primary_coefs["estimator"] == "FE")
                & (primary_coefs["variable"] == "esg")
            ][["dep_var", "variable", "coef"]]
            .dropna(subset=["dep_var", "variable", "coef"])
            .copy()
        )
        if not esg_sub.empty:
            coef_frames.append(esg_sub)

    if not pillar_coefs.empty and required_cols.issubset(pillar_coefs.columns):
        pil_sub = (
            pillar_coefs[
                (pillar_coefs["estimator"] == "FE")
                & (pillar_coefs["variable"].isin(["env", "soc", "gov"]))
            ]
            .dropna(subset=["dep_var", "variable", "coef"])
            .copy()
        )
        if "model" in pil_sub.columns and (pil_sub["model"] == "pillar_separate").any():
            pil_sub = pil_sub[pil_sub["model"] == "pillar_separate"].copy()
        if not pil_sub.empty:
            coef_frames.append(pil_sub[["dep_var", "variable", "coef"]])

    sub = pd.concat(coef_frames, ignore_index=True) if coef_frames else pd.DataFrame()
    if not sub.empty:
        hue_order = [v for v in ("esg", "env", "soc", "gov") if v in set(sub["variable"])]
        sns.barplot(
            data=sub, x="dep_var", y="coef", hue="variable", hue_order=hue_order, errorbar=None, ax=ax
        )
        ax.legend(title="ESG / Pillar")
    else:
        _annotate_empty(ax, "No FE ESG/pillar coefficients available")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Fixed-Effects ESG & Pillar Coefficients Across Financial Outcomes")
    ax.set_xlabel("Dependent Variable")
    ax.set_ylabel("Coefficient (pp per 1-point score increase)")
    saved.append(_save_figure(fig, out_dir / "pillar_coefficients.png"))

    return saved
