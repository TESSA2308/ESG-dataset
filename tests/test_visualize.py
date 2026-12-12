from pathlib import Path
import warnings
import numpy as np
import pandas as pd

from src.diagnostics import compute_correlations
from src.models import run_pillar_models, run_primary_models
from src.visualize import generate_figures


EXPECTED_FILENAMES = [
    "esg_distribution_by_sector.png",
    "correlation_heatmap.png",
    "esg_vs_cfp_trends.png",
    "pillar_coefficients.png",
]


def _synthetic_panel(n_firms: int = 18) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows = []
    sectors = ["Financials", "Industrials", "Technology"]
    for i in range(n_firms):
        sec = sectors[i % len(sectors)]
        fe_i = rng.normal(0, 1.5)
        for yr in range(2019, 2024):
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


def _assert_valid_png_outputs(paths: list[Path], figures_dir: Path) -> None:
    assert len(paths) == 4
    assert [p.name for p in paths] == EXPECTED_FILENAMES
    for p in paths:
        assert p.parent == figures_dir
        assert p.exists() and p.stat().st_size > 0
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def _filter_plot_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    return [
        f"{w.category.__name__}: {w.message}"
        for w in caught
        if any(
            pkg in str(w.filename).lower() or pkg in str(w.message).lower()
            for pkg in ("matplotlib", "seaborn", "tight_layout", "deprecat", "future")
        )
    ]


def test_generate_figures_creates_all_png_files(tmp_path: Path) -> None:
    df = _synthetic_panel(18)
    corr = compute_correlations(df, ["esg", "env", "soc", "gov", "roa", "roe", "stock_return"])
    primary = run_primary_models(df)
    _, pillars = run_pillar_models(df)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        paths = generate_figures(df, corr, primary["coefficients"], pillars, tmp_path)

    _assert_valid_png_outputs(paths, tmp_path)
    assert _filter_plot_warnings(caught) == []


def test_generate_figures_handles_empty_and_nan_inputs_cleanly(tmp_path: Path) -> None:
    # 1. Partial NaN groups (e.g. a sector with all-NaN ESG, some NaN years/outcomes)
    df_nans = _synthetic_panel(12)
    df_nans.loc[df_nans["trbc_sector"] == "Technology", "esg"] = np.nan
    df_nans.loc[df_nans["year"] == 2023, "stock_return"] = np.nan
    corr_nans = compute_correlations(df_nans, ["esg", "env", "soc", "gov", "roa", "roe", "stock_return"])
    empty_coefs = pd.DataFrame(columns=["model", "dep_var", "estimator", "variable", "coef"])

    out_dir_1 = tmp_path / "partial_nans"
    with warnings.catch_warnings(record=True) as caught_1:
        warnings.simplefilter("always")
        paths_1 = generate_figures(df_nans, corr_nans, empty_coefs, empty_coefs, out_dir_1)

    _assert_valid_png_outputs(paths_1, out_dir_1)
    assert _filter_plot_warnings(caught_1) == []

    # 2. Completely empty DataFrames
    empty_panel = df_nans.iloc[0:0].copy()
    empty_corr = pd.DataFrame()
    out_dir_2 = tmp_path / "nested" / "empty"
    with warnings.catch_warnings(record=True) as caught_2:
        warnings.simplefilter("always")
        paths_2 = generate_figures(empty_panel, empty_corr, pd.DataFrame(), pd.DataFrame(), out_dir_2)

    _assert_valid_png_outputs(paths_2, out_dir_2)
    assert _filter_plot_warnings(caught_2) == []


def test_generate_figures_handles_joint_and_separate_pillar_coefs(tmp_path: Path) -> None:
    df = _synthetic_panel(18)
    rng = np.random.default_rng(456)
    df["env"] = rng.normal(50.0, 10.0, len(df))
    df["soc"] = rng.normal(55.0, 10.0, len(df))
    df["gov"] = rng.normal(60.0, 10.0, len(df))

    corr = compute_correlations(df, ["esg", "env", "soc", "gov", "roa", "roe", "stock_return"])
    primary = run_primary_models(df)
    _, pillars = run_pillar_models(df, vif_threshold=5.0)
    assert "pillar_joint" in set(pillars["model"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        paths = generate_figures(df, corr, primary["coefficients"], pillars, tmp_path)

    _assert_valid_png_outputs(paths, tmp_path)
    assert _filter_plot_warnings(caught) == []


def test_esg_vs_cfp_trends_plots_esg_and_integer_year_ticks(
    tmp_path: Path, monkeypatch
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    df = _synthetic_panel(18)
    corr = compute_correlations(df, ["esg", "env", "soc", "gov", "roa", "roe", "stock_return"])
    primary = run_primary_models(df)
    _, pillars = run_pillar_models(df)

    captured_figs = []
    orig_close = plt.close

    def _capture_close(fig=None):
        if fig is not None:
            captured_figs.append(fig)
        return orig_close(fig)

    monkeypatch.setattr(plt, "close", _capture_close)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        paths = generate_figures(df, corr, primary["coefficients"], pillars, tmp_path)

    _assert_valid_png_outputs(paths, tmp_path)
    assert _filter_plot_warnings(caught) == []

    # Figure index 2 is esg_vs_cfp_trends.png
    trends_fig = captured_figs[2]
    main_axes = trends_fig.axes[:2]
    assert len(trends_fig.axes) >= 4, "Expected twin y-axes for ESG alongside ROA and stock_return"
    for ax in main_axes:
        loc = ax.xaxis.get_major_locator()
        assert isinstance(loc, MaxNLocator)
        assert loc._integer is True
        ticks = ax.get_xticks()
        assert all(float(t).is_integer() for t in ticks)

    all_labels = [line.get_label() for ax in trends_fig.axes for line in ax.get_lines()]
    esg_labels = [lbl for lbl in all_labels if "esg" in lbl.lower()]
    assert len(esg_labels) >= 2

    # Figure index 3 is pillar_coefficients.png and must include overall 'esg' FE from primary_coefs
    pillar_fig = captured_figs[3]
    pillar_ax = pillar_fig.axes[0]
    legend = pillar_ax.get_legend()
    assert legend is not None
    legend_texts = [t.get_text().lower() for t in legend.get_texts()]
    assert any("esg" in txt for txt in legend_texts)
