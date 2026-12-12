from pathlib import Path
from typing import Dict
import pandas as pd
from src.config import load_config
from src.csrhub import run_optional_csrhub_check
from src.diagnostics import compute_correlations, compute_descriptives
from src.ingest import load_and_harmonize
from src.models import run_pillar_models, run_primary_models, run_sector_models
from src.panel import build_panels
from src.robustness import run_robustness_suite
from src.visualize import generate_figures


ANALYSIS_VARS = [
    "esg",
    "env",
    "soc",
    "gov",
    "roa",
    "roe",
    "stock_return",
    "firm_size",
    "leverage",
    "firm_age",
    "revenue_growth",
]


def run_pipeline(config_path: Path | str = "config.yaml") -> Dict:
    """Execute full FTSE 100 ESG-CFP pipeline and export tables & figures."""
    cfg = load_config(config_path)
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    cfg.external_dir.mkdir(parents=True, exist_ok=True)
    cfg.outputs_tables_dir.mkdir(parents=True, exist_ok=True)
    cfg.outputs_figures_dir.mkdir(parents=True, exist_ok=True)

    all_years = sorted(set([cfg.history_start_year] + cfg.sample_years))
    ingested = load_and_harmonize(cfg.input_excel, years=all_years)
    ingested.audit_log.to_csv(cfg.processed_dir / "ingestion_audit.csv", index=False)

    bundle = build_panels(
        ingested,
        sample_years=cfg.sample_years,
        winsor_lower=cfg.winsor_lower,
        winsor_upper=cfg.winsor_upper,
    )
    bundle.strict_panel.to_csv(cfg.processed_dir / "strict_panel.csv", index=False)
    bundle.ever_member_panel.to_csv(cfg.processed_dir / "ever_member_panel.csv", index=False)

    strict = bundle.strict_panel
    desc_all = compute_descriptives(strict, ANALYSIS_VARS)
    desc_fin = compute_descriptives(strict[strict["is_financial"]], ANALYSIS_VARS)
    desc_nonfin = compute_descriptives(strict[~strict["is_financial"]], ANALYSIS_VARS)
    corr_pearson = compute_correlations(strict, ANALYSIS_VARS, method="pearson")
    corr_spearman = compute_correlations(strict, ANALYSIS_VARS, method="spearman")

    primary = run_primary_models(strict)
    vif_df, pillar_coefs = run_pillar_models(strict, vif_threshold=cfg.vif_threshold)
    sector_out = run_sector_models(strict, min_sector_firms=cfg.min_sector_firms_for_fe)
    robustness_df = run_robustness_suite(bundle)
    csrhub_res = run_optional_csrhub_check(strict, cfg.external_dir, cfg.csrhub_glob)

    csrhub_concordance = (
        csrhub_res.concordance
        if not csrhub_res.concordance.empty
        else pd.DataFrame([{"status": csrhub_res.status}])
    )
    tables: Dict[str, pd.DataFrame] = {
        "descriptives_all": desc_all.reset_index(),
        "descriptives_fin": desc_fin.reset_index(),
        "descriptives_nonfin": desc_nonfin.reset_index(),
        "corr_pearson": corr_pearson.reset_index(),
        "corr_spearman": corr_spearman.reset_index(),
        "vif": vif_df,
        "primary_coefs": primary["coefficients"],
        "primary_spec_tests": primary["spec_tests"],
        "pillar_coefs": pillar_coefs,
        "fin_vs_nonfin": sector_out["fin_vs_nonfin"],
        "sector_interactions": sector_out["sector_interactions"],
        "sector_splits": sector_out["sector_splits"],
        "robustness": robustness_df,
        "csrhub_concordance": csrhub_concordance,
        "csrhub_regressions": csrhub_res.regressions,
    }

    for name, tbl in tables.items():
        tbl.to_csv(cfg.outputs_tables_dir / f"{name}.csv", index=False)

    with pd.ExcelWriter(cfg.outputs_tables_dir / "all_results.xlsx", engine="openpyxl") as writer:
        for name, tbl in tables.items():
            tbl.to_excel(writer, sheet_name=name[:31], index=False)

    figs = generate_figures(
        strict,
        corr_pearson,
        primary["coefficients"],
        pillar_coefs,
        cfg.outputs_figures_dir,
    )
    from src.dashboard import build_dashboard_html

    dashboard_path = build_dashboard_html(config_path)
    return {
        "strict_rows": len(strict),
        "ever_member_rows": len(bundle.ever_member_panel),
        "csrhub_status": csrhub_res.status,
        "figures": [str(f) for f in figs],
        "dashboard_html": str(dashboard_path),
    }


if __name__ == "__main__":
    result = run_pipeline()
    print(result)
