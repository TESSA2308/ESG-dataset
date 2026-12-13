from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.run_all import run_pipeline


EXPECTED_FIGURES = [
    "esg_distribution_by_sector.png",
    "correlation_heatmap.png",
    "esg_vs_cfp_trends.png",
    "pillar_coefficients.png",
]


def test_end_to_end_pipeline_on_real_workbook_if_available(tmp_path: Path) -> None:
    repo_xlsx = Path(__file__).resolve().parents[1] / "data" / "raw" / "FTSE100 DATA CLEANING.xlsx"
    real_xlsx = repo_xlsx if repo_xlsx.exists() else Path("D:/sulu/FTSE100 DATA CLEANING.xlsx")
    if not real_xlsx.exists():
        pytest.skip(f"Workbook not found: {real_xlsx}")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f'input_excel: "{real_xlsx.as_posix()}"\n'
        'processed_dir: "data/processed"\n'
        'external_dir: "data/external"\n'
        'outputs_tables_dir: "outputs/tables"\n'
        'outputs_figures_dir: "outputs/figures"\n'
        'csrhub_glob: "csrhub.*"\n'
        'sample_years: [2019, 2020, 2021, 2022, 2023]\n'
        'history_start_year: 2018\n'
        'winsor_lower: 0.01\n'
        'winsor_upper: 0.99\n'
        'vif_threshold: 5.0\n'
        'min_sector_firms_for_fe: 10\n',
        encoding="utf-8",
    )
    summary = run_pipeline(cfg)
    assert summary["strict_rows"] == 498
    assert summary["ever_member_rows"] > 498
    assert summary["csrhub_status"] == "skipped_no_file"

    assert (tmp_path / "data/processed/strict_panel.csv").exists()
    assert (tmp_path / "data/processed/ever_member_panel.csv").exists()
    assert (tmp_path / "data/processed/ingestion_audit.csv").exists()

    tables_dir = tmp_path / "outputs/tables"
    xlsx_path = tables_dir / "all_results.xlsx"
    assert xlsx_path.exists()
    with pd.ExcelFile(xlsx_path) as xl:
        assert "primary_coefs" in xl.sheet_names
        assert "primary_spec_tests" in xl.sheet_names
        assert "robustness" in xl.sheet_names

    for tbl_name in ("primary_coefs", "pillar_coefs", "sector_splits", "robustness"):
        tbl = pd.read_csv(tables_dir / f"{tbl_name}.csv")
        assert not tbl.empty, f"{tbl_name}.csv should not be empty"
        assert np.isfinite(tbl[["coef", "std_err", "p_value"]]).all().all(), f"Non-finite values in {tbl_name}"
        assert (tbl["std_err"] > 1e-8).all(), f"Rank-collapsed SEs in {tbl_name}"

    spec = pd.read_csv(tables_dir / "primary_spec_tests.csv").set_index("dep_var")
    assert spec.loc["roa", "selected_estimator"] == "FE"
    assert spec.loc["stock_return", "selected_estimator"] == "FE"
    assert spec.loc["roa", "mundlak_p"] < 0.05
    assert spec.loc["stock_return", "mundlak_p"] < 0.05
    assert (spec["hausman_status"] == "ok").all()

    pillar_tbl = pd.read_csv(tables_dir / "pillar_coefs.csv")
    joint_rows = pillar_tbl[pillar_tbl["model"] == "pillar_joint"]
    assert set(joint_rows["estimator"]) == {"FE", "RE"}

    sector_splits = pd.read_csv(tables_dir / "sector_splits.csv")
    assert "Energy" not in set(sector_splits["sector"])
    assert "Real Estate" not in set(sector_splits["sector"])

    csrhub_conc = pd.read_csv(tables_dir / "csrhub_concordance.csv")
    assert len(csrhub_conc) == 1
    assert csrhub_conc.loc[0, "status"] == "skipped_no_file"

    for fig_name in EXPECTED_FIGURES:
        fig_path = tmp_path / "outputs/figures" / fig_name
        assert fig_path.exists() and fig_path.stat().st_size > 0
