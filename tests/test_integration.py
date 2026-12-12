from pathlib import Path
import pandas as pd
from src.run_all import run_pipeline


EXPECTED_FIGURES = [
    "esg_distribution_by_sector.png",
    "correlation_heatmap.png",
    "esg_vs_cfp_trends.png",
    "pillar_coefficients.png",
]


def test_end_to_end_pipeline_on_real_workbook_if_available(tmp_path: Path) -> None:
    real_xlsx = Path("D:/sulu/FTSE100 DATA CLEANING.xlsx")
    if not real_xlsx.exists():
        return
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

    xlsx_path = tmp_path / "outputs/tables/all_results.xlsx"
    assert xlsx_path.exists()
    xl = pd.ExcelFile(xlsx_path)
    assert "primary_coefs" in xl.sheet_names
    assert "primary_spec_tests" in xl.sheet_names
    assert "robustness" in xl.sheet_names

    for fig_name in EXPECTED_FIGURES:
        fig_path = tmp_path / "outputs/figures" / fig_name
        assert fig_path.exists() and fig_path.stat().st_size > 0
