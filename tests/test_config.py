from pathlib import Path
from src.config import PipelineConfig, load_config


def test_load_config_reads_defaults(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        'input_excel: "D:/sulu/FTSE100 DATA CLEANING.xlsx"\n'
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
    cfg = load_config(cfg_file)
    assert isinstance(cfg, PipelineConfig)
    assert cfg.sample_years == [2019, 2020, 2021, 2022, 2023]
    assert cfg.vif_threshold == 5.0
    assert cfg.winsor_lower == 0.01


def test_load_config_resolves_relative_and_absolute_input_excel(tmp_path: Path) -> None:
    rel_cfg = tmp_path / "rel_config.yaml"
    rel_cfg.write_text(
        'input_excel: "data/raw/sample.xlsx"\n'
        'processed_dir: "data/processed"\n'
        'external_dir: "data/external"\n'
        'outputs_tables_dir: "outputs/tables"\n'
        'outputs_figures_dir: "outputs/figures"\n'
        'csrhub_glob: "csrhub.*"\n'
        'sample_years: [2019, 2020]\n'
        'history_start_year: 2018\n'
        'winsor_lower: 0.01\n'
        'winsor_upper: 0.99\n'
        'vif_threshold: 5.0\n'
        'min_sector_firms_for_fe: 10\n',
        encoding="utf-8",
    )
    cfg = load_config(rel_cfg)
    assert cfg.input_excel == (tmp_path / "data/raw/sample.xlsx").resolve()

    abs_cfg = tmp_path / "abs_config.yaml"
    abs_path = (tmp_path / "other" / "abs.xlsx").resolve()
    abs_cfg.write_text(
        f'input_excel: "{abs_path.as_posix()}"\n'
        'processed_dir: "data/processed"\n'
        'external_dir: "data/external"\n'
        'outputs_tables_dir: "outputs/tables"\n'
        'outputs_figures_dir: "outputs/figures"\n'
        'csrhub_glob: "csrhub.*"\n'
        'sample_years: [2019, 2020]\n'
        'history_start_year: 2018\n'
        'winsor_lower: 0.01\n'
        'winsor_upper: 0.99\n'
        'vif_threshold: 5.0\n'
        'min_sector_firms_for_fe: 10\n',
        encoding="utf-8",
    )
    cfg_abs = load_config(abs_cfg)
    assert cfg_abs.input_excel == abs_path
