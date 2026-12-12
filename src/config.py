from dataclasses import dataclass
from pathlib import Path
from typing import List
import yaml


@dataclass(frozen=True)
class PipelineConfig:
    """Typed configuration for the FTSE 100 ESG-CFP pipeline."""

    input_excel: Path
    processed_dir: Path
    external_dir: Path
    outputs_tables_dir: Path
    outputs_figures_dir: Path
    csrhub_glob: str
    sample_years: List[int]
    history_start_year: int
    winsor_lower: float
    winsor_upper: float
    vif_threshold: float
    min_sector_firms_for_fe: int


def load_config(path: Path | str = "config.yaml") -> PipelineConfig:
    """Load YAML configuration and resolve relative directories."""
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    base_dir = cfg_path.parent
    return PipelineConfig(
        input_excel=(base_dir / raw["input_excel"]).resolve(),
        processed_dir=(base_dir / raw["processed_dir"]).resolve(),
        external_dir=(base_dir / raw["external_dir"]).resolve(),
        outputs_tables_dir=(base_dir / raw["outputs_tables_dir"]).resolve(),
        outputs_figures_dir=(base_dir / raw["outputs_figures_dir"]).resolve(),
        csrhub_glob=str(raw["csrhub_glob"]),
        sample_years=[int(y) for y in raw["sample_years"]],
        history_start_year=int(raw["history_start_year"]),
        winsor_lower=float(raw["winsor_lower"]),
        winsor_upper=float(raw["winsor_upper"]),
        vif_threshold=float(raw["vif_threshold"]),
        min_sector_firms_for_fe=int(raw["min_sector_firms_for_fe"]),
    )
