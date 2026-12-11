# FTSE 100 ESG & Corporate Financial Performance (CFP) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible, unit-tested Python econometric pipeline for the BUSI1783 FTSE 100 ESG–CFP dissertation (2019–2023), producing cleaned panels, diagnostic tests (VIF, Hausman/Mundlak), RQ1/RQ2/H3 panel regressions, robustness checks, optional CSRHub cross-validation, and publication-ready tables/figures.

**Architecture:** Modular `src/` Python package driven by `config.yaml`, separating Excel ingestion/unit harmonization (`ingest.py`), dynamic variable/panel building (`panel.py`), econometric diagnostics (`diagnostics.py`), primary & H3 regressions (`models.py`), robustness sensitivities (`robustness.py`), optional CSRHub plugin (`csrhub.py`), plotting (`visualize.py`), and CLI orchestration (`run_all.py`). Every methodological rationale is tracked in `docs/METHODOLOGY_DECISIONS.md`.

**Tech Stack:** Python 3.11+, `pandas`, `numpy`, `openpyxl`, `statsmodels`, `linearmodels`, `scipy`, `matplotlib`, `seaborn`, `pyyaml`, `pytest`.

## Global Constraints

- Workspace root: `D:\Tessa Project`.
- Source workbook path (read-only input): `D:\sulu\FTSE100 DATA CLEANING.xlsx`.
- Study window: `2019–2023` (using `2018` values solely for lagged ESG and 2019 revenue growth).
- Dependent variables (`ROA`, `ROE`, `stock_return`) must all be harmonized to **percentage points** (`× 100` applied to decimal values in `FTSE100 ESG MERGED DATA` and `FTSE100 REMAINING VARIABLES`, matching `MISSING COMPANY DATA`).
- Dynamic fiscal-year mapping in `FTSE100 ESG MERGED DATA` must use paired `(Financial Period Absolute)` columns (`FY2018`–`FY2023`), never positional `FY-7..FY0` assumptions.
- Deduplicate `AAL.L` in favor of `FTSE100 ESG MERGED DATA`.
- Compute `revenue_growth = (rev_t - rev_{t-1}) / abs(rev_{t-1})` and `esg_lag1` **before** filtering to `HISTORICAL MEMBERSHIP` constituent pairs.
- Winsorize `roa`, `roe`, `stock_return`, `leverage`, `revenue_growth` at `1% / 99%` while preserving raw `*_raw` columns.
- Enforce `VIF > 5` rule: if any joint pillar (`E`, `S`, `G`) VIF exceeds `5.0`, switch H3 pillar modeling to separate per-pillar regressions.
- Use firm-clustered standard errors and Year Fixed Effects; use Hausman (1978) with cluster-robust Mundlak fallback when covariance difference is not positive-definite.
- `csrhub` module must skip cleanly when no file exists in `data/external/` and run automatically when `data/external/csrhub.csv` or `.xlsx` is present.

---

### File Structure

| File | Responsibility |
|---|---|
| `config.yaml` | Central configuration for paths, years, winsorization cutoffs, VIF threshold, and CSRHub hook |
| `requirements.txt` | Pinned minimum dependencies including `statsmodels` and `linearmodels` |
| `src/config.py` | Load and validate `config.yaml` into a typed `PipelineConfig` dataclass |
| `src/ingest.py` | Parse all 4 Excel sheets, harmonize units to percentage points, deduplicate, emit ingestion audit log |
| `src/panel.py` | Compute controls/lags before membership filter, build `strict_constituents` & `ever_members` panels, winsorize |
| `src/diagnostics.py` | Descriptive stats, Pearson/Spearman correlations, VIF checks, Hausman & Mundlak specification tests |
| `src/models.py` | RQ1 (`ROA`, `ROE`), RQ2 (`stock_return`), H3 sector interactions/split-samples, and E/S/G pillar regressions |
| `src/robustness.py` | Lagged `ESG_{t-1}`, `ever_members`, Non-Financials, and un-winsorized sensitivity models |
| `src/csrhub.py` | Optional CSRHub loader, concordance check, and re-estimated RQ1/RQ2 models |
| `src/visualize.py` | Summary, diagnostic, and coefficient plots saved to `outputs/figures/` |
| `src/run_all.py` | End-to-end CLI pipeline executing all stages and writing `outputs/tables/all_results.xlsx` |
| `tests/test_*.py` | Independent unit and integration test suite (`pytest`) |

---

### Task 1: Project Scaffolding, Dependencies & Config

**Files:**
- Create: `requirements.txt`
- Create: `config.yaml`
- Create: `pytest.ini`
- Create: `src/__init__.py`
- Create: `src/config.py`
- Create: `data/external/.gitkeep`
- Create: `tests/test_config.py`

**Interfaces:**
- Consumes: `config.yaml` on disk.
- Produces: `PipelineConfig` dataclass and `load_config(path: Path | str = "config.yaml") -> PipelineConfig`.

- [ ] **Step 1: Write `requirements.txt`, `config.yaml`, and `pytest.ini`**

Create `D:\Tessa Project\requirements.txt`:
```text
pandas>=2.2.0
numpy>=1.26.0
openpyxl>=3.1.0
statsmodels>=0.14.0
linearmodels>=6.0
scipy>=1.13.0
matplotlib>=3.9.0
seaborn>=0.13.0
pyyaml>=6.0
pytest>=8.0.0
```

Create `D:\Tessa Project\config.yaml`:
```yaml
input_excel: "D:/sulu/FTSE100 DATA CLEANING.xlsx"
processed_dir: "data/processed"
external_dir: "data/external"
outputs_tables_dir: "outputs/tables"
outputs_figures_dir: "outputs/figures"
csrhub_glob: "csrhub.*"
sample_years: [2019, 2020, 2021, 2022, 2023]
history_start_year: 2018
winsor_lower: 0.01
winsor_upper: 0.99
vif_threshold: 5.0
min_sector_firms_for_fe: 10
```

Create `D:\Tessa Project\pytest.ini`:
```ini
[pytest]
pythonpath = .
testpaths = tests
```

Create `D:\Tessa Project\src\__init__.py` (empty package marker) and `D:\Tessa Project\data\external\.gitkeep` (empty placeholder).

- [ ] **Step 2: Install missing packages (`statsmodels`, `linearmodels`, `pyyaml`)**

Run: `pip install statsmodels linearmodels pyyaml`
Expected: Exit code 0; `python -c "import statsmodels, linearmodels, yaml; print('OK')"` prints `OK`.

- [ ] **Step 3: Write the failing test in `tests/test_config.py`**

```python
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
```

- [ ] **Step 4: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.config'`.

- [ ] **Step 5: Implement `src/config.py`**

```python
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
        input_excel=Path(raw["input_excel"]),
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
```

- [ ] **Step 6: Run test to verify it passes and commit**

Run: `pytest tests/test_config.py -v`
Expected: `1 passed`.

```bash
git add requirements.txt config.yaml pytest.ini src/__init__.py src/config.py data/external/.gitkeep tests/test_config.py
git commit -m "chore: scaffold project config and dependencies"
```

---

### Task 2: Multi-Sheet Excel Ingestion & Unit Harmonization

**Files:**
- Create: `src/ingest.py`
- Create: `tests/test_ingest.py`

**Interfaces:**
- Consumes: `excel_path: Path` (`FTSE100 DATA CLEANING.xlsx`).
- Produces:
  - `IngestedData(membership: pd.DataFrame, firm_years: pd.DataFrame, audit_log: pd.DataFrame)`
  - `load_and_harmonize(excel_path: Path, years: list[int] | None = None) -> IngestedData`
  - Columns of `firm_years`: `['ric', 'company_name', 'year', 'esg', 'env', 'soc', 'gov', 'roa', 'roe', 'total_assets', 'total_debt', 'revenue', 'stock_return', 'trbc_sector', 'founded_year', 'source']` where `roa`, `roe`, and `stock_return` are all in **percentage points**.

- [ ] **Step 1: Write the failing test in `tests/test_ingest.py`**

```python
from pathlib import Path
import openpyxl
import pandas as pd
import pytest
from src.ingest import load_and_harmonize


def _build_synthetic_workbook(path: Path) -> None:
    wb = openpyxl.Workbook()

    ws1 = wb.active
    ws1.title = "HISTORICAL MEMBERSHIP"
    ws1.append(["RIC", "Company name", "Year"])
    ws1.append(["FIRM1.L", "Firm One", 2019])
    ws1.append(["FIRM2.L", "Firm Two", 2019])

    ws2 = wb.create_sheet("FTSE100 ESG MERGED DATA")
    row1 = ["Identifier (RIC)", "Company Name", "ESG Score\n(FY0)"] + [""] * 224
    row2 = [None, None, None] + [""] * 224
    row3 = [None, None, None] + [""] * 224
    # Populate paired FY_abs + Value blocks matching exact sheet layout
    # ESG: FY_abs 11..18, val 27..34; ENV: 35..42 / 51..58; SOC: 59..66 / 75..82
    # GOV: 83..90 / 99..106; ROA: 107..114 / 123..130; ROE: 131..138 / 147..154
    # ASSETS: 163..170 / 179..186; DEBT: 195..202 / 211..218; REV: 219..226
    ws2.append(row1)
    ws2.append(row2)
    ws2.append(row3)

    r = [None] * 227
    r[0] = "FIRM1.L"
    r[1] = "Firm One"
    # Simulate FY2026 end so FY-7 is FY2019 (shifted relative to FY2025 firms)
    fys = [f"FY{y}" for y in range(2019, 2027)]
    for abs_start, val_start, base_val in [
        (11, 27, 70.0),   # ESG
        (35, 51, 65.0),   # ENV
        (59, 75, 72.0),   # SOC
        (83, 99, 74.0),   # GOV
        (107, 123, 0.08), # ROA decimal -> 8.0%
        (131, 147, 0.15), # ROE decimal -> 15.0%
        (163, 179, 1e9),  # Assets
        (195, 211, 2e8),  # Debt
    ]:
        for k, fy in enumerate(fys):
            r[abs_start + k] = fy
            r[val_start + k] = base_val
    for k in range(8):
        r[219 + k] = 5e8 + k * 1e7
    ws2.append(r)

    ws3 = wb.create_sheet("FTSE100 REMAINING VARIABLES")
    ws3.append([
        "Identifier (RIC)", "Company Name",
        "Total Return\n(2018-12-31:2019-12-31)",
        "Total Return\n(2019-12-31:2020-12-31)",
        "Total Return\n(2020-12-31:2021-12-31)",
        "Total Return\n(2021-12-31:2022-12-31)",
        "Total Return\n(2022-12-31:2023-12-31)",
        "TRBC Economic Sector Name",
        "Organization Founded Year",
    ])
    ws3.append(["FIRM1.L", "Firm One", 0.25, 0.10, 0.05, -0.02, 0.12, "Industrials", "1990"])

    ws4 = wb.create_sheet("MISSING COMPANY DATA")
    ws4.append([
        "RIC", "COMPANY NAME",
        "ESG 2019", "ESG 2020", "ESG2021", "ESG 2022", "ESG 2023",
        "ENV 2019", "ENVIR 2020", "ENVIR 2021", "ENVIR 2022", "ENVIRON 2023",
        "ROA 2019", "ROA 2020", "ROA 2021", "ROA 2022", "ROA 2023",
        "ROE 2019", "ROE 2020", "ROE 2021", "ROE 2022", "ROE 2023",
        "TOTAL ASSETS 2019", "TOTAL ASSETS 2020", "TOTAL ASSETS 2021", "TOTAL ASSETS 2022", "TOTAL ASSETS 2023",
        "TOTAL DEBT 2019", "TOTAL DEBT 2020", "TOTAL DEBT 2021", "TOTAL DEBT 2022", "TOTAL DEBT 2023",
        "TOTAL REVENUE 2018", "TOTAL REVENUE 2019", "TOTAL REVENUE 2020", "TOTAL REVENUE 2021", "TOTAL REVENUE 2022", "TOTAL REVENUE 2023",
        "STOCK RETURN 2019", "STOCK RETURN 2020", "STOCK RETURN 2021", "STOCK RETURN 2022", "STOCK RETURN 2023",
        "INDUSTRY SECTOR", "FOUNDED YEAR",
        "SOCIAL 2019", "SOCIAL 2020", "SOCIAL 2021", "SOCIAL 2022", "SOCIAL 2023",
        "GOVERNANCE 2019", "GOVERNANCE 2020", "GOVERNANCE 2021", "GOVERNANCE 2022", "GOVERNANCE 2023",
    ])
    # Duplicate FIRM1.L row (must be dropped in favor of MERGED) + FIRM2.L in pct points
    ws4.append(["FIRM1.L", "Firm One", 99.0] + ["NULL"] * 52)
    ws4.append([
        "FIRM2.L", "Firm Two",
        60.0, "NULL", "NULL", "NULL", "NULL",
        55.0, "NULL", "NULL", "NULL", "NULL",
        6.4, "NULL", "NULL", "NULL", "NULL",
        14.33, "NULL", "NULL", "NULL", "NULL",
        1e9, "NULL", "NULL", "NULL", "NULL",
        2e8, "NULL", "NULL", "NULL", "NULL",
        4e8, 4.4e8, "NULL", "NULL", "NULL", "NULL",
        30.5, "NULL", "NULL", "NULL", "NULL",
        "Financials", 2001,
        58.0, "NULL", "NULL", "NULL", "NULL",
        62.0, "NULL", "NULL", "NULL", "NULL",
    ])
    wb.save(path)


def test_load_and_harmonize_aligns_fy_and_scales_units(tmp_path: Path) -> None:
    xlsx = tmp_path / "sample.xlsx"
    _build_synthetic_workbook(xlsx)
    data = load_and_harmonize(xlsx, years=[2018, 2019, 2020, 2021, 2022, 2023])

    f1_2019 = data.firm_years.query("ric == 'FIRM1.L' and year == 2019").iloc[0]
    assert f1_2019["esg"] == pytest.approx(70.0)
    assert f1_2019["roa"] == pytest.approx(8.0)
    assert f1_2019["roe"] == pytest.approx(15.0)
    assert f1_2019["stock_return"] == pytest.approx(25.0)
    assert f1_2019["source"] == "merged"

    f2_2019 = data.firm_years.query("ric == 'FIRM2.L' and year == 2019").iloc[0]
    assert f2_2019["roa"] == pytest.approx(6.4)
    assert f2_2019["stock_return"] == pytest.approx(30.5)
    assert f2_2019["trbc_sector"] == "Financials"
    assert f2_2019["source"] == "missing_sheet"

    f2_2018 = data.firm_years.query("ric == 'FIRM2.L' and year == 2018").iloc[0]
    assert f2_2018["revenue"] == pytest.approx(4e8)
    assert pd.isna(f2_2018["esg"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ingest.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.ingest'`.

- [ ] **Step 3: Implement `src/ingest.py`**

```python
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict, List, Tuple
import numpy as np
import openpyxl
import pandas as pd


REQUIRED_SHEETS = {
    "HISTORICAL MEMBERSHIP",
    "FTSE100 ESG MERGED DATA",
    "FTSE100 REMAINING VARIABLES",
    "MISSING COMPANY DATA",
}

# Exact 8-FY column blocks in FTSE100 ESG MERGED DATA: (fy_abs_start, value_start)
MERGED_BLOCKS: Dict[str, Tuple[int, int]] = {
    "esg": (11, 27),
    "env": (35, 51),
    "soc": (59, 75),
    "gov": (83, 99),
    "roa": (107, 123),
    "roe": (131, 147),
    "total_assets": (163, 179),
    "total_debt": (195, 211),
}
REVENUE_VALUE_START = 219
REVENUE_FY_ABS_FALLBACK_START = 163  # Shares FY window with Total Assets


@dataclass(frozen=True)
class IngestedData:
    """Normalized long-format tables extracted from the Excel workbook."""

    membership: pd.DataFrame
    firm_years: pd.DataFrame
    audit_log: pd.DataFrame


def _to_float(val: Any) -> float:
    if val is None or (isinstance(val, str) and val.strip().upper() in ("", "NULL", "NA", "NAN")):
        return np.nan
    try:
        return float(val)
    except (TypeError, ValueError):
        return np.nan


def _parse_fy(val: Any) -> int | None:
    if val is None:
        return None
    match = re.search(r"(20\d{2})", str(val))
    return int(match.group(1)) if match else None


def _parse_membership(ws: Any) -> pd.DataFrame:
    rows = []
    for r in list(ws.iter_rows(values_only=True))[1:]:
        ric, name, year = r[0], r[1], r[2]
        if ric and year is not None:
            rows.append({
                "ric": str(ric).strip(),
                "company_name": str(name).strip() if name else "",
                "year": int(year),
            })
    return pd.DataFrame(rows).drop_duplicates(subset=["ric", "year"]).reset_index(drop=True)


def _parse_remaining(ws: Any) -> Dict[str, Dict[str, Any]]:
    rows = list(ws.iter_rows(values_only=True))
    header = rows[0]
    ret_cols: Dict[int, int] = {}
    for idx, col_name in enumerate(header):
        if col_name and "Total Return" in str(col_name):
            match = re.findall(r"(20\d{2})-\d{2}-\d{2}", str(col_name))
            if match:
                ret_cols[int(match[-1])] = idx

    out: Dict[str, Dict[str, Any]] = {}
    for r in rows[1:]:
        if not r[0]:
            continue
        ric = str(r[0]).strip()
        returns = {yr: _to_float(r[idx]) * 100.0 for yr, idx in ret_cols.items()}
        out[ric] = {
            "company_name": str(r[1]).strip() if r[1] else "",
            "trbc_sector": str(r[7]).strip() if r[7] else None,
            "founded_year": _to_float(r[8]),
            "returns": returns,
        }
    return out


def _parse_merged(
    ws: Any, remaining: Dict[str, Dict[str, Any]], target_years: List[int]
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    rows = list(ws.iter_rows(values_only=True))
    records: List[Dict[str, Any]] = []
    audit: List[Dict[str, Any]] = []

    for r in rows[3:]:
        if not r[0]:
            continue
        ric = str(r[0]).strip()
        name = str(r[1]).strip() if r[1] else ""
        rem = remaining.get(ric, {})

        # Build {metric: {year: value}} using paired Financial Period Absolute columns
        per_metric: Dict[str, Dict[int, float]] = {m: {} for m in MERGED_BLOCKS}
        for metric, (abs_start, val_start) in MERGED_BLOCKS.items():
            for offset in range(8):
                yr = _parse_fy(r[abs_start + offset])
                if yr is not None:
                    val = _to_float(r[val_start + offset])
                    if metric in ("roa", "roe") and not np.isnan(val):
                        val *= 100.0
                    per_metric[metric][yr] = val

        # Revenue aligns with Total Assets FY window
        rev_map: Dict[int, float] = {}
        for offset in range(8):
            yr = _parse_fy(r[REVENUE_FY_ABS_FALLBACK_START + offset])
            if yr is not None:
                rev_map[yr] = _to_float(r[REVENUE_VALUE_START + offset])
        per_metric["revenue"] = rev_map

        if all(len(v) == 0 for v in per_metric.values()):
            audit.append({
                "ric": ric,
                "company_name": name,
                "issue": "all_esg_and_financials_missing_in_merged",
                "action": "kept_only_remaining_metadata_drops_from_regressions",
            })

        for yr in target_years:
            records.append({
                "ric": ric,
                "company_name": name,
                "year": yr,
                "esg": per_metric["esg"].get(yr, np.nan),
                "env": per_metric["env"].get(yr, np.nan),
                "soc": per_metric["soc"].get(yr, np.nan),
                "gov": per_metric["gov"].get(yr, np.nan),
                "roa": per_metric["roa"].get(yr, np.nan),
                "roe": per_metric["roe"].get(yr, np.nan),
                "total_assets": per_metric["total_assets"].get(yr, np.nan),
                "total_debt": per_metric["total_debt"].get(yr, np.nan),
                "revenue": per_metric["revenue"].get(yr, np.nan),
                "stock_return": rem.get("returns", {}).get(yr, np.nan),
                "trbc_sector": rem.get("trbc_sector"),
                "founded_year": rem.get("founded_year", np.nan),
                "source": "merged",
            })
    return pd.DataFrame(records), audit


def _normalize_missing_header(col: Any) -> Tuple[str | None, int | None]:
    if col is None:
        return None, None
    s = re.sub(r"\s+", " ", str(col).strip().upper())
    if s in ("RIC", "COMPANY NAME", "INDUSTRY SECTOR", "FOUNDED YEAR"):
        return s, None
    m = re.match(r"^(ESG|ENV|ENVIR|ENVIRON|ROA|ROE|TOTAL ASSETS|TOTAL DEBT|TOTAL REVENUE|STOCK RETURN|SOCIAL|GOVERNANCE)\s*(\d{4})$", s)
    if not m:
        return None, None
    prefix, yr = m.group(1), int(m.group(2))
    mapping = {
        "ESG": "esg",
        "ENV": "env",
        "ENVIR": "env",
        "ENVIRON": "env",
        "ROA": "roa",
        "ROE": "roe",
        "TOTAL ASSETS": "total_assets",
        "TOTAL DEBT": "total_debt",
        "TOTAL REVENUE": "revenue",
        "STOCK RETURN": "stock_return",
        "SOCIAL": "soc",
        "GOVERNANCE": "gov",
    }
    return mapping[prefix], yr


def _parse_missing_sheet(
    ws: Any, existing_rics: set[str], target_years: List[int]
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    rows = list(ws.iter_rows(values_only=True))
    headers = [_normalize_missing_header(c) for c in rows[0]]
    records: List[Dict[str, Any]] = []
    audit: List[Dict[str, Any]] = []

    for r in rows[1:]:
        if not r[0]:
            continue
        ric = str(r[0]).strip()
        name = str(r[1]).strip() if r[1] else ""
        if ric in existing_rics:
            audit.append({
                "ric": ric,
                "company_name": name,
                "issue": "duplicate_ric_in_missing_sheet",
                "action": "deduplicated_kept_merged_sheet",
            })
            continue

        by_metric: Dict[str, Dict[int, float]] = {
            k: {} for k in ("esg", "env", "soc", "gov", "roa", "roe", "total_assets", "total_debt", "revenue", "stock_return")
        }
        sector = None
        founded = np.nan
        for idx, (key, yr) in enumerate(headers):
            if key is None or idx >= len(r):
                continue
            if key == "INDUSTRY SECTOR":
                sector = str(r[idx]).strip() if r[idx] not in (None, "", "NULL") else None
            elif key == "FOUNDED YEAR":
                founded = _to_float(r[idx])
            elif yr is not None and key in by_metric:
                by_metric[key][yr] = _to_float(r[idx])

        for yr in target_years:
            records.append({
                "ric": ric,
                "company_name": name,
                "year": yr,
                "esg": by_metric["esg"].get(yr, np.nan),
                "env": by_metric["env"].get(yr, np.nan),
                "soc": by_metric["soc"].get(yr, np.nan),
                "gov": by_metric["gov"].get(yr, np.nan),
                "roa": by_metric["roa"].get(yr, np.nan),
                "roe": by_metric["roe"].get(yr, np.nan),
                "total_assets": by_metric["total_assets"].get(yr, np.nan),
                "total_debt": by_metric["total_debt"].get(yr, np.nan),
                "revenue": by_metric["revenue"].get(yr, np.nan),
                "stock_return": by_metric["stock_return"].get(yr, np.nan),
                "trbc_sector": sector,
                "founded_year": founded,
                "source": "missing_sheet",
            })
    return pd.DataFrame(records), audit


def load_and_harmonize(
    excel_path: Path, years: List[int] | None = None
) -> IngestedData:
    """Load, align fiscal periods, harmonize units to percentage points, and deduplicate."""
    target_years = years or [2018, 2019, 2020, 2021, 2022, 2023]
    wb = openpyxl.load_workbook(excel_path, read_only=True, data_only=True)
    missing_sheets = REQUIRED_SHEETS - set(wb.sheetnames)
    if missing_sheets:
        raise ValueError(f"Workbook missing required sheets: {sorted(missing_sheets)}")

    membership = _parse_membership(wb["HISTORICAL MEMBERSHIP"])
    remaining = _parse_remaining(wb["FTSE100 REMAINING VARIABLES"])
    merged_df, audit_merged = _parse_merged(wb["FTSE100 ESG MERGED DATA"], remaining, target_years)
    existing_rics = set(merged_df["ric"].unique())
    missing_df, audit_missing = _parse_missing_sheet(wb["MISSING COMPANY DATA"], existing_rics, target_years)

    firm_years = pd.concat([merged_df, missing_df], ignore_index=True)
    firm_years = firm_years.sort_values(["ric", "year"]).reset_index(drop=True)
    audit_log = pd.DataFrame(audit_merged + audit_missing)
    return IngestedData(membership=membership, firm_years=firm_years, audit_log=audit_log)
```

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_ingest.py -v`
Expected: `1 passed`.

```bash
git add src/ingest.py tests/test_ingest.py
git commit -m "feat: add multi-sheet Excel ingestion with dynamic FY and unit harmonization"
```

---

### Task 3: Panel Construction, Controls, Lags & Winsorization

**Files:**
- Create: `src/panel.py`
- Create: `tests/test_panel.py`

**Interfaces:**
- Consumes: `IngestedData` from `src.ingest` and `PipelineConfig` from `src.config`.
- Produces:
  - `PanelBundle(strict_panel: pd.DataFrame, ever_member_panel: pd.DataFrame)`
  - `build_panels(data: IngestedData, sample_years: list[int], winsor_lower: float = 0.01, winsor_upper: float = 0.99) -> PanelBundle`
  - Key columns added: `firm_size`, `leverage`, `firm_age`, `revenue_growth`, `esg_lag1`, `env_lag1`, `soc_lag1`, `gov_lag1`, `is_financial`, plus raw `*_raw` backups for winsorized columns (`roa`, `roe`, `stock_return`, `leverage`, `revenue_growth`).

- [ ] **Step 1: Write the failing test in `tests/test_panel.py`**

```python
import numpy as np
import pandas as pd
import pytest
from src.ingest import IngestedData
from src.panel import build_panels


def test_panel_computes_lags_and_negative_rev_growth_before_membership_filter() -> None:
    membership = pd.DataFrame([
        {"ric": "F1.L", "company_name": "F1", "year": 2020},
        {"ric": "F2.L", "company_name": "F2", "year": 2019},
        {"ric": "F2.L", "company_name": "F2", "year": 2020},
    ])
    firm_years = pd.DataFrame([
        # F1 joined FTSE 100 in 2020, but 2019 data exists for lag and growth
        {"ric": "F1.L", "company_name": "F1", "year": 2019, "esg": 60.0, "env": 50.0, "soc": 60.0, "gov": 70.0,
         "roa": 5.0, "roe": 10.0, "total_assets": 1000.0, "total_debt": 200.0, "revenue": -100.0,
         "stock_return": 10.0, "trbc_sector": "Financials", "founded_year": 2000.0, "source": "merged"},
        {"ric": "F1.L", "company_name": "F1", "year": 2020, "esg": 65.0, "env": 55.0, "soc": 65.0, "gov": 75.0,
         "roa": 6.0, "roe": 12.0, "total_assets": 1200.0, "total_debt": 300.0, "revenue": 50.0,
         "stock_return": 15.0, "trbc_sector": "Financials", "founded_year": 2000.0, "source": "merged"},
        # F2 member in 2019 & 2020
        {"ric": "F2.L", "company_name": "F2", "year": 2019, "esg": 70.0, "env": 70.0, "soc": 70.0, "gov": 70.0,
         "roa": 8.0, "roe": 16.0, "total_assets": 2000.0, "total_debt": 400.0, "revenue": 500.0,
         "stock_return": 20.0, "trbc_sector": "Industrials", "founded_year": 1990.0, "source": "merged"},
        {"ric": "F2.L", "company_name": "F2", "year": 2020, "esg": 72.0, "env": 72.0, "soc": 72.0, "gov": 72.0,
         "roa": 9.0, "roe": 18.0, "total_assets": 2200.0, "total_debt": 440.0, "revenue": 550.0,
         "stock_return": 25.0, "trbc_sector": "Industrials", "founded_year": 1990.0, "source": "merged"},
    ])
    bundle = build_panels(
        IngestedData(membership=membership, firm_years=firm_years, audit_log=pd.DataFrame()),
        sample_years=[2019, 2020],
        winsor_lower=0.0,
        winsor_upper=1.0,
    )
    assert len(bundle.strict_panel) == 3
    assert len(bundle.ever_member_panel) == 4

    f1_2020 = bundle.strict_panel.query("ric == 'F1.L' and year == 2020").iloc[0]
    assert f1_2020["esg_lag1"] == pytest.approx(60.0)
    # (-100 -> +50): (50 - (-100)) / abs(-100) = +1.50
    assert f1_2020["revenue_growth"] == pytest.approx(1.50)
    assert f1_2020["firm_size"] == pytest.approx(np.log(1200.0))
    assert f1_2020["leverage"] == pytest.approx(0.25)
    assert f1_2020["firm_age"] == pytest.approx(20.0)
    assert bool(f1_2020["is_financial"]) is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_panel.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.panel'`.

- [ ] **Step 3: Implement `src/panel.py`**

```python
from dataclasses import dataclass
from typing import List
import numpy as np
import pandas as pd
from src.ingest import IngestedData


WINSOR_COLS = ["roa", "roe", "stock_return", "leverage", "revenue_growth"]


@dataclass(frozen=True)
class PanelBundle:
    """Strict FTSE 100 constituent panel and Ever-Member sensitivity panel."""

    strict_panel: pd.DataFrame
    ever_member_panel: pd.DataFrame


def _winsorize_series(s: pd.Series, lower: float, upper: float) -> pd.Series:
    valid = s.dropna()
    if valid.empty or (lower <= 0.0 and upper >= 1.0):
        return s.copy()
    lo_val = valid.quantile(lower)
    hi_val = valid.quantile(upper)
    return s.clip(lower=lo_val, upper=hi_val)


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["ric", "year"]).copy()
    out["firm_size"] = np.where(out["total_assets"] > 0, np.log(out["total_assets"]), np.nan)
    out["leverage"] = np.where(out["total_assets"] > 0, out["total_debt"] / out["total_assets"], np.nan)
    out["firm_age"] = np.where(
        out["founded_year"].notna(), out["year"] - out["founded_year"], np.nan
    )
    out.loc[out["firm_age"] < 0, "firm_age"] = np.nan

    grp = out.groupby("ric", sort=False)
    prev_rev = grp["revenue"].shift(1)
    prev_yr = grp["year"].shift(1)
    consecutive = (out["year"] - prev_yr) == 1

    out["revenue_growth"] = np.where(
        consecutive & prev_rev.notna() & (prev_rev.abs() > 0) & out["revenue"].notna(),
        (out["revenue"] - prev_rev) / prev_rev.abs(),
        np.nan,
    )
    for col in ("esg", "env", "soc", "gov"):
        lag_val = grp[col].shift(1)
        out[f"{col}_lag1"] = np.where(consecutive, lag_val, np.nan)

    out["is_financial"] = out["trbc_sector"] == "Financials"
    return out


def _apply_winsorization(df: pd.DataFrame, lower: float, upper: float) -> pd.DataFrame:
    out = df.copy()
    for col in WINSOR_COLS:
        out[f"{col}_raw"] = out[col]
        out[col] = _winsorize_series(out[col], lower, upper)
    return out


def build_panels(
    data: IngestedData,
    sample_years: List[int],
    winsor_lower: float = 0.01,
    winsor_upper: float = 0.99,
) -> PanelBundle:
    """Construct analysis-ready strict and ever-member panels."""
    enriched = _prepare_features(data.firm_years)
    in_window = enriched[enriched["year"].isin(sample_years)].copy()

    ever_rics = set(data.membership["ric"].unique())
    ever_member = in_window[in_window["ric"].isin(ever_rics)].copy()
    ever_member = _apply_winsorization(ever_member, winsor_lower, winsor_upper)

    mem_keys = data.membership[["ric", "year"]].drop_duplicates()
    strict = in_window.merge(mem_keys, on=["ric", "year"], how="inner")
    strict = _apply_winsorization(strict, winsor_lower, winsor_upper)

    return PanelBundle(
        strict_panel=strict.sort_values(["ric", "year"]).reset_index(drop=True),
        ever_member_panel=ever_member.sort_values(["ric", "year"]).reset_index(drop=True),
    )
```

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_panel.py -v`
Expected: `1 passed`.

```bash
git add src/panel.py tests/test_panel.py
git commit -m "feat: build strict and ever-member panels with pre-filter lags and winsorization"
```

---

### Task 4: Descriptive Statistics, Correlations, VIF & Hausman/Mundlak Diagnostics

**Files:**
- Create: `src/diagnostics.py`
- Create: `tests/test_diagnostics.py`

**Interfaces:**
- Consumes: `pd.DataFrame` panel from `src.panel`.
- Produces:
  - `compute_descriptives(df: pd.DataFrame, vars_list: list[str]) -> pd.DataFrame`
  - `compute_correlations(df: pd.DataFrame, vars_list: list[str], method: str = "pearson") -> pd.DataFrame`
  - `compute_vif(df: pd.DataFrame, predictors: list[str]) -> pd.DataFrame`
  - `should_split_pillars(vif_df: pd.DataFrame, threshold: float = 5.0) -> bool`
  - `run_hausman_test(fe_res, re_res) -> dict[str, float | str]`
  - `run_mundlak_test(df: pd.DataFrame, dep_var: str, exog_vars: list[str]) -> dict[str, float | str]`

- [ ] **Step 1: Write the failing test in `tests/test_diagnostics.py`**

```python
import numpy as np
import pandas as pd
from src.diagnostics import (
    compute_descriptives,
    compute_vif,
    should_split_pillars,
    run_mundlak_test,
)


def test_vif_flags_collinear_pillars_above_threshold() -> None:
    rng = np.random.default_rng(42)
    n = 120
    base = rng.normal(60, 10, n)
    df = pd.DataFrame({
        "env": base + rng.normal(0, 0.3, n),
        "soc": base + rng.normal(0, 0.3, n),
        "gov": rng.normal(55, 8, n),
        "firm_size": rng.normal(22, 1.5, n),
        "leverage": rng.uniform(0.1, 0.5, n),
    })
    vif_df = compute_vif(df, ["env", "soc", "gov", "firm_size", "leverage"])
    assert should_split_pillars(vif_df, threshold=5.0) is True

    desc = compute_descriptives(df, ["env", "gov"])
    assert list(desc.index) == ["env", "gov"]
    assert desc.loc["env", "count"] == n


def test_mundlak_test_returns_valid_p_value() -> None:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(30):
        alpha = rng.normal(0, 2)
        for t in range(2019, 2024):
            x = alpha + rng.normal(0, 1)
            y = 2.0 * x + alpha + rng.normal(0, 0.5)
            rows.append({"ric": f"F{i}", "year": t, "roa": y, "esg": x, "firm_size": 20.0 + i * 0.1})
    df = pd.DataFrame(rows)
    res = run_mundlak_test(df, "roa", ["esg", "firm_size"])
    assert 0.0 <= res["p_value"] <= 1.0
    assert res["recommended"] in ("FE", "RE")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_diagnostics.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.diagnostics'`.

- [ ] **Step 3: Implement `src/diagnostics.py`**

```python
from typing import Dict, List
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from linearmodels.panel import PanelOLS


def compute_descriptives(df: pd.DataFrame, vars_list: List[str]) -> pd.DataFrame:
    """Compute N, mean, std, min, p25, median, p75, max for selected variables."""
    rows = []
    for col in vars_list:
        s = df[col].dropna()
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
    return df[vars_list].corr(method=method)


def compute_vif(df: pd.DataFrame, predictors: List[str]) -> pd.DataFrame:
    """Compute Variance Inflation Factor for a set of predictors."""
    clean = df[predictors].dropna()
    X = sm.add_constant(clean.astype(float))
    rows = []
    for i, col in enumerate(X.columns):
        if col == "const":
            continue
        rows.append({"variable": col, "vif": float(variance_inflation_factor(X.values, i))})
    return pd.DataFrame(rows)


def should_split_pillars(vif_df: pd.DataFrame, threshold: float = 5.0) -> bool:
    """Return True if any E, S, or G pillar VIF exceeds threshold."""
    pillar_rows = vif_df[vif_df["variable"].isin(["env", "soc", "gov"])]
    return bool((pillar_rows["vif"] > threshold).any())


def run_hausman_test(fe_res, re_res) -> Dict[str, float | str]:
    """Classical Hausman (1978) test comparing common FE and RE slope coefficients."""
    common = [c for c in fe_res.params.index if c in re_res.params.index and c != "const"]
    if not common:
        return {"statistic": np.nan, "df": 0, "p_value": np.nan, "recommended": "FE", "status": "no_common_vars"}
    b_fe = fe_res.params[common]
    b_re = re_res.params[common]
    diff = (b_fe - b_re).values
    v_diff = (fe_res.cov.loc[common, common] - re_res.cov.loc[common, common]).values
    try:
        eigvals = np.linalg.eigvalsh(v_diff)
        if np.any(eigvals <= 1e-10):
            return {"statistic": np.nan, "df": len(common), "p_value": np.nan, "recommended": "MUNDLAK", "status": "non_pd_cov"}
        stat = float(diff.T @ np.linalg.inv(v_diff) @ diff)
        p_val = float(1.0 - stats.chi2.cdf(stat, df=len(common)))
        return {
            "statistic": stat,
            "df": len(common),
            "p_value": p_val,
            "recommended": "FE" if p_val < 0.05 else "RE",
            "status": "ok",
        }
    except np.linalg.LinAlgError:
        return {"statistic": np.nan, "df": len(common), "p_value": np.nan, "recommended": "MUNDLAK", "status": "singular"}


def run_mundlak_test(
    df: pd.DataFrame, dep_var: str, exog_vars: List[str]
) -> Dict[str, float | str]:
    """Cluster-robust Mundlak (1978) auxiliary regression test for FE vs RE."""
    cols = ["ric", "year", dep_var] + exog_vars
    clean = df[cols].dropna().copy()
    if clean.empty:
        return {"statistic": np.nan, "df": 0, "p_value": np.nan, "recommended": "FE", "status": "empty"}

    means_cols = []
    for col in exog_vars:
        m_col = f"mean_{col}"
        clean[m_col] = clean.groupby("ric")[col].transform("mean")
        if clean[m_col].std() > 1e-10:
            means_cols.append(m_col)

    if not means_cols:
        return {"statistic": np.nan, "df": 0, "p_value": np.nan, "recommended": "RE", "status": "no_varying_means"}

    panel = clean.set_index(["ric", "year"])
    exog = sm.add_constant(panel[exog_vars + means_cols])
    res = PanelOLS(panel[dep_var], exog, entity_effects=False, time_effects=True, drop_absorbed=True).fit(
        cov_type="clustered", cluster_entity=True
    )
    present_means = [m for m in means_cols if m in res.params.index]
    b_m = res.params[present_means].values
    v_m = res.cov.loc[present_means, present_means].values
    stat = float(b_m.T @ np.linalg.pinv(v_m) @ b_m)
    p_val = float(1.0 - stats.chi2.cdf(stat, df=len(present_means)))
    return {
        "statistic": stat,
        "df": len(present_means),
        "p_value": p_val,
        "recommended": "FE" if p_val < 0.05 else "RE",
        "status": "ok",
    }
```

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_diagnostics.py -v`
Expected: `2 passed`.

```bash
git add src/diagnostics.py tests/test_diagnostics.py
git commit -m "feat: add descriptives, VIF threshold check, Hausman and Mundlak diagnostics"
```

---

### Task 5: Primary RQ1/RQ2 & Secondary H3 Panel Regressions

**Files:**
- Create: `src/models.py`
- Create: `tests/test_models.py`

**Interfaces:**
- Consumes: `strict_panel: pd.DataFrame` from `src.panel`, `vif_threshold: float`, `min_sector_firms_for_fe: int`.
- Produces:
  - `fit_fe_and_re(df: pd.DataFrame, dep_var: str, exog_vars: list[str]) -> dict`
  - `run_primary_models(df: pd.DataFrame) -> dict[str, pd.DataFrame]` (RQ1 `roa`, `roe` & RQ2 `stock_return` FE/RE + Hausman/Mundlak choices)
  - `run_pillar_models(df: pd.DataFrame, vif_threshold: float = 5.0) -> tuple[pd.DataFrame, pd.DataFrame]` (VIF table + per-pillar & optional joint regression results)
  - `run_sector_models(df: pd.DataFrame, min_sector_firms: int = 10) -> dict[str, pd.DataFrame]` (Financials vs. Non-Financials, `ESG × Sector` interaction RE/Pooled models, and split-sample sector regressions with small-`N` flags)

- [ ] **Step 1: Write the failing test in `tests/test_models.py`**

```python
import numpy as np
import pandas as pd
from src.models import run_primary_models, run_pillar_models, run_sector_models


def _synthetic_panel(n_firms: int = 24) -> pd.DataFrame:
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
                "ric": f"F{i}.L", "company_name": f"Firm {i}", "year": yr,
                "esg": esg, "env": env, "soc": soc, "gov": gov,
                "roa": roa, "roe": roe, "stock_return": ret,
                "firm_size": size, "leverage": lev, "firm_age": age, "revenue_growth": growth,
                "trbc_sector": sec, "is_financial": sec == "Financials",
            })
    return pd.DataFrame(rows)


def test_primary_pillar_and_sector_models_produce_tidy_tables() -> None:
    df = _synthetic_panel(24)
    primary = run_primary_models(df)
    assert set(primary.keys()) == {"coefficients", "spec_tests"}
    assert set(primary["coefficients"]["dep_var"]) == {"roa", "roe", "stock_return"}

    vif_df, pillar_df = run_pillar_models(df, vif_threshold=5.0)
    assert not vif_df.empty
    assert set(pillar_df["pillar"]).issuperset({"env", "soc", "gov"})

    sector_out = run_sector_models(df, min_sector_firms=10)
    assert set(sector_out.keys()) == {"fin_vs_nonfin", "sector_interactions", "sector_splits"}
    assert set(sector_out["fin_vs_nonfin"]["group"]) == {"Financials", "Non-Financials"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.models'`.

- [ ] **Step 3: Implement `src/models.py`**

```python
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import PanelOLS, RandomEffects
from src.diagnostics import (
    compute_vif,
    run_hausman_test,
    run_mundlak_test,
    should_split_pillars,
)


BASE_CONTROLS = ["firm_size", "leverage", "firm_age", "revenue_growth"]


def _extract_coef_rows(
    res, model_label: str, dep_var: str, estimator: str, extra: Dict | None = None
) -> List[Dict]:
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
    exog_fe = sm.add_constant(panel[fe_vars])
    fe_res = PanelOLS(panel[dep_var], exog_fe, entity_effects=True, time_effects=True, drop_absorbed=True).fit(
        cov_type="clustered", cluster_entity=True
    )

    re_frame = panel[exog_vars].copy()
    if include_sector_dummies and "trbc_sector" in clean.columns and clean["trbc_sector"].nunique() > 1:
        sec_dummies = pd.get_dummies(panel["trbc_sector"], prefix="sec", drop_first=True, dtype=float)
        re_frame = pd.concat([re_frame, sec_dummies], axis=1)
    yr_dummies = pd.get_dummies(panel.index.get_level_values("year"), prefix="yr", drop_first=True, dtype=float)
    yr_dummies.index = panel.index
    exog_re = sm.add_constant(pd.concat([re_frame, yr_dummies], axis=1))
    re_res = RandomEffects(panel[dep_var], exog_re).fit(cov_type="clustered", cluster_entity=True)

    hausman = run_hausman_test(fe_res, re_res)
    mundlak = run_mundlak_test(clean, dep_var, [v for v in exog_vars if v != "firm_age"])
    selected = hausman["recommended"] if hausman["status"] == "ok" else mundlak["recommended"]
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
    return vif_df, pd.DataFrame(coef_rows)


def run_sector_models(
    df: pd.DataFrame, min_sector_firms: int = 10
) -> Dict[str, pd.DataFrame]:
    """Run H3 Financials vs Non-Financials, ESG x Sector interactions, and split-samples."""
    fin_rows: List[Dict] = []
    for label, sub in [("Financials", df[df["is_financial"]]), ("Non-Financials", df[~df["is_financial"]])]:
        for dep in ("roa", "roe", "stock_return"):
            fitted = fit_fe_and_re(sub, dep, ["esg"] + BASE_CONTROLS, include_sector_dummies=False)
            fin_rows.extend(_extract_coef_rows(fitted["fe"], "fin_split", dep, "FE", {"group": label}))
            fin_rows.extend(_extract_coef_rows(fitted["re"], "fin_split", dep, "RE", {"group": label}))

    # Interaction model using Random Effects (retains sector main effects + ESG x Sector)
    inter_rows: List[Dict] = []
    needed = ["ric", "year", "esg", "trbc_sector", "roa", "roe", "stock_return"] + BASE_CONTROLS
    clean = df[needed].dropna().copy()
    sec_dummies = pd.get_dummies(clean["trbc_sector"], prefix="sec", drop_first=True, dtype=float)
    inter_terms = pd.DataFrame(
        {f"esg_x_{c}": clean["esg"] * sec_dummies[c] for c in sec_dummies.columns},
        index=clean.index,
    )
    yr_dummies = pd.get_dummies(clean["year"], prefix="yr", drop_first=True, dtype=float)
    design = pd.concat([clean[["ric", "year", "esg"] + BASE_CONTROLS], sec_dummies, inter_terms, yr_dummies], axis=1)
    for dep in ("roa", "roe", "stock_return"):
        sub = pd.concat([design, clean[[dep]]], axis=1).set_index(["ric", "year"])
        exog = sm.add_constant(sub.drop(columns=[dep]))
        re_res = RandomEffects(sub[dep], exog).fit(cov_type="clustered", cluster_entity=True)
        inter_rows.extend(_extract_coef_rows(re_res, "sector_interaction", dep, "RE"))

    # Per-sector split-sample regressions
    split_rows: List[Dict] = []
    for sec, sub in df.groupby("trbc_sector"):
        n_firms = int(sub["ric"].nunique())
        low_n_flag = n_firms < min_sector_firms
        for dep in ("roa", "roe", "stock_return"):
            sub_clean = sub[["ric", "year", dep, "esg"] + BASE_CONTROLS].dropna()
            if len(sub_clean) < 12 or sub_clean["ric"].nunique() < 3:
                continue
            fitted = fit_fe_and_re(sub_clean, dep, ["esg"] + BASE_CONTROLS, include_sector_dummies=False)
            split_rows.extend(
                _extract_coef_rows(
                    fitted["fe"], "sector_split", dep, "FE",
                    {"sector": sec, "n_firms": n_firms, "low_n_warning": low_n_flag},
                )
            )

    return {
        "fin_vs_nonfin": pd.DataFrame(fin_rows),
        "sector_interactions": pd.DataFrame(inter_rows),
        "sector_splits": pd.DataFrame(split_rows),
    }
```

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_models.py -v`
Expected: `1 passed`.

```bash
git add src/models.py tests/test_models.py
git commit -m "feat: implement RQ1, RQ2, and H3 sector/pillar panel regression models"
```

---

### Task 6: Robustness Checks Suite

**Files:**
- Create: `src/robustness.py`
- Create: `tests/test_robustness.py`

**Interfaces:**
- Consumes: `PanelBundle` from `src.panel`.
- Produces: `run_robustness_suite(bundle: PanelBundle) -> pd.DataFrame` covering:
  1. `lagged_esg_full`: `esg_lag1` across 2019–2023.
  2. `lagged_esg_2020_2023`: `esg_lag1` restricted to 2020–2023 (excludes 2018-ESG gap).
  3. `ever_members`: expanded 125-firm panel.
  4. `non_financials_only`: excluding Financials.
  5. `unwinsorized_raw`: using `*_raw` dependent and control columns.

- [ ] **Step 1: Write the failing test in `tests/test_robustness.py`**

```python
import pandas as pd
from src.panel import PanelBundle
from src.robustness import run_robustness_suite
from tests.test_models import _synthetic_panel


def test_robustness_suite_runs_all_five_checks() -> None:
    df = _synthetic_panel(20)
    df = df.sort_values(["ric", "year"]).copy()
    df["esg_lag1"] = df.groupby("ric")["esg"].shift(1)
    for col in ("roa", "roe", "stock_return", "leverage", "revenue_growth"):
        df[f"{col}_raw"] = df[col]
    bundle = PanelBundle(strict_panel=df, ever_member_panel=df)
    res = run_robustness_suite(bundle)
    assert set(res["check_name"]) == {
        "lagged_esg_full",
        "lagged_esg_2020_2023",
        "ever_members",
        "non_financials_only",
        "unwinsorized_raw",
    }
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_robustness.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.robustness'`.

- [ ] **Step 3: Implement `src/robustness.py`**

```python
from typing import Dict, List
import pandas as pd
from src.models import BASE_CONTROLS, _extract_coef_rows, fit_fe_and_re
from src.panel import PanelBundle


def _run_check(
    df: pd.DataFrame, check_name: str, esg_col: str = "esg"
) -> List[Dict]:
    rows: List[Dict] = []
    for dep in ("roa", "roe", "stock_return"):
        fitted = fit_fe_and_re(df, dep, [esg_col] + BASE_CONTROLS, include_sector_dummies=True)
        rows.extend(_extract_coef_rows(fitted["fe"], check_name, dep, "FE", {"check_name": check_name}))
        rows.extend(_extract_coef_rows(fitted["re"], check_name, dep, "RE", {"check_name": check_name}))
    return rows


def run_robustness_suite(bundle: PanelBundle) -> pd.DataFrame:
    """Run lagged ESG, ever-member, non-financials, and un-winsorized checks."""
    strict = bundle.strict_panel
    all_rows: List[Dict] = []

    all_rows.extend(_run_check(strict, "lagged_esg_full", esg_col="esg_lag1"))
    all_rows.extend(_run_check(strict[strict["year"] >= 2020], "lagged_esg_2020_2023", esg_col="esg_lag1"))
    all_rows.extend(_run_check(bundle.ever_member_panel, "ever_members", esg_col="esg"))
    all_rows.extend(_run_check(strict[~strict["is_financial"]], "non_financials_only", esg_col="esg"))

    raw_df = strict.copy()
    for col in ("roa", "roe", "stock_return", "leverage", "revenue_growth"):
        raw_df[col] = raw_df[f"{col}_raw"]
    all_rows.extend(_run_check(raw_df, "unwinsorized_raw", esg_col="esg"))

    return pd.DataFrame(all_rows)
```

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_robustness.py -v`
Expected: `1 passed`.

```bash
git add src/robustness.py tests/test_robustness.py
git commit -m "feat: add lagged ESG, ever-member, non-financials, and un-winsorized robustness checks"
```

---

### Task 7: Optional CSRHub Cross-Provider Hook

**Files:**
- Create: `src/csrhub.py`
- Create: `tests/test_csrhub.py`

**Interfaces:**
- Consumes: `strict_panel: pd.DataFrame`, `external_dir: Path`, `pattern: str = "csrhub.*"`.
- Produces: `CSRHubResult(status: str, concordance: pd.DataFrame, regressions: pd.DataFrame)` via `run_optional_csrhub_check(panel: pd.DataFrame, external_dir: Path, pattern: str = "csrhub.*") -> CSRHubResult`.
- Expected external schema (flexible column normalization): `ric`, `year`, `csrhub_esg`.

- [ ] **Step 1: Write the failing test in `tests/test_csrhub.py`**

```python
from pathlib import Path
from src.csrhub import run_optional_csrhub_check
from tests.test_models import _synthetic_panel


def test_csrhub_skips_cleanly_when_absent(tmp_path: Path) -> None:
    df = _synthetic_panel(12)
    res = run_optional_csrhub_check(df, tmp_path)
    assert res.status == "skipped_no_file"
    assert res.concordance.empty
    assert res.regressions.empty


def test_csrhub_runs_concordance_and_regressions_when_present(tmp_path: Path) -> None:
    df = _synthetic_panel(15)
    csrhub_df = df[["ric", "year"]].copy()
    csrhub_df["csrhub_esg"] = df["esg"] * 0.9 + 5.0
    csrhub_df.to_csv(tmp_path / "csrhub.csv", index=False)

    res = run_optional_csrhub_check(df, tmp_path)
    assert res.status == "completed"
    assert res.concordance.loc[0, "pearson_r"] > 0.99
    assert not res.regressions.empty
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_csrhub.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.csrhub'`.

- [ ] **Step 3: Implement `src/csrhub.py`**

```python
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
from scipy import stats
from src.models import BASE_CONTROLS, _extract_coef_rows, fit_fe_and_re


@dataclass(frozen=True)
class CSRHubResult:
    """Result of optional CSRHub cross-provider validation."""

    status: str
    concordance: pd.DataFrame
    regressions: pd.DataFrame


def _load_csrhub_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    required = {"ric", "year", "csrhub_esg"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"CSRHub file {path.name} must contain columns {sorted(required)}")
    df["ric"] = df["ric"].astype(str).str.strip()
    df["year"] = df["year"].astype(int)
    df["csrhub_esg"] = pd.to_numeric(df["csrhub_esg"], errors="coerce")
    return df[["ric", "year", "csrhub_esg"]]


def run_optional_csrhub_check(
    panel: pd.DataFrame, external_dir: Path, pattern: str = "csrhub.*"
) -> CSRHubResult:
    """Skip cleanly if no CSRHub file exists; otherwise run divergence + RQ1/RQ2 checks."""
    matches = sorted(p for p in external_dir.glob(pattern) if p.suffix.lower() in (".csv", ".xlsx", ".xls"))
    if not matches:
        return CSRHubResult(status="skipped_no_file", concordance=pd.DataFrame(), regressions=pd.DataFrame())

    ext_df = _load_csrhub_file(matches[0])
    merged = panel.merge(ext_df, on=["ric", "year"], how="inner")
    valid = merged[["esg", "csrhub_esg"]].dropna()
    pearson_r, pearson_p = stats.pearsonr(valid["esg"], valid["csrhub_esg"])
    spearman_r, spearman_p = stats.spearmanr(valid["esg"], valid["csrhub_esg"])

    concordance = pd.DataFrame([{
        "file": matches[0].name,
        "n_matched": int(len(valid)),
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_rho": float(spearman_r),
        "spearman_p": float(spearman_p),
    }])

    reg_rows = []
    for dep in ("roa", "roe", "stock_return"):
        fitted = fit_fe_and_re(merged, dep, ["csrhub_esg"] + BASE_CONTROLS, include_sector_dummies=True)
        reg_rows.extend(_extract_coef_rows(fitted["fe"], "csrhub_crosscheck", dep, "FE"))
        reg_rows.extend(_extract_coef_rows(fitted["re"], "csrhub_crosscheck", dep, "RE"))

    return CSRHubResult(status="completed", concordance=concordance, regressions=pd.DataFrame(reg_rows))
```

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_csrhub.py -v`
Expected: `2 passed`.

```bash
git add src/csrhub.py tests/test_csrhub.py
git commit -m "feat: add optional drop-in CSRHub cross-provider validation hook"
```

---

### Task 8: Publication Tables & Matplotlib/Seaborn Figures

**Files:**
- Create: `src/visualize.py`
- Create: `tests/test_visualize.py`

**Interfaces:**
- Consumes: `strict_panel`, `corr_df`, `primary_coefs`, `pillar_coefs`, `fin_vs_nonfin`, `figures_dir: Path`.
- Produces: `generate_figures(...) -> list[Path]` writing high-DPI PNG charts (`esg_distribution_by_sector.png`, `correlation_heatmap.png`, `esg_vs_cfp_trends.png`, `pillar_coefficients.png`).

- [ ] **Step 1: Write the failing test in `tests/test_visualize.py`**

```python
from pathlib import Path
from src.diagnostics import compute_correlations
from src.models import run_pillar_models, run_primary_models
from src.visualize import generate_figures
from tests.test_models import _synthetic_panel


def test_generate_figures_creates_all_png_files(tmp_path: Path) -> None:
    df = _synthetic_panel(18)
    corr = compute_correlations(df, ["esg", "env", "soc", "gov", "roa", "roe", "stock_return"])
    primary = run_primary_models(df)
    _, pillars = run_pillar_models(df)

    paths = generate_figures(df, corr, primary["coefficients"], pillars, tmp_path)
    assert len(paths) == 4
    for p in paths:
        assert p.exists() and p.stat().st_size > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_visualize.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.visualize'`.

- [ ] **Step 3: Implement `src/visualize.py`**

```python
from pathlib import Path
from typing import List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def generate_figures(
    panel: pd.DataFrame,
    corr_df: pd.DataFrame,
    primary_coefs: pd.DataFrame,
    pillar_coefs: pd.DataFrame,
    figures_dir: Path,
) -> List[Path]:
    """Generate dissertation-ready diagnostic and regression figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")
    saved: List[Path] = []

    # 1. ESG distribution by TRBC Sector
    fig, ax = plt.subplots(figsize=(10, 5))
    order = panel.groupby("trbc_sector")["esg"].median().sort_values(ascending=False).index
    sns.boxplot(data=panel, x="trbc_sector", y="esg", order=order, ax=ax)
    ax.set_title("FTSE 100 ESG Score Distribution by TRBC Sector (2019–2023)")
    ax.set_xlabel("TRBC Economic Sector")
    ax.set_ylabel("ESG Score (0–100)")
    ax.tick_params(axis="x", rotation=30)
    p1 = figures_dir / "esg_distribution_by_sector.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved.append(p1)

    # 2. Correlation heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Pearson Correlation Matrix")
    p2 = figures_dir / "correlation_heatmap.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    saved.append(p2)

    # 3. Annual mean ESG vs ROA / Stock Return trends
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    yearly = panel.groupby("year")[["esg", "roa", "stock_return"]].mean().reset_index()
    axes[0].plot(yearly["year"], yearly["roa"], marker="o", label="Mean ROA (%)")
    axes[0].set_title("Mean ROA Over Time (2019–2023)")
    axes[0].set_ylabel("ROA (%)")
    axes[1].plot(yearly["year"], yearly["stock_return"], marker="s", color="tab:green", label="Mean Stock Return (%)")
    axes[1].set_title("Mean Annual Stock Return Over Time (2019–2023)")
    axes[1].set_ylabel("Total Return (%)")
    p3 = figures_dir / "esg_vs_cfp_trends.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved.append(p3)

    # 4. E/S/G Pillar FE coefficients comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    sub = pillar_coefs[
        (pillar_coefs["estimator"] == "FE") & (pillar_coefs["variable"].isin(["env", "soc", "gov"]))
    ].copy()
    if not sub.empty:
        sns.barplot(data=sub, x="dep_var", y="coef", hue="variable", ax=ax)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Fixed-Effects Pillar Coefficients Across Accounting & Market Outcomes")
    ax.set_xlabel("Dependent Variable")
    ax.set_ylabel("Coefficient (pp per 1-point pillar increase)")
    p4 = figures_dir / "pillar_coefficients.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    saved.append(p4)

    return saved
```

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_visualize.py -v`
Expected: `1 passed`.

```bash
git add src/visualize.py tests/test_visualize.py
git commit -m "feat: add matplotlib/seaborn figures for sector ESG, correlations, trends, and pillars"
```

---

### Task 9: End-to-End Orchestrator, Real-Data Execution & Verification

**Files:**
- Create: `src/run_all.py`
- Create: `tests/test_integration.py`

**Interfaces:**
- Consumes: `PipelineConfig` from `config.yaml`.
- Produces: `run_pipeline(config_path: Path | str = "config.yaml") -> dict`, writing cleaned CSVs to `data/processed/`, regression/diagnostic CSVs + `all_results.xlsx` to `outputs/tables/`, and PNGs to `outputs/figures/`.

- [ ] **Step 1: Write the failing test in `tests/test_integration.py`**

```python
from pathlib import Path
from src.run_all import run_pipeline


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
    assert summary["csrhub_status"] == "skipped_no_file"
    assert (tmp_path / "outputs/tables/all_results.xlsx").exists()
    assert (tmp_path / "outputs/figures/pillar_coefficients.png").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_integration.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.run_all'`.

- [ ] **Step 3: Implement `src/run_all.py`**

```python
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
    "esg", "env", "soc", "gov", "roa", "roe", "stock_return",
    "firm_size", "leverage", "firm_age", "revenue_growth",
]


def run_pipeline(config_path: Path | str = "config.yaml") -> Dict:
    """Execute full FTSE 100 ESG-CFP pipeline and export tables & figures."""
    cfg = load_config(config_path)
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    cfg.external_dir.mkdir(parents=True, exist_ok=True)
    cfg.outputs_tables_dir.mkdir(parents=True, exist_ok=True)
    cfg.outputs_figures_dir.mkdir(parents=True, exist_ok=True)

    all_years = [cfg.history_start_year] + cfg.sample_years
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
        "csrhub_concordance": csrhub_res.concordance,
        "csrhub_regressions": csrhub_res.regressions,
    }

    for name, tbl in tables.items():
        tbl.to_csv(cfg.outputs_tables_dir / f"{name}.csv", index=False)

    with pd.ExcelWriter(cfg.outputs_tables_dir / "all_results.xlsx", engine="openpyxl") as writer:
        for name, tbl in tables.items():
            tbl.to_excel(writer, sheet_name=name[:31], index=False)

    figs = generate_figures(strict, corr_pearson, primary["coefficients"], pillar_coefs, cfg.outputs_figures_dir)
    return {
        "strict_rows": len(strict),
        "ever_member_rows": len(bundle.ever_member_panel),
        "csrhub_status": csrhub_res.status,
        "figures": [str(f) for f in figs],
    }


if __name__ == "__main__":
    result = run_pipeline()
    print(result)
```

- [ ] **Step 4: Run full test suite & execute pipeline on real workbook**

Run: `pytest -v`
Expected: All tests across `test_config.py`, `test_ingest.py`, `test_panel.py`, `test_diagnostics.py`, `test_models.py`, `test_robustness.py`, `test_csrhub.py`, `test_visualize.py`, `test_integration.py` PASS.

Run: `python -m src.run_all`
Expected: Prints summary dict with `strict_rows: 498`, `csrhub_status: 'skipped_no_file'`, and writes `outputs/tables/all_results.xlsx` plus 4 PNG figures.

- [ ] **Step 5: Commit**

```bash
git add src/run_all.py tests/test_integration.py
git commit -m "feat: add end-to-end pipeline orchestrator and real-workbook integration test"
```
