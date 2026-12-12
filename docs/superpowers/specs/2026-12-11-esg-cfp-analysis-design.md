# FTSE 100 ESG & Corporate Financial Performance (CFP) Analysis — Design Specification

**Date:** 2026-12-11
**Project:** BUSI1783 Research Project (Tessa Shyjan, Student ID: 0015262235)
**Workspace:** `D:\Tessa Project`
**Source Proposal:** `D:\sulu\ESG_Research_Proposal TESSA SHYJAN.pdf`
**Source Dataset:** `D:\sulu\FTSE100 DATA CLEANING.xlsx`

---

## 1. Goal & Scope

Build a reproducible, modular Python econometric pipeline to test the relationship between Environmental, Social, and Governance (ESG) performance and Corporate Financial Performance (CFP) across FTSE 100 firms over **2019–2023**, directly implementing the BUSI1783 research proposal:

- **RQ1 (Accounting Performance):** Relationship between overall ESG score and Return on Assets (`ROA`) and Return on Equity (`ROE`), controlling for firm size, leverage, firm age, revenue growth, and industry sector.
- **RQ2 (Market Performance):** Relationship between overall ESG score and annual total stock return (`stock_return`), using the same controls.
- **Secondary Analysis (H3 — Sector & Pillar Disaggregation):** Whether the ESG–CFP relationship varies by TRBC industry sector (via sector interaction terms, Financials vs. Non-Financials comparison, and split-sample regressions) and whether the Governance (`G`) pillar maintains a stronger association than Environmental (`E`) or Social (`S`) once industry and controls are accounted for.
- **Robustness Checks:** 1-year lagged ESG (`ESG_{t-1}`), "Ever-Member" expanded panel sensitivity, Financials-excluded subsample, un-winsorized sensitivity, and an **optional drop-in CSRHub cross-check** (`src/csrhub.py`) that skips cleanly when absent and executes automatically when an external file is supplied.

---

## 2. Architecture Overview

Modular Python package (`src/`) with strict separation of responsibilities, automated `pytest` verification, config-driven paths/parameters, and an audit-trail methodology log (`docs/METHODOLOGY_DECISIONS.md`):

```text
D:\Tessa Project\
├── config.yaml                          # Input path, sample years, winsorization cutoffs, VIF threshold, CSRHub path
├── requirements.txt                     # pandas, numpy, openpyxl, statsmodels, linearmodels, scipy, matplotlib, seaborn, pytest, pyyaml
├── data/
│   ├── external/                        # Optional drop-in folder for CSRHub CSV/XLSX
│   └── processed/                       # Cleaned long panel, audit logs, missingness report
├── docs/
│   ├── METHODOLOGY_DECISIONS.md         # Full "why" rationale for every data, accounting, & econometric choice
│   └── superpowers/
│       ├── specs/2026-12-11-esg-cfp-analysis-design.md
│       └── plans/                       # Step-by-step implementation plan (created next)
├── outputs/
│   ├── tables/                          # Publication-ready CSV & Excel regression/diagnostic tables
│   └── figures/                         # High-DPI matplotlib/seaborn figures
├── src/
│   ├── __init__.py
│   ├── config.py                        # Typed config loader & path resolver
│   ├── ingest.py                        # Multi-sheet Excel parsing, dynamic FY alignment, unit harmonization, dedup
│   ├── panel.py                         # Variable construction (size, leverage, age, growth, lags), membership filter, winsorization
│   ├── diagnostics.py                   # Descriptive stats, correlations, VIF checks, Hausman test helper
│   ├── models.py                        # Primary RQ1/RQ2 panel regressions (FE/RE), H3 sector & pillar models
│   ├── robustness.py                    # Lagged ESG, Ever-Member sensitivity, Financials-excluded, un-winsorized checks
│   ├── csrhub.py                        # Optional CSRHub cross-provider concordance & re-estimation hook
│   ├── visualize.py                     # Diagnostic & result figures
│   └── run_all.py                       # End-to-end CLI pipeline orchestrator
└── tests/
    ├── test_ingest.py
    ├── test_panel.py
    ├── test_diagnostics.py
    ├── test_models.py
    └── test_csrhub.py
```

---

## 3. Data Flow & Empirical Rules

### 3.1 Stage 1 — Ingestion & Harmonization (`src/ingest.py`)
1. **`HISTORICAL MEMBERSHIP`:** Parse `(RIC, Company Name, Year)` for 2019–2023 (498 constituent firm-years across 125 unique RICs: 100 in 2019–2021, 99 in 2022–2023).
2. **`FTSE100 ESG MERGED DATA` (112 firms):**
   - Do **not** assume fixed `FY-7..FY0` positional mapping (8 firms end at `FY2026`, 14 at `FY2024`, 1 at `FY2021`, `AHT.L^C26` is all-`None`).
   - Parse each 8-column value block (`ESG`, `Environmental`, `Social`, `Governance`, `ROA`, `ROE`, `Total Assets`, `Total Debt`, `Total Revenue`) alongside its paired `(Financial Period Absolute)` block to map values dynamically to `FY2018`–`FY2023`.
   - For `Revenue` (which lacks its own `Financial Period Absolute` sub-header in columns 219–226), verify alignment against the `Total Assets` / `Total Debt` period mapping.
3. **`FTSE100 REMAINING VARIABLES` (112 firms):** Extract annual `Total Return` for 2019–2023, `TRBC Economic Sector Name`, and `Organization Founded Year`.
4. **`MISSING COMPANY DATA` (14 rows):**
   - Convert `'NULL'` / empty strings to `NaN`.
   - Deduplicate `AAL.L` (present in both `MERGED` and `MISSING COMPANY DATA`) by keeping `FTSE100 ESG MERGED DATA` as primary.
   - **Unit harmonization:** Scale `ROA`, `ROE`, and `Total Return` from `MERGED`/`REMAINING` (stored as decimals, e.g., `0.30505`) by `× 100` into **percentage points** (e.g., `30.505`), matching `MISSING COMPANY DATA` (`30.5051`, `6.4`, `14.33`) and ESG `0–100` score scales.
5. **Audit log:** Emit `data/processed/ingestion_audit.csv` documenting every dropped/missing observation (`AHT.L^C26`, `JE.L^C20`, `NMC.L^D20`, 4 missing stock-return firms, duplicate `AAL.L`).

### 3.2 Stage 2 — Panel Construction (`src/panel.py`)
1. **Compute dynamic variables BEFORE membership filtering** (using `2018` values where available):
   - `firm_size = ln(total_assets)` (guard `total_assets > 0`).
   - `leverage = total_debt / total_assets`.
   - `firm_age = year - founded_year`.
   - `revenue_growth = (revenue_t - revenue_{t-1}) / abs(revenue_{t-1})` (using `abs(revenue_{t-1})` because 9 investment-trust/insurer observations in `MERGED` have negative revenue under IFRS unrealized-loss accounting).
   - `esg_lag1`, `env_lag1`, `soc_lag1`, `gov_lag1` = value at `t - 1`.
2. **Sample definitions:**
   - **Primary Panel (`strict_constituents`):** Inner-join `(RIC, Year)` against `HISTORICAL MEMBERSHIP` (max 498 firm-years, 2019–2023).
   - **Sensitivity Panel (`ever_members`):** All 2019–2023 observations across all 125 RICs ever in FTSE 100 during 2019–2023.
3. **Outliers & Sector Flags:**
   - Flag `is_financial = (trbc_sector == "Financials")` (24 firms: 22 `MERGED` + 2 `MISSING`).
   - Winsorize continuous accounting/market variables (`roa`, `roe`, `stock_return`, `leverage`, `revenue_growth`) at the **1st and 99th percentiles** (retaining raw columns `*_raw` for un-winsorized sensitivity checks).

### 3.3 Stage 3 — Diagnostics & Primary Regressions (`src/diagnostics.py`, `src/models.py`)
1. **Descriptives & Correlations:** Full sample + Financials vs. Non-Financials summary statistics (`N`, mean, SD, median, min, max) and Pearson/Spearman correlation matrices.
2. **Multicollinearity (VIF):** Compute VIF for overall ESG + controls and jointly for `E`, `S`, `G` + controls. Enforce the proposal's **VIF > 5** rule programmatically: if any pillar VIF > 5, switch H3 pillar analysis to separate per-pillar regressions (and always report separate per-pillar tables alongside the diagnostic).
3. **Panel Estimators (`linearmodels`):**
   - Estimate both **Entity Fixed Effects (`FE`)** and **Random Effects (`RE`)** with **Time/Year Fixed Effects (`year` dummies)** and **firm-clustered standard errors** for `ROA`, `ROE` (RQ1), and `stock_return` (RQ2).
   - Run the **Hausman (1978) test** (and cluster-robust Mundlak/auxiliary-regression check if standard Hausman covariance is non-positive-definite under clustered errors) to select FE vs. RE per dependent variable.
   - Because `TRBC Sector` and `Founded Year` (and `firm_age` collinearity with entity + year FE) are absorbed by Entity FE, explicitly estimate industry effects via `RE` / `Pooled OLS + Industry & Year FE` and document the econometric reason in `docs/METHODOLOGY_DECISIONS.md`.

### 3.4 Stage 4 — Secondary H3 & Robustness (`src/models.py`, `src/robustness.py`, `src/csrhub.py`)
1. **H3 Sector Moderation:**
   - `Financials` (`n=24`) vs. `Non-Financials` (`n=101`) split-sample regressions.
   - Sector interaction model (`ESG × TRBC_Sector`) under RE / Pooled OLS with Year FE and firm-clustered SEs.
   - Per-sector split-sample regressions for all 10 TRBC sectors, explicitly flagging small-sample sectors (`Energy n=3`, `Real Estate n=4`, `Utilities n=6`, `Healthcare n=8`) with insufficient within-sector degrees of freedom for standalone FE.
2. **H3 Pillar Analysis:** Compare standardized and unstandardized `E`, `S`, and `G` coefficients (separate models if `VIF > 5`, or joint + separate) controlling for size, leverage, age, growth, and sector/time.
3. **Robustness Suite:**
   - Lagged `ESG_{t-1}` model (2019–2023 unbalanced + 2020–2023 sub-window excluding firms missing `2018` ESG).
   - `ever_members` sample sensitivity.
   - Non-Financials only sensitivity.
   - Un-winsorized variables sensitivity.
   - **Optional CSRHub Plugin (`src/csrhub.py`):** Looks for `data/external/csrhub.(csv|xlsx)` (or configured path). If missing, logs skip status cleanly and records `skipped` in manifest. If present, matches on `RIC`/`Company Name` + `Year`, computes Pearson/Spearman rating divergence vs. LSEG ESG, and re-runs RQ1/RQ2 primary models with CSRHub scores.

### 3.5 Stage 5 — Outputs & Rationale Documentation
- Export clean tables (`outputs/tables/*.csv`, `outputs/tables/all_results.xlsx`) and figures (`outputs/figures/*.png`).
- Maintain `docs/METHODOLOGY_DECISIONS.md` as the complete, supervisor-ready reference explaining *why* every decision was made.

---

## 4. Verification & Error Handling Strategy

- **Unit & Integration Tests (`pytest`):**
  - Synthetic unit tests for `FY_abs` dynamic alignment (including `FY2026` shift), `100x` unit harmonization, negative-revenue growth formula, `AAL.L` deduplication, `HISTORICAL MEMBERSHIP` filtering, VIF > 5 trigger, Hausman test calculation, and CSRHub present/absent behavior.
  - Smoke integration test running the full pipeline on the real workbook (or fixture) and verifying non-empty tables, finite coefficients, and zero `NaN` leaks in estimation matrices.
- **Explicit Error Handling:** Missing required Excel sheets/headers raise descriptive `ValueError`s; empty CSRHub folder logs and skips cleanly without failing the pipeline; non-positive-definite Hausman matrices fall back cleanly to the cluster-robust Mundlak auxiliary regression test and log both statistics.
