# Methodology & Engineering Decisions Log (The "Why" Behind Everything)

This document records **why** every data cleaning, variable construction, econometric, and software engineering decision was made for the BUSI1783 dissertation (*ESG Performance and Corporate Financial Performance: A Cross-Industry Regression Analysis of FTSE 100 Firms*), so every methodological choice can be justified transparently in Chapter 3 (Methodology) and Chapter 4/5 (Findings & Limitations).

---

## 1. Data Ingestion & Cleaning Decisions

### 1.1 Dynamic Fiscal-Year Mapping via `(Financial Period Absolute)` Instead of Fixed `FY-7..FY0` Columns
- **What we observed:** In `FTSE100 ESG MERGED DATA`, `FY0` is not the same calendar year across companies: 88 firms have `FY0 = FY2025`, 14 have `FY2024`, 8 have `FY2026` (`AUTOA.L`, `BRBY.L`, `FRAS.L`, `INVP.L`, `JD.L`, `SMIN.L`, `SMT.L`, `SVT.L`), 1 has `FY2021` (`EVRE.L`), and 1 (`AHT.L^C26`) is completely empty (`None`).
- **Why:** If we naively mapped `FY-6` to `2019` and `FY-2` to `2023`, the 8 `FY2026` firms and 14 `FY2024` firms would be shifted by ±1 year, misaligning ESG and financial statements against calendar-year stock returns and `HISTORICAL MEMBERSHIP`. Parsing the paired `(Financial Period Absolute)` column (`FY2018`–`FY2023`) guarantees exact year alignment per firm.

### 1.2 Harmonizing Units Across Sheets to Percentage Points (`× 100`)
- **What we observed:** `FTSE100 ESG MERGED DATA` (`ROA`, `ROE`) and `FTSE100 REMAINING VARIABLES` (`Total Return`) store ratios as **decimals** (e.g., `AAL.L` 2019 `Total Return = 0.305051`, `ROA = 0.084579`), whereas `MISSING COMPANY DATA` stores `ROA`, `ROE`, and `STOCK RETURN` as **percentage points** (`6.4`, `14.33`, `30.505107`).
- **Why:** Merging without scaling would make the 13 delisted/missing firms appear **100× larger** in profitability and returns, severely biasing all regression slopes and R². We multiply the decimal sheets by `100` so **all dependent variables (`ROA`, `ROE`, `stock_return`) are in percentage points** (`0–100` scale), matching the `0–100` ESG score scale and making regression coefficients directly interpretable (e.g., *"a 1-point increase in ESG is associated with a β percentage-point change in ROA"*).

### 1.3 Deduplicating `AAL.L` in Favor of `FTSE100 ESG MERGED DATA`
- **What we observed:** `AAL.L` (Anglo American PLC) appears in both `FTSE100 ESG MERGED DATA` and `MISSING COMPANY DATA`. Its ESG, Assets, Debt, Revenue, and Stock Returns match, while `ROA`/`ROE` in `MISSING` differ slightly (`6.4` vs. `8.46%`) due to differing LSEG field definitions (`ROA` vs. `Return on Average Total Assets - %`).
- **Why:** Keeping both rows would double-count Anglo American and violate panel uniqueness (`RIC × Year`). Retaining `FTSE100 ESG MERGED DATA` keeps the exact same LSEG field definition (`Return on Average Total Assets / Equity`) used for the other 111 firms.

### 1.4 Handling `AHT.L^C26`, `'NULL'` Strings, and Partial Delisted Firms
- **What we observed:** `AHT.L^C26` (Ashtead Group Ltd) has ESG/financials completely `None` in `MERGED` and is absent from `MISSING COMPANY DATA`; `JE.L^C20` and `NMC.L^D20` contain `'NULL'` strings for 48/53 columns; 4 firms in `REMAINING VARIABLES` (`EDV.L`, `EVRE.L`, `HLN.L`, `RDSb.L^A22`) have missing stock returns in specific non-active/restructuring years.
- **Why:** Converting `'NULL'` strings to `NaN` and leaving unretrieved firm-years missing (rather than imputing fake financial/ESG numbers) avoids fabrication bias and preserves an honest **unbalanced panel**, with every excluded row logged in `data/processed/ingestion_audit.csv`.

---

## 2. Sample & Variable Construction Decisions

### 2.1 Primary Sample = Strict `HISTORICAL MEMBERSHIP` (498 Firm-Years) + "Ever-Member" Robustness Check
- **What we observed:** Out of 125 unique RICs in `HISTORICAL MEMBERSHIP`, only 77 were FTSE 100 members in all 5 years (2019–2023); 48 rotated in/out (e.g., 13 for 1 year, 16 for 2 years), yielding 498 constituent firm-years (`100` in 2019–2021, `99` in 2022–2023).
- **Why:** The proposal explicitly specifies *"FTSE 100 constituent firms from 2019 to 2023."* Filtering to active constituent firm-years prevents non-FTSE-100 years (e.g., when a firm was still in FTSE 250) from distorting the primary FTSE 100 estimate. However, because 1-year constituents are singletons absorbed by entity Fixed Effects, we also run the full **Ever-Member (2019–2023)** panel as a sensitivity check to confirm results aren't driven by index rotation or singleton attrition.
- **Crucial ordering:** Lags (`ESG_{t-1}`) and `revenue_growth` are computed **before** membership filtering so 2018–2022 history is preserved for entrants' first FTSE 100 year.

### 2.2 Revenue Growth Denominator Uses `abs(Revenue_{t-1})`
- **What we observed:** 9 observations in `FTSE100 ESG MERGED DATA` (e.g., `FCIT.L`, `LGEN.L`, `MNG.L`, `PSHP.L`, `SDLF.L`, `SJP.L`, `SMT.L`) have **negative total revenue** under IFRS when unrealized investment/fair-value losses exceed fee income.
- **Why:** Standard `(Rev_t - Rev_{t-1}) / Rev_{t-1}` reverses sign when `Rev_{t-1} < 0` (making revenue recovery look like negative growth!). Dividing by `abs(Rev_{t-1})` preserves directional sign, and 1%/99% winsorization prevents small-denominator explosions.

### 2.3 Control Variable Transformations (`ln(Total Assets)`, `Debt / Total Assets`, `Year - Founded Year`)
- **Why:**
  - `ln(Total Assets)`: Firm assets span orders of magnitude across FTSE 100 banks, miners, and tech firms; log-transformation reduces right-skewness and captures diminishing scale effects.
  - `Leverage = Total Debt / Total Assets`: Directly controls for capital-structure sensitivity of `ROE` (as explicitly noted in Proposal Section 3.1).
  - `Firm Age = Year - Founded Year`: Controls for firm maturity/lifecycle effects on both ESG capacity and profitability.

### 2.4 Winsorization at 1st and 99th Percentiles (With Un-Winsorized Sensitivity)
- **What we observed:** Raw `ROE` ranges from `-238.8%` to `+612.7%` (e.g., near-zero or negative book equity spikes and COVID-2020 shocks).
- **Why:** In OLS/panel regressions, a handful of extreme ROE or revenue-growth outliers can dominate squared residuals and flip coefficients. Standard corporate-finance **1%/99% winsorization** limits extreme distortion without dropping valid distressed/COVID firm-years, and running an un-winsorized check verifies transparency.

---

## 3. Econometric & Modeling Decisions

### 3.1 Unadjusted Classical Hausman + Cluster-Robust Mundlak Primary Selection + Firm-Clustered Standard Errors
- **Why:**
  - **Firm-clustered SEs:** Panel residuals for the same firm across 2019–2023 are serially correlated; unclustered SEs understate standard errors and inflate false-positive significance. All reported coefficients, standard errors, and p-values use firm-clustered SEs (`cov_type="clustered", cluster_entity=True`).
  - **Year Fixed Effects:** Macroeconomic shocks across 2019–2023 (especially COVID-19 in 2020, inflation/rate hikes in 2022–2023) hit all UK equities simultaneously; year dummies isolate cross-sectional/within-firm ESG effects from macro cycles.
  - **Unadjusted-covariance Hausman + cluster-robust Mundlak primary selection:** Classical Hausman (1978) relies on the assumption that Random Effects is fully efficient under $H_0$, which only holds under homoskedastic/unadjusted covariances (`V_FE - V_RE` is not $\chi^2$-distributed when passed firm-clustered covariances, and clustered Hausman mis-selected `RE` for `roa` and `stock_return`). We therefore evaluate classical Hausman (`run_hausman_test`) on separate unadjusted FE/RE fits solely for the Hausman diagnostic, while preferring the **cluster-robust Mundlak (1978) / Wooldridge auxiliary regression** (`run_mundlak_test`, falling back to unadjusted Hausman only if Mundlak is non-`"ok"`). Under both unadjusted Hausman and cluster-robust Mundlak, `FE` is consistently selected for `roa` and `stock_return`, and `RE` for `roe`.

### 3.2 Handling Time-Invariant Variables (`TRBC Sector`, `Founded Year`, `Firm Age`) Under Fixed Effects
- **Why:** Under Entity Fixed Effects (`FE`), time-invariant `TRBC Sector` dummies are perfectly collinear with firm intercepts and automatically absorbed; similarly, `Firm Age = Year - Founded Year` increases by `+1` every year, making it collinear with `Entity FE + Year FE`. Therefore:
  - In **FE models**, entity-specific time-invariant heterogeneity and year shocks absorb sector & linear age automatically (noted explicitly in table footnotes).
  - For **H3 Industry Sector effects** (`ESG × Sector` interactions and sector intercepts), we estimate **Random Effects (RE)** and **Pooled OLS with Industry + Year FE** (with firm-clustered SEs), where `TRBC Sector` and `Firm Age` are directly identified.

### 3.3 Automated VIF > 5 Rule for E, S, and G Pillars
- **Why:** Directly implements Proposal Section 3.3 (Wooldridge, 2010; Berg et al., 2022). Because E, S, and G pillar scores from a single provider correlate strongly with each other and with firm size, estimating them in one joint regression can produce unstable or sign-flipped coefficients. Checking VIF first and switching to separate per-pillar regressions whenever `VIF > 5` protects inference validity.

### 3.4 Small-Sector Guardrails in H3 Split-Sample Regressions
- **What we observed:** Across the 125 firms, sector sizes are uneven: `Financials (24)`, `Consumer Cyclicals (22)`, `Industrials (20)`, `Basic Materials (14)`, `Consumer Non-Cyclicals (13)`, `Technology (11)`, `Healthcare (8)`, `Utilities (6)`, `Real Estate (4)`, `Energy (3)`. Moreover, in `Energy`, two of the three RICs (`RDSb.L^A22` and `SHEL.L`) represent Shell's pre-2022 dual-share-class lines and carry **identical consolidated ESG scores and financial statements** across 2019–2021, leaving only two independent entities (`BP.L` and `Shell`) and `df_resid = 2` (causing exact rank collapse in unguarded FE). Similarly, `Real Estate` has only 4 firms and `df_resid = 2`.
- **Why:** Standalone two-way FE regressions on `Energy` or `Real Estate` lack independent entities and residual degrees of freedom for year dummies + 4 controls. We therefore: (1) prioritize **Financials vs. Non-Financials** split (`n=24` vs. `n=101`, explicitly motivated by Proposal Section 3.2) and **Full-sample `ESG × Sector` interactions**; and (2) enforce strict within-sector guardrails on per-sector split-sample FE regressions—computing effective firm counts after dropping missing observations (`n_eff_firms`), skipping any sector-outcome cell with `n_eff_firms < 5`, `n_obs < 12`, `df_resid < 5`, or near-zero standard errors (`std_err <= 1e-10`), and attaching an explicit `low_n_warning` flag whenever `n_eff_firms < 10`.

### 3.5 Lagged ESG (`ESG_{t-1}`) & Optional CSRHub Hook
- **What we observed:** `MISSING COMPANY DATA` (13 firms) and the 8 `FY2026` firms in `MERGED` lack `2018` ESG scores, and no CSRHub dataset is currently supplied.
- **Why:**
  - Lagging ESG by 1 year (`ESG_{t-1}`) mitigates reverse causality (*"profitable firms afford better ESG"*). Because ~21 firms lack `2018` ESG, we report both the full unbalanced `2019–2023` lagged model and a `2020–2023` sensitivity check.
  - Implementing `src/csrhub.py` as an optional drop-in plugin honors Proposal Section 3.3 (*"when possible"*) without blocking current execution—if CSRHub data is obtained later, placing it in `data/external/` triggers cross-provider divergence analysis automatically.

---

## 4. Software Architecture Decisions

- **Modular `src/` Python package + `pytest` + `config.yaml` (instead of a single script or Jupyter notebook):** Guarantees deterministic top-to-bottom execution, unit-tested financial formulas (catching unit-scale or negative-revenue bugs early), and clean GitHub version control as specified in Proposal Section 3.3 & 4.2.
