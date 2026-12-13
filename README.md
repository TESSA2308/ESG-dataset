# ESG Performance and Corporate Financial Performance: A Cross-Industry Regression Analysis of FTSE 100 Firms

## Project Overview
This research investigates the relationship between Environmental, Social and Governance (ESG) performance and corporate financial performance among FTSE 100 companies.

## Academic Programme
- MSc Business Analytics
- University of Greenwich
- Module: BUSI1783

## Research Period
2019–2023

## Research Objectives
- Examine the relationship between ESG performance and accounting performance (ROA and ROE).
- Investigate the relationship between ESG performance and annual stock returns.
- Explore differences in the ESG-financial performance relationship across industry sectors.

## Data Source
LSEG Workspace

## Research Methodology
- Data preparation and cleaning
- Descriptive statistics
- Exploratory data analysis
- Correlation analysis
- Panel regression analysis
- Cross-industry analysis
- Robustness testing

## Quick Start (One-Click Windows Setup)
1. Clone or download this repository (`https://github.com/TESSA2308/ESG-dataset`).
2. Make sure **Python 3.11+** is installed (check **"Add Python to PATH"** during install).
3. Double-click **`setup_and_run.bat`**.
   - It automatically creates `.venv`, installs all required packages (`requirements.txt`), runs the full econometric pipeline on `data/raw/FTSE100 DATA CLEANING.xlsx`, and opens your interactive results dashboard in the browser at `http://127.0.0.1:8501`.

### Updating Your Data Later
- **Updated FTSE 100 workbook:** Replace `data/raw/FTSE100 DATA CLEANING.xlsx` locally and click **"Re-run Full Pipeline"** in the dashboard (or double-click `run_project.bat`).
- **Adding CSRHub cross-check data:** Drop `csrhub.csv` or `csrhub.xlsx` (with columns `ric`, `year`, `csrhub_esg`) into `data/external/` and click **"Re-run Full Pipeline"**.
- **Re-opening the dashboard later:** Double-click `launch_dashboard.bat` (or open `outputs/dashboard.html` offline).

## Tools and Technologies
- Microsoft Excel
- Python (`pandas`, `statsmodels`, `linearmodels`, `scipy`, `matplotlib`, `seaborn`, `flask`)
- GitHub

## Data Confidentiality
The dataset (`data/raw/FTSE100 DATA CLEANING.xlsx`) is obtained through academic access to LSEG Workspace for BUSI1783 dissertation research.

## Project Status
Full econometric pipeline, automated test suite, methodology decisions log (`docs/METHODOLOGY_DECISIONS.md`), and interactive results workbench implemented and verified.
