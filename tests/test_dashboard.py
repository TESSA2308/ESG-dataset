from pathlib import Path
import pandas as pd
from src.dashboard import build_dashboard_html, create_app


def _write_minimal_workspace(tmp_path: Path) -> Path:
    tables = tmp_path / "outputs" / "tables"
    figures = tmp_path / "outputs" / "figures"
    processed = tmp_path / "data" / "processed"
    external = tmp_path / "data" / "external"
    docs = tmp_path / "docs"
    for d in (tables, figures, processed, external, docs):
        d.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([
        {"dep_var": "roa", "hausman_stat": 26.9, "hausman_p": 0.00002, "hausman_status": "ok", "mundlak_stat": 11.68, "mundlak_p": 0.0199, "selected_estimator": "FE"},
        {"dep_var": "roe", "hausman_stat": 9.21, "hausman_p": 0.0561, "hausman_status": "ok", "mundlak_stat": 1.24, "mundlak_p": 0.8712, "selected_estimator": "RE"},
        {"dep_var": "stock_return", "hausman_stat": 11.05, "hausman_p": 0.0260, "hausman_status": "ok", "mundlak_stat": 10.70, "mundlak_p": 0.0302, "selected_estimator": "FE"},
    ]).to_csv(tables / "primary_spec_tests.csv", index=False)

    pd.DataFrame([
        {"model": "primary", "dep_var": "roa", "estimator": "FE", "variable": "esg", "coef": -0.0521, "std_err": 0.0477, "t_stat": -1.09, "p_value": 0.2759, "n_obs": 439, "r2_within": 0.1634, "r2_overall": -0.4086},
        {"model": "primary", "dep_var": "roe", "estimator": "RE", "variable": "esg", "coef": 0.1287, "std_err": 0.0849, "t_stat": 1.52, "p_value": 0.1303, "n_obs": 429, "r2_within": 0.0350, "r2_overall": 0.1521},
        {"model": "primary", "dep_var": "stock_return", "estimator": "FE", "variable": "esg", "coef": 0.0055, "std_err": 0.3173, "t_stat": 0.02, "p_value": 0.9861, "n_obs": 440, "r2_within": 0.0574, "r2_overall": -1.0457},
    ]).to_csv(tables / "primary_coefs.csv", index=False)

    pd.DataFrame([{"variable": "env", "vif": 2.01}, {"variable": "soc", "vif": 1.87}, {"variable": "gov", "vif": 1.46}]).to_csv(tables / "vif.csv", index=False)
    pd.DataFrame([{"status": "skipped_no_file"}]).to_csv(tables / "csrhub_concordance.csv", index=False)
    (tables / "csrhub_regressions.csv").write_text("\n", encoding="utf-8")
    pd.DataFrame([{"ric": "AAL.L", "year": 2019}]).to_csv(processed / "strict_panel.csv", index=False)
    pd.DataFrame([{"ric": "AAL.L", "year": 2019}]).to_csv(processed / "ever_member_panel.csv", index=False)
    pd.DataFrame([{"ric": "AHT.L^C26", "issue": "missing"}]).to_csv(processed / "ingestion_audit.csv", index=False)
    (tables / "all_results.xlsx").write_bytes(b"PK\x03\x04dummy")
    (docs / "METHODOLOGY_DECISIONS.md").write_text("# Why\n- Dynamic FY alignment\n", encoding="utf-8")

    # Minimal 1x1 PNG bytes for figure embedding
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00"
        b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    for fname in (
        "esg_distribution_by_sector.png",
        "correlation_heatmap.png",
        "esg_vs_cfp_trends.png",
        "pillar_coefficients.png",
    ):
        (figures / fname).write_bytes(png_bytes)

    cfg = tmp_path / "config.yaml"
    cfg.write_text(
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
    return cfg


def test_build_dashboard_html_and_flask_routes(tmp_path: Path) -> None:
    cfg = _write_minimal_workspace(tmp_path)
    out_html = build_dashboard_html(cfg)
    assert out_html.exists()
    html_text = out_html.read_text(encoding="utf-8")
    assert "FTSE 100 ESG" in html_text
    assert "data:image/png;base64," in html_text
    assert "-0.0521" in html_text

    app = create_app(cfg)
    client = app.test_client()
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Re-run Full Pipeline" in resp.data

    dl = client.get("/download/all_results.xlsx")
    assert dl.status_code == 200

    fig = client.get("/figures/pillar_coefficients.png")
    assert fig.status_code == 200
