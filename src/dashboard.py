import base64
import html
from pathlib import Path
from typing import Dict, List
from flask import Flask, Response, abort, jsonify, send_file
import pandas as pd
from src.config import PipelineConfig, load_config


FIGURE_META = [
    (
        "esg_vs_cfp_trends.png",
        "Figure 1 · ESG vs. Financial & Market Trends (2019–2023)",
        "Annual FTSE 100 mean ROA and Total Stock Return alongside Mean ESG Score.",
    ),
    (
        "pillar_coefficients.png",
        "Figure 2 · Overall ESG vs. E/S/G Pillar Fixed-Effects Slopes",
        "Comparison of within-firm ESG and disaggregated E, S, and G slopes across ROA, ROE, and Stock Return.",
    ),
    (
        "esg_distribution_by_sector.png",
        "Figure 3 · ESG Score Distribution by TRBC Sector",
        "Cross-industry dispersion across the 10 FTSE 100 TRBC Economic Sectors.",
    ),
    (
        "correlation_heatmap.png",
        "Figure 4 · Pearson Correlation Matrix",
        "Pairwise correlations among ESG scores, pillars, performance outcomes, and controls.",
    ),
]


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size < 5:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _sig_stars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def _fmt_cell(col: str, val) -> str:
    if pd.isna(val):
        return "—"
    if isinstance(val, (bool,)):
        return "Yes" if val else "No"
    if col in ("year", "n_obs", "n_firms", "count", "n_matched"):
        try:
            return f"{int(val):,}"
        except (TypeError, ValueError):
            return html.escape(str(val))
    if isinstance(val, (int, float)):
        if col in ("p_value", "hausman_p", "mundlak_p", "pearson_p", "spearman_p"):
            stars = _sig_stars(float(val))
            formatted = f"{val:.2e}" if (0 < abs(val) < 1e-4) else f"{val:.4f}"
            return f"{formatted} {stars}".strip()
        return f"{val:.4f}"
    return html.escape(str(val))


def _df_to_html_table(df: pd.DataFrame, empty_msg: str = "No rows generated.") -> str:
    if df.empty:
        return f'<p class="empty-note">{html.escape(empty_msg)}</p>'
    ths = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body_rows: List[str] = []
    for _, row in df.iterrows():
        tds = []
        for col in df.columns:
            cls = "num" if pd.api.types.is_numeric_dtype(df[col]) and col not in ("year",) else ""
            if col == "low_n_warning" and bool(row[col]):
                cls = "warn-cell"
            tds.append(f'<td class="{cls}">{_fmt_cell(str(col), row[col])}</td>')
        body_rows.append(f"<tr>{''.join(tds)}</tr>")
    return (
        '<div class="table-wrap"><table>'
        f"<thead><tr>{ths}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def _encode_png(path: Path) -> str:
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _extract_verdict_cards(
    strict_df: pd.DataFrame,
    ever_df: pd.DataFrame,
    spec_df: pd.DataFrame,
    primary_df: pd.DataFrame,
    vif_df: pd.DataFrame,
    csrhub_df: pd.DataFrame,
) -> str:
    selected_map: Dict[str, str] = {}
    if not spec_df.empty and {"dep_var", "selected_estimator"}.issubset(spec_df.columns):
        selected_map = dict(zip(spec_df["dep_var"], spec_df["selected_estimator"]))

    cards = [
        (
            "Sample Scope",
            f"{len(strict_df):,} firm-yrs" if not strict_df.empty else "—",
            f"{strict_df['ric'].nunique() if 'ric' in strict_df.columns else 0} constituents · {len(ever_df):,} ever-member",
            "pine",
        )
    ]

    labels = [
        ("roa", "RQ1 · ROA (Accounting)"),
        ("roe", "RQ1 · ROE (Accounting)"),
        ("stock_return", "RQ2 · Stock Return (Market)"),
    ]
    for dep, title in labels:
        est = selected_map.get(dep, "FE")
        sub = primary_df[
            (primary_df.get("dep_var") == dep)
            & (primary_df.get("estimator") == est)
            & (primary_df.get("variable") == "esg")
        ] if not primary_df.empty else pd.DataFrame()
        if not sub.empty:
            r = sub.iloc[0]
            pval = float(r["p_value"])
            stars = _sig_stars(pval) or "n.s."
            val_txt = f"{r['coef']:+.4f} ({stars})"
            sub_txt = f"Selected: {est} · SE {r['std_err']:.4f} · p={pval:.3f} · N={int(r['n_obs'])}"
        else:
            val_txt, sub_txt = "—", f"Selected: {est}"
        cards.append((title, val_txt, sub_txt, "cobalt" if dep == "stock_return" else "pine"))

    max_vif = float(vif_df["vif"].max()) if not vif_df.empty and "vif" in vif_df.columns else float("nan")
    cards.append((
        "Max Pillar VIF",
        f"{max_vif:.2f}" if pd.notna(max_vif) else "—",
        "Joint + separate pillars valid (<= 5.0)" if pd.notna(max_vif) and max_vif <= 5.0 else "VIF > 5.0 split active",
        "pine",
    ))

    cs_status = str(csrhub_df.iloc[0]["status"]) if not csrhub_df.empty and "status" in csrhub_df.columns else "completed"
    cards.append((
        "CSRHub Cross-Check",
        cs_status,
        "Drop csrhub.csv into data/external/ to activate" if cs_status == "skipped_no_file" else "Cross-provider check loaded",
        "amber" if cs_status == "skipped_no_file" else "pine",
    ))

    html_cards = []
    for title, value, sub, tone in cards:
        html_cards.append(
            f'<div class="verdict-card tone-{tone}">'
            f'<div class="card-label">{html.escape(title)}</div>'
            f'<div class="card-value">{html.escape(value)}</div>'
            f'<div class="card-sub">{html.escape(sub)}</div>'
            "</div>"
        )
    return "".join(html_cards)


def _render_dashboard(cfg: PipelineConfig, server_mode: bool = False) -> str:
    tables_dir = cfg.outputs_tables_dir
    processed_dir = cfg.processed_dir
    figures_dir = cfg.outputs_figures_dir

    strict_df = _safe_read_csv(processed_dir / "strict_panel.csv")
    ever_df = _safe_read_csv(processed_dir / "ever_member_panel.csv")
    audit_df = _safe_read_csv(processed_dir / "ingestion_audit.csv")

    spec_df = _safe_read_csv(tables_dir / "primary_spec_tests.csv")
    primary_df = _safe_read_csv(tables_dir / "primary_coefs.csv")
    vif_df = _safe_read_csv(tables_dir / "vif.csv")
    pillar_df = _safe_read_csv(tables_dir / "pillar_coefs.csv")
    fin_df = _safe_read_csv(tables_dir / "fin_vs_nonfin.csv")
    inter_df = _safe_read_csv(tables_dir / "sector_interactions.csv")
    splits_df = _safe_read_csv(tables_dir / "sector_splits.csv")
    robust_df = _safe_read_csv(tables_dir / "robustness.csv")
    desc_all = _safe_read_csv(tables_dir / "descriptives_all.csv")
    desc_fin = _safe_read_csv(tables_dir / "descriptives_fin.csv")
    desc_nonfin = _safe_read_csv(tables_dir / "descriptives_nonfin.csv")
    corr_p = _safe_read_csv(tables_dir / "corr_pearson.csv")
    csrhub_conc = _safe_read_csv(tables_dir / "csrhub_concordance.csv")
    csrhub_reg = _safe_read_csv(tables_dir / "csrhub_regressions.csv")

    verdict_html = _extract_verdict_cards(strict_df, ever_df, spec_df, primary_df, vif_df, csrhub_conc)

    fig_cards = []
    for fname, title, caption in FIGURE_META:
        src = f"/figures/{fname}" if server_mode else _encode_png(figures_dir / fname)
        img_tag = (
            f'<img src="{src}" alt="{html.escape(title)}" loading="lazy" />'
            if src
            else '<p class="empty-note">Figure not generated yet. Run pipeline first.</p>'
        )
        fig_cards.append(
            f'<figure class="fig-card">'
            f"<figcaption><strong>{html.escape(title)}</strong><span>{html.escape(caption)}</span></figcaption>"
            f"{img_tag}"
            "</figure>"
        )

    decisions_path = cfg.input_excel.parent / "METHODOLOGY_DECISIONS.md"
    repo_decisions = Path(cfg.processed_dir).parents[1] / "docs" / "METHODOLOGY_DECISIONS.md"
    dec_text = ""
    for cand in (repo_decisions, decisions_path):
        if cand.exists():
            dec_text = cand.read_text(encoding="utf-8")
            break

    rerun_controls = (
        '<button id="rerunBtn" class="btn btn-primary" onclick="rerunPipeline()">Re-run Full Pipeline</button>'
        '<a class="btn btn-secondary" href="/download/all_results.xlsx">Download all_results.xlsx</a>'
        if server_mode
        else '<span class="static-pill">Static Snapshot · Run <code>launch_dashboard.bat</code> for live Re-run</span>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>FTSE 100 ESG &amp; CFP Research Workbench · BUSI1783</title>
<style>
  :root {{
    --bg: #F5F7FA;
    --surface: #FFFFFF;
    --ink: #0F172A;
    --muted: #475569;
    --border: #DCE3EC;
    --pine: #0B3B2E;
    --pine-soft: #E7F2EE;
    --cobalt: #1D4E89;
    --cobalt-soft: #EBF2FA;
    --amber: #B45309;
    --amber-soft: #FEF3C7;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: "Segoe UI", system-ui, -apple-system, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: var(--sans);
    background: var(--bg);
    color: var(--ink);
    line-height: 1.5;
  }}
  header.topbar {{
    background: var(--pine);
    color: #FFFFFF;
    padding: 20px 32px;
    border-bottom: 4px solid #155E4B;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
  }}
  .eyebrow {{
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #A7D7C5;
    font-weight: 600;
  }}
  h1 {{ margin: 4px 0 2px; font-size: 22px; font-weight: 700; letter-spacing: -0.01em; }}
  .subtitle {{ font-size: 13px; color: #D1EAE0; }}
  .actions {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
  .btn {{
    border: none;
    border-radius: 6px;
    padding: 9px 15px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    text-decoration: none;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .btn-primary {{ background: #FFFFFF; color: var(--pine); }}
  .btn-primary:hover {{ background: #E7F2EE; }}
  .btn-primary:disabled {{ opacity: 0.6; cursor: wait; }}
  .btn-secondary {{ background: rgba(255,255,255,0.14); color: #FFFFFF; border: 1px solid rgba(255,255,255,0.3); }}
  .btn-secondary:hover {{ background: rgba(255,255,255,0.22); }}
  .static-pill {{
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.25);
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 12px;
    color: #E2F3EC;
  }}
  .status-banner {{
    display: none;
    padding: 10px 32px;
    font-size: 13px;
    font-weight: 600;
    background: var(--pine-soft);
    color: var(--pine);
    border-bottom: 1px solid var(--border);
  }}
  main {{ max-width: 1380px; margin: 0 auto; padding: 24px 32px 64px; }}
  .verdict-strip {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(205px, 1fr));
    gap: 12px;
    margin-bottom: 24px;
  }}
  .verdict-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 3px solid var(--pine);
    border-radius: 8px;
    padding: 14px 16px;
  }}
  .verdict-card.tone-cobalt {{ border-top-color: var(--cobalt); }}
  .verdict-card.tone-amber {{ border-top-color: var(--amber); }}
  .card-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); font-weight: 700; }}
  .card-value {{ font-family: var(--mono); font-size: 19px; font-weight: 700; margin: 6px 0 4px; color: var(--ink); }}
  .card-sub {{ font-size: 12px; color: var(--muted); }}
  nav.tabs {{
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    border-bottom: 2px solid var(--border);
    margin-bottom: 22px;
  }}
  nav.tabs button {{
    background: transparent;
    border: none;
    padding: 10px 16px;
    font-size: 13px;
    font-weight: 600;
    color: var(--muted);
    cursor: pointer;
    border-bottom: 2px solid transparent;
    margin-bottom: -2px;
  }}
  nav.tabs button.active {{
    color: var(--pine);
    border-bottom-color: var(--pine);
    background: rgba(11,59,46,0.05);
  }}
  section.tab-panel {{ display: none; }}
  section.tab-panel.active {{ display: block; }}
  .fig-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
    gap: 18px;
  }}
  .fig-card {{
    margin: 0;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px;
  }}
  .fig-card figcaption {{ display: flex; flex-direction: column; gap: 2px; margin-bottom: 12px; }}
  .fig-card figcaption strong {{ font-size: 14px; color: var(--pine); }}
  .fig-card figcaption span {{ font-size: 12px; color: var(--muted); }}
  .fig-card img {{ width: 100%; height: auto; border-radius: 4px; border: 1px solid #EEF2F6; }}
  .panel-block {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 18px 20px;
    margin-bottom: 20px;
  }}
  .panel-block h2 {{ margin: 0 0 6px; font-size: 16px; color: var(--pine); }}
  .panel-block p.desc {{ margin: 0 0 14px; font-size: 13px; color: var(--muted); }}
  .table-wrap {{ overflow-x: auto; max-height: 460px; border: 1px solid var(--border); border-radius: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th {{
    position: sticky;
    top: 0;
    background: #EFF3F8;
    color: var(--ink);
    text-align: left;
    padding: 8px 10px;
    font-weight: 700;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  td {{
    padding: 7px 10px;
    border-bottom: 1px solid #EEF2F6;
    white-space: nowrap;
  }}
  td.num {{ font-family: var(--mono); text-align: right; }}
  td.warn-cell {{ background: var(--amber-soft); color: var(--amber); font-weight: 700; }}
  tr:hover td {{ background: #F8FAFC; }}
  pre.decisions {{
    white-space: pre-wrap;
    font-family: var(--mono);
    font-size: 12.5px;
    background: #F8FAFC;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 16px;
    margin: 0;
  }}
  .empty-note {{ font-size: 13px; color: var(--muted); font-style: italic; }}
  @media (max-width: 720px) {{
    header.topbar, main {{ padding: 16px; }}
    .fig-grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<header class="topbar">
  <div>
    <div class="eyebrow">BUSI1783 · FTSE 100 ESG &amp; Corporate Financial Performance (2019–2023)</div>
    <h1>Tessa Shyjan — Empirical Results Workbench</h1>
    <div class="subtitle">Panel Regression Pipeline · Firm-Clustered SEs + Year FE · Unadjusted Hausman &amp; Cluster-Robust Mundlak</div>
  </div>
  <div class="actions">{rerun_controls}</div>
</header>
<div id="statusBanner" class="status-banner"></div>
<main>
  <div class="verdict-strip">{verdict_html}</div>

  <nav class="tabs" role="tablist">
    <button class="active" onclick="openTab(event, 'tab-figures')">Figures &amp; Overview</button>
    <button onclick="openTab(event, 'tab-primary')">RQ1 &amp; RQ2 Primary</button>
    <button onclick="openTab(event, 'tab-h3')">H3 Pillars &amp; Sectors</button>
    <button onclick="openTab(event, 'tab-robust')">Robustness &amp; CSRHub</button>
    <button onclick="openTab(event, 'tab-desc')">Descriptives &amp; Audit</button>
    <button onclick="openTab(event, 'tab-why')">Methodology "Why"</button>
  </nav>

  <section id="tab-figures" class="tab-panel active">
    <div class="fig-grid">{''.join(fig_cards)}</div>
  </section>

  <section id="tab-primary" class="tab-panel">
    <div class="panel-block">
      <h2>Specification Tests (Unadjusted Hausman &amp; Cluster-Robust Mundlak)</h2>
      <p class="desc">Significance stars: *** p &lt; 0.01, ** p &lt; 0.05, * p &lt; 0.10. Under firm-clustered SEs, Mundlak and unadjusted Hausman agree on FE for ROA &amp; Stock Return and RE for ROE.</p>
      {_df_to_html_table(spec_df)}
    </div>
    <div class="panel-block">
      <h2>Primary Regressions — RQ1 (ROA, ROE) &amp; RQ2 (Annual Stock Return)</h2>
      <p class="desc">Full FE and RE parameter estimates with firm-clustered standard errors and Year Fixed Effects.</p>
      {_df_to_html_table(primary_df)}
    </div>
  </section>

  <section id="tab-h3" class="tab-panel">
    <div class="panel-block">
      <h2>Multicollinearity Check (VIF &gt; 5.0 Rule)</h2>
      <p class="desc">If any E/S/G pillar VIF exceeds 5.0, joint estimation is suppressed automatically.</p>
      {_df_to_html_table(vif_df)}
    </div>
    <div class="panel-block">
      <h2>H3 · Environmental, Social &amp; Governance Pillar Regressions</h2>
      <p class="desc">Separate per-pillar and joint-pillar FE/RE models across ROA, ROE, and Stock Return.</p>
      {_df_to_html_table(pillar_df)}
    </div>
    <div class="panel-block">
      <h2>H3 · Financials vs. Non-Financials Split</h2>
      {_df_to_html_table(fin_df)}
    </div>
    <div class="panel-block">
      <h2>H3 · Per-Sector Fixed-Effects Splits</h2>
      <p class="desc">Sectors with &lt; 5 effective firms or rank-collapsed degrees of freedom (Energy, Real Estate) are omitted from standalone FE; sectors &lt; 10 firms carry a low_n_warning flag.</p>
      {_df_to_html_table(splits_df)}
    </div>
    <div class="panel-block">
      <h2>H3 · ESG × TRBC Sector Interactions (Random Effects)</h2>
      {_df_to_html_table(inter_df)}
    </div>
  </section>

  <section id="tab-robust" class="tab-panel">
    <div class="panel-block">
      <h2>Robustness Suite (Lagged ESG, Ever-Members, Non-Financials, Un-winsorized)</h2>
      {_df_to_html_table(robust_df)}
    </div>
    <div class="panel-block">
      <h2>Optional CSRHub Cross-Provider Concordance</h2>
      {_df_to_html_table(csrhub_conc)}
    </div>
    <div class="panel-block">
      <h2>CSRHub Cross-Check Regressions</h2>
      {_df_to_html_table(csrhub_reg, "CSRHub cross-check skipped (drop csrhub.csv or csrhub.xlsx into data/external/ and re-run).")}
    </div>
  </section>

  <section id="tab-desc" class="tab-panel">
    <div class="panel-block">
      <h2>Descriptive Statistics — Full Strict Sample</h2>
      {_df_to_html_table(desc_all)}
    </div>
    <div class="panel-block">
      <h2>Descriptive Statistics — Financials vs. Non-Financials</h2>
      {_df_to_html_table(desc_fin)}
      <div style="height:14px"></div>
      {_df_to_html_table(desc_nonfin)}
    </div>
    <div class="panel-block">
      <h2>Pearson Correlation Matrix</h2>
      {_df_to_html_table(corr_p)}
    </div>
    <div class="panel-block">
      <h2>Data Ingestion Audit Log</h2>
      {_df_to_html_table(audit_df)}
    </div>
  </section>

  <section id="tab-why" class="tab-panel">
    <div class="panel-block">
      <h2>Methodology &amp; Engineering Decisions Rationale (docs/METHODOLOGY_DECISIONS.md)</h2>
      <pre class="decisions">{html.escape(dec_text) if dec_text else "See docs/METHODOLOGY_DECISIONS.md"}</pre>
    </div>
  </section>
</main>

<script>
function openTab(evt, tabId) {{
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('nav.tabs button').forEach(b => b.classList.remove('active'));
  document.getElementById(tabId).classList.add('active');
  evt.currentTarget.classList.add('active');
}}

async function rerunPipeline() {{
  const btn = document.getElementById('rerunBtn');
  const banner = document.getElementById('statusBanner');
  btn.disabled = true;
  btn.textContent = 'Running Pipeline...';
  banner.style.display = 'block';
  banner.textContent = 'Re-running Excel ingestion, diagnostics, panel regressions, and charts...';
  try {{
    const res = await fetch('/run', {{ method: 'POST' }});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Pipeline failed');
    banner.textContent = 'Pipeline completed (' + data.strict_rows + ' strict rows, CSRHub: ' + data.csrhub_status + '). Reloading results...';
    setTimeout(() => window.location.reload(), 600);
  }} catch (err) {{
    banner.style.background = '#FEE2E2';
    banner.style.color = '#991B1B';
    banner.textContent = 'Error: ' + err.message;
    btn.disabled = false;
    btn.textContent = 'Re-run Full Pipeline';
  }}
}}
</script>
</body>
</html>
"""


def build_dashboard_html(config_path: Path | str = "config.yaml") -> Path:
    """Build standalone HTML report at outputs/dashboard.html."""
    cfg = load_config(config_path)
    out_path = cfg.outputs_tables_dir.parent / "dashboard.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_render_dashboard(cfg, server_mode=False), encoding="utf-8")
    return out_path


def create_app(config_path: Path | str = "config.yaml") -> Flask:
    """Create local Flask workbench app for running and viewing results."""
    app = Flask(__name__)
    cfg_path = Path(config_path)

    @app.get("/")
    def index() -> Response:
        cfg = load_config(cfg_path)
        return Response(_render_dashboard(cfg, server_mode=True), mimetype="text/html")

    @app.post("/run")
    def rerun():
        try:
            from src.run_all import run_pipeline

            summary = run_pipeline(cfg_path)
            build_dashboard_html(cfg_path)
            return jsonify(summary), 200
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.get("/figures/<path:filename>")
    def serve_figure(filename: str):
        cfg = load_config(cfg_path)
        target = (cfg.outputs_figures_dir / filename).resolve()
        if target.parent != cfg.outputs_figures_dir.resolve() or not target.exists():
            abort(404)
        return send_file(target, mimetype="image/png")

    @app.get("/download/all_results.xlsx")
    def download_excel():
        cfg = load_config(cfg_path)
        target = cfg.outputs_tables_dir / "all_results.xlsx"
        if not target.exists():
            abort(404)
        return send_file(target, as_attachment=True, download_name="all_results.xlsx")

    return app


if __name__ == "__main__":
    build_dashboard_html()
    flask_app = create_app()
    print("Dashboard running at http://127.0.0.1:8501 (Ctrl+C to stop)")
    flask_app.run(host="127.0.0.1", port=8501, debug=False)
