"""Self-contained static HTML dashboard generator (zero external CDN dependencies)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from src.schemas import ValuationOutput


def _build_reliability_svg(report: Dict[str, Any]) -> str:
    """Render an inline SVG reliability diagram comparing Raw vs. Scaled CQR."""
    w, h = 440, 310
    pad_l, pad_r, pad_t, pad_b = 54, 24, 26, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    def sx(val: float) -> float:
        return pad_l + (val - 0.40) / 0.60 * plot_w

    def sy(val: float) -> float:
        return pad_t + (1.0 - (val - 0.40) / 0.60) * plot_h

    raw_cov = report["calibration_comparison"]["raw_uncalibrated"]["coverage"]
    cqr_cov = report["calibration_comparison"]["scaled_cqr"]["coverage"]
    nominals = [("50", 0.50), ("80", 0.80), ("90", 0.90), ("95", 0.95)]

    grid_lines = []
    for tick in (0.50, 0.60, 0.70, 0.80, 0.90, 1.00):
        x = sx(tick)
        y = sy(tick)
        pct = f"{int(round(tick * 100))}%"
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" '
            f'stroke="#1e293b" stroke-width="1"/>'
        )
        grid_lines.append(
            f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{h - pad_b}" '
            f'stroke="#1e293b" stroke-width="1"/>'
        )
        grid_lines.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" fill="#94a3b8" font-size="11" '
            f'text-anchor="end">{pct}</text>'
        )
        grid_lines.append(
            f'<text x="{x:.1f}" y="{h - pad_b + 18}" fill="#94a3b8" font-size="11" '
            f'text-anchor="middle">{pct}</text>'
        )

    ideal = (
        f'<line x1="{sx(0.45):.1f}" y1="{sy(0.45):.1f}" '
        f'x2="{sx(0.98):.1f}" y2="{sy(0.98):.1f}" '
        f'stroke="#64748b" stroke-dasharray="5,4" stroke-width="1.5"/>'
    )

    raw_pts = " ".join(
        f"{sx(nom):.1f},{sy(float(raw_cov[k])):.1f}" for k, nom in nominals
    )
    cqr_pts = " ".join(
        f"{sx(nom):.1f},{sy(float(cqr_cov[k])):.1f}" for k, nom in nominals
    )

    raw_circles = "".join(
        f'<circle cx="{sx(nom):.1f}" cy="{sy(float(raw_cov[k])):.1f}" r="4.5" fill="#f59e0b"/>'
        for k, nom in nominals
    )
    cqr_circles = "".join(
        f'<circle cx="{sx(nom):.1f}" cy="{sy(float(cqr_cov[k])):.1f}" r="5" fill="#10b981"/>'
        for k, nom in nominals
    )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" role="img" '
        f'aria-label="Calibration Reliability Curve">'
        + "".join(grid_lines)
        + ideal
        + f'<polyline fill="none" stroke="#f59e0b" stroke-width="2.2" points="{raw_pts}"/>'
        + f'<polyline fill="none" stroke="#10b981" stroke-width="2.6" points="{cqr_pts}"/>'
        + raw_circles
        + cqr_circles
        + f'<text x="{pad_l + plot_w / 2:.1f}" y="{h - 8}" fill="#cbd5e1" font-size="12" '
          f'text-anchor="middle">Nominal Coverage Level</text>'
        + f'<text x="16" y="{pad_t + plot_h / 2:.1f}" fill="#cbd5e1" font-size="12" '
          f'text-anchor="middle" transform="rotate(-90 16 {pad_t + plot_h / 2:.1f})">'
          f'Empirical Coverage</text>'
        + '<rect x="64" y="34" width="12" height="3" fill="#10b981"/>'
        + '<text x="82" y="39" fill="#e2e8f0" font-size="11">Scaled CQR</text>'
        + '<rect x="162" y="34" width="12" height="3" fill="#f59e0b"/>'
        + '<text x="180" y="39" fill="#e2e8f0" font-size="11">Raw Quantiles</text>'
        + '<line x1="274" y1="35" x2="290" y2="35" stroke="#64748b" stroke-dasharray="4,3" stroke-width="1.5"/>'
        + '<text x="296" y="39" fill="#94a3b8" font-size="11">Ideal y=x</text>'
        + "</svg>"
    )


def generate_dashboard_html(
    report: Dict[str, Any],
    outputs: Sequence[ValuationOutput],
    output_path: Path = Path("artifacts/valuation_dashboard.html"),
    bond_metadata: Dict[str, Dict[str, Any]] = None,  # type: ignore[assignment]
) -> Path:
    """Write a self-contained static HTML valuation & calibration dashboard."""
    bond_meta = bond_metadata or {}
    meta = report["metadata"]
    pa = report["point_accuracy"]["hybrid_lgbm_cqr"]
    pa_mat = report["point_accuracy"]["rating_tenor_matrix"]
    pa_ridge = report["point_accuracy"]["ridge_baseline"]
    raw = report["calibration_comparison"]["raw_uncalibrated"]
    cqr = report["calibration_comparison"]["scaled_cqr"]
    stress = report["stress_slices"]
    sys_p = report["systems_performance"]

    rows_data: List[Dict[str, Any]] = []
    for o in outputs[:120]:
        bm = bond_meta.get(o.bond_id, {})
        rows_data.append(
            {
                "bond_id": o.bond_id,
                "rating": bm.get("rating", "N/A"),
                "sector": bm.get("sector", "N/A"),
                "seniority": bm.get("seniority", "N/A"),
                "cold_start": bool(bm.get("is_cold_start", False)),
                "days_stale": round(o.uncertainty.days_stale, 1),
                "clean_price": round(o.clean_price, 3),
                "p90_low": round(o.price_intervals["90"].low, 3),
                "p90_high": round(o.price_intervals["90"].high, 3),
                "spread_bps": round(o.credit_spread_bps, 1),
                "s90_low": round(o.spread_intervals_bps["90"].low, 1),
                "s90_high": round(o.spread_intervals_bps["90"].high, 1),
                "dv01": round(o.dv01, 4),
                "confidence": round(o.confidence_score, 1),
                "aleatoric": round(o.uncertainty.aleatoric_bps, 1),
                "epistemic": round(o.uncertainty.epistemic_bps, 1),
            }
        )

    svg_html = _build_reliability_svg(report)
    rows_json = json.dumps(rows_data)

    stress_rows_html = ""
    for key in ("liquid_le_15d", "deeply_stale_gt_60d", "cold_start_issuers"):
        s = stress[key]
        stress_rows_html += (
            f"<tr>"
            f"<td>{html.escape(s['slice'])}</td>"
            f"<td>{s['count']}</td>"
            f"<td>{s['spread_mae_bps']:.2f} bps</td>"
            f"<td>{s['coverage_90']*100:.1f}%</td>"
            f"<td>{s['mean_width_90_bps']:.2f} bps</td>"
            f"<td>{s['mean_confidence']:.1f}</td>"
            f"</tr>"
        )
    sh = stress["macro_rate_shock_plus_200bps"]
    stress_rows_html += (
        f"<tr>"
        f"<td>{html.escape(sh['slice'])}</td>"
        f"<td>{sh['count']}</td>"
        f"<td>Price MAE {sh['shocked_price_mae']:.3f}</td>"
        f"<td>{sh['shocked_price_coverage_90']*100:.1f}% (Price)</td>"
        f"<td>Avg Chg {sh['mean_price_change']:.3f}</td>"
        f"<td>Drift {sh['spread_drift_bps']:.4f} bps</td>"
        f"</tr>"
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Yubi Illiquid Asset Valuation & Uncertainty Calibration Dashboard</title>
<style>
  :root {{
    --bg: #0b1120; --panel: #111827; --border: #1f2937;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #10b981;
    --warn: #f59e0b; --blue: #38bdf8; --danger: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); padding: 24px; line-height: 1.45;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; font-weight: 700; }}
  .subtitle {{ color: var(--muted); font-size: 13px; margin-bottom: 20px; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }}
  .card {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px;
  }}
  .kpi-label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }}
  .kpi-val {{ font-size: 24px; font-weight: 700; margin-top: 6px; color: #f8fafc; }}
  .kpi-sub {{ font-size: 12px; color: var(--accent); margin-top: 4px; }}
  .two-col {{ display: grid; grid-template-columns: 1.05fr 1fr; gap: 18px; margin-bottom: 20px; }}
  @media (max-width: 960px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  h2 {{ font-size: 16px; margin: 0 0 12px; color: #f1f5f9; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 12px; background: #0f172a; position: sticky; top: 0; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }}
  input, select {{
    background: #0f172a; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 7px 10px; font-size: 13px;
  }}
  .table-wrap {{ max-height: 460px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
  }}
  .b-high {{ background: rgba(16,185,129,.18); color: #34d399; }}
  .b-mid {{ background: rgba(245,158,11,.18); color: #fbbf24; }}
  .b-low {{ background: rgba(239,68,68,.18); color: #f87171; }}
  .split-bar {{
    width: 110px; height: 8px; background: #1e293b; border-radius: 4px;
    overflow: hidden; display: inline-flex; vertical-align: middle; margin-right: 6px;
  }}
  .bar-ale {{ background: var(--blue); height: 100%; }}
  .bar-epi {{ background: var(--warn); height: 100%; }}
</style>
</head>
<body>
<div class="container">
  <h1>Illiquid Asset Valuation &amp; Scaled CQR Calibration Dashboard</h1>
  <div class="subtitle">
    Valuation Date: {meta['valuation_date']} | Trades: {meta['n_historical_trades']} ({meta['n_outlier_trades']} fat-finger outliers clipped) |
    Split: Train {meta['n_train']} / Cal {meta['n_calibration']} / Test {meta['n_test']} | Seed: {meta['seed']}
  </div>

  <div class="kpi-grid">
    <div class="card">
      <div class="kpi-label">Spread MAE (Hybrid CQR)</div>
      <div class="kpi-val">{pa['spread_mae_bps']:.2f} bps</div>
      <div class="kpi-sub">vs Matrix {pa_mat['spread_mae_bps']:.2f} / Ridge {pa_ridge['spread_mae_bps']:.2f}</div>
    </div>
    <div class="card">
      <div class="kpi-label">Clean Price MAE</div>
      <div class="kpi-val">{pa['price_mae']:.3f}</div>
      <div class="kpi-sub">Per 100 Face Value (vs Matrix {pa_mat['price_mae']:.3f})</div>
    </div>
    <div class="card">
      <div class="kpi-label">Scaled CQR MCE</div>
      <div class="kpi-val">{cqr['mce']*100:.2f}%</div>
      <div class="kpi-sub">Raw Quantiles MCE: {raw['mce']*100:.2f}%</div>
    </div>
    <div class="card">
      <div class="kpi-label">90% Empirical Coverage</div>
      <div class="kpi-val">{cqr['coverage']['90']*100:.1f}%</div>
      <div class="kpi-sub">Winkler 90%: {cqr['winkler_90_bps']:.1f} bps (Raw {raw['winkler_90_bps']:.1f})</div>
    </div>
    <div class="card">
      <div class="kpi-label">Single-Bond p99 Latency</div>
      <div class="kpi-val">{sys_p['latency_p99_ms']:.2f} ms</div>
      <div class="kpi-sub">Batch {sys_p['batch_throughput_bonds_per_sec']:.0f} b/s | RAM {sys_p['peak_ram_mb']:.0f} MB</div>
    </div>
  </div>

  <div class="two-col">
    <div class="card">
      <h2>Calibration Reliability Curve (Raw vs. Scaled CQR)</h2>
      {svg_html}
    </div>
    <div class="card">
      <h2>Raw Uncalibrated vs. Scaled CQR Comparison</h2>
      <table>
        <thead>
          <tr><th>Metric</th><th>Raw Quantiles</th><th>Scaled CQR</th></tr>
        </thead>
        <tbody>
          <tr><td>50% Coverage</td><td>{raw['coverage']['50']*100:.1f}%</td><td>{cqr['coverage']['50']*100:.1f}%</td></tr>
          <tr><td>80% Coverage</td><td>{raw['coverage']['80']*100:.1f}%</td><td>{cqr['coverage']['80']*100:.1f}%</td></tr>
          <tr><td>90% Coverage</td><td>{raw['coverage']['90']*100:.1f}%</td><td>{cqr['coverage']['90']*100:.1f}%</td></tr>
          <tr><td>95% Coverage</td><td>{raw['coverage']['95']*100:.1f}%</td><td>{cqr['coverage']['95']*100:.1f}%</td></tr>
          <tr><td>Mean Calibration Error (MCE)</td><td>{raw['mce']*100:.2f}%</td><td><strong>{cqr['mce']*100:.2f}%</strong></td></tr>
          <tr><td>Mean Pinball Loss (bps)</td><td>{raw['pinball_loss_bps']:.3f}</td><td>{cqr['pinball_loss_bps']:.3f}</td></tr>
          <tr><td>Winkler 90% Score (bps)</td><td>{raw['winkler_90_bps']:.2f}</td><td>{cqr['winkler_90_bps']:.2f}</td></tr>
          <tr><td>Mean 90% Spread Width (bps)</td><td>{raw['mean_width_90_bps']:.2f}</td><td>{cqr['mean_width_90_bps']:.2f}</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <div class="card" style="margin-bottom: 20px;">
    <h2>Stress-Test &amp; Liquidity Regime Breakdown</h2>
    <table>
      <thead>
        <tr>
          <th>Stress Slice</th><th>Bonds</th><th>Accuracy</th>
          <th>90% Empirical Coverage</th><th>90% Width / Avg Chg</th><th>Mean Confidence / Drift</th>
        </tr>
      </thead>
      <tbody>{stress_rows_html}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>Interactive Bond Valuation Ledger (Top {len(rows_data)} Test Instruments)</h2>
    <div class="controls">
      <input id="searchBox" type="text" placeholder="Search bond_id or sector..." />
      <select id="ratingFilter"><option value="">All Ratings</option></select>
      <select id="staleFilter">
        <option value="">All Liquidity Regimes</option>
        <option value="liquid">Liquid (&le;15d stale)</option>
        <option value="mid">Moderate (15&ndash;60d)</option>
        <option value="stale">Deeply Stale (&gt;60d)</option>
        <option value="cold">Cold-Start Issuers</option>
      </select>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Bond ID</th><th>Rating</th><th>Sector</th><th>Stale (d)</th>
            <th>Clean Price</th><th>90% Price Interval</th><th>Spread (bps)</th>
            <th>Confidence</th><th>Aleatoric (Blue) vs Epistemic (Amber)</th>
          </tr>
        </thead>
        <tbody id="bondTbody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const ROWS = {rows_json};
const ratingSel = document.getElementById("ratingFilter");
const ratings = [...new Set(ROWS.map(r => r.rating))].sort();
ratings.forEach(r => {{
  const opt = document.createElement("option");
  opt.value = r; opt.textContent = r;
  ratingSel.appendChild(opt);
}});

function render() {{
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  const rVal = ratingSel.value;
  const sVal = document.getElementById("staleFilter").value;
  const filtered = ROWS.filter(r => {{
    if (q && !r.bond_id.toLowerCase().includes(q) && !r.sector.toLowerCase().includes(q)) return false;
    if (rVal && r.rating !== rVal) return false;
    if (sVal === "liquid" && r.days_stale > 15) return false;
    if (sVal === "mid" && (r.days_stale <= 15 || r.days_stale > 60)) return false;
    if (sVal === "stale" && r.days_stale <= 60) return false;
    if (sVal === "cold" && !r.cold_start) return false;
    return true;
  }});

  const tbody = document.getElementById("bondTbody");
  tbody.innerHTML = filtered.map(r => {{
    const cls = r.confidence >= 70 ? "b-high" : (r.confidence >= 45 ? "b-mid" : "b-low");
    const tot = Math.max(r.aleatoric + r.epistemic, 0.1);
    const alePct = (r.aleatoric / tot * 100).toFixed(0);
    const epiPct = (100 - Number(alePct)).toFixed(0);
    const tag = r.cold_start ? ' <span class="badge b-low">COLD</span>' : '';
    return `<tr>
      <td><strong>${{r.bond_id}}</strong>${{tag}}</td>
      <td>${{r.rating}}</td>
      <td>${{r.sector}}</td>
      <td>${{r.days_stale}}</td>
      <td>${{r.clean_price.toFixed(3)}}</td>
      <td>[${{r.p90_low.toFixed(2)}}, ${{r.p90_high.toFixed(2)}}]</td>
      <td>${{r.spread_bps.toFixed(1)}} [${{r.s90_low.toFixed(0)}}..${{r.s90_high.toFixed(0)}}]</td>
      <td><span class="badge ${{cls}}">${{r.confidence.toFixed(1)}}</span></td>
      <td>
        <span class="split-bar"><span class="bar-ale" style="width:${{alePct}}%"></span><span class="bar-epi" style="width:${{epiPct}}%"></span></span>
        ${{r.aleatoric.toFixed(1)}} / ${{r.epistemic.toFixed(1)}} bps
      </td>
    </tr>`;
  }}).join("");
}}
document.getElementById("searchBox").addEventListener("input", render);
ratingSel.addEventListener("change", render);
document.getElementById("staleFilter").addEventListener("change", render);
render();
</script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(page, encoding="utf-8")
    return output_path
