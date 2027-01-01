"""Generate the zero-CDN GitHub Pages overview & live benchmark showcase (`docs/index.html`).

Runs `agent_csi_sense.benchmark.run_benchmark()` deterministically and embeds the
real computed metrics and pure inline SVG charts directly into `docs/index.html`
with strict synthetic provenance and zero external CDN requests.
"""

from __future__ import annotations

import html
from pathlib import Path

from agent_csi_sense import __version__
from agent_csi_sense.benchmark import (
    _svg_breathing_chart,
    _svg_scorecard_chart,
    run_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"


def build_docs_index_html() -> str:
    report = run_benchmark(seeds=[42])
    s = report["summary"]
    p = s["presence"]
    b = s["breathing"]
    f = s["fall"]

    scorecard_svg = _svg_scorecard_chart(report)
    breathing_svg = _svg_breathing_chart(report)
    mae_str = f"{b['mae_bpm']:.2f} BPM" if b["mae_bpm"] is not None else "--"
    rmse_str = f"{b['rmse_bpm']:.2f} BPM" if b["rmse_bpm"] is not None else "--"
    lat_str = f"{f['mean_detection_latency_s']:.2f} s" if f["mean_detection_latency_s"] is not None else "--"

    scenario_rows: list[str] = []
    for sc in report["scenarios"]:
        sp = sc["presence"]
        sb = sc["breathing"]
        sf = sc["fall"]
        p_acc = f"{sp['accuracy'] * 100:.1f}%" if sp["accuracy"] is not None else "—"
        p_f1 = f"{sp['f1'] * 100:.1f}%" if sp["f1"] is not None else "—"
        b_cell = (
            f"GT {sb['target_bpm']:.0f} / Est {sb['median_pred_bpm']:.1f} (MAE {sb['mae_bpm']:.2f}, cov {sb['coverage'] * 100:.0f}%)"
            if sb["target_bpm"] is not None and sb["mae_bpm"] is not None and sb["median_pred_bpm"] is not None
            else "—"
        )
        f_cell = (
            f"TP={sf['tp']} FP={sf['fp']} FN={sf['fn']}"
            + (f" · lat {sf['mean_detection_latency_s']:.2f}s" if sf["mean_detection_latency_s"] is not None else "")
            + (f" · stillness {sf['post_fall_stillness_confirmed']}/{sf['expected_stillness_episodes']}" if sf["expected_stillness_episodes"] else "")
        )
        scenario_rows.append(
            f"""          <tr>
            <td class="mono">{html.escape(sc['scenario'])}</td>
            <td>{html.escape(sc['description'])}</td>
            <td class="mono">{sc['duration_s']:.1f}s</td>
            <td class="mono">{p_acc} / {p_f1}</td>
            <td class="mono">{html.escape(b_cell)}</td>
            <td class="mono">{html.escape(f_cell)}</td>
          </tr>"""
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>agent-csi-sense v{html.escape(__version__)} — Wi-Fi CSI Sensing &amp; Benchmark Showcase</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --subtle: #f1f5f9;
      --border: #e2e8f0;
      --ink: #0f172a;
      --muted: #475569;
      --soft: #64748b;
      --accent: #0f766e;
      --accent-tint: #e6f4f2;
      --link: #1d4ed8;
      --warn-bg: #fffbeb;
      --warn-border: #fcd34d;
      --warn-ink: #92400e;
      --font-sans: "Segoe UI", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
      --font-mono: ui-monospace, "Cascadia Mono", Consolas, monospace;
    }}
    body {{
      font-family: var(--font-sans);
      background: var(--bg);
      color: var(--ink);
      line-height: 1.55;
      padding: 28px 18px 48px;
    }}
    .wrap {{
      max-width: 1180px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }}
    .honesty-bar {{
      background: var(--warn-bg);
      border: 1px solid var(--warn-border);
      color: var(--warn-ink);
      border-radius: 8px;
      padding: 10px 14px;
      font-size: 13px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px;
    }}
    .hero {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-top: 3px solid var(--accent);
      border-radius: 8px;
      padding: 22px 24px;
    }}
    .eyebrow {{
      font-family: var(--font-mono);
      font-size: 11.5px;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: var(--accent);
      font-weight: 600;
      margin-bottom: 6px;
    }}
    .hero h1 {{
      font-size: clamp(1.5rem, 2.5vw, 2.1rem);
      font-weight: 700;
      margin-bottom: 8px;
    }}
    .hero p {{
      color: var(--muted);
      max-width: 80ch;
      font-size: 14px;
    }}
    .badges {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 14px;
    }}
    .badge {{
      font-family: var(--font-mono);
      font-size: 12px;
      padding: 4px 10px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--subtle);
      color: var(--ink);
    }}
    .badge strong {{ color: var(--accent); }}
    .links {{
      margin-top: 14px;
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-family: var(--font-mono);
      font-size: 12.5px;
    }}
    .links a {{
      color: var(--link);
      text-decoration: none;
      border-bottom: 1px solid transparent;
    }}
    .links a:hover {{ border-bottom-color: var(--link); }}
    .grid-4 {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }}
    .grid-3 {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
    }}
    .grid-2 {{
      display: grid;
      grid-template-columns: 1.15fr 1fr;
      gap: 12px;
    }}
    .kpi, .feat {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 16px;
    }}
    .kpi-label {{ font-size: 12px; color: var(--soft); margin-bottom: 4px; }}
    .kpi-val {{ font-family: var(--font-mono); font-size: 22px; font-weight: 700; color: var(--ink); }}
    .kpi-sub {{ font-family: var(--font-mono); font-size: 11.5px; color: var(--muted); margin-top: 4px; }}
    .feat h3 {{ font-size: 14px; margin-bottom: 6px; color: var(--ink); }}
    .feat p {{ font-size: 13px; color: var(--muted); }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
    }}
    .card-hd {{
      padding: 11px 16px;
      border-bottom: 1px solid var(--border);
      background: var(--subtle);
      font-size: 13.5px;
      font-weight: 600;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }}
    .card-bd {{ padding: 14px 16px; overflow-x: auto; }}
    .card-bd svg {{ display: block; max-width: 100%; height: auto; margin: 0 auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    th, td {{ padding: 9px 12px; text-align: left; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ background: var(--subtle); color: var(--muted); font-weight: 600; white-space: nowrap; }}
    .mono {{ font-family: var(--font-mono); font-size: 12px; }}
    pre {{
      background: #0f172a;
      color: #e2e8f0;
      border-radius: 6px;
      padding: 14px 16px;
      font-family: var(--font-mono);
      font-size: 12px;
      line-height: 1.55;
      overflow-x: auto;
    }}
    footer {{
      border-top: 1px solid var(--border);
      padding-top: 12px;
      color: var(--soft);
      font-size: 12px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px;
    }}
    @media (max-width: 960px) {{
      .grid-4 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .grid-3, .grid-2 {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="honesty-bar">
      <strong>HONESTY NOTICE — SYNTHETIC BENCHMARK SHOWCASE (NON-CLINICAL PROTOTYPE)</strong>
      <span class="mono">data_source=synthetic · is_simulated_or_unverified=true · clinical_grade=false</span>
    </div>

    <header class="hero">
      <div class="eyebrow">agent-csi-sense v{html.escape(__version__)} · Zero-CDN Offline Overview &amp; Benchmark</div>
      <h1>Wi-Fi CSI Spatial Sensing, Vital-Sign DSP &amp; Eldercare Alert Toolkit</h1>
      <p>
        Standalone Python (<code>uv</code>) toolkit + ESP-IDF C reference firmware for ESP32-S3/C6/P4 AIoT and
        eldercare research. Implements byte-exact ADR-018/ADR-081/ADR-110 binary protocols, Hampel + EMA + resonator
        DSP, presence/breathing/heart-rate/fall detectors, a zero-CDN local HTTP/SSE dashboard with ground-truth
        interval labeling &amp; JSONL dataset export, a deterministic offline benchmark engine, and a 6-tool Stdio MCP server.
      </p>
      <div class="badges">
        <span class="badge"><strong>7</strong> Benchmark Scenarios</span>
        <span class="badge"><strong>6</strong> Stdio MCP Tools</span>
        <span class="badge"><strong>C / Python</strong> Byte-Parity Verified</span>
        <span class="badge"><strong>Zero-CDN</strong> CSP Dashboard + GT Labeling</span>
        <span class="badge"><strong>Strict</strong> Provenance Contract</span>
      </div>
      <div class="links">
        <a href="https://github.com/linxi27667/agent-csi-sense">GitHub Repository</a>
        <a href="https://github.com/linxi27667/agent-csi-sense/releases">Releases</a>
        <a href="https://github.com/linxi27667/agent-csi-sense/blob/main/docs/ESP32_CSI_PROTOCOL.md">ADR-018 / ADR-081 Protocol Spec</a>
        <a href="https://github.com/linxi27667/agent-csi-sense/blob/main/docs/ESP32_YINLING_CARE_GUIDE.md">Integration Guide</a>
      </div>
    </header>

    <section class="grid-4" aria-label="Synthetic Benchmark KPIs">
      <div class="kpi">
        <div class="kpi-label">Presence Accuracy / F1 (Synthetic)</div>
        <div class="kpi-val">{p['accuracy'] * 100:.1f}%</div>
        <div class="kpi-sub">F1 {p['f1'] * 100:.1f}% · TP={p['tp']} FP={p['fp']} TN={p['tn']} FN={p['fn']}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Breathing MAE / RMSE (Synthetic)</div>
        <div class="kpi-val">{mae_str}</div>
        <div class="kpi-sub">RMSE {rmse_str} · Coverage {b['coverage'] * 100:.1f}%</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Fall Precision / Recall / F1</div>
        <div class="kpi-val">{f['f1'] * 100:.1f}%</div>
        <div class="kpi-sub">P={f['precision'] * 100:.0f}% R={f['recall'] * 100:.0f}% · Stillness {f['post_fall_stillness_confirmed']}/{f['expected_stillness_episodes']}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Fall FAR / Detection Latency</div>
        <div class="kpi-val">{f['false_alarm_rate_per_hour']:.2f} /hr</div>
        <div class="kpi-sub">FP={f['fp']} · Mean latency {lat_str}</div>
      </div>
    </section>

    <section class="grid-2">
      <div class="card">
        <div class="card-hd">
          <span>Deterministic Benchmark Scorecard (Seed 42)</span>
          <span class="mono">data_source=synthetic</span>
        </div>
        <div class="card-bd">{scorecard_svg}</div>
      </div>
      <div class="card">
        <div class="card-hd">
          <span>Breathing Cadence Accuracy (10 / 15 / 24 BPM)</span>
          <span class="mono">0.1–0.5 Hz Resonator</span>
        </div>
        <div class="card-bd">{breathing_svg}</div>
      </div>
    </section>

    <section class="card">
      <div class="card-hd">
        <span>7-Scenario Deterministic Evaluation Breakdown</span>
        <span class="mono">{s['total_frames']} frames · {s['total_duration_s']:.1f} s @ 20 Hz</span>
      </div>
      <div class="card-bd" style="padding:0;">
        <table>
          <thead>
            <tr>
              <th>Scenario</th>
              <th>Description</th>
              <th>Duration</th>
              <th>Presence Acc / F1</th>
              <th>Breathing (Steady-State)</th>
              <th>Fall &amp; Disturbance</th>
            </tr>
          </thead>
          <tbody>
{chr(10).join(scenario_rows)}
          </tbody>
        </table>
      </div>
    </section>

    <section class="grid-3">
      <div class="feat">
        <h3>1. Offline Benchmark Engine (v0.3)</h3>
        <p>Run <code>csi-sense benchmark --out-html report.html --out-json report.json</code> or MCP <code>csi_benchmark</code> to compute reproducible Presence, Breathing, Fall, FAR, and Detection Latency metrics across 7 scenarios.</p>
      </div>
      <div class="feat">
        <h3>2. Live Ground-Truth Labeling &amp; Export</h3>
        <p>Tag <code>empty</code>, <code>presence</code>, <code>walking</code>, <code>fall</code>, and <code>breathing_ref</code> intervals in the zero-CDN dashboard via <code>/api/labels</code> and download annotated CSI I/Q JSONL via <code>/api/export-dataset</code>.</p>
      </div>
      <div class="feat">
        <h3>3. C / Python Byte-Parity Firmware</h3>
        <p>ESP-IDF reference UDP sender implements ADR-018, ADR-081 (+ IEEE CRC32), and Espressif <code>[Im, Re] -&gt; [I, Q]</code> byte conversion verified byte-for-byte against Python in CI.</p>
      </div>
    </section>

    <section class="card">
      <div class="card-hd"><span>Quick Start CLI</span><span class="mono">uv / Python 3.11+</span></div>
      <div class="card-bd">
        <pre>uv sync --extra dev
uv run csi-sense benchmark --out-html benchmark_report.html --out-json benchmark_report.json
uv run csi-sense serve --source simulate --scenario eldercare_demo --port 8765
uv run csi-sense mcp</pre>
      </div>
    </section>

    <footer>
      <span>Generated offline by <code>scripts/build_docs_page.py</code> using real <code>agent-csi-sense</code> v{html.escape(__version__)} benchmark output.</span>
      <span>MIT License · Non-Clinical Research Prototype</span>
    </footer>
  </div>
</body>
</html>
"""


def main() -> int:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")
    out_html = DOCS_DIR / "index.html"
    out_html.write_text(build_docs_index_html(), encoding="utf-8")
    print(f"Wrote {out_html} ({out_html.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
