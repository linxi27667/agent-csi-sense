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
from agent_csi_sense.calibration import calibrate_from_frames
from agent_csi_sense.fusion import fuse_node_frames
from agent_csi_sense.simulator import SimulatorConfig, generate_synthetic_frames

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"


def build_docs_index_html() -> str:
    report = run_benchmark(seeds=[42])
    s = report["summary"]
    p = s["presence"]
    b = s["breathing"]
    f = s["fall"]

    # Deterministic v0.4.0 calibration & multi-node false-alarm suppression showcase (SYNTHETIC)
    empty_frames = generate_synthetic_frames(SimulatorConfig(scenario="empty", duration_s=12.0, node_id=1, seed=42))
    cal_profile = calibrate_from_frames(empty_frames, profile_name="showcase_room", room_label="living_room")
    node1_fall = generate_synthetic_frames(SimulatorConfig(scenario="fall", duration_s=28.0, node_id=1, seed=42))
    node2_calm = generate_synthetic_frames(SimulatorConfig(scenario="breathing", duration_s=28.0, node_id=2, seed=43))
    fusion_fa_demo = fuse_node_frames(node1_fall + node2_calm, min_fall_quorum=2)
    node1_both = generate_synthetic_frames(SimulatorConfig(scenario="fall", duration_s=28.0, node_id=1, seed=42))
    node2_both = generate_synthetic_frames(SimulatorConfig(scenario="fall", duration_s=28.0, node_id=2, seed=43))
    fusion_true_demo = fuse_node_frames(node1_both + node2_both, min_fall_quorum=2)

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
        DSP, persisted room environment calibration (<code>calibration.json</code>) + ESP-IDF C header export
        (<code>csi_calibration_config.h</code>), multi-node confidence fusion &amp; false-alarm quorum voting, a zero-CDN
        local HTTP/SSE dashboard with ground-truth labeling, a 7-scenario benchmark engine, and an 8-tool Stdio MCP server.
      </p>
      <div class="badges">
        <span class="badge"><strong>7</strong> Benchmark Scenarios</span>
        <span class="badge"><strong>8</strong> Stdio MCP Tools</span>
        <span class="badge"><strong>Room</strong> Calibration + C Header Export</span>
        <span class="badge"><strong>Multi-Node</strong> Quorum Fusion</span>
        <span class="badge"><strong>C / Python</strong> Byte-Parity Verified</span>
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
        <h3>1. Room Calibration &amp; C Header Export (v0.4)</h3>
        <p>Run <code>csi-sense calibrate</code> on an empty-room capture to compute per-subcarrier clutter, MAD noise floors, SNR grade (<code>{cal_profile.snr_grade}</code> · {cal_profile.mean_snr_db:.1f} dB · {cal_profile.active_subcarrier_count}/{cal_profile.n_subcarriers} active), adaptive thresholds (pres <code>{cal_profile.recommended_presence_threshold:.4f}</code>, fall <code>{cal_profile.recommended_fall_accel_threshold:.2f}</code>), and export CRC32-verified <code>csi_calibration_config.h</code>.</p>
      </div>
      <div class="feat">
        <h3>2. Multi-Node Confidence Fusion (v0.4)</h3>
        <p>Run <code>csi-sense fuse</code> across 2+ synchronized ESP32 nodes: single-node false alarm suppressed (<code>{fusion_fa_demo.raw_single_node_fall_count}</code> raw → <code>{fusion_fa_demo.fused_fall_count}</code> fused, <code>{fusion_fa_demo.suppressed_single_node_fall_count}</code> suppressed), while true 2-node corroborated falls pass with quorum (<code>{fusion_true_demo.fused_fall_count}</code> confirmed, coherence <code>{fusion_true_demo.node_coherence_mean:.2f}</code>).</p>
      </div>
      <div class="feat">
        <h3>3. Benchmark + GT Labeling + C Byte-Parity</h3>
        <p>7-scenario benchmark (<code>csi-sense benchmark</code>), zero-CDN live dashboard with <code>/api/labels</code> + <code>/api/export-dataset</code>, and GCC C11 byte-parity verification across ADR-018, ADR-081 (+ IEEE CRC32), and exported calibration headers.</p>
      </div>
    </section>

    <section class="card">
      <div class="card-hd"><span>Quick Start CLI (v0.4.0)</span><span class="mono">uv / Python 3.11+</span></div>
      <div class="card-bd">
        <pre>uv sync --extra dev
uv run csi-sense calibrate --input empty_room.jsonl --output calibration.json --export-header csi_calibration_config.h
uv run csi-sense analyze --input session.jsonl --calibration calibration.json
uv run csi-sense fuse --inputs node1.jsonl node2.jsonl --min-fall-quorum 2
uv run csi-sense export-firmware-config --calibration calibration.json --output csi_calibration_config.h
uv run csi-sense benchmark --out-html benchmark_report.html --out-json benchmark_report.json
uv run csi-sense serve --source simulate --scenario eldercare_demo --calibration calibration.json --port 8765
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
