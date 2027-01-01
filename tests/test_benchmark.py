"""Tests for the deterministic offline evaluation benchmark engine and zero-CDN docs showcase."""

from __future__ import annotations

import json
import re
from pathlib import Path

from agent_csi_sense.benchmark import (
    BENCHMARK_SCENARIOS,
    render_benchmark_html,
    run_benchmark,
    write_benchmark_outputs,
)


def test_benchmark_full_7_scenarios_deterministic_and_honest(tmp_path: Path) -> None:
    r1 = run_benchmark(seeds=[42])
    r2 = run_benchmark(seeds=[42])
    assert r1 == r2, "Benchmark must be strictly deterministic for the same seed"

    # Strict honesty contract
    assert r1["data_source"] == "synthetic"
    assert r1["is_simulated_or_unverified"] is True
    assert r1["clinical_grade"] is False
    assert r1["validation_status"] == "unvalidated_prototype"

    s = r1["summary"]
    assert s["scenarios_run"] == len(BENCHMARK_SCENARIOS) == 7
    assert s["presence"]["accuracy"] >= 0.95
    assert s["presence"]["f1"] >= 0.95

    assert s["breathing"]["evaluated_frames"] > 0
    assert s["breathing"]["coverage"] > 0.5
    assert s["breathing"]["mae_bpm"] is not None and s["breathing"]["mae_bpm"] < 3.0
    assert s["breathing"]["rmse_bpm"] is not None and s["breathing"]["rmse_bpm"] < 4.0

    # Fall detection: 1 true fall in fall_stillness, 0 false alarms in empty/walking/disturbance
    assert s["fall"]["tp"] == 1
    assert s["fall"]["fp"] == 0
    assert s["fall"]["fn"] == 0
    assert s["fall"]["precision"] == 1.0
    assert s["fall"]["recall"] == 1.0
    assert s["fall"]["f1"] == 1.0
    assert s["fall"]["false_alarm_rate_per_hour"] == 0.0
    assert s["fall"]["mean_detection_latency_s"] is not None
    assert 0.0 <= s["fall"]["mean_detection_latency_s"] <= 1.0
    assert s["fall"]["post_fall_stillness_confirmed"] == 1

    # Zero-CDN HTML+SVG + JSON export
    out_json = tmp_path / "bench.json"
    out_html = tmp_path / "bench.html"
    written = write_benchmark_outputs(r1, out_json=out_json, out_html=out_html)
    assert Path(written["json"]).is_file()
    assert Path(written["html"]).is_file()

    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["summary"]["fall"]["tp"] == 1

    html_text = out_html.read_text(encoding="utf-8")
    assert html_text == render_benchmark_html(r1)
    assert "is_simulated_or_unverified=true" in html_text
    assert "clinical_grade=false" in html_text
    assert html_text.count("<svg ") == 2
    urls = re.findall(r"https?://[^\s\"'<>)]+", html_text)
    external = [u for u in urls if u != "http://www.w3.org/2000/svg"]
    assert external == [], f"Unexpected external URLs in benchmark report: {external}"


def test_docs_pages_showcase_is_zero_cdn_and_honest() -> None:
    docs_html = Path(__file__).resolve().parent.parent / "docs" / "index.html"
    assert docs_html.is_file(), "docs/index.html showcase must exist"
    text = docs_html.read_text(encoding="utf-8")
    lowered = text.lower()
    assert "<script src=" not in lowered
    assert "<link rel=\"stylesheet\"" not in lowered
    for banned in ("fonts.googleapis", "fonts.gstatic", "unpkg.com", "jsdelivr.net", "cdnjs."):
        assert banned not in lowered
    assert "is_simulated_or_unverified=true" in text
    assert "clinical_grade=false" in text
    assert text.count("<svg ") == 2
