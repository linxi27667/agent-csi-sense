"""Tests for room environment calibration, pipeline/dashboard integration, and multi-node fusion."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pytest

from agent_csi_sense.benchmark import run_benchmark
from agent_csi_sense.calibration import (
    build_pipeline_config_from_calibration,
    calibrate_from_frames,
    load_calibration_profile,
    save_calibration_profile,
)
from agent_csi_sense.dashboard import DashboardConfig, DashboardServer
from agent_csi_sense.detectors import SensingPipeline
from agent_csi_sense.fusion import fuse_files, fuse_node_frames
from agent_csi_sense.models import DataSourceType, VitalStatus
from agent_csi_sense.protocol import write_jsonl
from agent_csi_sense.service import analyze_file, detect_events_in_file
from agent_csi_sense.simulator import SimulatorConfig, generate_synthetic_frames


def test_room_calibration_profile_masks_dead_subcarriers_and_verifies_crc(tmp_path: Path) -> None:
    empty_frames = generate_synthetic_frames(
        SimulatorConfig(scenario="empty", duration_s=12.0, node_id=3, n_subcarriers=56, seed=42)
    )
    # Zero out subcarriers 0 and 1 (simulating Espressif first_word_invalid DC nulling)
    corrupted = [
        f.model_copy(
            update={
                "i_values": [0, 0, *f.i_values[2:]],
                "q_values": [0, 0, *f.q_values[2:]],
            }
        )
        for f in empty_frames
    ]

    profile = calibrate_from_frames(
        corrupted,
        profile_name="north_bedroom",
        room_label="bedroom",
    )
    assert profile.node_id == 3
    assert profile.n_subcarriers == 56
    assert profile.active_subcarrier_mask[0] == 0
    assert profile.active_subcarrier_mask[1] == 0
    assert profile.active_subcarrier_count == 54
    assert profile.snr_grade in {"A", "B", "C", "D"}
    assert profile.mean_snr_db > 20.0
    assert profile.recommended_presence_threshold >= 0.008
    assert profile.recommended_fall_accel_threshold >= 0.85
    assert profile.data_source == DataSourceType.SYNTHETIC
    assert profile.is_simulated_or_unverified is True
    assert profile.clinical_grade is False
    assert profile.verify_crc32() is True

    # Pipeline initialized with calibration profile must exclude masked subcarriers 0 & 1
    cfg = build_pipeline_config_from_calibration(profile)
    pipe = SensingPipeline(cfg)
    for fr in corrupted[:30]:
        pipe.process_frame(fr)
    selected = pipe._top_k_indices()
    assert 0 not in selected
    assert 1 not in selected

    # Save & load round-trip
    cal_path = save_calibration_profile(profile, tmp_path / "calibration.json")
    loaded = load_calibration_profile(cal_path)
    assert loaded.profile_crc32 == profile.profile_crc32
    assert loaded.active_subcarrier_mask == profile.active_subcarrier_mask

    # Tampering threshold fails CRC check cleanly
    tampered = json.loads(cal_path.read_text(encoding="utf-8"))
    tampered["recommended_presence_threshold"] = 0.999999
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="CRC32 mismatch"):
        load_calibration_profile(tampered_path)


def test_calibration_integrates_with_analyze_benchmark_and_dashboard(tmp_path: Path) -> None:
    empty_frames = generate_synthetic_frames(
        SimulatorConfig(scenario="empty", duration_s=10.0, node_id=1, seed=42)
    )
    cal = calibrate_from_frames(empty_frames, profile_name="living_baseline", room_label="living_room")
    cal_path = save_calibration_profile(cal, tmp_path / "calibration.json")

    demo_frames = generate_synthetic_frames(
        SimulatorConfig(scenario="eldercare_demo", node_id=1, seed=42)
    )
    demo_path = tmp_path / "demo.jsonl"
    write_jsonl(demo_path, demo_frames)

    ana = analyze_file(demo_path, calibration_path=cal_path)
    assert ana["calibration_applied"] is True
    assert ana["calibration_profile"]["profile_name"] == "living_baseline"
    assert ana["fall_event_count"] == 1

    evts = detect_events_in_file(demo_path, calibration_path=cal_path, min_severity="warning")
    assert evts["calibration_applied"] is True
    assert any(e["event_type"] == "fall_detected" for e in evts["events"])

    bench = run_benchmark(scenarios=["empty_room", "fall_stillness"], seeds=[42], calibration_path=cal_path)
    assert bench["config"]["calibration_profile"] == "living_baseline"
    assert bench["summary"]["fall"]["tp"] == 1

    # Dashboard serve with calibration profile loaded
    srv = DashboardServer(
        DashboardConfig(
            host="127.0.0.1",
            port=0,
            mode="simulate",
            scenario="empty",
            speed=0.0,
            loop=False,
            max_frames=30,
            calibration_path=str(cal_path),
        )
    )
    with srv:
        with urllib.request.urlopen(f"{srv.url}/api/status", timeout=5) as resp:
            status = json.loads(resp.read().decode("utf-8"))
        assert status["calibration_profile"]["profile_name"] == "living_baseline"
        assert status["calibration_profile"]["snr_grade"] == cal.snr_grade
        assert status["calibrating"] is False


def test_multi_node_fusion_suppresses_single_node_false_fall_alarm() -> None:
    # Node 1 triggers a localized false fall; Node 2 stays calm with steady breathing.
    node1_false_fall = generate_synthetic_frames(
        SimulatorConfig(scenario="fall", duration_s=28.0, node_id=1, seed=42)
    )
    node2_calm = generate_synthetic_frames(
        SimulatorConfig(scenario="breathing", duration_s=28.0, node_id=2, seed=43)
    )

    report = fuse_node_frames(node1_false_fall + node2_calm, min_fall_quorum=2, include_timeline=True)
    assert report.node_count == 2
    assert report.node_ids == [1, 2]
    assert report.raw_single_node_fall_count == 1
    assert report.fused_fall_count == 0
    assert report.suppressed_single_node_fall_count == 1
    assert report.fall_false_alarm_suppression_ratio == 1.0
    assert len(report.suppressed_falls) == 1
    assert report.suppressed_falls[0].node_id == 1
    assert report.clinical_grade is False
    assert report.is_simulated_or_unverified is True
    assert len(report.timeline) > 0


def test_multi_node_fusion_confirms_corroborated_fall_and_fuses_breathing(tmp_path: Path) -> None:
    # Both Node 1 and Node 2 observe the same eldercare fall (with 0.2 s clock offset) and 15 BPM breathing.
    node1 = generate_synthetic_frames(
        SimulatorConfig(scenario="eldercare_demo", node_id=1, breathing_bpm=15.0, seed=42)
    )
    node2_raw = generate_synthetic_frames(
        SimulatorConfig(scenario="eldercare_demo", node_id=2, breathing_bpm=15.0, seed=43)
    )
    node2 = [
        fr.model_copy(update={"timestamp_s": round(fr.timestamp_s + 0.2, 6), "rssi_dbm": -44})
        for fr in node2_raw
    ]

    p1 = tmp_path / "node1.jsonl"
    p2 = tmp_path / "node2.jsonl"
    write_jsonl(p1, node1)
    write_jsonl(p2, node2)

    fused = fuse_files([p1, p2], min_fall_quorum=2, fall_vote_window_s=1.5)
    assert fused["node_count"] == 2
    assert fused["raw_single_node_fall_count"] == 2
    assert fused["fused_fall_count"] == 1
    assert fused["suppressed_single_node_fall_count"] == 0
    assert fused["fused_stillness_count"] >= 1
    assert fused["node_coherence_mean"] > 0.7
    assert fused["data_source"] == "replay_synthetic"
    assert fused["clinical_grade"] is False

    evt_types = {e["event_type"] for e in fused["events"]}
    assert "fused_fall_detected" in evt_types
    assert "fused_post_fall_stillness" in evt_types
    assert "fused_presence_entered" in evt_types

    assert fused["fused_breathing_estimate"]["status"] in {VitalStatus.VALID.value, VitalStatus.DEGRADED.value}
    assert fused["fused_breathing_median_bpm"] is not None
    assert abs(fused["fused_breathing_median_bpm"] - 15.0) <= 2.5

    # Also verify multiplexed single-file multi-node input works cleanly
    mux_path = tmp_path / "mux.jsonl"
    write_jsonl(mux_path, sorted(node1 + node2, key=lambda f: f.timestamp_s))
    mux_fused = fuse_files([mux_path], min_fall_quorum=2)
    assert mux_fused["node_count"] == 2
    assert mux_fused["fused_fall_count"] == 1
