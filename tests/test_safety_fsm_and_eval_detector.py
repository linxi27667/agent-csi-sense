"""Tests for multi-feature IndoorSafetyStateMachine and JSONL replay confusion-matrix evaluator (`eval-detector`)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from agent_csi_sense.cli import main as cli_main
from agent_csi_sense.eval_detector import EVAL_CLASSES, evaluate_jsonl_recordings
from agent_csi_sense.mcp_server import handle_rpc_request
from agent_csi_sense.models import CsiFrame, DataSourceType
from agent_csi_sense.protocol import frame_to_json_record, write_jsonl
from agent_csi_sense.safety_fsm import IndoorSafetyStateMachine, SafetyFsmConfig, SafetyState


def _clamp_i8(val: float) -> int:
    return max(-127, min(127, int(round(val))))


def _synth_custom_recording(
    mode: str,
    *,
    sample_rate_hz: float = 20.0,
    n_subcarriers: int = 56,
    seed: int = 77,
) -> list[CsiFrame]:
    """Generate physics-grounded synthetic CSI recordings for safety FSM validation."""
    rng = np.random.default_rng(seed)
    sc_idx = np.arange(n_subcarriers, dtype=np.float64)
    center = n_subcarriers / 2.0
    human_gain = np.exp(-0.5 * ((sc_idx - center) / max(4.0, n_subcarriers / 5.0)) ** 2)
    # Narrow localized gain for small pet crossing edge subcarriers (~12% spread)
    pet_gain = np.exp(-0.5 * ((sc_idx - 5.0) / 1.8) ** 2)
    base_amp = 78.0 + 7.0 * np.sin(sc_idx * 0.22)
    base_phase = np.linspace(-0.75, 0.75, n_subcarriers) + 0.12 * np.cos(sc_idx * 0.35)

    durations = {
        "fall_and_stillness": 24.0,
        "pet_and_brief_sit": 26.0,
        "prolonged_stillness": 26.0,
        "breathing_apnea": 30.0,
    }
    n_frames = int(round(durations[mode] * sample_rate_hz))
    frames: list[CsiFrame] = []

    for idx in range(n_frames):
        t = idx / sample_rate_hz
        amp = base_amp.copy()
        phase = base_phase.copy()
        noise_a = 0.35
        noise_p = 0.008
        rssi = -56
        label = "empty"

        if mode == "fall_and_stillness":
            if t < 5.0:
                label = "empty"
            elif t < 11.0:
                label = "walking"
                w = math.sin(2.0 * math.pi * 1.15 * t)
                amp = amp + human_gain * (15.0 + 16.0 * w)
                phase = phase + 0.40 * np.sin(2.0 * math.pi * 1.15 * t + sc_idx * 0.05)
                noise_a, noise_p, rssi = 0.85, 0.02, -46
            elif t < 11.45:
                label = "fall"
                k = int(round((t - 11.0) * sample_rate_hz))
                fall_pattern = (0.15, 1.55, 1.65, -1.25, -1.15, 1.70, 1.60, 0.85, 0.65)
                pulse = fall_pattern[min(k, len(fall_pattern) - 1)]
                amp = amp + human_gain * (28.0 * (1.0 if k % 2 == 0 else -0.85))
                phase = phase + pulse
                noise_a, noise_p, rssi = 1.1, 0.035, -42
            else:
                label = "post_fall_stillness"
                sh_br = math.sin(2.0 * math.pi * 0.25 * t)
                amp = amp - 10.0 + human_gain * (8.0 + 1.8 * sh_br)
                phase = phase + 0.65 + human_gain * (0.06 * sh_br)
                noise_a, noise_p, rssi = 0.35, 0.01, -52

        elif mode == "pet_and_brief_sit":
            if t < 5.0:
                label = "empty"
            elif 6.0 <= t < 9.0:
                # Localized pet scampering on edge subcarriers (narrow spatial spread)
                label = "pet_disturbance"
                pw = math.sin(2.0 * math.pi * 2.4 * t)
                amp = amp + pet_gain * (12.0 + 11.0 * pw)
                phase = phase + pet_gain * (1.1 * pw)
                noise_a, noise_p, rssi = 0.45, 0.012, -53
            elif abs(t - 11.0) < 0.025:
                # Single-frame door slam spike (fails 3-frame debounce)
                label = "door_slam_1frame"
                amp = amp + human_gain * 24.0
                phase = phase + 1.9
                rssi = -46
            elif 13.0 <= t < 16.5:
                # Human walks into room
                label = "walking"
                w = math.sin(2.0 * math.pi * 1.1 * t)
                amp = amp + human_gain * (14.0 + 15.0 * w)
                phase = phase + 0.35 * np.sin(2.0 * math.pi * 1.1 * t + sc_idx * 0.05)
                noise_a, noise_p, rssi = 0.75, 0.02, -47
            elif 16.5 <= t < 18.0:
                # Brief controlled sit-down (moderate Doppler without multi-frame impact acceleration)
                label = "brief_sit"
                frac = (t - 16.5) / 1.5
                sit_env = math.sin(math.pi * frac)
                amp = amp + human_gain * (11.0 + 8.0 * sit_env)
                phase = phase + human_gain * (0.42 * sit_env)
                noise_a, noise_p, rssi = 0.50, 0.015, -48
            else:
                # Normal seated breathing after sitting down (moderate micro-motion)
                label = "breathing"
                br = math.sin(2.0 * math.pi * 0.25 * t)
                amp = amp + human_gain * (12.0 + 8.5 * br)
                phase = phase + human_gain * (0.30 * br)
                noise_a, noise_p, rssi = 0.45, 0.012, -48

        elif mode == "prolonged_stillness":
            if t < 5.0:
                label = "empty"
            elif t < 9.0:
                label = "walking"
                w = math.sin(2.0 * math.pi * 1.1 * t)
                amp = amp + human_gain * (15.0 + 14.0 * w)
                phase = phase + 0.36 * np.sin(2.0 * math.pi * 1.1 * t + sc_idx * 0.05)
                noise_a, noise_p, rssi = 0.80, 0.02, -46
            elif t < 22.0:
                # Person becomes unusually still/unresponsive while remaining in room (DC offset stays high)
                label = "prolonged_stillness"
                amp = amp + human_gain * 11.5
                phase = phase + 0.25
                noise_a, noise_p, rssi = 0.35, 0.008, -49
            else:
                # Recovery movement exits PROLONGED_STILLNESS via hysteresis
                label = "walking"
                w = math.sin(2.0 * math.pi * 1.2 * t)
                amp = amp + human_gain * (16.0 + 16.0 * w)
                phase = phase + 0.42 * np.sin(2.0 * math.pi * 1.2 * t + sc_idx * 0.05)
                noise_a, noise_p, rssi = 0.85, 0.02, -46

        elif mode == "breathing_apnea":
            if t < 5.0:
                label = "empty"
            elif t < 19.0:
                label = "breathing"
                br = math.sin(2.0 * math.pi * 0.25 * t)
                amp = amp + human_gain * (12.0 + 9.0 * br)
                phase = phase + human_gain * (0.28 * br)
                noise_a, noise_p, rssi = 0.42, 0.012, -48
            else:
                # Breathing ceases while body stays present (apnea)
                label = "apnea"
                amp = amp + human_gain * 11.0
                phase = phase + 0.15
                noise_a, noise_p, rssi = 0.38, 0.01, -49

        a_noisy = amp + rng.normal(0.0, noise_a, size=n_subcarriers)
        p_noisy = phase + rng.normal(0.0, noise_p, size=n_subcarriers)
        i_vals = [_clamp_i8(float(v)) for v in (a_noisy * np.cos(p_noisy))]
        q_vals = [_clamp_i8(float(v)) for v in (a_noisy * np.sin(p_noisy))]
        frames.append(
            CsiFrame(
                timestamp_s=round(t, 6),
                node_id=1,
                seq=idx,
                n_antennas=1,
                n_subcarriers=n_subcarriers,
                channel_freq_mhz=2437,
                rssi_dbm=rssi,
                noise_floor_dbm=-92,
                i_values=i_vals,
                q_values=q_vals,
                data_source=DataSourceType.SYNTHETIC,
                scenario_label=label,
            )
        )
    return frames


def test_safety_fsm_fall_stillness_breathing_and_anti_fp_pet_brief_sit() -> None:
    # 1. Fall + post-fall stillness -> reaches FALL_CANDIDATE then FALL_CONFIRMED
    fall_frames = _synth_custom_recording("fall_and_stillness")
    fsm_fall = IndoorSafetyStateMachine(SafetyFsmConfig(prolonged_stillness_s=12.0))
    res_fall = fsm_fall.analyze_frames(fall_frames)
    assert res_fall["clinical_grade"] is False
    assert res_fall["is_simulated_or_unverified"] is True
    assert res_fall["state_counts"][SafetyState.FALL_CANDIDATE.value] > 0
    assert res_fall["state_counts"][SafetyState.FALL_CONFIRMED.value] > 0

    # 2. Pet + single-frame door slam + brief sit-down -> ZERO fall/stillness/breathing false alarms!
    dist_frames = _synth_custom_recording("pet_and_brief_sit")
    fsm_dist = IndoorSafetyStateMachine(SafetyFsmConfig(prolonged_stillness_s=12.0))
    res_dist = fsm_dist.analyze_frames(dist_frames)
    assert res_dist["state_counts"][SafetyState.FALL_CONFIRMED.value] == 0
    assert res_dist["state_counts"][SafetyState.PROLONGED_STILLNESS.value] == 0
    assert res_dist["state_counts"][SafetyState.BREATHING_ANOMALY.value] == 0

    # 3. Prolonged stillness with hysteresis exit on recovery walking
    still_frames = _synth_custom_recording("prolonged_stillness")
    fsm_still = IndoorSafetyStateMachine(SafetyFsmConfig(prolonged_stillness_s=8.0))
    res_still = fsm_still.analyze_frames(still_frames)
    assert res_still["state_counts"][SafetyState.PROLONGED_STILLNESS.value] > 0
    assert res_still["state_counts"][SafetyState.FALL_CONFIRMED.value] == 0
    # Hysteresis exit: final state returns to NORMAL_ACTIVE when walking resumes
    assert res_still["snapshots"][-1].state == SafetyState.NORMAL_ACTIVE

    # 4. Breathing anomaly (apnea after prior valid breathing)
    apnea_frames = _synth_custom_recording("breathing_apnea")
    fsm_apnea = IndoorSafetyStateMachine(SafetyFsmConfig(prolonged_stillness_s=20.0, apnea_duration_s=4.0))
    res_apnea = fsm_apnea.analyze_frames(apnea_frames)
    assert res_apnea["state_counts"][SafetyState.BREATHING_ANOMALY.value] > 0
    assert res_apnea["state_counts"][SafetyState.FALL_CONFIRMED.value] == 0


def test_eval_detector_batch_jsonl_confusion_matrix_latency_html_cli_and_mcp(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir()

    # Recording A: inline JSONL ground_truth_intervals header (fall)
    fall_path = rec_dir / "rec_fall.jsonl"
    fall_frames = _synth_custom_recording("fall_and_stillness")
    with fall_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(
            json.dumps(
                {
                    "type": "ground_truth_intervals",
                    "intervals": [{"label": "fall", "start_s": 11.0, "end_s": 24.0}],
                }
            )
            + "\n"
        )
        for fr in fall_frames:
            fh.write(json.dumps(frame_to_json_record(fr), separators=(",", ":")) + "\n")

    # Recording B: per-frame labels (pet + door slam + brief sit distractors -> 0 alarms)
    dist_path = rec_dir / "rec_distractors.jsonl"
    write_jsonl(dist_path, _synth_custom_recording("pet_and_brief_sit"))

    # Recording C: external annotations manifest (prolonged_stillness)
    still_path = rec_dir / "rec_stillness.jsonl"
    write_jsonl(still_path, _synth_custom_recording("prolonged_stillness"))

    # Recording D: per-frame labels (apnea -> breathing_anomaly)
    apnea_path = rec_dir / "rec_apnea.jsonl"
    write_jsonl(apnea_path, _synth_custom_recording("breathing_apnea"))

    ann_path = tmp_path / "batch_annotations.json"
    ann_path.write_text(
        json.dumps(
            {
                "recordings": [
                    {
                        "file": "rec_stillness.jsonl",
                        "intervals": [{"label": "prolonged_stillness", "start_s": 9.0, "end_s": 22.0}],
                    }
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    out_json = tmp_path / "eval_report.json"
    out_html = tmp_path / "eval_report.html"

    rep = evaluate_jsonl_recordings(
        rec_dir,
        annotations_path=ann_path,
        fsm_config=SafetyFsmConfig(prolonged_stillness_s=8.0, apnea_duration_s=4.0),
        out_json=out_json,
        out_html=out_html,
    )

    assert rep["clinical_grade"] is False
    assert rep["is_simulated_or_unverified"] is True
    assert rep["data_source"] == "replay_synthetic"
    assert rep["summary"]["recordings_evaluated"] == 4
    assert rep["confusion_matrix"]["labels"] == list(EVAL_CLASSES)
    assert len(rep["confusion_matrix"]["matrix"]) == 4

    em = rep["summary"]["episode_metrics"]
    assert em["per_class"]["fall"]["tp"] == 1
    assert em["per_class"]["fall"]["fp"] == 0
    assert em["per_class"]["prolonged_stillness"]["tp"] == 1
    assert em["per_class"]["breathing_anomaly"]["tp"] == 1
    assert em["precision"] >= 0.75
    assert em["recall"] == 1.0
    assert em["f1"] >= 0.85
    assert em["detection_latency_ms"]["count"] == 3
    assert em["detection_latency_ms"]["mean_ms"] is not None and em["detection_latency_ms"]["mean_ms"] >= 0.0

    # Distractors (pet, door slam, brief sit) must achieve 100% rejection
    assert rep["summary"]["distractor_rejection"]["total"] >= 3
    assert rep["summary"]["distractor_rejection"]["rejection_rate"] == 1.0

    # Zero-CDN offline HTML+SVG report verification
    assert out_json.is_file() and out_html.is_file()
    html_txt = out_html.read_text(encoding="utf-8")
    assert "Frame-Level Confusion Matrix" in html_txt
    assert "clinical_grade=False" in html_txt
    assert "<svg" in html_txt
    assert not re.search(r"""<(?:script|link|img)[^>]+(?:src|href)\s*=\s*["']https?://""", html_txt, re.IGNORECASE)
    stripped_ns = html_txt.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "http://" not in stripped_ns and "https://" not in stripped_ns

    # CLI eval-detector roundtrip + --fail-min-f1 gate
    cli_html = tmp_path / "cli_eval.html"
    rc_ok = cli_main(
        [
            "eval-detector",
            "--inputs",
            str(rec_dir),
            "--annotations",
            str(ann_path),
            "--stillness-alert-s",
            "8.0",
            "--apnea-duration-s",
            "4.0",
            "--out-html",
            str(cli_html),
            "--fail-min-f1",
            "0.8",
        ]
    )
    assert rc_ok == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["summary"]["episode_metrics"]["f1"] >= 0.8
    assert cli_html.is_file()

    # MCP csi_eval_detector dispatch
    mcp_resp = handle_rpc_request(
        {
            "jsonrpc": "2.0",
            "id": 910,
            "method": "tools/call",
            "params": {
                "name": "csi_eval_detector",
                "arguments": {
                    "input_paths": [str(fall_path), str(dist_path)],
                    "stillness_alert_s": 12.0,
                },
            },
        }
    )
    assert mcp_resp is not None and mcp_resp["result"]["isError"] is False
    mcp_data = json.loads(mcp_resp["result"]["content"][0]["text"])
    assert mcp_data["summary"]["episode_metrics"]["per_class"]["fall"]["tp"] == 1
    assert mcp_data["summary"]["episode_metrics"]["fp"] == 0

    # CLI --fail-min-f1 returns exit code 2 when an impossible ground truth interval misses recall
    miss_ann = tmp_path / "impossible_gt.json"
    miss_ann.write_text(
        json.dumps({"intervals": [{"label": "fall", "start_s": 1.0, "end_s": 2.0}]}),
        encoding="utf-8",
    )
    rc_fail = cli_main(
        [
            "eval-detector",
            "--inputs",
            str(dist_path),
            "--annotations",
            str(miss_ann),
            "--fail-min-f1",
            "0.5",
        ]
    )
    assert rc_fail == 2
    capsys.readouterr()


def test_safety_fsm_fall_candidate_cancelled_on_quick_recovery() -> None:
    """Brief high-Doppler drop followed immediately by active walking cancels FALL_CANDIDATE without FALL_CONFIRMED."""
    frames = _synth_custom_recording("fall_and_stillness")
    # Replace post-fall stillness frames (t >= 11.45s) with vigorous walking frames -> recovery!
    walk_donor = [f for f in frames if f.scenario_label == "walking"]
    patched: list[CsiFrame] = []
    w_idx = 0
    for fr in frames:
        if fr.timestamp_s >= 11.45:
            src = walk_donor[w_idx % len(walk_donor)]
            w_idx += 1
            patched.append(
                fr.model_copy(
                    update={
                        "i_values": list(src.i_values),
                        "q_values": list(src.q_values),
                        "scenario_label": "walking",
                    }
                )
            )
        else:
            patched.append(fr)

    fsm = IndoorSafetyStateMachine(SafetyFsmConfig(fall_confirm_timeout_s=3.0))
    res = fsm.analyze_frames(patched)
    assert res["state_counts"][SafetyState.FALL_CANDIDATE.value] > 0
    assert res["state_counts"][SafetyState.FALL_CONFIRMED.value] == 0
    assert res["anti_fp_stats"]["brief_sit_rejections"] >= 1

