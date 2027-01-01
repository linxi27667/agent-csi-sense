"""Deterministic offline multi-scenario evaluation benchmark engine (strictly SYNTHETIC).

Evaluates Presence Accuracy/F1, Breathing MAE/RMSE/Coverage, and Fall
Precision/Recall/F1/FAR/Detection Latency across standardized synthetic
scenarios, and generates a zero-CDN single-file HTML+SVG report.

Honesty contract: all outputs carry `data_source="synthetic"`,
`is_simulated_or_unverified=True`, `clinical_grade=False`, and
`validation_status="unvalidated_prototype"`.
"""

from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from agent_csi_sense import __version__
from agent_csi_sense.calibration import (
    build_pipeline_config_from_calibration,
    load_calibration_profile,
)
from agent_csi_sense.detectors import PipelineConfig, SensingPipeline
from agent_csi_sense.models import (
    DEFAULT_DISCLAIMER,
    CsiFrame,
    DataSourceType,
    VitalStatus,
)

BENCHMARK_SCENARIOS: tuple[str, ...] = (
    "empty_room",
    "static_presence",
    "slow_breathing",
    "fast_breathing",
    "walking",
    "fall_stillness",
    "false_alarm_disturbance",
)

SCENARIO_DESCRIPTIONS: dict[str, str] = {
    "empty_room": "Unoccupied room baseline (zero-presence & zero-false-alarm check)",
    "static_presence": "Empty calibration followed by static seated presence (15.0 BPM normal breathing)",
    "slow_breathing": "Empty calibration followed by slow resting respiration (10.0 BPM / 0.167 Hz)",
    "fast_breathing": "Empty calibration followed by rapid respiration (24.0 BPM / 0.40 Hz)",
    "walking": "Empty calibration followed by sustained walking (high motion without fall false positives)",
    "fall_stillness": "Empty -> breathing -> walking -> fall impulse -> post-fall stillness recovery test",
    "false_alarm_disturbance": "Empty room with brief door-slam spikes & low-cross-section pet motion transients",
}


def _clamp_i8(val: float) -> int:
    return max(-127, min(127, int(round(val))))


@dataclass(slots=True)
class GroundTruthFrame:
    frame: CsiFrame
    present: bool | None  # None excludes ambiguous post-fall stillness from motion-presence accuracy
    breathing_bpm: float | None  # Steady-state target BPM when breathing window is filled
    phase_label: str


@dataclass(slots=True)
class ScenarioSpec:
    name: str
    description: str
    gt_frames: list[GroundTruthFrame]
    fall_onsets_s: list[float]
    expect_stillness: int
    target_breathing_bpm: float | None


def _build_scenario_frames(
    scenario: str,
    *,
    sample_rate_hz: float = 20.0,
    n_subcarriers: int = 56,
    seed: int = 42,
) -> ScenarioSpec:
    if scenario not in BENCHMARK_SCENARIOS:
        raise ValueError(
            f"Unknown benchmark scenario '{scenario}'. Available: {', '.join(BENCHMARK_SCENARIOS)}"
        )

    rng = np.random.default_rng(seed)
    sc_idx = np.arange(n_subcarriers, dtype=np.float64)
    center_sc = n_subcarriers / 2.0
    sigma_sc = max(4.0, n_subcarriers / 6.0)
    sc_gain = np.exp(-0.5 * ((sc_idx - center_sc) / sigma_sc) ** 2)
    # Localized low-subcarrier gain for small pet / peripheral door disturbance
    pet_gain = np.exp(-0.5 * ((sc_idx - n_subcarriers * 0.18) / max(2.5, n_subcarriers / 12.0)) ** 2)
    base_amp = 78.0 + 8.0 * np.sin(sc_idx * 0.22)
    base_phase = np.linspace(-0.8, 0.8, n_subcarriers) + 0.15 * np.cos(sc_idx * 0.35)

    durations: dict[str, float] = {
        "empty_room": 20.0,
        "static_presence": 34.0,
        "slow_breathing": 42.0,
        "fast_breathing": 34.0,
        "walking": 24.0,
        "fall_stillness": 36.0,
        "false_alarm_disturbance": 30.0,
    }
    duration_s = durations[scenario]
    n_frames = max(1, int(round(duration_s * sample_rate_hz)))

    target_br_map: dict[str, float | None] = {
        "empty_room": None,
        "static_presence": 15.0,
        "slow_breathing": 10.0,
        "fast_breathing": 24.0,
        "walking": None,
        "fall_stillness": 15.0,
        "false_alarm_disturbance": None,
    }
    br_bpm = target_br_map[scenario] or 15.0
    br_hz = br_bpm / 60.0
    hr_hz = 72.0 / 60.0

    fall_onsets: list[float] = [20.0] if scenario == "fall_stillness" else []
    expect_stillness = 1 if scenario == "fall_stillness" else 0
    gt_frames: list[GroundTruthFrame] = []

    for frame_idx in range(n_frames):
        t = frame_idx / sample_rate_hz
        amp = base_amp.copy()
        phase = base_phase.copy()
        noise_amp = 0.35
        noise_phase = 0.008
        rssi = -56
        gt_present: bool | None = False
        gt_br: float | None = None
        phase_label = "empty"

        if scenario == "empty_room":
            phase_label = "empty"
            gt_present = False
        elif scenario in ("static_presence", "slow_breathing", "fast_breathing"):
            if t < 6.0:
                phase_label = "empty"
                gt_present = False
            else:
                phase_label = "breathing"
                gt_present = True
                br_wave = math.sin(2.0 * math.pi * br_hz * t)
                hr_wave = math.sin(2.0 * math.pi * hr_hz * t)
                amp = amp + sc_gain * (12.0 + 8.5 * br_wave + 2.2 * hr_wave)
                phase = phase + sc_gain * (0.28 * br_wave + 0.07 * hr_wave)
                noise_amp = 0.45
                noise_phase = 0.012
                rssi = -48
                # Steady-state evaluation after BreathingExtractor window fills cleanly
                steady_start = 22.0 if scenario == "slow_breathing" else 17.5
                if t >= steady_start:
                    gt_br = br_bpm
        elif scenario == "walking":
            if t < 6.0:
                phase_label = "empty"
                gt_present = False
            else:
                phase_label = "walking"
                gt_present = True
                walk_wave = math.sin(2.0 * math.pi * 1.15 * t)
                walk_env = 0.6 + 0.4 * math.sin(2.0 * math.pi * 0.35 * t)
                amp = amp + sc_gain * (16.0 + 18.0 * walk_env * walk_wave)
                phase = phase + 0.45 * walk_env * np.sin(2.0 * math.pi * 1.15 * t + sc_idx * 0.05)
                noise_amp = 0.9
                noise_phase = 0.025
                rssi = -45
        elif scenario == "fall_stillness":
            if t < 6.0:
                phase_label = "empty"
                gt_present = False
            elif t < 14.0:
                phase_label = "breathing"
                gt_present = True
                br_wave = math.sin(2.0 * math.pi * br_hz * t)
                hr_wave = math.sin(2.0 * math.pi * hr_hz * t)
                amp = amp + sc_gain * (12.0 + 8.5 * br_wave + 2.2 * hr_wave)
                phase = phase + sc_gain * (0.28 * br_wave + 0.07 * hr_wave)
                noise_amp = 0.45
                noise_phase = 0.012
                rssi = -48
            elif t < 20.0:
                phase_label = "walking"
                gt_present = True
                walk_wave = math.sin(2.0 * math.pi * 1.15 * t)
                walk_env = 0.6 + 0.4 * math.sin(2.0 * math.pi * 0.35 * t)
                amp = amp + sc_gain * (16.0 + 18.0 * walk_env * walk_wave)
                phase = phase + 0.45 * walk_env * np.sin(2.0 * math.pi * 1.15 * t + sc_idx * 0.05)
                noise_amp = 0.9
                noise_phase = 0.025
                rssi = -45
            elif t < 20.45:
                phase_label = "fall"
                gt_present = True
                # Phase-invariant body-drop acceleration + impact-rebound profile (within +-pi unwrap range)
                k = int(round((t - 20.0) * sample_rate_hz))
                fall_pattern = (0.1, 1.5, 1.6, -1.2, -1.1, 1.7, 1.6, 0.8, 0.65)
                pulse = fall_pattern[min(k, len(fall_pattern) - 1)]
                amp = amp + sc_gain * (28.0 * (1.0 if k % 2 == 0 else -0.8))
                phase = phase + pulse
                noise_amp = 1.2
                noise_phase = 0.04
                rssi = -42
            elif t < 31.0:
                phase_label = "post_fall_stillness"
                gt_present = None  # Lying still near floor: stillness is verified via fall detector
                shallow_br = math.sin(2.0 * math.pi * br_hz * t)
                amp = amp - 10.0 + sc_gain * (6.0 + 2.5 * shallow_br)
                phase = phase + 0.65 + sc_gain * (0.09 * shallow_br)
                noise_amp = 0.35
                noise_phase = 0.01
                rssi = -52
            else:
                phase_label = "empty"
                gt_present = False
        elif scenario == "false_alarm_disturbance":
            # Empty room with non-fall disturbances that MUST NOT trigger fall alarms:
            # 1) Single-frame RF/door-slam impulse at t=10.0s (rejected by 3-frame debounce)
            # 2) Smooth damped door-open/close swing at t=16.0s..16.35s (sub-fall acceleration)
            # 3) Localized pet motion at t=21.0s..24.0s (gentle low-subcarrier ripple)
            gt_present = False
            if abs(t - 10.0) < 0.025:
                phase_label = "door_slam_1frame"
                amp = amp + sc_gain * 22.0
                phase = phase + 1.8
                rssi = -47
            elif 16.0 <= t < 16.35:
                phase_label = "door_swing"
                gt_present = None
                frac = (t - 16.0) / 0.35
                swing = math.sin(math.pi * frac)
                amp = amp + sc_gain * (9.0 * swing)
                phase = phase + 0.55 * swing
                rssi = -51
            elif 21.0 <= t < 24.0:
                phase_label = "pet_disturbance"
                # Small pet crossing edge subcarriers: moderate motion, no fall-level acceleration
                gt_present = None  # Ambiguous non-human motion; primary check is 0 fall false alarms
                pet_wave = math.sin(2.0 * math.pi * 1.8 * t)
                amp = amp + pet_gain * (5.0 + 4.5 * pet_wave)
                phase = phase + pet_gain * (0.18 * pet_wave)
                noise_amp = 0.55
                noise_phase = 0.015
                rssi = -53

        a_noisy = amp + rng.normal(0.0, noise_amp, size=n_subcarriers)
        p_noisy = phase + rng.normal(0.0, noise_phase, size=n_subcarriers)
        i_vec = [_clamp_i8(float(v)) for v in (a_noisy * np.cos(p_noisy))]
        q_vec = [_clamp_i8(float(v)) for v in (a_noisy * np.sin(p_noisy))]

        frame = CsiFrame(
            timestamp_s=round(t, 6),
            node_id=1,
            seq=frame_idx,
            n_antennas=1,
            n_subcarriers=n_subcarriers,
            channel_freq_mhz=2437,
            rssi_dbm=rssi,
            noise_floor_dbm=-92,
            i_values=i_vec,
            q_values=q_vec,
            data_source=DataSourceType.SYNTHETIC,
            scenario_label=phase_label,
        )
        gt_frames.append(
            GroundTruthFrame(
                frame=frame,
                present=gt_present,
                breathing_bpm=gt_br,
                phase_label=phase_label,
            )
        )

    return ScenarioSpec(
        name=scenario,
        description=SCENARIO_DESCRIPTIONS[scenario],
        gt_frames=gt_frames,
        fall_onsets_s=fall_onsets,
        expect_stillness=expect_stillness,
        target_breathing_bpm=target_br_map[scenario] if scenario in ("static_presence", "slow_breathing", "fast_breathing") else None,
    )


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0.0 else 0.0


def _compute_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * prec * rec, prec + rec)
    return round(prec, 4), round(rec, 4), round(f1, 4)


def run_benchmark(
    *,
    scenarios: list[str] | tuple[str, ...] | None = None,
    seeds: list[int] | tuple[int, ...] = (42,),
    sample_rate_hz: float = 20.0,
    n_subcarriers: int = 56,
    calib_frames: int = 100,
    presence_settle_s: float = 1.0,
    calibration_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run deterministic multi-scenario evaluation and compute real pipeline metrics."""
    selected = list(scenarios) if scenarios else list(BENCHMARK_SCENARIOS)
    for sc in selected:
        if sc not in BENCHMARK_SCENARIOS:
            raise ValueError(
                f"Unknown benchmark scenario '{sc}'. Available: {', '.join(BENCHMARK_SCENARIOS)}"
            )
    seed_list = [int(s) for s in seeds] if seeds else [42]
    cal_profile = load_calibration_profile(calibration_path) if calibration_path is not None else None

    # Global accumulators
    pres_tp = pres_fp = pres_tn = pres_fn = 0
    br_errors: list[float] = []
    br_eval_total = 0
    br_valid_total = 0
    fall_tp = fall_fp = fall_fn = 0
    fall_latencies: list[float] = []
    stillness_confirmed = 0
    stillness_expected = 0
    total_frames = 0
    total_duration_s = 0.0

    scenario_reports: list[dict[str, Any]] = []

    for sc_name in selected:
        sc_tp = sc_fp = sc_tn = sc_fn = 0
        sc_br_errs: list[float] = []
        sc_br_preds: list[float] = []
        sc_br_eval = 0
        sc_br_valid = 0
        sc_fall_tp = sc_fall_fp = sc_fall_fn = 0
        sc_fall_lats: list[float] = []
        sc_still_ok = 0
        sc_still_exp = 0
        sc_frames = 0
        sc_dur = 0.0
        sc_desc = SCENARIO_DESCRIPTIONS[sc_name]
        sc_target_br: float | None = None

        for seed in seed_list:
            spec = _build_scenario_frames(
                sc_name,
                sample_rate_hz=sample_rate_hz,
                n_subcarriers=n_subcarriers,
                seed=seed,
            )
            sc_target_br = spec.target_breathing_bpm
            base_cfg = PipelineConfig(
                sample_rate_hz=sample_rate_hz,
                presence_calib_frames=calib_frames,
            )
            pipe_cfg = (
                build_pipeline_config_from_calibration(cal_profile, base_cfg)
                if cal_profile is not None
                else base_cfg
            )
            pipeline = SensingPipeline(pipe_cfg)
            snaps = []
            events = []
            for gt in spec.gt_frames:
                snap, evts = pipeline.process_frame(gt.frame)
                snaps.append(snap)
                events.extend(evts)

            dur = (
                spec.gt_frames[-1].frame.timestamp_s - spec.gt_frames[0].frame.timestamp_s
                if len(spec.gt_frames) > 1
                else 0.0
            )
            sc_frames += len(spec.gt_frames)
            sc_dur += dur

            # Detect phase transition timestamps so brief filter settle at exact switch edge is excluded cleanly
            transition_ts: list[float] = []
            for idx in range(1, len(spec.gt_frames)):
                if spec.gt_frames[idx].present != spec.gt_frames[idx - 1].present:
                    transition_ts.append(spec.gt_frames[idx].frame.timestamp_s)

            for idx, (gt, snap) in enumerate(zip(spec.gt_frames, snaps, strict=True)):
                ts = gt.frame.timestamp_s
                # Presence evaluation (post-calibration, outside 1s switch settle edge)
                if idx >= calib_frames and gt.present is not None:
                    in_settle = any(0.0 <= (ts - t_tr) < presence_settle_s for t_tr in transition_ts)
                    if not in_settle:
                        if gt.present and snap.presence_detected:
                            sc_tp += 1
                        elif not gt.present and snap.presence_detected:
                            sc_fp += 1
                        elif not gt.present and not snap.presence_detected:
                            sc_tn += 1
                        else:
                            sc_fn += 1

                # Breathing evaluation (steady-state segments where gt.breathing_bpm is defined)
                if gt.breathing_bpm is not None:
                    sc_br_eval += 1
                    if snap.breathing.status in {VitalStatus.VALID, VitalStatus.DEGRADED}:
                        sc_br_valid += 1
                        err = snap.breathing.value_bpm - gt.breathing_bpm
                        sc_br_errs.append(err)
                        sc_br_preds.append(snap.breathing.value_bpm)

            # Fall & post-fall stillness evaluation
            fall_events = [e for e in events if e.event_type == "fall_detected"]
            still_events = [e for e in events if e.event_type == "post_fall_stillness"]
            matched_event_ids: set[str] = set()

            for onset_s in spec.fall_onsets_s:
                cand = [
                    e
                    for e in fall_events
                    if (onset_s - 0.25) <= e.timestamp_s <= (onset_s + 3.0)
                    and e.event_id not in matched_event_ids
                ]
                if cand:
                    first_hit = min(cand, key=lambda e: e.timestamp_s)
                    matched_event_ids.add(first_hit.event_id)
                    sc_fall_tp += 1
                    sc_fall_lats.append(max(0.0, first_hit.timestamp_s - onset_s))
                else:
                    sc_fall_fn += 1

            for e in fall_events:
                if e.event_id not in matched_event_ids:
                    sc_fall_fp += 1

            sc_still_exp += spec.expect_stillness
            if spec.expect_stillness > 0 and still_events:
                sc_still_ok += min(spec.expect_stillness, len(still_events))

        pres_tp += sc_tp
        pres_fp += sc_fp
        pres_tn += sc_tn
        pres_fn += sc_fn
        br_errors.extend(sc_br_errs)
        br_eval_total += sc_br_eval
        br_valid_total += sc_br_valid
        fall_tp += sc_fall_tp
        fall_fp += sc_fall_fp
        fall_fn += sc_fall_fn
        fall_latencies.extend(sc_fall_lats)
        stillness_confirmed += sc_still_ok
        stillness_expected += sc_still_exp
        total_frames += sc_frames
        total_duration_s += sc_dur

        sc_pres_total = sc_tp + sc_fp + sc_tn + sc_fn
        sc_pres_acc = round(_safe_div(sc_tp + sc_tn, sc_pres_total), 4) if sc_pres_total else None
        _, _, sc_pres_f1 = _compute_prf(sc_tp, sc_fp, sc_fn)
        sc_br_cov = round(_safe_div(sc_br_valid, sc_br_eval), 4) if sc_br_eval else None
        sc_br_mae = round(float(np.mean(np.abs(sc_br_errs))), 3) if sc_br_errs else None
        sc_br_rmse = round(float(np.sqrt(np.mean(np.square(sc_br_errs)))), 3) if sc_br_errs else None
        sc_br_med = round(float(np.median(sc_br_preds)), 2) if sc_br_preds else None
        sc_fall_p, sc_fall_r, sc_fall_f1 = _compute_prf(sc_fall_tp, sc_fall_fp, sc_fall_fn)
        sc_dur_h = sc_dur / 3600.0

        scenario_reports.append(
            {
                "scenario": sc_name,
                "description": sc_desc,
                "frames": sc_frames,
                "duration_s": round(sc_dur, 2),
                "presence": {
                    "evaluated_frames": sc_pres_total,
                    "accuracy": sc_pres_acc,
                    "f1": sc_pres_f1 if (sc_tp + sc_fn + sc_fp) > 0 else None,
                    "tp": sc_tp,
                    "fp": sc_fp,
                    "tn": sc_tn,
                    "fn": sc_fn,
                },
                "breathing": {
                    "target_bpm": sc_target_br,
                    "median_pred_bpm": sc_br_med,
                    "evaluated_frames": sc_br_eval,
                    "valid_frames": sc_br_valid,
                    "coverage": sc_br_cov,
                    "mae_bpm": sc_br_mae,
                    "rmse_bpm": sc_br_rmse,
                },
                "fall": {
                    "tp": sc_fall_tp,
                    "fp": sc_fall_fp,
                    "fn": sc_fall_fn,
                    "precision": sc_fall_p if (sc_fall_tp + sc_fall_fp) > 0 else None,
                    "recall": sc_fall_r if (sc_fall_tp + sc_fall_fn) > 0 else None,
                    "f1": sc_fall_f1 if (sc_fall_tp + sc_fall_fp + sc_fall_fn) > 0 else None,
                    "false_alarm_rate_per_hour": round(_safe_div(sc_fall_fp, sc_dur_h), 3) if sc_dur_h > 0 else 0.0,
                    "mean_detection_latency_s": round(float(np.mean(sc_fall_lats)), 3) if sc_fall_lats else None,
                    "post_fall_stillness_confirmed": sc_still_ok,
                    "expected_stillness_episodes": sc_still_exp,
                },
            }
        )

    pres_total = pres_tp + pres_fp + pres_tn + pres_fn
    pres_acc = round(_safe_div(pres_tp + pres_tn, pres_total), 4)
    pres_p, pres_r, pres_f1 = _compute_prf(pres_tp, pres_fp, pres_fn)

    br_cov = round(_safe_div(br_valid_total, br_eval_total), 4) if br_eval_total else 0.0
    br_mae = round(float(np.mean(np.abs(br_errors))), 3) if br_errors else None
    br_rmse = round(float(np.sqrt(np.mean(np.square(br_errors)))), 3) if br_errors else None

    fall_p, fall_r, fall_f1 = _compute_prf(fall_tp, fall_fp, fall_fn)
    total_hours = total_duration_s / 3600.0
    fall_far = round(_safe_div(fall_fp, total_hours), 3) if total_hours > 0 else 0.0

    return {
        "schema_version": "1.0.0",
        "package": "agent-csi-sense",
        "version": __version__,
        "data_source": DataSourceType.SYNTHETIC.value,
        "is_simulated_or_unverified": True,
        "clinical_grade": False,
        "validation_status": "unvalidated_prototype",
        "disclaimer": DEFAULT_DISCLAIMER,
        "config": {
            "scenarios": selected,
            "seeds": seed_list,
            "sample_rate_hz": sample_rate_hz,
            "n_subcarriers": n_subcarriers,
            "calib_frames": calib_frames,
            "presence_settle_s": presence_settle_s,
            "calibration_profile": cal_profile.profile_name if cal_profile is not None else None,
        },
        "summary": {
            "scenarios_run": len(selected),
            "total_frames": total_frames,
            "total_duration_s": round(total_duration_s, 2),
            "total_duration_hours": round(total_hours, 5),
            "presence": {
                "evaluated_frames": pres_total,
                "accuracy": pres_acc,
                "precision": pres_p,
                "recall": pres_r,
                "f1": pres_f1,
                "tp": pres_tp,
                "fp": pres_fp,
                "tn": pres_tn,
                "fn": pres_fn,
            },
            "breathing": {
                "evaluated_frames": br_eval_total,
                "valid_frames": br_valid_total,
                "coverage": br_cov,
                "mae_bpm": br_mae,
                "rmse_bpm": br_rmse,
            },
            "fall": {
                "tp": fall_tp,
                "fp": fall_fp,
                "fn": fall_fn,
                "precision": fall_p,
                "recall": fall_r,
                "f1": fall_f1,
                "false_alarm_rate_per_hour": fall_far,
                "mean_detection_latency_s": round(float(np.mean(fall_latencies)), 3) if fall_latencies else None,
                "min_detection_latency_s": round(float(np.min(fall_latencies)), 3) if fall_latencies else None,
                "max_detection_latency_s": round(float(np.max(fall_latencies)), 3) if fall_latencies else None,
                "post_fall_stillness_confirmed": stillness_confirmed,
                "expected_stillness_episodes": stillness_expected,
            },
        },
        "scenarios": scenario_reports,
    }


def _svg_scorecard_chart(report: dict[str, Any]) -> str:
    """Pure inline SVG horizontal bar chart summarizing core normalized benchmark metrics (0-100%)."""
    s = report["summary"]
    items = [
        ("Presence Accuracy", s["presence"]["accuracy"] * 100.0, "#0f766e"),
        ("Presence F1", s["presence"]["f1"] * 100.0, "#0f766e"),
        ("Breathing Coverage", s["breathing"]["coverage"] * 100.0, "#1d4ed8"),
        ("Fall Precision", s["fall"]["precision"] * 100.0, "#b45309"),
        ("Fall Recall", s["fall"]["recall"] * 100.0, "#b45309"),
        ("Fall F1", s["fall"]["f1"] * 100.0, "#0f766e"),
    ]
    w, h = 640, 236
    pad_l, pad_r, pad_t = 168, 72, 22
    bar_w_max = w - pad_l - pad_r
    row_h = 32
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-labelledby="bench-score-title">',
        '<title id="bench-score-title">Offline Synthetic Benchmark Core Metrics (%)</title>',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
    ]
    for tick in (0, 25, 50, 75, 100):
        tx = pad_l + (tick / 100.0) * bar_w_max
        parts.append(
            f'<line x1="{tx:.1f}" y1="{pad_t}" x2="{tx:.1f}" y2="{pad_t + len(items) * row_h}" '
            f'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{pad_t + len(items) * row_h + 16}" fill="#64748b" font-size="10.5" '
            f'font-family="ui-monospace, Consolas, monospace" text-anchor="middle">{tick}%</text>'
        )

    for idx, (label, pct, color) in enumerate(items):
        ry = pad_t + idx * row_h + 6
        bw = max(2.0, min(bar_w_max, (pct / 100.0) * bar_w_max))
        parts.append(
            f'<text x="{pad_l - 12}" y="{ry + 13}" fill="#1e293b" font-size="12" font-weight="500" '
            f'font-family="system-ui, sans-serif" text-anchor="end">{html.escape(label)}</text>'
        )
        parts.append(
            f'<rect x="{pad_l}" y="{ry}" width="{bar_w_max}" height="18" rx="3" fill="#f1f5f9"/>'
        )
        parts.append(
            f'<rect x="{pad_l}" y="{ry}" width="{bw:.1f}" height="18" rx="3" fill="{color}" fill-opacity="0.88"/>'
        )
        parts.append(
            f'<text x="{pad_l + bar_w_max + 8}" y="{ry + 13}" fill="#0f172a" font-size="11.5" font-weight="600" '
            f'font-family="ui-monospace, Consolas, monospace">{pct:.1f}%</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_breathing_chart(report: dict[str, Any]) -> str:
    """Pure inline SVG grouped comparison of Ground Truth vs Estimated Median BPM."""
    br_rows = [
        sc
        for sc in report["scenarios"]
        if sc["breathing"]["target_bpm"] is not None
    ]
    w, h = 520, 236
    if not br_rows:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" aria-label="No breathing scenarios evaluated">'
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>'
            f'<text x="{w / 2:.0f}" y="{h / 2:.0f}" fill="#64748b" font-size="12" text-anchor="middle">'
            f"No breathing scenarios selected</text></svg>"
        )

    pad_l, pad_r, pad_t, pad_b = 54, 24, 30, 44
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    y_max = 30.0

    def y_of(v: float) -> float:
        return pad_t + plot_h - (max(0.0, min(y_max, v)) / y_max) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-labelledby="bench-br-title">',
        '<title id="bench-br-title">Breathing Rate Ground Truth vs Pipeline Median (BPM)</title>',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
    ]
    for tick in (0, 10, 20, 30):
        ty = y_of(tick)
        parts.append(
            f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{pad_l + plot_w}" y2="{ty:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{ty + 4:.1f}" fill="#64748b" font-size="10.5" '
            f'font-family="ui-monospace, Consolas, monospace" text-anchor="end">{tick}</text>'
        )
    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" '
        f'stroke="#334155" stroke-width="1.2"/>'
    )

    group_w = plot_w / len(br_rows)
    bar_w = min(38.0, group_w * 0.28)
    for idx, sc in enumerate(br_rows):
        cx = pad_l + (idx + 0.5) * group_w
        gt_v = float(sc["breathing"]["target_bpm"])
        pred_v = float(sc["breathing"]["median_pred_bpm"] or 0.0)
        mae = sc["breathing"]["mae_bpm"]

        # GT bar
        y_gt = y_of(gt_v)
        parts.append(
            f'<rect x="{cx - bar_w - 3:.1f}" y="{y_gt:.1f}" width="{bar_w:.1f}" '
            f'height="{pad_t + plot_h - y_gt:.1f}" rx="3" fill="#94a3b8"/>'
        )
        parts.append(
            f'<text x="{cx - bar_w / 2 - 3:.1f}" y="{y_gt - 5:.1f}" fill="#475569" font-size="10" '
            f'font-family="ui-monospace, Consolas, monospace" text-anchor="middle">{gt_v:.1f}</text>'
        )
        # Pred bar
        y_pr = y_of(pred_v)
        parts.append(
            f'<rect x="{cx + 3:.1f}" y="{y_pr:.1f}" width="{bar_w:.1f}" '
            f'height="{pad_t + plot_h - y_pr:.1f}" rx="3" fill="#0f766e"/>'
        )
        parts.append(
            f'<text x="{cx + bar_w / 2 + 3:.1f}" y="{y_pr - 5:.1f}" fill="#0f766e" font-size="10" font-weight="600" '
            f'font-family="ui-monospace, Consolas, monospace" text-anchor="middle">{pred_v:.1f}</text>'
        )
        # Label + MAE sub-tag
        short_lbl = sc["scenario"].replace("_", " ")
        parts.append(
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 16}" fill="#1e293b" font-size="11" font-weight="500" '
            f'font-family="system-ui, sans-serif" text-anchor="middle">{html.escape(short_lbl)}</text>'
        )
        if mae is not None:
            parts.append(
                f'<text x="{cx:.1f}" y="{pad_t + plot_h + 31}" fill="#64748b" font-size="10" '
                f'font-family="ui-monospace, Consolas, monospace" text-anchor="middle">MAE {mae:.2f} BPM</text>'
            )

    # Compact top legend
    parts.append('<rect x="58" y="8" width="12" height="10" rx="2" fill="#94a3b8"/>')
    parts.append('<text x="75" y="17" fill="#475569" font-size="10.5" font-family="system-ui, sans-serif">Ground Truth (BPM)</text>')
    parts.append('<rect x="206" y="8" width="12" height="10" rx="2" fill="#0f766e"/>')
    parts.append('<text x="223" y="17" fill="#0f766e" font-size="10.5" font-weight="600" font-family="system-ui, sans-serif">Estimated Median (BPM)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_benchmark_html(report: dict[str, Any]) -> str:
    """Render a zero-CDN single-file HTML+SVG benchmark report."""
    s = report["summary"]
    p = s["presence"]
    b = s["breathing"]
    f = s["fall"]

    scorecard_svg = _svg_scorecard_chart(report)
    breathing_svg = _svg_breathing_chart(report)

    mae_str = f"{b['mae_bpm']:.2f} BPM" if b["mae_bpm"] is not None else "--"
    rmse_str = f"{b['rmse_bpm']:.2f} BPM" if b["rmse_bpm"] is not None else "--"
    lat_str = f"{f['mean_detection_latency_s']:.2f} s" if f["mean_detection_latency_s"] is not None else "--"

    rows_html: list[str] = []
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
            + (f" · still {sf['post_fall_stillness_confirmed']}/{sf['expected_stillness_episodes']}" if sf["expected_stillness_episodes"] else "")
        )
        rows_html.append(
            f"""        <tr>
          <td class="mono">{html.escape(sc['scenario'])}</td>
          <td>{html.escape(sc['description'])}</td>
          <td class="mono">{sc['duration_s']:.1f}s ({sc['frames']})</td>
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
  <title>agent-csi-sense v{html.escape(str(report['version']))} — Offline Evaluation Benchmark Report</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
      background: #f8fafc;
      color: #0f172a;
      line-height: 1.5;
      padding: 24px 18px 40px;
    }}
    .wrap {{ max-width: 1180px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }}
    .banner {{
      background: #fffbeb;
      border: 1px solid #fcd34d;
      color: #92400e;
      border-radius: 8px;
      padding: 10px 14px;
      font-size: 13px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px;
    }}
    .hero {{
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      padding: 18px 20px;
    }}
    .eyebrow {{
      font-family: ui-monospace, Consolas, monospace;
      font-size: 11.5px;
      text-transform: uppercase;
      letter-spacing: 0.12em;
      color: #0f766e;
      font-weight: 600;
      margin-bottom: 4px;
    }}
    h1 {{ font-size: 22px; font-weight: 600; margin-bottom: 6px; }}
    .sub {{ color: #475569; font-size: 13.5px; }}
    .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
    .kpi {{
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      padding: 14px 16px;
    }}
    .kpi-label {{ font-size: 12px; color: #64748b; margin-bottom: 4px; }}
    .kpi-val {{ font-family: ui-monospace, Consolas, monospace; font-size: 22px; font-weight: 700; color: #0f172a; }}
    .kpi-sub {{ font-family: ui-monospace, Consolas, monospace; font-size: 11.5px; color: #475569; margin-top: 4px; }}
    .charts {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 12px; }}
    .card {{
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      overflow: hidden;
    }}
    .card-hd {{
      padding: 10px 16px;
      border-bottom: 1px solid #e2e8f0;
      background: #f8fafc;
      font-size: 13.5px;
      font-weight: 600;
    }}
    .card-bd {{ padding: 14px 16px; overflow-x: auto; }}
    .card-bd svg {{ display: block; max-width: 100%; height: auto; margin: 0 auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    th, td {{ padding: 9px 12px; text-align: left; border-bottom: 1px solid #e2e8f0; vertical-align: top; }}
    th {{ background: #f8fafc; color: #475569; font-weight: 600; white-space: nowrap; }}
    .mono {{ font-family: ui-monospace, Consolas, monospace; font-size: 12px; }}
    @media (max-width: 960px) {{
      .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .charts {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="banner">
      <strong>SYNTHETIC OFFLINE BENCHMARK — NOT CLINICAL OR HARDWARE-VALIDATED</strong>
      <span class="mono">data_source={html.escape(report['data_source'])} · is_simulated_or_unverified=true · clinical_grade=false</span>
    </div>

    <header class="hero">
      <div class="eyebrow">agent-csi-sense v{html.escape(str(report['version']))} · Deterministic Evaluation Engine</div>
      <h1>Offline Multi-Scenario Wi-Fi CSI Sensing Benchmark</h1>
      <p class="sub">
        Evaluated {s['scenarios_run']} deterministic synthetic scenarios ({s['total_frames']} frames,
        {s['total_duration_s']:.1f} s @ {report['config']['sample_rate_hz']} Hz, {report['config']['n_subcarriers']} subcarriers,
        seeds={html.escape(str(report['config']['seeds']))}) with zero external network assets.
      </p>
    </header>

    <section class="kpis">
      <div class="kpi">
        <div class="kpi-label">Presence Accuracy / F1</div>
        <div class="kpi-val">{p['accuracy'] * 100:.1f}%</div>
        <div class="kpi-sub">F1 {p['f1'] * 100:.1f}% · TP={p['tp']} FP={p['fp']} TN={p['tn']} FN={p['fn']}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Breathing MAE / RMSE</div>
        <div class="kpi-val">{mae_str}</div>
        <div class="kpi-sub">RMSE {rmse_str} · Coverage {b['coverage'] * 100:.1f}%</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Fall Precision / Recall / F1</div>
        <div class="kpi-val">{f['f1'] * 100:.1f}%</div>
        <div class="kpi-sub">P={f['precision'] * 100:.0f}% R={f['recall'] * 100:.0f}% · Stillness {f['post_fall_stillness_confirmed']}/{f['expected_stillness_episodes']}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Fall FAR / Latency</div>
        <div class="kpi-val">{f['false_alarm_rate_per_hour']:.2f} /hr</div>
        <div class="kpi-sub">FP={f['fp']} · Mean latency {lat_str}</div>
      </div>
    </section>

    <section class="charts">
      <div class="card">
        <div class="card-hd">Core Detection Scorecard (%)</div>
        <div class="card-bd">{scorecard_svg}</div>
      </div>
      <div class="card">
        <div class="card-hd">Breathing Rate Accuracy Across Cadences (BPM)</div>
        <div class="card-bd">{breathing_svg}</div>
      </div>
    </section>

    <section class="card">
      <div class="card-hd">Scenario-by-Scenario Breakdown</div>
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
{chr(10).join(rows_html)}
          </tbody>
        </table>
      </div>
    </section>
  </div>
</body>
</html>
"""


def write_benchmark_outputs(
    report: dict[str, Any],
    *,
    out_json: str | Path | None = None,
    out_html: str | Path | None = None,
) -> dict[str, str]:
    written: dict[str, str] = {}
    if out_json is not None:
        p = Path(out_json).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        written["json"] = str(p)
    if out_html is not None:
        p = Path(out_html).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_benchmark_html(report), encoding="utf-8")
        written["html"] = str(p)
    return written


__all__ = [
    "BENCHMARK_SCENARIOS",
    "SCENARIO_DESCRIPTIONS",
    "render_benchmark_html",
    "run_benchmark",
    "write_benchmark_outputs",
]
