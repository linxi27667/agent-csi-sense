"""Streaming JSONL replay evaluator, confusion matrix & detection-latency benchmarker (`eval-detector`).

Replays one or more JSONL CSI recordings annotated with ground-truth time intervals
(inline metadata records, external sidecar/batch JSON manifest, or per-frame labels)
through `IndoorSafetyStateMachine`, computing:
  - Frame-level multi-class Confusion Matrix, Accuracy, Macro Precision/Recall/F1
  - Episode / event-level Precision, Recall, F1, False Alarm Rate/hr
  - Exact Detection Latency in milliseconds (mean, median, P95, min, max)
  - Distractor rejection audit (pet, brief sitting, single-frame door-slam spikes)
  - Zero-CDN single-file offline HTML+SVG evaluation report
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from agent_csi_sense import __version__
from agent_csi_sense.calibration import load_calibration_profile
from agent_csi_sense.models import DEFAULT_DISCLAIMER, CsiFrame, DataSourceType
from agent_csi_sense.protocol import InvalidFrameError, frame_from_json_record
from agent_csi_sense.safety_fsm import (
    IndoorSafetyStateMachine,
    SafetyFsmConfig,
    SafetyState,
    SafetyStateSnapshot,
)

EVAL_CLASSES: tuple[str, ...] = (
    "normal",
    "fall",
    "prolonged_stillness",
    "breathing_anomaly",
)
ALARM_CLASSES: tuple[str, ...] = (
    "fall",
    "prolonged_stillness",
    "breathing_anomaly",
)

_LABEL_TO_CLASS: dict[str, str] = {
    "normal": "normal",
    "normal_active": "normal",
    "empty": "normal",
    "empty_room": "normal",
    "breathing": "normal",
    "static_presence": "normal",
    "walking": "normal",
    "sitting": "normal",
    "sitting_brief": "normal",
    "brief_sit": "normal",
    "pet": "normal",
    "pet_disturbance": "normal",
    "door_slam": "normal",
    "door_slam_1frame": "normal",
    "door_swing": "normal",
    "fall": "fall",
    "fall_detected": "fall",
    "fall_candidate": "fall",
    "fall_confirmed": "fall",
    "post_fall_stillness": "fall",
    "prolonged_stillness": "prolonged_stillness",
    "stillness": "prolonged_stillness",
    "inactivity": "prolonged_stillness",
    "elderly_inactivity_anomaly": "prolonged_stillness",
    "unresponsive": "prolonged_stillness",
    "breathing_anomaly": "breathing_anomaly",
    "apnea": "breathing_anomaly",
    "bradypnea": "breathing_anomaly",
    "tachypnea": "breathing_anomaly",
    "respiratory_anomaly": "breathing_anomaly",
}

_DISTRACTOR_LABELS = {
    "pet",
    "pet_disturbance",
    "brief_sit",
    "sitting_brief",
    "sitting",
    "door_slam",
    "door_slam_1frame",
    "door_swing",
}


def normalize_eval_label(raw: str | None) -> str:
    if not raw:
        return "normal"
    key = raw.strip().lower().replace("-", "_").replace(" ", "_")
    return _LABEL_TO_CLASS.get(key, "normal")


def state_to_eval_class(state: SafetyState) -> str:
    if state == SafetyState.FALL_CONFIRMED:
        return "fall"
    if state == SafetyState.PROLONGED_STILLNESS:
        return "prolonged_stillness"
    if state == SafetyState.BREATHING_ANOMALY:
        return "breathing_anomaly"
    return "normal"


@dataclass(slots=True)
class GroundTruthInterval:
    label: str
    start_s: float
    end_s: float
    raw_label: str = ""


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0.0 else 0.0


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = _safe_div(tp, tp + fp)
    r = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * p * r, p + r)
    return round(p, 4), round(r, 4), round(f1, 4)


def _load_jsonl_with_inline_gt(
    path: Path,
) -> tuple[list[CsiFrame], list[GroundTruthInterval], list[str | None]]:
    """Stream-parse JSONL file supporting optional inline `ground_truth_intervals` metadata lines."""
    frames: list[CsiFrame] = []
    inline_intervals: list[GroundTruthInterval] = []
    per_frame_raw_labels: list[str | None] = []

    with path.open("r", encoding="utf-8-sig") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise InvalidFrameError(f"Invalid JSONL at {path.name}:{line_no}: {exc}") from exc

            if not isinstance(rec, dict):
                continue

            rec_type = str(rec.get("type", "")).lower()
            if rec_type in {"ground_truth_intervals", "annotations", "metadata"} or (
                "intervals" in rec and "i_values" not in rec
            ):
                for iv in rec.get("intervals") or []:
                    if isinstance(iv, dict) and "start_s" in iv and "end_s" in iv:
                        raw_lbl = str(iv.get("label", "normal"))
                        inline_intervals.append(
                            GroundTruthInterval(
                                label=normalize_eval_label(raw_lbl),
                                start_s=float(iv["start_s"]),
                                end_s=float(iv["end_s"]),
                                raw_label=raw_lbl,
                            )
                        )
                continue

            frame = frame_from_json_record(rec, is_replay=True)
            raw_lbl = rec.get("ground_truth") or rec.get("gt_label") or frame.scenario_label
            frames.append(frame)
            per_frame_raw_labels.append(str(raw_lbl) if raw_lbl is not None else None)

    return frames, inline_intervals, per_frame_raw_labels


def _load_external_annotations(ann_path: Path | None) -> dict[str, list[GroundTruthInterval]]:
    """Load single-file or batch ground-truth interval annotations JSON."""
    if ann_path is None:
        return {}
    if not ann_path.is_file():
        raise FileNotFoundError(f"Annotations file not found: {ann_path}")
    data = json.loads(ann_path.read_text(encoding="utf-8-sig"))
    out: dict[str, list[GroundTruthInterval]] = {}

    def _parse_list(items: list[Any]) -> list[GroundTruthInterval]:
        parsed: list[GroundTruthInterval] = []
        for iv in items:
            if isinstance(iv, dict) and "start_s" in iv and "end_s" in iv:
                raw_lbl = str(iv.get("label", "normal"))
                parsed.append(
                    GroundTruthInterval(
                        label=normalize_eval_label(raw_lbl),
                        start_s=float(iv["start_s"]),
                        end_s=float(iv["end_s"]),
                        raw_label=raw_lbl,
                    )
                )
        return parsed

    if isinstance(data, list):
        out["*"] = _parse_list(data)
    elif isinstance(data, dict):
        if "intervals" in data and isinstance(data["intervals"], list):
            out["*"] = _parse_list(data["intervals"])
        if "recordings" in data and isinstance(data["recordings"], list):
            for entry in data["recordings"]:
                if isinstance(entry, dict) and entry.get("file"):
                    ivs = _parse_list(entry.get("intervals") or [])
                    key_name = Path(str(entry["file"])).name
                    out[key_name] = ivs
                    out[str(entry["file"])] = ivs
        for k, v in data.items():
            if k in {"intervals", "recordings", "schema_version", "description"}:
                continue
            if isinstance(v, list):
                out[Path(str(k)).name] = _parse_list(v)
                out[str(k)] = _parse_list(v)
    return out


def _derive_intervals_from_frames(
    frames: list[CsiFrame],
    raw_labels: list[str | None],
) -> tuple[list[GroundTruthInterval], list[GroundTruthInterval]]:
    """Collapse contiguous per-frame labels into alarm intervals and distractor intervals."""
    alarm_ivs: list[GroundTruthInterval] = []
    distractor_ivs: list[GroundTruthInterval] = []

    cur_cls: str | None = None
    cur_raw = ""
    start_s = 0.0
    end_s = 0.0

    for fr, rlbl in zip(frames, raw_labels, strict=True):
        cls = normalize_eval_label(rlbl)
        r_low = (rlbl or "").strip().lower()
        is_dist = r_low in _DISTRACTOR_LABELS
        key = cls if cls != "normal" else (f"dist:{r_low}" if is_dist else "normal")

        if key != cur_cls:
            if cur_cls is not None and cur_cls != "normal":
                if cur_cls.startswith("dist:"):
                    distractor_ivs.append(GroundTruthInterval("normal", start_s, end_s, raw_label=cur_raw))
                else:
                    alarm_ivs.append(GroundTruthInterval(cur_cls, start_s, end_s, raw_label=cur_raw))
            cur_cls = key
            cur_raw = rlbl or ""
            start_s = fr.timestamp_s
            end_s = fr.timestamp_s
        else:
            end_s = fr.timestamp_s

    if cur_cls is not None and cur_cls != "normal":
        if cur_cls.startswith("dist:"):
            distractor_ivs.append(GroundTruthInterval("normal", start_s, end_s, raw_label=cur_raw))
        else:
            alarm_ivs.append(GroundTruthInterval(cur_cls, start_s, end_s, raw_label=cur_raw))

    return alarm_ivs, distractor_ivs


def _extract_predicted_episodes(snaps: list[SafetyStateSnapshot]) -> list[dict[str, Any]]:
    """Collapse predicted non-normal FSM states into contiguous alarm episodes."""
    episodes: list[dict[str, Any]] = []
    cur_cls: str | None = None
    start_s = 0.0
    end_s = 0.0
    peak_doppler = 0.0

    for snap in snaps:
        cls = state_to_eval_class(snap.state)
        if cls != cur_cls:
            if cur_cls is not None and cur_cls in ALARM_CLASSES:
                episodes.append({
                    "label": cur_cls,
                    "start_s": round(start_s, 4),
                    "end_s": round(end_s, 4),
                    "peak_doppler": round(peak_doppler, 4),
                })
            cur_cls = cls
            start_s = snap.timestamp_s
            end_s = snap.timestamp_s
            peak_doppler = snap.features.doppler_energy_burst
        else:
            end_s = snap.timestamp_s
            peak_doppler = max(peak_doppler, snap.features.doppler_energy_burst)

    if cur_cls is not None and cur_cls in ALARM_CLASSES:
        episodes.append({
            "label": cur_cls,
            "start_s": round(start_s, 4),
            "end_s": round(end_s, 4),
            "peak_doppler": round(peak_doppler, 4),
        })
    return episodes


def _resolve_input_files(inputs: list[str | Path]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        p = Path(item).resolve()
        if p.is_dir():
            files.extend(sorted(p.glob("*.jsonl")))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"JSONL input not found: {item}")
    if not files:
        raise ValueError("No .jsonl recording files found for evaluation")
    return files


def evaluate_jsonl_recordings(
    inputs: list[str | Path] | str | Path,
    *,
    annotations_path: str | Path | None = None,
    fsm_config: SafetyFsmConfig | None = None,
    calibration_path: str | Path | None = None,
    onset_lead_s: float = 0.5,
    onset_tail_s: float = 2.5,
    out_json: str | Path | None = None,
    out_html: str | Path | None = None,
) -> dict[str, Any]:
    """Batch-replay JSONL CSI recordings, compute confusion matrix, P/R/F1 & detection latency (ms)."""
    input_list = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
    files = _resolve_input_files(input_list)
    ext_annotations = _load_external_annotations(Path(annotations_path).resolve() if annotations_path else None)
    cal_profile = load_calibration_profile(calibration_path) if calibration_path is not None else None

    cls_idx = {c: i for i, c in enumerate(EVAL_CLASSES)}
    conf_matrix = [[0 for _ in EVAL_CLASSES] for _ in EVAL_CLASSES]

    ep_stats: dict[str, dict[str, Any]] = {
        c: {"tp": 0, "fp": 0, "fn": 0, "latencies_ms": []} for c in ALARM_CLASSES
    }
    all_episode_records: list[dict[str, Any]] = []
    recording_reports: list[dict[str, Any]] = []
    distractor_total = 0
    distractor_rejected = 0
    total_frames = 0
    total_duration_s = 0.0
    data_sources_seen: set[DataSourceType] = set()

    for fpath in files:
        frames, inline_ivs, raw_labels = _load_jsonl_with_inline_gt(fpath)
        if not frames:
            continue
        for fr in frames:
            data_sources_seen.add(fr.data_source)

        # Resolve ground-truth intervals priority: external manifest -> sidecar <stem>.gt.json -> inline -> per-frame
        sidecar = fpath.with_suffix(".gt.json")
        sidecar_ivs = _load_external_annotations(sidecar).get("*") if sidecar.is_file() else []
        derived_alarms, distractor_ivs = _derive_intervals_from_frames(frames, raw_labels)

        if fpath.name in ext_annotations:
            gt_all = ext_annotations[fpath.name]
        elif str(fpath) in ext_annotations:
            gt_all = ext_annotations[str(fpath)]
        elif "*" in ext_annotations and len(files) == 1:
            gt_all = ext_annotations["*"]
        elif sidecar_ivs:
            gt_all = sidecar_ivs
        elif inline_ivs:
            gt_all = inline_ivs
        else:
            gt_all = derived_alarms

        # Split explicit intervals into alarm intervals vs explicit distractor intervals
        gt_alarm_ivs = [iv for iv in gt_all if iv.label in ALARM_CLASSES]
        explicit_distractors = [
            iv for iv in gt_all
            if iv.label == "normal" and iv.raw_label.strip().lower() in _DISTRACTOR_LABELS
        ]
        all_distractors = explicit_distractors or distractor_ivs

        # Build FSM config (optionally overlaid with room calibration profile)
        base_cfg = fsm_config if fsm_config is not None else SafetyFsmConfig()
        cfg = SafetyFsmConfig(
            sample_rate_hz=base_cfg.sample_rate_hz,
            top_k_subcarriers=base_cfg.top_k_subcarriers,
            ema_alpha=base_cfg.ema_alpha,
            hampel_half_window=base_cfg.hampel_half_window,
            hampel_threshold=base_cfg.hampel_threshold,
            presence_threshold=cal_profile.suggested_presence_threshold if cal_profile else base_cfg.presence_threshold,
            presence_calib_frames=base_cfg.presence_calib_frames,
            presence_hyst_ratio=base_cfg.presence_hyst_ratio,
            presence_clear_frames=base_cfg.presence_clear_frames,
            dc_shift_presence_threshold=base_cfg.dc_shift_presence_threshold,
            subcarrier_perturb_amp_thresh=base_cfg.subcarrier_perturb_amp_thresh,
            subcarrier_perturb_phase_thresh=base_cfg.subcarrier_perturb_phase_thresh,
            min_human_subcarrier_spread=base_cfg.min_human_subcarrier_spread,
            min_fall_amp_delta_var=base_cfg.min_fall_amp_delta_var,
            fall_doppler_threshold=base_cfg.fall_doppler_threshold,
            fall_phase_accel_min=base_cfg.fall_phase_accel_min,
            fall_debounce_frames=base_cfg.fall_debounce_frames,
            fall_confirm_stillness_s=base_cfg.fall_confirm_stillness_s,
            fall_confirm_timeout_s=base_cfg.fall_confirm_timeout_s,
            fall_cooldown_s=base_cfg.fall_cooldown_s,
            fall_exit_motion_threshold=base_cfg.fall_exit_motion_threshold,
            fall_exit_debounce_frames=base_cfg.fall_exit_debounce_frames,
            sit_doppler_threshold=base_cfg.sit_doppler_threshold,
            sit_max_duration_s=base_cfg.sit_max_duration_s,
            stillness_motion_threshold=base_cfg.stillness_motion_threshold,
            stillness_amp_var_threshold=base_cfg.stillness_amp_var_threshold,
            stillness_phase_vel_threshold=base_cfg.stillness_phase_vel_threshold,
            stillness_exit_hysteresis_mult=base_cfg.stillness_exit_hysteresis_mult,
            stillness_exit_debounce_frames=base_cfg.stillness_exit_debounce_frames,
            prolonged_stillness_s=base_cfg.prolonged_stillness_s,
            breathing_low_bpm=base_cfg.breathing_low_bpm,
            breathing_high_bpm=base_cfg.breathing_high_bpm,
            breathing_min_confidence=base_cfg.breathing_min_confidence,
            breathing_max_motion_energy=base_cfg.breathing_max_motion_energy,
            breathing_anomaly_debounce_s=base_cfg.breathing_anomaly_debounce_s,
            apnea_energy_ratio_threshold=base_cfg.apnea_energy_ratio_threshold,
            apnea_duration_s=base_cfg.apnea_duration_s,
            breathing_recovery_frames=base_cfg.breathing_recovery_frames,
            calibration_static_amplitude=tuple(cal_profile.static_amplitude_mean) if cal_profile else base_cfg.calibration_static_amplitude,
            calibration_active_mask=tuple(cal_profile.active_subcarrier_mask) if cal_profile else base_cfg.calibration_active_mask,
            calibration_amp_noise_floor=tuple(cal_profile.amplitude_noise_std) if cal_profile else base_cfg.calibration_amp_noise_floor,
        )

        fsm = IndoorSafetyStateMachine(cfg)
        res = fsm.analyze_frames(frames)
        snaps: list[SafetyStateSnapshot] = res["snapshots"]
        dur = float(res["duration_s"])
        total_frames += len(frames)
        total_duration_s += dur

        # 1. Frame-level confusion matrix
        for snap in snaps:
            ts = snap.timestamp_s
            gt_cls = "normal"
            for iv in gt_alarm_ivs:
                if iv.start_s <= ts <= iv.end_s:
                    gt_cls = iv.label
                    break
            pred_cls = state_to_eval_class(snap.state)
            conf_matrix[cls_idx[gt_cls]][cls_idx[pred_cls]] += 1

        # 2. Episode-level matching & detection latency (ms)
        pred_episodes = _extract_predicted_episodes(snaps)
        matched_pred_indices: set[int] = set()
        rec_tp = rec_fp = rec_fn = 0
        rec_lats: list[float] = []

        for iv in gt_alarm_ivs:
            candidates = [
                (p_idx, ep)
                for p_idx, ep in enumerate(pred_episodes)
                if p_idx not in matched_pred_indices
                and ep["label"] == iv.label
                and ep["start_s"] <= (iv.end_s + onset_tail_s)
                and ep["end_s"] >= (iv.start_s - onset_lead_s)
            ]
            if candidates:
                best_idx, best_ep = min(candidates, key=lambda pair: pair[1]["start_s"])
                matched_pred_indices.add(best_idx)
                latency_ms = round(max(0.0, (best_ep["start_s"] - iv.start_s) * 1000.0), 2)
                ep_stats[iv.label]["tp"] += 1
                ep_stats[iv.label]["latencies_ms"].append(latency_ms)
                rec_tp += 1
                rec_lats.append(latency_ms)
                all_episode_records.append({
                    "recording": fpath.name,
                    "label": iv.label,
                    "outcome": "TP",
                    "gt_start_s": iv.start_s,
                    "gt_end_s": iv.end_s,
                    "pred_start_s": best_ep["start_s"],
                    "pred_end_s": best_ep["end_s"],
                    "detection_latency_ms": latency_ms,
                })
            else:
                ep_stats[iv.label]["fn"] += 1
                rec_fn += 1
                all_episode_records.append({
                    "recording": fpath.name,
                    "label": iv.label,
                    "outcome": "FN",
                    "gt_start_s": iv.start_s,
                    "gt_end_s": iv.end_s,
                    "pred_start_s": None,
                    "pred_end_s": None,
                    "detection_latency_ms": None,
                })

        for p_idx, ep in enumerate(pred_episodes):
            if p_idx in matched_pred_indices:
                continue
            ep_stats[ep["label"]]["fp"] += 1
            rec_fp += 1
            all_episode_records.append({
                "recording": fpath.name,
                "label": ep["label"],
                "outcome": "FP",
                "gt_start_s": None,
                "gt_end_s": None,
                "pred_start_s": ep["start_s"],
                "pred_end_s": ep["end_s"],
                "detection_latency_ms": None,
            })

        # 3. Distractor rejection audit
        rec_dist_ok = 0
        for dist in all_distractors:
            distractor_total += 1
            triggered_fp = any(
                ep["start_s"] <= (dist.end_s + 1.5) and ep["end_s"] >= (dist.start_s - 0.25)
                for ep in pred_episodes
            )
            if not triggered_fp:
                distractor_rejected += 1
                rec_dist_ok += 1

        rp, rr, rf1 = _prf(rec_tp, rec_fp, rec_fn)
        recording_reports.append({
            "file": fpath.name,
            "frames": len(frames),
            "duration_s": round(dur, 2),
            "gt_alarm_intervals": len(gt_alarm_ivs),
            "predicted_episodes": len(pred_episodes),
            "tp": rec_tp,
            "fp": rec_fp,
            "fn": rec_fn,
            "precision": rp,
            "recall": rr,
            "f1": rf1,
            "mean_latency_ms": round(float(np.mean(rec_lats)), 2) if rec_lats else None,
            "distractors_rejected": rec_dist_ok,
            "distractors_total": len(all_distractors),
            "anti_fp_stats": res["anti_fp_stats"],
        })

    # Compute overall frame-level confusion metrics
    frame_per_class: dict[str, dict[str, Any]] = {}
    total_correct = 0
    for i, cname in enumerate(EVAL_CLASSES):
        tp = conf_matrix[i][i]
        total_correct += tp
        fp = sum(conf_matrix[r][i] for r in range(len(EVAL_CLASSES)) if r != i)
        fn = sum(conf_matrix[i][c] for c in range(len(EVAL_CLASSES)) if c != i)
        support = sum(conf_matrix[i])
        p, r, f1 = _prf(tp, fp, fn)
        frame_per_class[cname] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": support,
            "precision": p,
            "recall": r,
            "f1": f1,
        }

    active_frame_classes = [c for c in EVAL_CLASSES if frame_per_class[c]["support"] > 0]
    macro_p = round(float(np.mean([frame_per_class[c]["precision"] for c in active_frame_classes])), 4) if active_frame_classes else 0.0
    macro_r = round(float(np.mean([frame_per_class[c]["recall"] for c in active_frame_classes])), 4) if active_frame_classes else 0.0
    macro_f1 = round(float(np.mean([frame_per_class[c]["f1"] for c in active_frame_classes])), 4) if active_frame_classes else 0.0
    frame_acc = round(_safe_div(total_correct, total_frames), 4)

    # Compute episode-level metrics + detection latency (ms)
    ep_per_class: dict[str, dict[str, Any]] = {}
    all_lats_ms: list[float] = []
    tot_tp = tot_fp = tot_fn = 0
    for cname in ALARM_CLASSES:
        st = ep_stats[cname]
        tp, fp, fn = st["tp"], st["fp"], st["fn"]
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        lats = st["latencies_ms"]
        all_lats_ms.extend(lats)
        p, r, f1 = _prf(tp, fp, fn)
        ep_per_class[cname] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": p,
            "recall": r,
            "f1": f1,
            "mean_latency_ms": round(float(np.mean(lats)), 2) if lats else None,
            "median_latency_ms": round(float(np.median(lats)), 2) if lats else None,
            "p95_latency_ms": round(float(np.percentile(lats, 95)), 2) if lats else None,
            "max_latency_ms": round(float(np.max(lats)), 2) if lats else None,
        }

    ov_p, ov_r, ov_f1 = _prf(tot_tp, tot_fp, tot_fn)
    total_hours = total_duration_s / 3600.0
    far_per_hr = round(_safe_div(tot_fp, total_hours), 3) if total_hours > 0 else 0.0

    if len(data_sources_seen) == 1:
        dom_source = next(iter(data_sources_seen))
    elif DataSourceType.SYNTHETIC in data_sources_seen or DataSourceType.REPLAY_SYNTHETIC in data_sources_seen:
        dom_source = DataSourceType.REPLAY_SYNTHETIC
    else:
        dom_source = DataSourceType.REPLAY_UNKNOWN

    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "package": "agent-csi-sense",
        "version": __version__,
        "data_source": dom_source.value,
        "is_simulated_or_unverified": dom_source.is_simulated_or_unverified,
        "clinical_grade": False,
        "validation_status": "unvalidated_prototype",
        "disclaimer": DEFAULT_DISCLAIMER,
        "summary": {
            "recordings_evaluated": len(recording_reports),
            "total_frames": total_frames,
            "total_duration_s": round(total_duration_s, 2),
            "episode_metrics": {
                "tp": tot_tp,
                "fp": tot_fp,
                "fn": tot_fn,
                "precision": ov_p,
                "recall": ov_r,
                "f1": ov_f1,
                "false_alarm_rate_per_hour": far_per_hr,
                "detection_latency_ms": {
                    "count": len(all_lats_ms),
                    "mean_ms": round(float(np.mean(all_lats_ms)), 2) if all_lats_ms else None,
                    "median_ms": round(float(np.median(all_lats_ms)), 2) if all_lats_ms else None,
                    "p95_ms": round(float(np.percentile(all_lats_ms, 95)), 2) if all_lats_ms else None,
                    "min_ms": round(float(np.min(all_lats_ms)), 2) if all_lats_ms else None,
                    "max_ms": round(float(np.max(all_lats_ms)), 2) if all_lats_ms else None,
                },
                "per_class": ep_per_class,
            },
            "frame_metrics": {
                "accuracy": frame_acc,
                "macro_precision": macro_p,
                "macro_recall": macro_r,
                "macro_f1": macro_f1,
                "per_class": frame_per_class,
            },
            "distractor_rejection": {
                "rejected": distractor_rejected,
                "total": distractor_total,
                "rejection_rate": round(_safe_div(distractor_rejected, distractor_total), 4) if distractor_total else 1.0,
            },
        },
        "confusion_matrix": {
            "labels": list(EVAL_CLASSES),
            "matrix": conf_matrix,
        },
        "recordings": recording_reports,
        "episodes": all_episode_records,
    }

    written: dict[str, str] = {}
    if out_json is not None:
        jp = Path(out_json).resolve()
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        written["json"] = str(jp)
    if out_html is not None:
        hp = Path(out_html).resolve()
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(render_eval_report_html(report), encoding="utf-8", newline="\n")
        written["html"] = str(hp)
    if written:
        report["reports_written"] = written

    return report


def _svg_confusion_matrix(cm: dict[str, Any]) -> str:
    labels: list[str] = cm["labels"]
    mat: list[list[int]] = cm["matrix"]
    n = len(labels)
    cell_w, cell_h = 112, 46
    pad_l, pad_t, pad_r, pad_b = 148, 52, 20, 26
    w = pad_l + n * cell_w + pad_r
    h = pad_t + n * cell_h + pad_b

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg" '
        'role="img" aria-label="Frame-Level Multi-Class Confusion Matrix">',
        f'<rect width="{w}" height="{h}" rx="8" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="{pad_l}" y="18" fill="#334155" font-size="11" font-weight="700" font-family="ui-monospace,monospace">'
        "PREDICTED CLASS (COLUMNS) vs GROUND TRUTH (ROWS)</text>",
    ]
    for j, lbl in enumerate(labels):
        cx = pad_l + j * cell_w + cell_w / 2
        short = lbl.replace("_", " ")
        parts.append(
            f'<text x="{cx:.1f}" y="40" text-anchor="middle" fill="#1e293b" font-size="10.5" '
            f'font-weight="600" font-family="system-ui,sans-serif">{html.escape(short)}</text>'
        )

    for i, r_lbl in enumerate(labels):
        ry = pad_t + i * cell_h
        row_sum = sum(mat[i]) or 1
        parts.append(
            f'<text x="{pad_l - 10}" y="{ry + cell_h / 2 + 4:.1f}" text-anchor="end" fill="#1e293b" '
            f'font-size="10.5" font-weight="600" font-family="system-ui,sans-serif">{html.escape(r_lbl.replace("_", " "))}</text>'
        )
        for j in range(n):
            val = mat[i][j]
            ratio = val / row_sum
            cx = pad_l + j * cell_w
            if i == j:
                fill = f"rgba(15, 118, 110, {0.12 + 0.72 * ratio:.2f})" if val > 0 else "#f8fafc"
                txt_col = "#ffffff" if ratio > 0.55 else "#0f172a"
            else:
                fill = f"rgba(220, 38, 38, {0.12 + 0.68 * ratio:.2f})" if val > 0 else "#f8fafc"
                txt_col = "#ffffff" if ratio > 0.55 else "#0f172a"
            parts.append(
                f'<rect x="{cx + 2}" y="{ry + 2}" width="{cell_w - 4}" height="{cell_h - 4}" rx="4" '
                f'fill="{fill}" stroke="#cbd5e1"/>'
            )
            parts.append(
                f'<text x="{cx + cell_w / 2:.1f}" y="{ry + 21}" text-anchor="middle" fill="{txt_col}" '
                f'font-size="12" font-weight="700" font-family="ui-monospace,monospace">{val}</text>'
            )
            parts.append(
                f'<text x="{cx + cell_w / 2:.1f}" y="{ry + 36}" text-anchor="middle" fill="{txt_col}" '
                f'font-size="9.5" font-family="ui-monospace,monospace">{ratio * 100:.1f}%</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_prf_chart(ep_per_class: dict[str, dict[str, Any]]) -> str:
    w, h = 580, 196
    pad_l, pad_r, pad_t = 148, 70, 28
    bar_max = w - pad_l - pad_r
    row_h = 48
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg" '
        'role="img" aria-label="Per-Class Event Precision Recall F1">',
        f'<rect width="{w}" height="{h}" rx="8" fill="#ffffff" stroke="#e2e8f0"/>',
        '<text x="16" y="18" fill="#334155" font-size="11" font-weight="700" font-family="ui-monospace,monospace">'
        "EVENT-LEVEL PRECISION / RECALL / F1 (%)</text>",
    ]
    for idx, cname in enumerate(ALARM_CLASSES):
        st = ep_per_class[cname]
        y0 = pad_t + idx * row_h + 6
        parts.append(
            f'<text x="{pad_l - 10}" y="{y0 + 18}" text-anchor="end" fill="#0f172a" font-size="11.5" '
            f'font-weight="600" font-family="system-ui,sans-serif">{html.escape(cname.replace("_", " "))}</text>'
        )
        for m_idx, (mkey, col) in enumerate((("precision", "#2563eb"), ("recall", "#d97706"), ("f1", "#0f766e"))):
            val = float(st[mkey]) * 100.0
            by = y0 + m_idx * 11
            bw = max(2.0, (val / 100.0) * bar_max)
            parts.append(f'<rect x="{pad_l}" y="{by}" width="{bar_max}" height="8" rx="2" fill="#f1f5f9"/>')
            parts.append(f'<rect x="{pad_l}" y="{by}" width="{bw:.1f}" height="8" rx="2" fill="{col}"/>')
        parts.append(
            f'<text x="{pad_l + bar_max + 8}" y="{y0 + 20}" fill="#0f172a" font-size="10.5" '
            f'font-family="ui-monospace,monospace">F1 {st["f1"] * 100:.0f}%</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def render_eval_report_html(report: dict[str, Any]) -> str:
    """Render a zero-CDN single-file offline HTML+SVG evaluation & confusion matrix report."""
    s = report["summary"]
    em = s["episode_metrics"]
    fm = s["frame_metrics"]
    lat = em["detection_latency_ms"]
    dist = s["distractor_rejection"]

    cm_svg = _svg_confusion_matrix(report["confusion_matrix"])
    prf_svg = _svg_prf_chart(em["per_class"])

    mean_lat_s = f"{lat['mean_ms']:.0f} ms" if lat["mean_ms"] is not None else "--"
    p95_lat_s = f"{lat['p95_ms']:.0f} ms" if lat["p95_ms"] is not None else "--"

    rec_rows_list: list[str] = []
    for r in report.get("recordings") or []:
        lat_cell = f"{r['mean_latency_ms']:.0f} ms" if r["mean_latency_ms"] is not None else "—"
        rec_rows_list.append(
            f"<tr><td class='mono'>{html.escape(r['file'])}</td>"
            f"<td class='mono'>{r['duration_s']:.1f}s ({r['frames']})</td>"
            f"<td class='mono'>TP={r['tp']} FP={r['fp']} FN={r['fn']}</td>"
            f"<td class='mono'>{r['precision'] * 100:.1f}% / {r['recall'] * 100:.1f}% / {r['f1'] * 100:.1f}%</td>"
            f"<td class='mono'>{lat_cell}</td>"
            f"<td class='mono'>{r['distractors_rejected']}/{r['distractors_total']}</td></tr>"
        )
    rec_rows = "".join(rec_rows_list)

    ep_rows_list: list[str] = []
    for e in (report.get("episodes") or [])[:60]:
        gt_win = f"{e['gt_start_s']:.2f}..{e['gt_end_s']:.2f}s" if e["gt_start_s"] is not None else "—"
        pr_win = f"{e['pred_start_s']:.2f}..{e['pred_end_s']:.2f}s" if e["pred_start_s"] is not None else "—"
        lat_ms = f"{e['detection_latency_ms']:.1f} ms" if e["detection_latency_ms"] is not None else "—"
        ep_rows_list.append(
            f"<tr><td class='mono'>{html.escape(e['recording'])}</td>"
            f"<td class='mono'>{html.escape(e['label'])}</td>"
            f"<td><span class='pill pill-{e['outcome'].lower()}'>{e['outcome']}</span></td>"
            f"<td class='mono'>{gt_win}</td>"
            f"<td class='mono'>{pr_win}</td>"
            f"<td class='mono'>{lat_ms}</td></tr>"
        )
    ep_rows = "".join(ep_rows_list)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>agent-csi-sense v{html.escape(str(report['version']))} — Safety FSM Replay Evaluation Report</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: "Segoe UI", system-ui, sans-serif; background: #f8fafc; color: #0f172a; line-height: 1.5; padding: 24px 16px 48px; }}
    .wrap {{ max-width: 1160px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }}
    .banner {{ background: #fffbeb; border: 1px solid #fcd34d; color: #92400e; border-radius: 8px; padding: 10px 14px; font-size: 13px; }}
    .hero, .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; }}
    h1 {{ font-size: 20px; font-weight: 700; }}
    h2 {{ font-size: 15px; font-weight: 700; margin-bottom: 12px; color: #1e293b; }}
    .sub {{ font-size: 13px; color: #475569; margin-top: 4px; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; }}
    .kpi {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 13px; }}
    .kpi-lbl {{ font-size: 11px; color: #64748b; text-transform: uppercase; }}
    .kpi-val {{ font-size: 20px; font-weight: 700; margin-top: 4px; font-family: ui-monospace, Consolas, monospace; }}
    .mono {{ font-family: ui-monospace, Consolas, monospace; }}
    .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: #f1f5f9; color: #334155; }}
    .pill {{ padding: 2px 7px; border-radius: 4px; font-size: 10.5px; font-weight: 700; }}
    .pill-tp {{ background: #dcfce7; color: #166534; }}
    .pill-fp {{ background: #fee2e2; color: #991b1b; }}
    .pill-fn {{ background: #fef3c7; color: #92400e; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="banner">
      <strong>Data Provenance:</strong> <span class="mono">{html.escape(report['data_source'])}</span>
      &middot; <code>clinical_grade=False</code> &middot; {html.escape(report['disclaimer'])}
    </div>
    <header class="hero">
      <h1>Indoor Safety FSM — JSONL Replay &amp; Confusion Matrix Report</h1>
      <div class="sub">Recordings: {s['recordings_evaluated']} &middot; Frames: {s['total_frames']:,} ({s['total_duration_s']:.1f}s) &middot; Zero-CDN Offline Evaluation Archive</div>
    </header>
    <div class="kpis">
      <div class="kpi"><div class="kpi-lbl">Event Precision</div><div class="kpi-val">{em['precision'] * 100:.1f}%</div></div>
      <div class="kpi"><div class="kpi-lbl">Event Recall</div><div class="kpi-val">{em['recall'] * 100:.1f}%</div></div>
      <div class="kpi"><div class="kpi-lbl">Event F1</div><div class="kpi-val">{em['f1'] * 100:.1f}%</div></div>
      <div class="kpi"><div class="kpi-lbl">Mean Latency</div><div class="kpi-val">{mean_lat_s}</div></div>
      <div class="kpi"><div class="kpi-lbl">P95 Latency</div><div class="kpi-val">{p95_lat_s}</div></div>
      <div class="kpi"><div class="kpi-lbl">Frame Macro-F1</div><div class="kpi-val">{fm['macro_f1'] * 100:.1f}%</div></div>
      <div class="kpi"><div class="kpi-lbl">Distractors Rejected</div><div class="kpi-val">{dist['rejected']}/{dist['total']}</div></div>
    </div>
    <div class="grid2">
      <section class="card">
        <h2>Frame-Level Confusion Matrix</h2>
        {cm_svg}
      </section>
      <section class="card">
        <h2>Per-Class Event Performance</h2>
        {prf_svg}
      </section>
    </div>
    <section class="card">
      <h2>Per-Recording Replay Summary</h2>
      <table>
        <thead><tr><th>Recording</th><th>Duration (Frames)</th><th>TP / FP / FN</th><th>P / R / F1</th><th>Mean Latency</th><th>Distractors Rejected</th></tr></thead>
        <tbody>{rec_rows}</tbody>
      </table>
    </section>
    <section class="card">
      <h2>Episode Detection &amp; Latency Breakdown</h2>
      <table>
        <thead><tr><th>Recording</th><th>Class</th><th>Outcome</th><th>Ground Truth Window</th><th>Predicted Episode</th><th>Latency (ms)</th></tr></thead>
        <tbody>{ep_rows or '<tr><td colspan="6">No alarm episodes recorded.</td></tr>'}</tbody>
      </table>
    </section>
  </div>
</body>
</html>
"""
