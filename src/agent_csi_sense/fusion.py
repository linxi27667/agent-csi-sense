"""Multi-node Wi-Fi CSI confidence fusion & false-alarm suppression engine.

Fuses telemetry from 2+ synchronized ESP32 CSI sensor nodes (`node_id`) using
time-aligned window voting and SNR-weighted confidence combination:
  - Slashes single-node false fall alarms via multi-node temporal quorum voting.
  - Boosts presence and breathing/heart-rate reliability via SNR-weighted
    combination and inter-node coherence scoring.
  - Preserves strict data-source provenance (never upgrades synthetic/replay
    streams to `real_hardware`; always `clinical_grade=False`).
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from agent_csi_sense.calibration import (
    RoomCalibrationProfile,
    build_pipeline_config_from_calibration,
    load_calibration_profile,
)
from agent_csi_sense.detectors import PipelineConfig, SensingPipeline
from agent_csi_sense.models import (
    DEFAULT_DISCLAIMER,
    CsiFrame,
    DataSourceType,
    EventSeverity,
    FrameSnapshot,
    SensingEvent,
    VitalEstimate,
    VitalStatus,
)
from agent_csi_sense.transports import ReplayFileSource


class NodeSummary(BaseModel):
    """Per-node sensing summary prior to multi-node fusion."""

    node_id: int
    frame_count: int
    duration_s: float
    mean_rssi_dbm: float
    mean_noise_floor_dbm: float
    estimated_snr_db: float
    snr_weight: float
    presence_ratio: float
    raw_fall_count: int
    raw_stillness_count: int
    breathing_median_bpm: float | None = None
    heart_rate_median_bpm: float | None = None
    calibration_applied: bool = False


class SuppressedSingleNodeFall(BaseModel):
    """Single-node fall candidate rejected by multi-node quorum voting."""

    timestamp_s: float
    node_id: int
    confidence: float
    supporting_nodes: list[int]
    required_quorum: int
    reason: str


class FusedWindowSnapshot(BaseModel):
    """Time-aligned fused sensing state across active ESP32 nodes."""

    window_start_s: float
    window_end_s: float
    active_nodes: list[int]
    presence_votes: int
    fused_presence_confidence: float
    fused_presence_detected: bool
    fused_motion_energy: float
    fused_breathing: VitalEstimate
    fused_heart_rate: VitalEstimate
    node_coherence: float
    fall_supporting_nodes: list[int] = Field(default_factory=list)
    fused_fall_detected: bool = False


class MultiNodeFusionReport(BaseModel):
    """Top-level report emitted by `fuse_node_frames` / `csi-sense fuse` / `csi_fuse_nodes`."""

    schema_version: str = "1.0.0"
    data_source: DataSourceType
    is_simulated_or_unverified: bool
    clinical_grade: bool = False
    validation_status: str = "unvalidated_prototype"
    disclaimer: str = DEFAULT_DISCLAIMER
    node_count: int
    node_ids: list[int]
    window_s: float
    fall_vote_window_s: float
    required_fall_quorum: int
    presence_vote_threshold: float
    total_frames: int
    duration_s: float
    fused_presence_ratio: float
    node_coherence_mean: float
    raw_single_node_fall_count: int
    fused_fall_count: int
    suppressed_single_node_fall_count: int
    fall_false_alarm_suppression_ratio: float
    fused_stillness_count: int
    fused_breathing_estimate: VitalEstimate
    fused_heart_rate_estimate: VitalEstimate
    fused_breathing_median_bpm: float | None = None
    fused_heart_rate_median_bpm: float | None = None
    nodes: list[NodeSummary] = Field(default_factory=list)
    suppressed_falls: list[SuppressedSingleNodeFall] = Field(default_factory=list)
    events: list[SensingEvent] = Field(default_factory=list)
    timeline: list[FusedWindowSnapshot] = Field(default_factory=list)


def _dominant_source(frames: list[CsiFrame]) -> DataSourceType:
    sources = {f.data_source for f in frames}
    if len(sources) == 1:
        return next(iter(sources))
    if DataSourceType.SYNTHETIC in sources or DataSourceType.REPLAY_SYNTHETIC in sources:
        return DataSourceType.REPLAY_SYNTHETIC
    return DataSourceType.REPLAY_UNKNOWN


def _fuse_vital_window(
    node_vitals: list[tuple[int, VitalEstimate, float]],
    *,
    data_source: DataSourceType,
    total_active_nodes: int,
    spread_scale_bpm: float,
) -> tuple[VitalEstimate, float]:
    """Combine per-node vital estimates via SNR*confidence weighting + coherence check.

    Returns `(fused_estimate, vital_agreement_0_to_1)`.
    """
    usable = [
        (nid, est, w)
        for nid, est, w in node_vitals
        if est.status in {VitalStatus.VALID, VitalStatus.DEGRADED} and est.confidence > 0.0
    ]
    if not usable:
        usable = [
            (nid, est, w)
            for nid, est, w in node_vitals
            if est.status != VitalStatus.UNAVAILABLE and est.confidence > 0.0
        ]
    if not usable:
        return VitalEstimate.unavailable(data_source), 1.0

    weights = [max(1e-4, w * max(0.1, est.confidence)) for _, est, w in usable]
    bpms = [est.value_bpm for _, est, _ in usable]
    w_sum = sum(weights)
    fused_bpm = sum(b * alpha for b, alpha in zip(bpms, weights, strict=True)) / w_sum
    base_conf = sum(est.confidence * alpha for (_, est, _), alpha in zip(usable, weights, strict=True)) / w_sum

    if len(usable) >= 2:
        bpm_std = float(np.std(bpms))
        agreement = math.exp(-bpm_std / max(1.0, spread_scale_bpm))
        # Multi-node agreement boosts reliability; strong disagreement dampens confidence.
        boost = 0.72 + 0.38 * agreement
        fused_conf = max(0.0, min(1.0, base_conf * boost))
    else:
        agreement = 0.85 if total_active_nodes > 1 else 1.0
        penalty = 0.92 if total_active_nodes > 1 else 1.0
        fused_conf = max(0.0, min(1.0, base_conf * penalty))

    if fused_conf >= 0.65:
        status = VitalStatus.VALID
    elif fused_conf >= 0.35:
        status = VitalStatus.DEGRADED
    else:
        status = VitalStatus.UNRELIABLE

    return (
        VitalEstimate(
            value_bpm=round(fused_bpm, 2),
            confidence=round(fused_conf, 4),
            status=status,
            data_source=data_source,
            is_simulated_or_unverified=data_source.is_simulated_or_unverified,
        ),
        round(agreement, 4),
    )


def fuse_node_frames(
    frames: list[CsiFrame],
    *,
    sample_rate_hz: float = 20.0,
    window_s: float = 1.0,
    fall_vote_window_s: float = 1.5,
    min_fall_quorum: int = 2,
    presence_vote_threshold: float = 0.5,
    presence_threshold: float = 0.0,
    calibrations: dict[int, RoomCalibrationProfile] | RoomCalibrationProfile | None = None,
    include_timeline: bool = False,
) -> MultiNodeFusionReport:
    """Fuse synchronized CSI streams from multiple ESP32 nodes (`node_id`)."""
    if not frames:
        raise ValueError("Cannot fuse an empty frame list.")
    if window_s <= 0.0:
        raise ValueError("window_s must be > 0")
    if fall_vote_window_s <= 0.0:
        raise ValueError("fall_vote_window_s must be > 0")
    if min_fall_quorum < 1:
        raise ValueError("min_fall_quorum must be >= 1")
    if not (0.0 < presence_vote_threshold <= 1.0):
        raise ValueError("presence_vote_threshold must be in (0, 1]")

    by_node: dict[int, list[CsiFrame]] = defaultdict(list)
    for frame in frames:
        by_node[frame.node_id].append(frame)

    node_ids = sorted(by_node.keys())
    n_nodes = len(node_ids)
    report_source = _dominant_source(frames)

    # Sort each node's frames chronologically and compute SNR weights.
    raw_snr_by_node: dict[int, float] = {}
    cal_by_node: dict[int, RoomCalibrationProfile | None] = {}
    for nid in node_ids:
        by_node[nid].sort(key=lambda f: (f.timestamp_s, f.seq))
        cal: RoomCalibrationProfile | None = None
        if isinstance(calibrations, RoomCalibrationProfile):
            cal = calibrations
        elif isinstance(calibrations, dict):
            cal = calibrations.get(nid)
        cal_by_node[nid] = cal

        rssi_mean = float(np.mean([f.rssi_dbm for f in by_node[nid]]))
        nf_mean = float(np.mean([f.noise_floor_dbm for f in by_node[nid]]))
        rf_snr = max(1.0, rssi_mean - nf_mean)
        est_snr = 0.6 * cal.mean_snr_db + 0.4 * rf_snr if cal is not None else rf_snr
        raw_snr_by_node[nid] = est_snr

    raw_weights = {nid: max(0.2, min(2.0, raw_snr_by_node[nid] / 30.0)) for nid in node_ids}
    weight_total = sum(raw_weights.values()) or 1.0
    snr_weights = {nid: raw_weights[nid] / weight_total for nid in node_ids}

    # Run independent SensingPipeline per node.
    node_snapshots: dict[int, list[FrameSnapshot]] = {}
    node_events: dict[int, list[SensingEvent]] = {}
    node_summaries: list[NodeSummary] = []

    for nid in node_ids:
        n_frames = by_node[nid]
        cal = cal_by_node[nid]
        base_cfg = PipelineConfig(
            sample_rate_hz=sample_rate_hz,
            presence_threshold=presence_threshold,
        )
        cfg = (
            build_pipeline_config_from_calibration(
                cal,
                base_cfg,
                override_presence_threshold=presence_threshold,
            )
            if cal is not None
            else base_cfg
        )
        pipeline = SensingPipeline(cfg)
        snaps: list[FrameSnapshot] = []
        evts: list[SensingEvent] = []
        for fr in n_frames:
            snap, frame_evts = pipeline.process_frame(fr)
            snaps.append(snap)
            evts.extend(frame_evts)
        node_snapshots[nid] = snaps
        node_events[nid] = evts

        dur = max(0.0, n_frames[-1].timestamp_s - n_frames[0].timestamp_s) if len(n_frames) > 1 else 0.0
        pres_ratio = sum(1 for s in snaps if s.presence_detected) / float(len(snaps))
        br_vals = [
            s.breathing.value_bpm
            for s in snaps
            if s.breathing.status in {VitalStatus.VALID, VitalStatus.DEGRADED}
        ]
        hr_vals = [
            s.heart_rate.value_bpm
            for s in snaps
            if s.heart_rate.status in {VitalStatus.VALID, VitalStatus.DEGRADED}
        ]
        node_summaries.append(
            NodeSummary(
                node_id=nid,
                frame_count=len(n_frames),
                duration_s=round(dur, 3),
                mean_rssi_dbm=round(float(np.mean([f.rssi_dbm for f in n_frames])), 2),
                mean_noise_floor_dbm=round(float(np.mean([f.noise_floor_dbm for f in n_frames])), 2),
                estimated_snr_db=round(raw_snr_by_node[nid], 2),
                snr_weight=round(snr_weights[nid], 4),
                presence_ratio=round(pres_ratio, 4),
                raw_fall_count=sum(1 for e in evts if e.event_type == "fall_detected"),
                raw_stillness_count=sum(1 for e in evts if e.event_type == "post_fall_stillness"),
                breathing_median_bpm=round(float(np.median(br_vals)), 2) if br_vals else None,
                heart_rate_median_bpm=round(float(np.median(hr_vals)), 2) if hr_vals else None,
                calibration_applied=cal is not None,
            )
        )

    # 1. Multi-node temporal quorum fall voting & false-alarm suppression.
    required_quorum = min(min_fall_quorum, n_nodes)
    all_raw_falls = sorted(
        [e for evts in node_events.values() for e in evts if e.event_type == "fall_detected"],
        key=lambda e: (e.timestamp_s, e.node_id),
    )
    all_raw_stillness = sorted(
        [e for evts in node_events.values() for e in evts if e.event_type == "post_fall_stillness"],
        key=lambda e: (e.timestamp_s, e.node_id),
    )

    clusters: list[list[SensingEvent]] = []
    for ev in all_raw_falls:
        if not clusters or (ev.timestamp_s - clusters[-1][0].timestamp_s) > fall_vote_window_s:
            clusters.append([ev])
        else:
            clusters[-1].append(ev)

    fused_events: list[SensingEvent] = []
    suppressed_falls: list[SuppressedSingleNodeFall] = []
    confirmed_fall_windows: list[tuple[float, list[int]]] = []
    evt_seq = 0
    fused_stillness_count = 0

    def _emit_fused(
        ts: float,
        event_type: str,
        severity: EventSeverity,
        confidence: float,
        message: str,
        details: dict[str, Any],
    ) -> None:
        nonlocal evt_seq
        evt_seq += 1
        fused_events.append(
            SensingEvent(
                event_id=f"fused-{evt_seq:04d}",
                timestamp_s=round(ts, 4),
                node_id=0,
                event_type=event_type,
                severity=severity,
                confidence=round(max(0.0, min(1.0, confidence)), 4),
                message=message,
                details=details,
                data_source=report_source,
                is_simulated_or_unverified=report_source.is_simulated_or_unverified,
            )
        )

    for cluster in clusters:
        best_by_node: dict[int, SensingEvent] = {}
        for ev in cluster:
            prev = best_by_node.get(ev.node_id)
            if prev is None or ev.confidence > prev.confidence:
                best_by_node[ev.node_id] = ev
        supporting = sorted(best_by_node.keys())
        consensus_ts = float(np.median([ev.timestamp_s for ev in best_by_node.values()]))

        if len(supporting) >= required_quorum:
            weighted_conf = sum(snr_weights[nid] * best_by_node[nid].confidence for nid in supporting)
            vote_ratio = len(supporting) / float(n_nodes)
            fused_conf = min(1.0, 0.55 * weighted_conf / max(sum(snr_weights[n] for n in supporting), 1e-6) + 0.45 * vote_ratio)
            confirmed_fall_windows.append((consensus_ts, supporting))
            _emit_fused(
                consensus_ts,
                "fused_fall_detected",
                EventSeverity.WARNING,
                fused_conf,
                f"Multi-node corroborated fall candidate ({len(supporting)}/{n_nodes} nodes: {supporting})",
                {
                    "supporting_nodes": supporting,
                    "required_quorum": required_quorum,
                    "total_nodes": n_nodes,
                    "per_node_timestamps": {str(n): best_by_node[n].timestamp_s for n in supporting},
                    "weighted_confidence": round(fused_conf, 4),
                },
            )
            # Check post-fall stillness corroboration within 15 s after consensus fall.
            still_hits = [
                se
                for se in all_raw_stillness
                if (consensus_ts - 0.5) <= se.timestamp_s <= (consensus_ts + 15.0)
            ]
            if still_hits:
                still_nodes = sorted({se.node_id for se in still_hits})
                still_ts = min(se.timestamp_s for se in still_hits)
                fused_stillness_count += 1
                _emit_fused(
                    still_ts,
                    "fused_post_fall_stillness",
                    EventSeverity.CRITICAL,
                    min(1.0, 0.78 + 0.22 * (len(still_nodes) / float(n_nodes))),
                    f"Post-fall stillness corroborated after multi-node fall ({len(still_nodes)}/{n_nodes} nodes)",
                    {
                        "supporting_nodes": still_nodes,
                        "fall_timestamp_s": round(consensus_ts, 4),
                    },
                )
        else:
            lead = cluster[0]
            suppressed_falls.append(
                SuppressedSingleNodeFall(
                    timestamp_s=round(consensus_ts, 4),
                    node_id=lead.node_id,
                    confidence=lead.confidence,
                    supporting_nodes=supporting,
                    required_quorum=required_quorum,
                    reason=f"insufficient_node_quorum ({len(supporting)}/{required_quorum} required across {n_nodes} nodes)",
                )
            )

    # 2. Time-aligned sliding window fusion across all active nodes.
    t_min = min(by_node[nid][0].timestamp_s for nid in node_ids)
    t_max = max(by_node[nid][-1].timestamp_s for nid in node_ids)
    duration_s = max(0.0, t_max - t_min)
    n_bins = max(1, int(math.floor(duration_s / window_s)) + 1)

    bins: list[dict[int, list[FrameSnapshot]]] = [defaultdict(list) for _ in range(n_bins)]
    for nid, snaps in node_snapshots.items():
        for snap in snaps:
            b_idx = min(n_bins - 1, max(0, int(math.floor((snap.timestamp_s - t_min) / window_s))))
            bins[b_idx][nid].append(snap)

    fused_windows: list[FusedWindowSnapshot] = []
    prev_fused_present = False
    coherence_vals: list[float] = []

    for b_idx, node_map in enumerate(bins):
        if not node_map:
            continue
        w_start = t_min + b_idx * window_s
        w_end = w_start + window_s
        active = sorted(node_map.keys())
        active_w_sum = sum(snr_weights[nid] for nid in active) or 1.0

        pres_weight = 0.0
        pres_votes = 0
        motion_num = 0.0
        br_inputs: list[tuple[int, VitalEstimate, float]] = []
        hr_inputs: list[tuple[int, VitalEstimate, float]] = []

        for nid in active:
            snaps_w = node_map[nid]
            w_n = snr_weights[nid]
            present_frac = sum(1 for s in snaps_w if s.presence_detected) / float(len(snaps_w))
            node_present = present_frac >= 0.5
            if node_present:
                pres_votes += 1
                pres_weight += w_n
            motion_num += w_n * float(np.mean([s.motion_energy for s in snaps_w]))

            br_candidates = [s.breathing for s in snaps_w if s.breathing.status != VitalStatus.UNAVAILABLE]
            if br_candidates:
                br_inputs.append((nid, max(br_candidates, key=lambda e: e.confidence), w_n))
            hr_candidates = [s.heart_rate for s in snaps_w if s.heart_rate.status != VitalStatus.UNAVAILABLE]
            if hr_candidates:
                hr_inputs.append((nid, max(hr_candidates, key=lambda e: e.confidence), w_n))

        fused_pres_conf = pres_weight / active_w_sum
        fused_present = fused_pres_conf >= presence_vote_threshold
        fused_motion = motion_num / active_w_sum

        fused_br, br_agree = _fuse_vital_window(
            br_inputs,
            data_source=report_source,
            total_active_nodes=len(active),
            spread_scale_bpm=4.0,
        )
        fused_hr, hr_agree = _fuse_vital_window(
            hr_inputs,
            data_source=report_source,
            total_active_nodes=len(active),
            spread_scale_bpm=10.0,
        )

        # Presence agreement: 1.0 when unanimous, 0.0 when evenly split 50/50.
        pres_agree = abs(2.0 * fused_pres_conf - 1.0)
        vital_agree = br_agree if fused_br.status != VitalStatus.UNAVAILABLE else hr_agree
        coherence = round(0.6 * pres_agree + 0.4 * vital_agree, 4)
        coherence_vals.append(coherence)

        win_fall_nodes: list[int] = []
        for f_ts, sup in confirmed_fall_windows:
            if w_start <= f_ts < w_end:
                win_fall_nodes = sup
                break

        if fused_present and not prev_fused_present:
            _emit_fused(
                w_start,
                "fused_presence_entered",
                EventSeverity.INFO,
                fused_pres_conf,
                f"Multi-node presence confirmed ({pres_votes}/{len(active)} active nodes)",
                {"active_nodes": active, "presence_votes": pres_votes, "confidence": round(fused_pres_conf, 4)},
            )
        elif not fused_present and prev_fused_present:
            _emit_fused(
                w_start,
                "fused_presence_cleared",
                EventSeverity.INFO,
                1.0 - fused_pres_conf,
                f"Multi-node presence cleared ({pres_votes}/{len(active)} active nodes)",
                {"active_nodes": active, "presence_votes": pres_votes, "confidence": round(1.0 - fused_pres_conf, 4)},
            )
        prev_fused_present = fused_present

        fused_windows.append(
            FusedWindowSnapshot(
                window_start_s=round(w_start, 3),
                window_end_s=round(w_end, 3),
                active_nodes=active,
                presence_votes=pres_votes,
                fused_presence_confidence=round(fused_pres_conf, 4),
                fused_presence_detected=fused_present,
                fused_motion_energy=round(fused_motion, 6),
                fused_breathing=fused_br,
                fused_heart_rate=fused_hr,
                node_coherence=coherence,
                fall_supporting_nodes=win_fall_nodes,
                fused_fall_detected=bool(win_fall_nodes),
            )
        )

    fused_events.sort(key=lambda e: (e.timestamp_s, e.event_id))

    fused_pres_ratio = (
        sum(1 for w in fused_windows if w.fused_presence_detected) / float(len(fused_windows))
        if fused_windows
        else 0.0
    )

    valid_br = [
        w.fused_breathing
        for w in fused_windows
        if w.fused_breathing.status in {VitalStatus.VALID, VitalStatus.DEGRADED}
    ]
    if not valid_br:
        valid_br = [w.fused_breathing for w in fused_windows if w.fused_breathing.status != VitalStatus.UNAVAILABLE]
    best_br = max(valid_br, key=lambda e: e.confidence) if valid_br else VitalEstimate.unavailable(report_source)
    br_median = float(np.median([e.value_bpm for e in valid_br])) if valid_br else None

    valid_hr = [
        w.fused_heart_rate
        for w in fused_windows
        if w.fused_heart_rate.status in {VitalStatus.VALID, VitalStatus.DEGRADED}
    ]
    if not valid_hr:
        valid_hr = [w.fused_heart_rate for w in fused_windows if w.fused_heart_rate.status != VitalStatus.UNAVAILABLE]
    best_hr = max(valid_hr, key=lambda e: e.confidence) if valid_hr else VitalEstimate.unavailable(report_source)
    hr_median = float(np.median([e.value_bpm for e in valid_hr])) if valid_hr else None

    raw_fall_count = len(all_raw_falls)
    fused_fall_count = len(confirmed_fall_windows)
    suppressed_count = len(suppressed_falls)
    suppression_ratio = (
        round((raw_fall_count - fused_fall_count) / float(raw_fall_count), 4)
        if raw_fall_count > 0
        else 0.0
    )

    return MultiNodeFusionReport(
        data_source=report_source,
        is_simulated_or_unverified=report_source.is_simulated_or_unverified,
        node_count=n_nodes,
        node_ids=node_ids,
        window_s=round(window_s, 3),
        fall_vote_window_s=round(fall_vote_window_s, 3),
        required_fall_quorum=required_quorum,
        presence_vote_threshold=round(presence_vote_threshold, 3),
        total_frames=len(frames),
        duration_s=round(duration_s, 3),
        fused_presence_ratio=round(fused_pres_ratio, 4),
        node_coherence_mean=round(float(np.mean(coherence_vals)), 4) if coherence_vals else 0.0,
        raw_single_node_fall_count=raw_fall_count,
        fused_fall_count=fused_fall_count,
        suppressed_single_node_fall_count=suppressed_count,
        fall_false_alarm_suppression_ratio=suppression_ratio,
        fused_stillness_count=fused_stillness_count,
        fused_breathing_estimate=best_br,
        fused_heart_rate_estimate=best_hr,
        fused_breathing_median_bpm=round(br_median, 2) if br_median is not None else None,
        fused_heart_rate_median_bpm=round(hr_median, 2) if hr_median is not None else None,
        nodes=node_summaries,
        suppressed_falls=suppressed_falls,
        events=fused_events,
        timeline=fused_windows if include_timeline else [],
    )


def fuse_files(
    input_paths: list[Path | str],
    *,
    sample_rate_hz: float = 20.0,
    declared_source: str | None = None,
    window_s: float = 1.0,
    fall_vote_window_s: float = 1.5,
    min_fall_quorum: int = 2,
    presence_vote_threshold: float = 0.5,
    presence_threshold: float = 0.0,
    calibration_paths: list[Path | str] | None = None,
    include_timeline: bool = False,
) -> dict[str, Any]:
    """Load one or more CSI capture files (each carrying distinct `node_id`s) and fuse them."""
    if not input_paths:
        raise ValueError("Provide at least one input file for multi-node fusion.")

    all_frames: list[CsiFrame] = []
    skipped_total = 0
    resolved_inputs: list[str] = []
    for path in input_paths:
        src = ReplayFileSource(
            path,
            sample_rate_hz=sample_rate_hz,
            declared_source=declared_source,
        )
        loaded = list(src.iter_frames())
        if not loaded:
            raise ValueError(f"No valid CSI frames found in {path}")
        all_frames.extend(loaded)
        skipped_total += len(src.skipped_packets)
        resolved_inputs.append(str(Path(path).resolve()))

    cal_map: dict[int, RoomCalibrationProfile] | RoomCalibrationProfile | None = None
    if calibration_paths:
        loaded_cals = [load_calibration_profile(p) for p in calibration_paths]
        cal_map = loaded_cals[0] if len(loaded_cals) == 1 else {c.node_id: c for c in loaded_cals}

    report = fuse_node_frames(
        all_frames,
        sample_rate_hz=sample_rate_hz,
        window_s=window_s,
        fall_vote_window_s=fall_vote_window_s,
        min_fall_quorum=min_fall_quorum,
        presence_vote_threshold=presence_vote_threshold,
        presence_threshold=presence_threshold,
        calibrations=cal_map,
        include_timeline=include_timeline,
    )
    payload = report.model_dump(mode="json")
    payload["input_paths"] = resolved_inputs
    payload["skipped_sibling_packets"] = skipped_total
    return payload
