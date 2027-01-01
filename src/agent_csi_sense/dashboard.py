"""Zero-external-CDN local HTTP/SSE dashboard server for agent-csi-sense.

Uses only Python standard library networking (`http.server` + SSE) so the
dashboard runs completely offline with zero frontend build step or CDN assets.
Every API payload and SSE message preserves strict data-source provenance
(`SIMULATED`, `REPLAY`, or `LIVE_ESP32`) and `clinical_grade: false`.
"""

from __future__ import annotations

import contextlib
import json
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import StrEnum
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from agent_csi_sense import __version__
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
    VitalStatus,
)
from agent_csi_sense.simulator import (
    AVAILABLE_SCENARIOS,
    SimulatorConfig,
    generate_synthetic_frames,
)
from agent_csi_sense.transports import ReplayFileSource, UdpCsiReceiver

WEB_INDEX_PATH = Path(__file__).resolve().parent / "web" / "index.html"

DASHBOARD_CSP = (
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "connect-src 'self'; "
    "img-src 'self' data:; "
    "base-uri 'none'; "
    "form-action 'none'; "
    "frame-ancestors 'none'"
)

SOURCE_BADGES: dict[DataSourceType, str] = {
    DataSourceType.REAL_HARDWARE: "LIVE_ESP32",
    DataSourceType.SYNTHETIC: "SIMULATED",
    DataSourceType.REPLAY_SYNTHETIC: "REPLAY",
    DataSourceType.REPLAY_HARDWARE: "REPLAY",
    DataSourceType.REPLAY_UNKNOWN: "REPLAY",
}

SEVERITY_RANK: dict[str, int] = {
    EventSeverity.INFO.value: 0,
    EventSeverity.WARNING.value: 1,
    EventSeverity.CRITICAL.value: 2,
}

ALLOWED_GT_LABELS: tuple[str, ...] = (
    "empty",
    "presence",
    "walking",
    "fall",
    "breathing_ref",
)


class ActivityState(StrEnum):
    """High-level room/alert state machine derived from SensingPipeline output."""

    EMPTY = "EMPTY"
    PRESENT = "PRESENT"
    WALKING = "WALKING"
    FALL_CANDIDATE = "FALL_CANDIDATE"
    POST_FALL_STILLNESS = "POST_FALL_STILLNESS"


ACTIVITY_LABELS: dict[ActivityState, str] = {
    ActivityState.EMPTY: "无人",
    ActivityState.PRESENT: "在场静息",
    ActivityState.WALKING: "走动中",
    ActivityState.FALL_CANDIDATE: "疑似跌倒",
    ActivityState.POST_FALL_STILLNESS: "跌倒后静止",
}


def source_badge_for(data_source: DataSourceType) -> str:
    """Map an exact DataSourceType to one of SIMULATED, REPLAY, or LIVE_ESP32."""
    return SOURCE_BADGES[data_source]


def load_dashboard_html() -> str:
    """Load the self-contained single-file offline HTML dashboard."""
    if not WEB_INDEX_PATH.is_file():
        raise FileNotFoundError(f"Dashboard HTML asset not found: {WEB_INDEX_PATH}")
    return WEB_INDEX_PATH.read_text(encoding="utf-8")


class ActivityStateMachine:
    """Deterministic presence / walking / fall alert state machine."""

    def __init__(
        self,
        *,
        walking_threshold: float = 0.14,
        walking_hold_s: float = 1.8,
        fall_hold_s: float = 6.0,
        stillness_hold_s: float = 30.0,
        recovery_walk_frames: int = 10,
    ) -> None:
        self.walking_threshold = float(walking_threshold)
        self.walking_hold_s = float(walking_hold_s)
        self.fall_hold_s = float(fall_hold_s)
        self.stillness_hold_s = float(stillness_hold_s)
        self.recovery_walk_frames = max(1, int(recovery_walk_frames))
        self.state = ActivityState.EMPTY
        self.reason = "等待 CSI 帧输入"
        self.entered_s = 0.0
        self.transition_count = 0
        self._last_walking_s: float | None = None
        self._fall_ts: float | None = None
        self._stillness_ts: float | None = None
        self._recovery_streak = 0
        self.history: deque[dict[str, Any]] = deque(maxlen=20)

    def _transition(self, target: ActivityState, timestamp_s: float, reason: str) -> None:
        if target == self.state:
            self.reason = reason
            return
        prev = self.state
        self.state = target
        self.entered_s = round(timestamp_s, 3)
        self.reason = reason
        self.transition_count += 1
        self.history.append(
            {
                "timestamp_s": round(timestamp_s, 3),
                "from_state": prev.value,
                "to_state": target.value,
                "label": ACTIVITY_LABELS[target],
                "reason": reason,
            }
        )

    def update(self, snapshot: FrameSnapshot, events: list[SensingEvent]) -> dict[str, Any]:
        ts = snapshot.timestamp_s
        event_types = {e.event_type for e in events}
        is_walking_energy = snapshot.motion_energy >= self.walking_threshold
        if is_walking_energy:
            self._last_walking_s = ts

        if "post_fall_stillness" in event_types:
            self._fall_ts = ts
            self._stillness_ts = ts
            self._recovery_streak = 0
            self._transition(
                ActivityState.POST_FALL_STILLNESS,
                ts,
                "跌倒后持续低动作能量（建议立即语音二次确认）",
            )
        elif "fall_detected" in event_types or snapshot.fall_detected:
            self._fall_ts = ts
            self._stillness_ts = None
            self._recovery_streak = 0
            self._transition(
                ActivityState.FALL_CANDIDATE,
                ts,
                f"相位加速度突变 {snapshot.phase_acceleration:.3f} rad/frame^2",
            )
        elif self.state == ActivityState.POST_FALL_STILLNESS:
            # Keep fall-stillness alert sticky even if low motion drops presence_detected.
            if is_walking_energy:
                self._recovery_streak += 1
            else:
                self._recovery_streak = 0
            still_elapsed = (ts - self._stillness_ts) if self._stillness_ts is not None else 0.0
            if self._recovery_streak >= self.recovery_walk_frames:
                self._fall_ts = None
                self._stillness_ts = None
                self._recovery_streak = 0
                self._transition(ActivityState.WALKING, ts, "检测到连续走动动作，解除静止保持")
            elif not snapshot.presence_detected and still_elapsed >= self.stillness_hold_s:
                self._fall_ts = None
                self._stillness_ts = None
                self._last_walking_s = None
                self._recovery_streak = 0
                self._transition(ActivityState.EMPTY, ts, "静止保持窗口已届满且持续无人")
            else:
                self.reason = "跌倒后持续静止，等待语音确认或连续恢复动作"
        elif self.state == ActivityState.FALL_CANDIDATE:
            # Never cancel FALL_CANDIDATE prematurely on stillness-induced presence_cleared.
            if self._fall_ts is not None and (ts - self._fall_ts) >= self.fall_hold_s:
                self._fall_ts = None
                if not snapshot.presence_detected:
                    self._last_walking_s = None
                    self._transition(ActivityState.EMPTY, ts, "跌倒候选窗口结束且当前无明显在场信号")
                elif is_walking_energy:
                    self._transition(ActivityState.WALKING, ts, "跌倒候选窗口结束，当前存在显著走动")
                else:
                    self._transition(ActivityState.PRESENT, ts, "跌倒候选窗口结束，回归在场静息监测")
            else:
                self.reason = "跌倒候选观察中，监测是否转入持续静止"
        elif not snapshot.presence_detected:
            self._fall_ts = None
            self._stillness_ts = None
            self._last_walking_s = None
            self._recovery_streak = 0
            self._transition(ActivityState.EMPTY, ts, "房间无人或低于施密特滞回门限")
        else:
            recently_walking = (
                self._last_walking_s is not None and (ts - self._last_walking_s) <= self.walking_hold_s
            )
            if is_walking_energy or recently_walking:
                self._transition(
                    ActivityState.WALKING,
                    ts,
                    f"动作能量 {snapshot.motion_energy:.4f} >= {self.walking_threshold:.2f}",
                )
            else:
                self._transition(
                    ActivityState.PRESENT,
                    ts,
                    f"在场静息（得分 {snapshot.presence_score:.4f}）",
                )

        return self.to_dict()

    def reset_for_loop(self) -> None:
        self._last_walking_s = None
        self._fall_ts = None
        self._stillness_ts = None
        self._recovery_streak = 0
        self.state = ActivityState.EMPTY
        self.reason = "新循环开始，重新建立空房间基线"

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "label": ACTIVITY_LABELS[self.state],
            "reason": self.reason,
            "entered_s": self.entered_s,
            "transition_count": self.transition_count,
            "walking_threshold": self.walking_threshold,
            "fall_hold_s": self.fall_hold_s,
            "history": list(self.history)[-8:],
        }


@dataclass(slots=True)
class DashboardConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    mode: str = "simulate"  # "simulate", "replay", or "udp"
    scenario: str = "eldercare_demo"
    input_path: str | None = None
    udp_host: str = "127.0.0.1"
    udp_port: int = 5005
    sample_rate_hz: float = 20.0
    speed: float = 1.0  # 0 => emit without pacing sleep
    loop: bool = True
    max_frames: int | None = None
    declared_source: str | None = None
    origin_verified_hardware: bool = False
    synthetic_source: bool = False
    presence_threshold: float = 0.0
    presence_calib_frames: int = 100
    inactivity_alert_s: float = 0.0
    calibration_path: str | None = None
    seed: int = 42
    history_size: int = 300
    export_buffer_size: int = 6000
    max_events: int = 120
    udp_timeout_s: float = 0.25
    max_clients: int = 32
    walking_threshold: float = 0.14


def resolve_initial_source(cfg: DashboardConfig) -> DataSourceType:
    """Determine honest provenance for the configured dashboard feed."""
    if cfg.mode == "simulate":
        if cfg.origin_verified_hardware:
            raise ValueError("Cannot pass --origin-verified-hardware with --source simulate.")
        if cfg.scenario not in AVAILABLE_SCENARIOS:
            raise ValueError(
                f"Unknown scenario '{cfg.scenario}'. Available: {', '.join(AVAILABLE_SCENARIOS)}"
            )
        return DataSourceType.SYNTHETIC

    if cfg.mode == "replay":
        if cfg.origin_verified_hardware:
            raise ValueError(
                "Offline replay files cannot be labeled LIVE_ESP32 / real_hardware. "
                "Use --declared-source real_hardware to mark them honestly as replay_hardware."
            )
        if not cfg.input_path:
            raise ValueError("--input is required when --source replay.")
        path = Path(cfg.input_path)
        if not path.is_file():
            raise FileNotFoundError(f"Replay input file not found: {path}")
        return DataSourceType.REPLAY_UNKNOWN

    if cfg.mode == "udp":
        if cfg.origin_verified_hardware and cfg.synthetic_source:
            raise ValueError("Cannot combine --origin-verified-hardware and --synthetic-source.")
        if cfg.synthetic_source:
            return DataSourceType.SYNTHETIC
        if cfg.origin_verified_hardware:
            return DataSourceType.REAL_HARDWARE
        return DataSourceType.REPLAY_UNKNOWN

    raise ValueError(f"Unsupported dashboard source mode '{cfg.mode}' (expected simulate, replay, or udp).")


def _format_frame_payload(
    frame: CsiFrame,
    snapshot: FrameSnapshot,
    amp_row: list[float],
    selected_subcarriers: list[int],
    state_dict: dict[str, Any],
) -> dict[str, Any]:
    br_val = (
        round(snapshot.breathing.value_bpm, 2)
        if snapshot.breathing.status != VitalStatus.UNAVAILABLE
        else None
    )
    hr_val = (
        round(snapshot.heart_rate.value_bpm, 2)
        if snapshot.heart_rate.status != VitalStatus.UNAVAILABLE
        else None
    )
    return {
        "timestamp_s": round(snapshot.timestamp_s, 3),
        "seq": snapshot.seq,
        "node_id": snapshot.node_id,
        "rssi_dbm": frame.rssi_dbm,
        "noise_floor_dbm": frame.noise_floor_dbm,
        "n_subcarriers": frame.n_subcarriers,
        "channel_freq_mhz": frame.channel_freq_mhz,
        "selected_subcarriers": selected_subcarriers,
        "presence_detected": snapshot.presence_detected,
        "presence_score": round(snapshot.presence_score, 6),
        "presence_threshold": round(snapshot.presence_threshold, 6),
        "motion_energy": round(snapshot.motion_energy, 6),
        "phase_acceleration": round(snapshot.phase_acceleration, 6),
        "fall_detected": snapshot.fall_detected,
        "outliers_replaced": snapshot.outliers_replaced,
        "breathing_bpm": br_val,
        "breathing_confidence": round(snapshot.breathing.confidence, 3),
        "breathing_status": snapshot.breathing.status.value,
        "heart_rate_bpm": hr_val,
        "heart_rate_confidence": round(snapshot.heart_rate.confidence, 3),
        "heart_rate_status": snapshot.heart_rate.status.value,
        "scenario_label": snapshot.scenario_label,
        "data_source": snapshot.data_source.value,
        "source_badge": source_badge_for(snapshot.data_source),
        "is_simulated_or_unverified": snapshot.is_simulated_or_unverified,
        "clinical_grade": False,
        "activity_state": state_dict["state"],
        "activity_label": state_dict["label"],
        "activity_reason": state_dict["reason"],
        "amp_row": amp_row,
    }


class DashboardHub:
    """Thread-safe bounded state buffer and SSE pub/sub hub."""

    def __init__(self, cfg: DashboardConfig, initial_source: DataSourceType) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._data_source = initial_source
        self._frames: deque[dict[str, Any]] = deque(maxlen=max(20, cfg.history_size))
        self._raw_frames: deque[dict[str, Any]] = deque(maxlen=max(100, cfg.export_buffer_size))
        self._events: deque[dict[str, Any]] = deque(maxlen=max(10, cfg.max_events))
        self._labels: list[dict[str, Any]] = []
        self._label_seq = 0
        self._subscribers: list[queue.Queue[tuple[str, dict[str, Any]]]] = []
        self.state_machine = ActivityStateMachine(walking_threshold=cfg.walking_threshold)
        self.frames_processed = 0
        self.dropped_frames = 0
        self.parse_errors = 0
        self.skipped_sibling_packets = 0
        self.total_outliers_replaced = 0
        self.n_subcarriers = 0
        self.selected_subcarriers: list[int] = []
        self.node_id = 1
        self.channel_freq_mhz = 2437
        self.stream_active = True
        self.stream_finished = False
        self.stream_error: str | None = None
        self.loop_count = 0
        self.udp_bound_port: int | None = None
        self.calibration_profile_summary: dict[str, Any] | None = None
        self.started_wall_s = time.monotonic()
        self.last_frame_wall_s: float | None = None

    def set_data_source(self, source: DataSourceType) -> None:
        with self._lock:
            self._data_source = source

    def update_transport_stats(
        self,
        *,
        dropped_frames: int | None = None,
        parse_errors: int | None = None,
        skipped_sibling_packets: int | None = None,
        udp_bound_port: int | None = None,
    ) -> None:
        with self._lock:
            if dropped_frames is not None:
                self.dropped_frames = dropped_frames
            if parse_errors is not None:
                self.parse_errors = parse_errors
            if skipped_sibling_packets is not None:
                self.skipped_sibling_packets = skipped_sibling_packets
            if udp_bound_port is not None:
                self.udp_bound_port = udp_bound_port

    def mark_loop(self, loop_count: int) -> None:
        with self._lock:
            self.loop_count = loop_count
            self.state_machine.reset_for_loop()

    def mark_stream_state(
        self,
        *,
        active: bool,
        finished: bool = False,
        error: str | None = None,
    ) -> None:
        with self._lock:
            self.stream_active = active
            self.stream_finished = finished
            self.stream_error = error

    def publish_frame(
        self,
        frame: CsiFrame,
        snapshot: FrameSnapshot,
        events: list[SensingEvent],
        amp_row: list[float],
        selected_subcarriers: list[int],
        *,
        pipeline_dropped: int = 0,
        pipeline_outliers: int = 0,
    ) -> None:
        with self._lock:
            self._data_source = frame.data_source
            state_dict = self.state_machine.update(snapshot, events)
            payload = _format_frame_payload(
                frame,
                snapshot,
                amp_row,
                selected_subcarriers,
                state_dict,
            )
            self._frames.append(payload)
            self._raw_frames.append(
                {
                    "timestamp_s": round(frame.timestamp_s, 6),
                    "seq": frame.seq,
                    "node_id": frame.node_id,
                    "n_antennas": frame.n_antennas,
                    "n_subcarriers": frame.n_subcarriers,
                    "channel_freq_mhz": frame.channel_freq_mhz,
                    "rssi_dbm": frame.rssi_dbm,
                    "noise_floor_dbm": frame.noise_floor_dbm,
                    "i_values": list(frame.i_values),
                    "q_values": list(frame.q_values),
                    "scenario_label": frame.scenario_label,
                    "data_source": frame.data_source.value,
                    "source_badge": source_badge_for(frame.data_source),
                    "is_simulated_or_unverified": frame.is_simulated_or_unverified,
                    "clinical_grade": False,
                    "pred_presence": snapshot.presence_detected,
                    "pred_motion_energy": round(snapshot.motion_energy, 6),
                    "pred_phase_acceleration": round(snapshot.phase_acceleration, 6),
                    "pred_breathing_bpm": payload["breathing_bpm"],
                    "pred_breathing_status": payload["breathing_status"],
                    "pred_fall_detected": snapshot.fall_detected,
                    "pred_activity_state": state_dict["state"],
                }
            )
            self.frames_processed += 1
            self.n_subcarriers = frame.n_subcarriers
            self.selected_subcarriers = list(selected_subcarriers)
            self.node_id = frame.node_id
            self.channel_freq_mhz = frame.channel_freq_mhz
            self.total_outliers_replaced = pipeline_outliers
            if self.cfg.mode != "udp":
                self.dropped_frames = pipeline_dropped
            self.last_frame_wall_s = time.monotonic()

            event_dicts = [e.model_dump(mode="json") for e in events]
            for ev_dict in event_dicts:
                ev_dict["source_badge"] = source_badge_for(DataSourceType(ev_dict["data_source"]))
                self._events.append(ev_dict)

            status_summary = self._status_locked()
            frame_msg = {"frame": payload, "state_machine": state_dict, "status": status_summary}
            subscribers = list(self._subscribers)

        for sub_q in subscribers:
            self._enqueue(sub_q, "frame", frame_msg)
            for ev_dict in event_dicts:
                self._enqueue(sub_q, "alert", ev_dict)

    @staticmethod
    def _enqueue(
        sub_q: queue.Queue[tuple[str, dict[str, Any]]],
        event_name: str,
        data: dict[str, Any],
    ) -> None:
        try:
            sub_q.put_nowait((event_name, data))
            return
        except queue.Full:
            pass
        # Drop the oldest buffered item so slow browsers never stall the CSI pipeline.
        with contextlib.suppress(queue.Empty):
            sub_q.get_nowait()
        with contextlib.suppress(queue.Full):
            sub_q.put_nowait((event_name, data))

    def subscribe(self) -> queue.Queue[tuple[str, dict[str, Any]]]:
        sub_q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue(maxsize=256)
        with self._lock:
            if len(self._subscribers) >= self.cfg.max_clients:
                raise RuntimeError("Maximum SSE client limit reached")
            self._subscribers.append(sub_q)
        return sub_q

    def unsubscribe(self, sub_q: queue.Queue[tuple[str, dict[str, Any]]]) -> None:
        with self._lock:
            if sub_q in self._subscribers:
                self._subscribers.remove(sub_q)

    def _status_locked(self) -> dict[str, Any]:
        latest_frame = self._frames[-1] if self._frames else None
        calibrating = (
            self.cfg.presence_threshold <= 0.0
            and self.calibration_profile_summary is None
            and self.frames_processed < self.cfg.presence_calib_frames
        )
        return {
            "version": __version__,
            "mode": self.cfg.mode,
            "scenario": self.cfg.scenario if self.cfg.mode == "simulate" else None,
            "input_path": str(Path(self.cfg.input_path).name) if self.cfg.input_path else None,
            "calibration_profile": self.calibration_profile_summary,
            "data_source": self._data_source.value,
            "source_badge": source_badge_for(self._data_source),
            "is_simulated_or_unverified": self._data_source.is_simulated_or_unverified,
            "clinical_grade": False,
            "validation_status": "unvalidated_prototype",
            "disclaimer": DEFAULT_DISCLAIMER,
            "sample_rate_hz": self.cfg.sample_rate_hz,
            "speed": self.cfg.speed,
            "loop": self.cfg.loop,
            "loop_count": self.loop_count,
            "node_id": self.node_id,
            "channel_freq_mhz": self.channel_freq_mhz,
            "n_subcarriers": self.n_subcarriers,
            "selected_subcarriers": list(self.selected_subcarriers),
            "frames_processed": self.frames_processed,
            "dropped_frames": self.dropped_frames,
            "parse_errors": self.parse_errors,
            "skipped_sibling_packets": self.skipped_sibling_packets,
            "total_outliers_replaced": self.total_outliers_replaced,
            "event_count": len(self._events),
            "label_count": len(self._labels),
            "exportable_frames": len(self._raw_frames),
            "calibrating": calibrating,
            "presence_calib_frames": self.cfg.presence_calib_frames,
            "presence_threshold_config": self.cfg.presence_threshold,
            "stream_active": self.stream_active,
            "stream_finished": self.stream_finished,
            "stream_error": self.stream_error,
            "connected_clients": len(self._subscribers),
            "udp_host": self.cfg.udp_host if self.cfg.mode == "udp" else None,
            "udp_port": self.udp_bound_port if self.cfg.mode == "udp" else None,
            "uptime_s": round(time.monotonic() - self.started_wall_s, 2),
            "state_machine": self.state_machine.to_dict(),
            "latest_frame": latest_frame,
        }

    def build_status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_locked()

    def build_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": self._status_locked(),
                "frames": list(self._frames),
                "events": list(reversed(self._events)),
                "labels": list(self._labels),
                "history_size": self._frames.maxlen,
            }

    def get_labels(self) -> dict[str, Any]:
        with self._lock:
            return {
                "data_source": self._data_source.value,
                "source_badge": source_badge_for(self._data_source),
                "is_simulated_or_unverified": self._data_source.is_simulated_or_unverified,
                "clinical_grade": False,
                "allowed_labels": list(ALLOWED_GT_LABELS),
                "count": len(self._labels),
                "labels": list(self._labels),
            }

    def add_label(
        self,
        label: str,
        start_s: float | None = None,
        end_s: float | None = None,
        *,
        breathing_bpm_ref: float | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        norm_label = str(label or "").strip().lower()
        if norm_label not in ALLOWED_GT_LABELS:
            raise ValueError(
                f"Invalid label '{label}'. Allowed: {', '.join(ALLOWED_GT_LABELS)}"
            )
        if breathing_bpm_ref is not None:
            br_ref = float(breathing_bpm_ref)
            if not np.isfinite(br_ref) or br_ref <= 0.0 or br_ref > 120.0:
                raise ValueError("breathing_bpm_ref must be finite and within (0, 120].")
        else:
            br_ref = None

        clean_note = str(note or "").strip()[:240]

        with self._lock:
            latest_ts = float(self._frames[-1]["timestamp_s"]) if self._frames else 0.0
            s_val = float(latest_ts if start_s is None else start_s)
            e_val = float(s_val if end_s is None else end_s)
            if not (np.isfinite(s_val) and np.isfinite(e_val)):
                raise ValueError("start_s and end_s must be finite numbers.")
            if e_val < s_val:
                raise ValueError(f"end_s ({e_val}) must be >= start_s ({s_val}).")

            self._label_seq += 1
            entry: dict[str, Any] = {
                "id": f"lbl-{self._label_seq:04d}",
                "label": norm_label,
                "start_s": round(s_val, 3),
                "end_s": round(e_val, 3),
                "duration_s": round(e_val - s_val, 3),
                "breathing_bpm_ref": round(br_ref, 2) if br_ref is not None else None,
                "note": clean_note,
                "data_source": self._data_source.value,
                "source_badge": source_badge_for(self._data_source),
                "is_simulated_or_unverified": self._data_source.is_simulated_or_unverified,
                "clinical_grade": False,
            }
            self._labels.append(entry)
            labels_payload = {
                "count": len(self._labels),
                "labels": list(self._labels),
            }
            subscribers = list(self._subscribers)

        for sub_q in subscribers:
            self._enqueue(sub_q, "labels", labels_payload)

        return {
            "created": entry,
            "count": labels_payload["count"],
            "labels": labels_payload["labels"],
            "clinical_grade": False,
        }

    def delete_label(
        self,
        label_id: str | None = None,
        *,
        delete_all: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if delete_all:
                removed = list(self._labels)
                self._labels.clear()
            else:
                if not label_id:
                    raise ValueError("Provide label id or all=1 to delete ground-truth labels.")
                idx = next((i for i, item in enumerate(self._labels) if item["id"] == label_id), None)
                if idx is None:
                    raise KeyError(f"Ground-truth label not found: {label_id}")
                removed = [self._labels.pop(idx)]

            labels_payload = {
                "count": len(self._labels),
                "labels": list(self._labels),
            }
            subscribers = list(self._subscribers)

        for sub_q in subscribers:
            self._enqueue(sub_q, "labels", labels_payload)

        return {
            "deleted": removed,
            "deleted_count": len(removed),
            "count": labels_payload["count"],
            "labels": labels_payload["labels"],
            "clinical_grade": False,
        }

    def export_annotated_jsonl(self, *, labeled_only: bool = False) -> str:
        """Export buffered CSI frames annotated with ground-truth interval labels as JSONL."""
        with self._lock:
            raw_copy = list(self._raw_frames)
            labels_copy = list(self._labels)

        lines: list[str] = []
        for rec in raw_copy:
            ts = float(rec["timestamp_s"])
            matched: dict[str, Any] | None = None
            for lbl in reversed(labels_copy):
                if float(lbl["start_s"]) <= ts <= float(lbl["end_s"]):
                    matched = lbl
                    break
            if labeled_only and matched is None:
                continue
            out_row = dict(rec)
            out_row["ground_truth_label"] = matched["label"] if matched else None
            out_row["ground_truth_breathing_bpm"] = matched["breathing_bpm_ref"] if matched else None
            out_row["ground_truth_label_id"] = matched["id"] if matched else None
            out_row["ground_truth_note"] = matched["note"] if (matched and matched["note"]) else None
            lines.append(json.dumps(out_row, ensure_ascii=False))
        return ("\n".join(lines) + "\n") if lines else ""

    def get_events(self, *, min_severity: str = "info", limit: int = 100) -> dict[str, Any]:
        min_rank = SEVERITY_RANK.get(min_severity, 0)
        bounded_limit = max(1, min(500, limit))
        with self._lock:
            filtered = [
                e for e in reversed(self._events) if SEVERITY_RANK.get(e.get("severity", "info"), 0) >= min_rank
            ][:bounded_limit]
            return {
                "data_source": self._data_source.value,
                "source_badge": source_badge_for(self._data_source),
                "is_simulated_or_unverified": self._data_source.is_simulated_or_unverified,
                "clinical_grade": False,
                "min_severity": min_severity,
                "total_events": len(self._events),
                "events": filtered,
            }


def _make_handler(hub: DashboardHub, html_bytes: bytes) -> type[BaseHTTPRequestHandler]:
    class DashboardRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            # Suppress noisy per-request stderr logs during CLI/test execution.
            return

        def _send_bytes(
            self,
            status: HTTPStatus,
            body: bytes,
            content_type: str,
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for key, val in extra_headers.items():
                    self.send_header(key, val)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, encoded, "application/json; charset=utf-8")

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                self._send_bytes(
                    HTTPStatus.OK,
                    html_bytes,
                    "text/html; charset=utf-8",
                    extra_headers={"Content-Security-Policy": DASHBOARD_CSP},
                )
                return

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "version": __version__})
                return

            if path == "/api/status":
                self._send_json(HTTPStatus.OK, hub.build_status())
                return

            if path == "/api/snapshot":
                self._send_json(HTTPStatus.OK, hub.build_snapshot())
                return

            if path == "/api/events":
                min_sev = (query.get("min_severity") or ["info"])[0].strip().lower()
                if min_sev not in SEVERITY_RANK:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": f"Invalid min_severity '{min_sev}'"},
                    )
                    return
                raw_limit = (query.get("limit") or ["100"])[0]
                try:
                    limit = int(raw_limit)
                except ValueError:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": f"Invalid limit '{raw_limit}'"},
                    )
                    return
                self._send_json(HTTPStatus.OK, hub.get_events(min_severity=min_sev, limit=limit))
                return

            if path == "/api/labels":
                self._send_json(HTTPStatus.OK, hub.get_labels())
                return

            if path == "/api/export-dataset":
                labeled_only_raw = (query.get("labeled_only") or ["0"])[0].strip().lower()
                labeled_only = labeled_only_raw in {"1", "true", "yes"}
                jsonl_bytes = hub.export_annotated_jsonl(labeled_only=labeled_only).encode("utf-8")
                self._send_bytes(
                    HTTPStatus.OK,
                    jsonl_bytes,
                    "application/x-ndjson; charset=utf-8",
                    extra_headers={
                        "Content-Disposition": 'attachment; filename="csi_labeled_dataset.jsonl"',
                    },
                )
                return

            if path == "/api/stream":
                self._handle_sse()
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path != "/api/labels":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
                return
            try:
                raw_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header"})
                return
            if raw_len <= 0 or raw_len > 65536:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Request body must be 1..65536 bytes"})
                return
            raw_body = self.rfile.read(raw_len)
            try:
                body = json.loads(raw_body.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object.")
                result = hub.add_label(
                    label=str(body.get("label", "")),
                    start_s=float(body["start_s"]) if body.get("start_s") is not None else None,
                    end_s=float(body["end_s"]) if body.get("end_s") is not None else None,
                    breathing_bpm_ref=(
                        float(body["breathing_bpm_ref"])
                        if body.get("breathing_bpm_ref") not in (None, "")
                        else None
                    ),
                    note=str(body.get("note", "")),
                )
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.CREATED, result)

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            if path == "/api/labels":
                delete_all = (query.get("all") or ["0"])[0].strip().lower() in {"1", "true", "yes"}
                lbl_id = (query.get("id") or [None])[0]
            elif path.startswith("/api/labels/"):
                delete_all = False
                lbl_id = path.split("/api/labels/", 1)[1].strip()
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
                return

            try:
                res = hub.delete_label(lbl_id, delete_all=delete_all)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, res)

        def _handle_sse(self) -> None:
            try:
                sub_q = hub.subscribe()
            except RuntimeError as exc:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
                return

            try:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()

                init_payload = json.dumps(hub.build_snapshot(), ensure_ascii=False)
                self.wfile.write(f"event: init\ndata: {init_payload}\n\n".encode())
                self.wfile.flush()

                while not self.server._shutdown_sse.is_set():  # type: ignore[attr-defined]
                    try:
                        event_name, data = sub_q.get(timeout=0.5)
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        continue
                    encoded = json.dumps(data, ensure_ascii=False)
                    self.wfile.write(f"event: {event_name}\ndata: {encoded}\n\n".encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return
            finally:
                hub.unsubscribe(sub_q)

    return DashboardRequestHandler


class _DashboardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
    ) -> None:
        self._shutdown_sse = threading.Event()
        super().__init__(server_address, handler_class)

    def handle_error(self, request: object, client_address: object) -> None:
        exc_type = sys.exc_info()[0]
        if exc_type is not None and issubclass(
            exc_type, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)
        ):
            return
        super().handle_error(request, client_address)


class DashboardServer:
    """Self-contained HTTP/SSE server coupled to simulator, replay, or UDP CSI feed."""

    def __init__(self, config: DashboardConfig | None = None) -> None:
        self.cfg = config or DashboardConfig()
        initial_source = resolve_initial_source(self.cfg)
        self._calibration: RoomCalibrationProfile | None = (
            load_calibration_profile(self.cfg.calibration_path)
            if self.cfg.calibration_path
            else None
        )
        self._replay_frames: list[CsiFrame] | None = None
        replay_skipped_count = 0
        if self.cfg.mode == "replay":
            assert self.cfg.input_path is not None
            replay = ReplayFileSource(
                self.cfg.input_path,
                sample_rate_hz=self.cfg.sample_rate_hz,
                declared_source=self.cfg.declared_source,
            )
            self._replay_frames = list(replay.iter_frames())
            if not self._replay_frames:
                raise ValueError(f"No valid CSI frames found in {self.cfg.input_path}")
            initial_source = replay.data_source
            replay_skipped_count = len(replay.skipped_packets)

        self.hub = DashboardHub(self.cfg, initial_source)
        if self._calibration is not None:
            self.hub.calibration_profile_summary = {
                "profile_name": self._calibration.profile_name,
                "room_label": self._calibration.room_label,
                "snr_grade": self._calibration.snr_grade,
                "mean_snr_db": self._calibration.mean_snr_db,
                "recommended_presence_threshold": self._calibration.recommended_presence_threshold,
                "recommended_fall_accel_threshold": self._calibration.recommended_fall_accel_threshold,
                "profile_crc32": f"0x{self._calibration.profile_crc32:08X}",
            }
        if self.cfg.mode == "replay" and replay_skipped_count > 0:
            self.hub.update_transport_stats(skipped_sibling_packets=replay_skipped_count)

        self._html_bytes = load_dashboard_html().encode("utf-8")
        self._stop_event = threading.Event()
        self._httpd: _DashboardHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._pump_thread: threading.Thread | None = None
        self._udp_receiver: UdpCsiReceiver | None = None
        self.bound_port: int | None = None
        self.udp_bound_port: int | None = None

    @property
    def url(self) -> str:
        port = self.bound_port if self.bound_port is not None else self.cfg.port
        return f"http://{self.cfg.host}:{port}"

    def _new_pipeline(self) -> SensingPipeline:
        base_cfg = PipelineConfig(
            sample_rate_hz=self.cfg.sample_rate_hz,
            presence_threshold=self.cfg.presence_threshold,
            presence_calib_frames=self.cfg.presence_calib_frames,
            inactivity_alert_s=self.cfg.inactivity_alert_s,
        )
        cfg = (
            build_pipeline_config_from_calibration(
                self._calibration,
                base_cfg,
                override_presence_threshold=self.cfg.presence_threshold,
            )
            if self._calibration is not None
            else base_cfg
        )
        return SensingPipeline(cfg)

    def _process_and_publish(self, pipeline: SensingPipeline, frame: CsiFrame) -> None:
        amp_2d, _ = frame.to_amplitude_phase()
        amp_vec = np.mean(amp_2d, axis=0)
        amp_row = [round(float(val), 2) for val in amp_vec]
        snapshot, events = pipeline.process_frame(frame)
        selected = pipeline._top_k_indices()
        self.hub.publish_frame(
            frame,
            snapshot,
            events,
            amp_row,
            selected,
            pipeline_dropped=pipeline.dropped_frames,
            pipeline_outliers=pipeline.total_outliers_replaced,
        )

    def _pace_sleep(self, dt_s: float) -> bool:
        if dt_s <= 0.0:
            return not self._stop_event.is_set()
        return not self._stop_event.wait(dt_s)

    def _pump_batch_source(self, source_frames: list[CsiFrame]) -> None:
        if not source_frames:
            self.hub.mark_stream_state(active=False, finished=True)
            return

        base_dt = 1.0 / self.cfg.sample_rate_hz if self.cfg.sample_rate_hz > 0 else 0.05
        sleep_dt = (base_dt / self.cfg.speed) if self.cfg.speed > 0 else 0.0
        span_s = max(base_dt, (source_frames[-1].timestamp_s - source_frames[0].timestamp_s) + base_dt)

        emitted_total = 0
        cycle = 0
        while not self._stop_event.is_set():
            pipeline = self._new_pipeline()
            time_offset = cycle * span_s
            if cycle > 0:
                self.hub.mark_loop(cycle)
            for idx, frame in enumerate(source_frames):
                if self._stop_event.is_set():
                    self.hub.mark_stream_state(active=False, finished=False)
                    return
                if self.cfg.max_frames is not None and emitted_total >= self.cfg.max_frames:
                    self.hub.mark_stream_state(active=False, finished=True)
                    return
                shifted = frame.model_copy(
                    update={"timestamp_s": round(frame.timestamp_s + time_offset, 6)}
                )
                self._process_and_publish(pipeline, shifted)
                emitted_total += 1
                if idx < len(source_frames) - 1 and not self._pace_sleep(sleep_dt):
                    self.hub.mark_stream_state(active=False, finished=False)
                    return
            if not self.cfg.loop:
                break
            cycle += 1
            if not self._pace_sleep(sleep_dt):
                break
        self.hub.mark_stream_state(active=False, finished=True)

    def _pump_udp(self) -> None:
        assert self._udp_receiver is not None
        pipeline = self._new_pipeline()
        try:
            for frame in self._udp_receiver.iter_frames(
                max_frames=self.cfg.max_frames,
                stop_event=self._stop_event,
            ):
                if self._stop_event.is_set():
                    break
                self._process_and_publish(pipeline, frame)
                self.hub.update_transport_stats(
                    dropped_frames=self._udp_receiver.drop_count,
                    parse_errors=self._udp_receiver.parse_errors,
                    skipped_sibling_packets=len(self._udp_receiver.skipped_packets),
                )
        except Exception as exc:
            self.hub.mark_stream_state(active=False, finished=False, error=str(exc))
            return
        self.hub.update_transport_stats(
            dropped_frames=self._udp_receiver.drop_count,
            parse_errors=self._udp_receiver.parse_errors,
            skipped_sibling_packets=len(self._udp_receiver.skipped_packets),
        )
        self.hub.mark_stream_state(active=False, finished=not self._stop_event.is_set())

    def _pump_loop(self) -> None:
        try:
            if self.cfg.mode == "simulate":
                frames = generate_synthetic_frames(
                    SimulatorConfig(
                        scenario=self.cfg.scenario,
                        sample_rate_hz=self.cfg.sample_rate_hz,
                        seed=self.cfg.seed,
                    )
                )
                self._pump_batch_source(frames)
            elif self.cfg.mode == "replay":
                assert self._replay_frames is not None
                self._pump_batch_source(self._replay_frames)
            elif self.cfg.mode == "udp":
                self._pump_udp()
        except Exception as exc:
            self.hub.mark_stream_state(active=False, finished=False, error=str(exc))

    def start(self) -> None:
        """Bind HTTP (and UDP if configured) sockets and start serving in background threads."""
        if self._httpd is not None:
            return
        self._stop_event.clear()

        if self.cfg.mode == "udp":
            override = DataSourceType.SYNTHETIC if self.cfg.synthetic_source else None
            receiver = UdpCsiReceiver(
                host=self.cfg.udp_host,
                port=self.cfg.udp_port,
                timeout_s=self.cfg.udp_timeout_s,
                sample_rate_hz=self.cfg.sample_rate_hz,
                origin_verified_hardware=self.cfg.origin_verified_hardware,
                source_override=override,
            )
            receiver.open()
            self._udp_receiver = receiver
            self.udp_bound_port = receiver.bound_port
            self.hub.update_transport_stats(udp_bound_port=receiver.bound_port)

        handler = _make_handler(self.hub, self._html_bytes)
        self._httpd = _DashboardHTTPServer((self.cfg.host, self.cfg.port), handler)
        self.bound_port = int(self._httpd.server_address[1])

        self._pump_thread = threading.Thread(target=self._pump_loop, name="csi-pump", daemon=True)
        self._http_thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="csi-http",
            daemon=True,
        )
        self._http_thread.start()
        self._pump_thread.start()

    def serve_forever(self) -> None:
        """Start server and block until KeyboardInterrupt."""
        self.start()
        try:
            while not self._stop_event.is_set():
                time.sleep(0.25)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        """Cleanly terminate pump thread, SSE streams, UDP socket, and HTTP server."""
        self._stop_event.set()
        if self._httpd is not None:
            self._httpd._shutdown_sse.set()
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._http_thread is not None:
            self._http_thread.join(timeout=2.0)
            self._http_thread = None
        if self._pump_thread is not None:
            self._pump_thread.join(timeout=2.0)
            self._pump_thread = None
        if self._udp_receiver is not None:
            self._udp_receiver.close()
            self._udp_receiver = None
        self.hub.mark_stream_state(active=False, finished=False)

    def __enter__(self) -> DashboardServer:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
