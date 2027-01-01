"""Multi-feature indoor safety Finite State Machine (FSM) detector.

Deterministic, configurable-threshold safety classifier targeting:
  - Fall detection (`FALL_CANDIDATE` -> `FALL_CONFIRMED`)
  - Prolonged stillness / unresponsiveness (`PROLONGED_STILLNESS`)
  - Breathing anomalies: apnea, bradypnea, tachypnea (`BREATHING_ANOMALY`)

Built-in anti-false-positive protections:
  - Pet / localized-disturbance rejection via active subcarrier spatial spread
    and minimum amplitude-variance floor
  - Brief sitting-down rejection via controlled-descent absorption state
    (`SITTING_BRIEF`), multi-frame Doppler burst debounce, and post-impact
    stillness confirmation
  - Hysteresis on occupancy, stillness exit, and breathing anomaly recovery

Honesty contract: strictly preserves `data_source`, `is_simulated_or_unverified`,
`clinical_grade=False`, and `validation_status="unvalidated_prototype"`.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from agent_csi_sense.detectors import BreathingExtractor, PresenceDetector
from agent_csi_sense.models import (
    DEFAULT_DISCLAIMER,
    CsiFrame,
    DataSourceType,
    EventSeverity,
    VitalEstimate,
    VitalStatus,
)
from agent_csi_sense.signal import (
    CsiVitalPreprocessor,
    ResonatorBandpass,
    StreamingHampel2D,
    WelfordTracker,
    fuse_weighted_residuals,
    linear_phase_sanitize,
    unwrap_step,
)


class SafetyState(StrEnum):
    """Discrete indoor safety FSM states."""

    EMPTY = "empty"
    NORMAL_ACTIVE = "normal_active"
    SITTING_BRIEF = "sitting_brief"
    FALL_CANDIDATE = "fall_candidate"
    FALL_CONFIRMED = "fall_confirmed"
    PROLONGED_STILLNESS = "prolonged_stillness"
    BREATHING_ANOMALY = "breathing_anomaly"


class SafetyFeatures(BaseModel):
    """Per-frame multi-feature vector driving FSM transitions."""

    subcarrier_amp_variance: float = 0.0
    instant_amp_delta_var: float = 0.0
    active_subcarrier_spread: float = Field(default=0.0, ge=0.0, le=1.0)
    doppler_energy_burst: float = 0.0
    phase_velocity: float = 0.0
    phase_acceleration: float = 0.0
    motion_energy: float = 0.0
    dc_body_shift: float = 0.0
    stillness_duration_s: float = 0.0
    breathing_energy_ratio: float = 0.0


class SafetyTransitionEvent(BaseModel):
    """Structured state transition event emitted by `IndoorSafetyStateMachine`."""

    event_id: str
    timestamp_s: float
    node_id: int
    prev_state: SafetyState
    new_state: SafetyState
    severity: EventSeverity
    reason: str
    confidence: float = Field(ge=0.0, le=1.0)
    features: SafetyFeatures
    data_source: DataSourceType
    is_simulated_or_unverified: bool
    clinical_grade: bool = False
    validation_status: str = "unvalidated_prototype"


class SafetyStateSnapshot(BaseModel):
    """Per-frame output of the indoor safety FSM."""

    timestamp_s: float
    seq: int
    node_id: int
    state: SafetyState
    occupied: bool
    features: SafetyFeatures
    breathing: VitalEstimate
    scenario_label: str | None = None
    data_source: DataSourceType
    is_simulated_or_unverified: bool
    clinical_grade: bool = False


@dataclass(slots=True)
class SafetyFsmConfig:
    """Configurable thresholds, debounce windows, and hysteresis factors."""

    sample_rate_hz: float = 20.0
    top_k_subcarriers: int = 10
    ema_alpha: float = 0.05
    hampel_half_window: int = 3
    hampel_threshold: float = 3.5

    # Occupancy & empty-room baseline calibration
    presence_threshold: float = 0.0
    presence_calib_frames: int = 80
    presence_hyst_ratio: float = 0.45
    presence_clear_frames: int = 8
    dc_shift_presence_threshold: float = 3.5  # Mean amplitude shift (I/Q units) indicating static seated/lying body

    # Anti-pet spatial spread & amplitude-variance floors
    subcarrier_perturb_amp_thresh: float = 4.0
    subcarrier_perturb_phase_thresh: float = 0.14
    min_human_subcarrier_spread: float = 0.35
    min_fall_amp_delta_var: float = 6.0

    # Fall burst detection, debounce & post-fall confirmation
    fall_doppler_threshold: float = 1.05
    fall_phase_accel_min: float = 0.65
    fall_debounce_frames: int = 3
    fall_confirm_stillness_s: float = 1.5
    fall_confirm_timeout_s: float = 8.0
    fall_cooldown_s: float = 5.0
    fall_exit_motion_threshold: float = 0.14
    fall_exit_debounce_frames: int = 10

    # Brief sitting absorption (moderate controlled descent)
    sit_doppler_threshold: float = 0.35
    sit_max_duration_s: float = 6.0

    # Stillness & prolonged immobility monitoring (with hysteresis)
    stillness_motion_threshold: float = 0.018
    stillness_amp_var_threshold: float = 4.5
    stillness_phase_vel_threshold: float = 0.14
    stillness_exit_hysteresis_mult: float = 2.0
    stillness_exit_debounce_frames: int = 6
    prolonged_stillness_s: float = 10.0

    # Breathing anomaly monitoring (apnea / bradypnea / tachypnea with hysteresis)
    breathing_low_bpm: float = 8.0
    breathing_high_bpm: float = 30.0
    breathing_min_confidence: float = 0.35
    breathing_max_motion_energy: float = 0.08
    breathing_anomaly_debounce_s: float = 2.0
    apnea_energy_ratio_threshold: float = 0.32
    apnea_duration_s: float = 4.5
    breathing_recovery_frames: int = 15

    # Optional room calibration profile overrides
    calibration_static_amplitude: tuple[float, ...] | None = None
    calibration_active_mask: tuple[int, ...] | None = None
    calibration_amp_noise_floor: tuple[float, ...] | None = None


class IndoorSafetyStateMachine:
    """Multi-feature deterministic indoor safety state machine for Wi-Fi CSI."""

    def __init__(self, config: SafetyFsmConfig | None = None) -> None:
        self.cfg = config or SafetyFsmConfig()
        self._n_subcarriers: int | None = None
        self._amp_hampel: StreamingHampel2D | None = None
        self._phase_hampel: StreamingHampel2D | None = None
        self._vital_pp: CsiVitalPreprocessor | None = None
        self._prev_unwrapped_phase: np.ndarray | None = None
        self._prev_amp_clean: np.ndarray | None = None
        self._empty_amp_baseline: np.ndarray | None = None
        self._empty_calib_accum: list[np.ndarray] = []

        self._phase_trackers: list[WelfordTracker] = []
        self._amp_trackers: list[WelfordTracker] = []
        self._motion_phase_hist: deque[float] = deque(maxlen=20)
        self._motion_amp_hist: deque[float] = deque(maxlen=20)
        self._amp_var_hist: deque[float] = deque(maxlen=20)
        self._doppler_vel_hist: deque[float] = deque(maxlen=16)

        self._presence = PresenceDetector(
            threshold=self.cfg.presence_threshold,
            hyst_ratio=self.cfg.presence_hyst_ratio,
            clear_frames=self.cfg.presence_clear_frames,
            calib_frames=self.cfg.presence_calib_frames,
        )
        self._breathing = BreathingExtractor(sample_rate_hz=self.cfg.sample_rate_hz)
        self._resp_band = ResonatorBandpass(0.1, 0.5, self.cfg.sample_rate_hz)
        self._resp_energy_win: deque[float] = deque(
            maxlen=max(20, int(round(self.cfg.sample_rate_hz * 4.0)))
        )
        self._normal_resp_rms_tracker = WelfordTracker()

        self._state: SafetyState = SafetyState.EMPTY
        self._prev_phase_vel: float | None = None
        self._event_seq = 0

        # Debounce, hysteresis & timers
        self._fall_burst_consec = 0
        self._fall_candidate_ts: float | None = None
        self._fall_candidate_still_start_ts: float | None = None
        self._last_fall_confirmed_ts = -math.inf
        self._fall_exit_consec = 0

        self._sit_entered_ts: float | None = None
        self._still_since_ts: float | None = None
        self._still_exit_consec = 0

        self._br_anomaly_since_ts: float | None = None
        self._apnea_low_since_ts: float | None = None
        self._br_recovery_consec = 0
        self._had_valid_breathing = False

        # Anti-false-positive audit counters
        self.pet_disturbances_rejected = 0
        self.brief_sit_rejections = 0
        self.single_spike_rejections = 0
        self._prev_burst_rejected_spike = False

    @property
    def state(self) -> SafetyState:
        return self._state

    def _init_subcarriers(self, n_sc: int) -> None:
        self._n_subcarriers = n_sc
        amp_min_sigma = 0.75
        if (
            self.cfg.calibration_amp_noise_floor is not None
            and len(self.cfg.calibration_amp_noise_floor) == n_sc
        ):
            cal_med = float(np.median(self.cfg.calibration_amp_noise_floor))
            if math.isfinite(cal_med) and cal_med > amp_min_sigma:
                amp_min_sigma = cal_med

        self._amp_hampel = StreamingHampel2D(
            n_sc,
            half_window=self.cfg.hampel_half_window,
            threshold=self.cfg.hampel_threshold,
            min_sigma=amp_min_sigma,
        )
        self._phase_hampel = StreamingHampel2D(
            n_sc,
            half_window=self.cfg.hampel_half_window,
            threshold=self.cfg.hampel_threshold,
            min_sigma=0.02,
        )
        init_base = (
            self.cfg.calibration_static_amplitude
            if (
                self.cfg.calibration_static_amplitude is not None
                and len(self.cfg.calibration_static_amplitude) == n_sc
            )
            else None
        )
        if init_base is not None:
            self._empty_amp_baseline = np.asarray(init_base, dtype=np.float64)
        self._vital_pp = CsiVitalPreprocessor(
            n_sc,
            alpha=self.cfg.ema_alpha,
            initial_baseline=init_base,
        )
        self._phase_trackers = [WelfordTracker() for _ in range(n_sc)]
        self._amp_trackers = [WelfordTracker() for _ in range(n_sc)]

    def _top_k_indices(self) -> list[int]:
        if not self._phase_trackers:
            return []
        n_total = len(self._phase_trackers)
        mask = self.cfg.calibration_active_mask
        if mask is not None and len(mask) == n_total:
            candidates = [i for i, flag in enumerate(mask) if flag] or list(range(n_total))
        else:
            candidates = list(range(n_total))
        k = min(self.cfg.top_k_subcarriers, len(candidates))
        ranked = sorted(
            candidates,
            key=lambda i: self._phase_trackers[i].variance + 0.05 * self._amp_trackers[i].variance,
            reverse=True,
        )
        return ranked[:k]

    def _transition(
        self,
        frame: CsiFrame,
        new_state: SafetyState,
        severity: EventSeverity,
        reason: str,
        confidence: float,
        features: SafetyFeatures,
    ) -> SafetyTransitionEvent:
        prev = self._state
        self._state = new_state
        self._event_seq += 1
        return SafetyTransitionEvent(
            event_id=f"fsm-{frame.node_id}-{self._event_seq:04d}",
            timestamp_s=round(frame.timestamp_s, 4),
            node_id=frame.node_id,
            prev_state=prev,
            new_state=new_state,
            severity=severity,
            reason=reason,
            confidence=round(max(0.0, min(1.0, confidence)), 4),
            features=features,
            data_source=frame.data_source,
            is_simulated_or_unverified=frame.is_simulated_or_unverified,
        )

    def process_frame(
        self,
        frame: CsiFrame,
    ) -> tuple[SafetyStateSnapshot, list[SafetyTransitionEvent]]:
        """Process one CSI frame through multi-feature extraction and deterministic FSM."""
        amp_2d, phase_2d = frame.to_amplitude_phase()
        amp_vec = np.mean(amp_2d, axis=0)
        raw_phase_vec = phase_2d[0]
        n_sc = amp_vec.size

        if self._n_subcarriers != n_sc:
            self._init_subcarriers(n_sc)

        assert self._amp_hampel is not None
        assert self._phase_hampel is not None
        assert self._vital_pp is not None

        if self._prev_unwrapped_phase is None or self._prev_unwrapped_phase.size != n_sc:
            unwrapped = np.unwrap(raw_phase_vec)
        else:
            unwrapped = np.array(
                [
                    unwrap_step(float(self._prev_unwrapped_phase[i]), float(raw_phase_vec[i]))
                    for i in range(n_sc)
                ],
                dtype=np.float64,
            )
        prev_phase = self._prev_unwrapped_phase.copy() if self._prev_unwrapped_phase is not None else unwrapped.copy()
        self._prev_unwrapped_phase = unwrapped

        sanitized_phase = linear_phase_sanitize(unwrapped)
        amp_clean, _ = self._amp_hampel.process(amp_vec)
        phase_clean, _ = self._phase_hampel.process(sanitized_phase)

        # Capture initial empty-room amplitude baseline when no calibration profile was supplied
        if self._empty_amp_baseline is None:
            self._empty_calib_accum.append(amp_clean.copy())
            if len(self._empty_calib_accum) >= min(self.cfg.presence_calib_frames, 60):
                self._empty_amp_baseline = np.mean(np.stack(self._empty_calib_accum, axis=0), axis=0)
                self._empty_calib_accum.clear()

        for i in range(n_sc):
            self._amp_trackers[i].update(float(amp_clean[i]))
            self._phase_trackers[i].update(float(phase_clean[i]))

        residuals = self._vital_pp.process(amp_clean)
        if residuals is None:
            residuals = np.zeros(n_sc, dtype=np.float64)

        top_k = self._top_k_indices() or list(range(n_sc))

        # 1. Subcarrier amplitude variance & instantaneous delta variance
        phase_sig = float(np.mean(phase_clean[top_k]))
        amp_res_sig = float(np.mean(residuals[top_k]))
        self._motion_phase_hist.append(phase_sig)
        self._motion_amp_hist.append(amp_res_sig)

        phase_var = float(np.var(list(self._motion_phase_hist))) if len(self._motion_phase_hist) >= 5 else 0.0
        amp_var = float(np.var(list(self._motion_amp_hist))) if len(self._motion_amp_hist) >= 5 else 0.0
        self._amp_var_hist.append(amp_var)
        subcarrier_amp_variance = float(np.mean(list(self._amp_var_hist))) if self._amp_var_hist else 0.0

        if self._prev_amp_clean is not None and self._prev_amp_clean.size == n_sc:
            amp_delta = amp_clean - self._prev_amp_clean
            instant_amp_delta_var = float(np.var(amp_delta))
        else:
            amp_delta = np.zeros(n_sc, dtype=np.float64)
            instant_amp_delta_var = 0.0
        self._prev_amp_clean = amp_clean.copy()

        motion_energy = phase_var + 0.0025 * amp_var

        # 2. Active subcarrier spatial spread (key pet/door-edge vs human-body discriminator)
        step_deltas_all = np.abs(unwrapped - prev_phase)
        if self._empty_amp_baseline is not None:
            amp_shift_all = np.abs(amp_clean - self._empty_amp_baseline)
            dc_body_shift = float(np.mean(amp_shift_all[top_k]))
        else:
            amp_shift_all = np.abs(residuals)
            dc_body_shift = float(np.mean(amp_shift_all[top_k]))

        perturbed_mask = (
            (amp_shift_all >= self.cfg.subcarrier_perturb_amp_thresh)
            | (np.abs(amp_delta) >= self.cfg.subcarrier_perturb_amp_thresh * 0.6)
            | (step_deltas_all >= self.cfg.subcarrier_perturb_phase_thresh)
        )
        active_subcarrier_spread = float(np.mean(perturbed_mask))

        # 3. Doppler energy burst (median phase velocity + acceleration + high-freq velocity energy)
        phase_vel = float(np.median(step_deltas_all[top_k]))
        phase_accel = 0.0 if self._prev_phase_vel is None else abs(phase_vel - self._prev_phase_vel)
        self._prev_phase_vel = phase_vel
        self._doppler_vel_hist.append(phase_vel)

        if len(self._doppler_vel_hist) >= 6:
            dv = np.asarray(self._doppler_vel_hist, dtype=np.float64)
            hf_doppler = float(np.std(np.diff(dv)))
        else:
            hf_doppler = 0.0
        doppler_energy_burst = phase_accel + 0.45 * phase_vel + 0.25 * hf_doppler

        # 4. Occupancy with DC static-body hold (prevents losing static/apnea/lying person!)
        motion_present, _, _ = self._presence.update(motion_energy)
        static_body_present = (
            self._empty_amp_baseline is not None
            and dc_body_shift >= self.cfg.dc_shift_presence_threshold
            and active_subcarrier_spread >= 0.25
        )
        occupied = motion_present or static_body_present or self._state in {
            SafetyState.FALL_CANDIDATE,
            SafetyState.FALL_CONFIRMED,
        }
        # Allow FALL_CONFIRMED to clear only when both static body shift and motion vanish
        if self._state == SafetyState.FALL_CONFIRMED and not motion_present and not static_body_present:
            self._fall_exit_consec += 1
            if self._fall_exit_consec >= self.cfg.presence_clear_frames:
                occupied = False
        elif self._state == SafetyState.FALL_CONFIRMED:
            self._fall_exit_consec = 0

        # 5. Breathing extractor + respiratory-band energy tracking (for apnea detection)
        breathing = VitalEstimate.unavailable(frame.data_source)
        resp_energy_ratio = 1.0
        if occupied:
            sel_res = residuals[top_k]
            var_weights = [max(1e-6, self._amp_trackers[i].variance) for i in top_k]
            br_est = self._breathing.extract(sel_res, var_weights, data_source=frame.data_source)
            if br_est is not None:
                breathing = br_est

            fused_res = fuse_weighted_residuals(sel_res, var_weights)
            resp_val, resp_ok = self._resp_band.process(fused_res)
            if resp_ok and math.isfinite(resp_val):
                self._resp_energy_win.append(resp_val)
            if len(self._resp_energy_win) >= int(round(self.cfg.sample_rate_hz * 2.0)):
                cur_rms = float(np.sqrt(np.mean(np.square(list(self._resp_energy_win)))))
                # Learn normal breathing RMS only when breathing estimate is valid & normal & calm
                if (
                    breathing.status in {VitalStatus.VALID, VitalStatus.DEGRADED}
                    and breathing.confidence >= self.cfg.breathing_min_confidence
                    and self.cfg.breathing_low_bpm <= breathing.value_bpm <= self.cfg.breathing_high_bpm
                    and motion_energy <= self.cfg.breathing_max_motion_energy
                ):
                    self._had_valid_breathing = True
                    self._normal_resp_rms_tracker.update(cur_rms)
                if self._normal_resp_rms_tracker.count >= 5 and self._normal_resp_rms_tracker.mean > 1e-6:
                    resp_energy_ratio = cur_rms / self._normal_resp_rms_tracker.mean
                else:
                    resp_energy_ratio = 1.0
        else:
            self._breathing.reset()
            self._resp_band.reset()
            self._resp_energy_win.clear()
            self._apnea_low_since_ts = None
            self._br_anomaly_since_ts = None
            self._br_recovery_consec = 0

        # 6. Stillness duration window with hysteresis (requires low motion + low subcarrier amp variance)
        t = frame.timestamp_s
        is_calm_enter = (
            motion_energy <= self.cfg.stillness_motion_threshold
            and subcarrier_amp_variance <= self.cfg.stillness_amp_var_threshold
            and phase_vel <= self.cfg.stillness_phase_vel_threshold
        )
        is_active_exit = (
            motion_energy > self.cfg.stillness_motion_threshold * self.cfg.stillness_exit_hysteresis_mult
            or subcarrier_amp_variance > self.cfg.stillness_amp_var_threshold * self.cfg.stillness_exit_hysteresis_mult
            or phase_vel > self.cfg.stillness_phase_vel_threshold * self.cfg.stillness_exit_hysteresis_mult
        )
        if occupied:
            if self._still_since_ts is None:
                if is_calm_enter:
                    self._still_since_ts = t
                    self._still_exit_consec = 0
            else:
                if is_active_exit:
                    self._still_exit_consec += 1
                    if self._still_exit_consec >= self.cfg.stillness_exit_debounce_frames:
                        self._still_since_ts = None
                        self._still_exit_consec = 0
                else:
                    self._still_exit_consec = 0
        else:
            self._still_since_ts = None
            self._still_exit_consec = 0

        stillness_duration_s = (t - self._still_since_ts) if self._still_since_ts is not None else 0.0

        features = SafetyFeatures(
            subcarrier_amp_variance=round(subcarrier_amp_variance, 5),
            instant_amp_delta_var=round(instant_amp_delta_var, 5),
            active_subcarrier_spread=round(active_subcarrier_spread, 4),
            doppler_energy_burst=round(doppler_energy_burst, 5),
            phase_velocity=round(phase_vel, 5),
            phase_acceleration=round(phase_accel, 5),
            motion_energy=round(motion_energy, 6),
            dc_body_shift=round(dc_body_shift, 4),
            stillness_duration_s=round(stillness_duration_s, 3),
            breathing_energy_ratio=round(resp_energy_ratio, 4),
        )

        # 7. Fall burst debounce & pet rejection gate
        raw_high_doppler = (
            doppler_energy_burst >= self.cfg.fall_doppler_threshold
            and phase_accel >= self.cfg.fall_phase_accel_min
        )
        human_spatial_ok = (
            active_subcarrier_spread >= self.cfg.min_human_subcarrier_spread
            and (instant_amp_delta_var >= self.cfg.min_fall_amp_delta_var or amp_var >= self.cfg.min_fall_amp_delta_var)
        )
        if raw_high_doppler and human_spatial_ok:
            self._fall_burst_consec += 1
            self._prev_burst_rejected_spike = False
        else:
            if raw_high_doppler and not human_spatial_ok:
                self.pet_disturbances_rejected += 1
            elif 0 < self._fall_burst_consec < self.cfg.fall_debounce_frames:
                self.single_spike_rejections += 1
            self._fall_burst_consec = 0

        fall_burst_triggered = (
            self._fall_burst_consec >= self.cfg.fall_debounce_frames
            and (t - self._last_fall_confirmed_ts) >= self.cfg.fall_cooldown_s
        )

        # 8. Breathing anomaly condition check (rate bounds OR respiratory-band collapse apnea)
        br_rate_abnormal = (
            occupied
            and motion_energy <= self.cfg.breathing_max_motion_energy
            and breathing.status in {VitalStatus.VALID, VitalStatus.DEGRADED}
            and breathing.confidence >= self.cfg.breathing_min_confidence
            and (
                breathing.value_bpm < self.cfg.breathing_low_bpm
                or breathing.value_bpm > self.cfg.breathing_high_bpm
            )
        )
        if br_rate_abnormal:
            if self._br_anomaly_since_ts is None:
                self._br_anomaly_since_ts = t
        else:
            self._br_anomaly_since_ts = None

        apnea_low = (
            occupied
            and self._had_valid_breathing
            and motion_energy <= self.cfg.breathing_max_motion_energy
            and resp_energy_ratio <= self.cfg.apnea_energy_ratio_threshold
        )
        if apnea_low:
            if self._apnea_low_since_ts is None:
                self._apnea_low_since_ts = t
        else:
            self._apnea_low_since_ts = None

        br_anomaly_triggered = (
            (
                self._br_anomaly_since_ts is not None
                and (t - self._br_anomaly_since_ts) >= self.cfg.breathing_anomaly_debounce_s
            )
            or (
                self._apnea_low_since_ts is not None
                and (t - self._apnea_low_since_ts) >= self.cfg.apnea_duration_s
            )
        )
        br_recovered = (
            breathing.status in {VitalStatus.VALID, VitalStatus.DEGRADED}
            and breathing.confidence >= max(0.4, self.cfg.breathing_min_confidence)
            and self.cfg.breathing_low_bpm <= breathing.value_bpm <= self.cfg.breathing_high_bpm
            and resp_energy_ratio > self.cfg.apnea_energy_ratio_threshold * 1.4
        )

        # 9. Deterministic State Machine Transitions
        events: list[SafetyTransitionEvent] = []

        if not occupied:
            if self._state != SafetyState.EMPTY:
                self._fall_candidate_ts = None
                self._fall_candidate_still_start_ts = None
                self._sit_entered_ts = None
                events.append(
                    self._transition(
                        frame,
                        SafetyState.EMPTY,
                        EventSeverity.INFO,
                        "Room unoccupied after hysteresis clear window",
                        0.88,
                        features,
                    )
                )
        elif self._state == SafetyState.EMPTY:
            if fall_burst_triggered:
                self._fall_burst_consec = 0
                self._fall_candidate_ts = t
                self._fall_candidate_still_start_ts = None
                events.append(
                    self._transition(
                        frame,
                        SafetyState.FALL_CANDIDATE,
                        EventSeverity.WARNING,
                        "Multi-frame Doppler burst + wide subcarrier spread impact detected",
                        min(1.0, doppler_energy_burst / max(self.cfg.fall_doppler_threshold * 1.6, 1e-6)),
                        features,
                    )
                )
            elif active_subcarrier_spread >= self.cfg.min_human_subcarrier_spread or motion_present:
                events.append(
                    self._transition(
                        frame,
                        SafetyState.NORMAL_ACTIVE,
                        EventSeverity.INFO,
                        "Human presence detected",
                        0.85,
                        features,
                    )
                )
        elif self._state == SafetyState.FALL_CANDIDATE:
            assert self._fall_candidate_ts is not None
            elapsed = t - self._fall_candidate_ts
            if elapsed >= 0.45:
                if is_calm_enter:
                    if self._fall_candidate_still_start_ts is None:
                        self._fall_candidate_still_start_ts = t
                    elif (t - self._fall_candidate_still_start_ts) >= self.cfg.fall_confirm_stillness_s:
                        self._last_fall_confirmed_ts = t
                        self._fall_candidate_ts = None
                        self._fall_candidate_still_start_ts = None
                        events.append(
                            self._transition(
                                frame,
                                SafetyState.FALL_CONFIRMED,
                                EventSeverity.CRITICAL,
                                "Fall confirmed: high-Doppler wide-spread impact followed by post-fall stillness",
                                0.91,
                                features,
                            )
                        )
                else:
                    # Active recovery (e.g. vigorous sit-down or resumed walking) resets post-impact stillness
                    self._fall_candidate_still_start_ts = None
                    if elapsed >= self.cfg.fall_confirm_timeout_s:
                        self._fall_candidate_ts = None
                        self.brief_sit_rejections += 1
                        events.append(
                            self._transition(
                                frame,
                                SafetyState.NORMAL_ACTIVE,
                                EventSeverity.INFO,
                                "Fall candidate cancelled: normal activity resumed without post-impact stillness",
                                0.80,
                                features,
                            )
                        )
        elif self._state == SafetyState.FALL_CONFIRMED:
            # Stay in FALL_CONFIRMED until clear recovery motion sustained (hysteresis)
            if motion_energy >= self.cfg.fall_exit_motion_threshold:
                self._fall_exit_consec += 1
                if self._fall_exit_consec >= self.cfg.fall_exit_debounce_frames:
                    self._fall_exit_consec = 0
                    events.append(
                        self._transition(
                            frame,
                            SafetyState.NORMAL_ACTIVE,
                            EventSeverity.INFO,
                            "Sustained recovery motion detected after confirmed fall",
                            0.82,
                            features,
                        )
                    )
            else:
                self._fall_exit_consec = 0
        elif self._state == SafetyState.PROLONGED_STILLNESS:
            if fall_burst_triggered:
                self._fall_burst_consec = 0
                self._fall_candidate_ts = t
                self._fall_candidate_still_start_ts = None
                events.append(
                    self._transition(
                        frame,
                        SafetyState.FALL_CANDIDATE,
                        EventSeverity.WARNING,
                        "Impact burst detected during stillness monitoring",
                        0.85,
                        features,
                    )
                )
            elif br_anomaly_triggered:
                events.append(
                    self._transition(
                        frame,
                        SafetyState.BREATHING_ANOMALY,
                        EventSeverity.CRITICAL,
                        "Breathing anomaly / apnea escalated from prolonged stillness",
                        0.84,
                        features,
                    )
                )
            elif self._still_since_ts is None:
                events.append(
                    self._transition(
                        frame,
                        SafetyState.NORMAL_ACTIVE,
                        EventSeverity.INFO,
                        "Activity resumed after prolonged stillness (hysteresis exit)",
                        0.85,
                        features,
                    )
                )
        elif self._state == SafetyState.BREATHING_ANOMALY:
            if fall_burst_triggered:
                self._fall_burst_consec = 0
                self._fall_candidate_ts = t
                self._fall_candidate_still_start_ts = None
                events.append(
                    self._transition(
                        frame,
                        SafetyState.FALL_CANDIDATE,
                        EventSeverity.WARNING,
                        "Fall impact detected during breathing anomaly",
                        0.86,
                        features,
                    )
                )
            elif br_recovered or motion_energy > self.cfg.breathing_max_motion_energy * 2.5:
                self._br_recovery_consec += 1
                if self._br_recovery_consec >= self.cfg.breathing_recovery_frames:
                    self._br_recovery_consec = 0
                    self._apnea_low_since_ts = None
                    self._br_anomaly_since_ts = None
                    events.append(
                        self._transition(
                            frame,
                            SafetyState.NORMAL_ACTIVE,
                            EventSeverity.INFO,
                            "Normal respiratory pattern or active movement restored",
                            0.84,
                            features,
                        )
                    )
            else:
                self._br_recovery_consec = 0
        elif self._state in {SafetyState.NORMAL_ACTIVE, SafetyState.SITTING_BRIEF}:
            if fall_burst_triggered:
                self._fall_burst_consec = 0
                self._fall_candidate_ts = t
                self._fall_candidate_still_start_ts = None
                self._sit_entered_ts = None
                events.append(
                    self._transition(
                        frame,
                        SafetyState.FALL_CANDIDATE,
                        EventSeverity.WARNING,
                        "Multi-frame Doppler burst + wide subcarrier spread impact detected",
                        min(1.0, doppler_energy_burst / max(self.cfg.fall_doppler_threshold * 1.6, 1e-6)),
                        features,
                    )
                )
            elif br_anomaly_triggered:
                self._sit_entered_ts = None
                reason = (
                    f"Possible apnea: respiratory energy collapsed (ratio={resp_energy_ratio:.2f})"
                    if self._apnea_low_since_ts is not None
                    else f"Abnormal respiratory rate detected ({breathing.value_bpm:.1f} BPM)"
                )
                events.append(
                    self._transition(
                        frame,
                        SafetyState.BREATHING_ANOMALY,
                        EventSeverity.CRITICAL,
                        reason,
                        max(0.72, breathing.confidence),
                        features,
                    )
                )
            elif (
                stillness_duration_s >= self.cfg.prolonged_stillness_s
                and self._apnea_low_since_ts is None
            ):
                self._sit_entered_ts = None
                events.append(
                    self._transition(
                        frame,
                        SafetyState.PROLONGED_STILLNESS,
                        EventSeverity.WARNING,
                        f"Prolonged stillness ({stillness_duration_s:.1f}s) without recovery movement",
                        0.82,
                        features,
                    )
                )
            elif (
                self._state == SafetyState.NORMAL_ACTIVE
                and self.cfg.sit_doppler_threshold <= doppler_energy_burst < self.cfg.fall_doppler_threshold
                and active_subcarrier_spread >= self.cfg.min_human_subcarrier_spread
                and phase_accel < self.cfg.fall_phase_accel_min
            ):
                self._sit_entered_ts = t
                self.brief_sit_rejections += 1
                events.append(
                    self._transition(
                        frame,
                        SafetyState.SITTING_BRIEF,
                        EventSeverity.INFO,
                        "Controlled posture change / brief sitting absorbed (non-fall)",
                        0.76,
                        features,
                    )
                )
            elif (
                self._state == SafetyState.SITTING_BRIEF
                and self._sit_entered_ts is not None
                and (t - self._sit_entered_ts) >= self.cfg.sit_max_duration_s
            ):
                self._sit_entered_ts = None
                events.append(
                    self._transition(
                        frame,
                        SafetyState.NORMAL_ACTIVE,
                        EventSeverity.INFO,
                        "Returned to normal occupancy after brief sitting",
                        0.80,
                        features,
                    )
                )

        snap = SafetyStateSnapshot(
            timestamp_s=round(t, 4),
            seq=frame.seq,
            node_id=frame.node_id,
            state=self._state,
            occupied=occupied,
            features=features,
            breathing=breathing,
            scenario_label=frame.scenario_label,
            data_source=frame.data_source,
            is_simulated_or_unverified=frame.is_simulated_or_unverified,
        )
        return snap, events

    def analyze_frames(self, frames: list[CsiFrame]) -> dict[str, Any]:
        """Stream all frames through the safety FSM and return structured state & transition summary."""
        if not frames:
            raise ValueError("Cannot run safety FSM on an empty frame list")
        sources = {f.data_source for f in frames}
        if len(sources) == 1:
            dom_source = next(iter(sources))
        elif DataSourceType.SYNTHETIC in sources or DataSourceType.REPLAY_SYNTHETIC in sources:
            dom_source = DataSourceType.REPLAY_SYNTHETIC
        else:
            dom_source = DataSourceType.REPLAY_UNKNOWN

        snaps: list[SafetyStateSnapshot] = []
        transitions: list[SafetyTransitionEvent] = []
        state_counts: dict[str, int] = {s.value: 0 for s in SafetyState}

        for fr in frames:
            snap, evts = self.process_frame(fr)
            snaps.append(snap)
            transitions.extend(evts)
            state_counts[snap.state.value] += 1

        return {
            "data_source": dom_source.value,
            "is_simulated_or_unverified": dom_source.is_simulated_or_unverified,
            "clinical_grade": False,
            "validation_status": "unvalidated_prototype",
            "disclaimer": DEFAULT_DISCLAIMER,
            "frame_count": len(frames),
            "duration_s": round(max(0.0, frames[-1].timestamp_s - frames[0].timestamp_s), 3),
            "state_counts": state_counts,
            "transition_count": len(transitions),
            "anti_fp_stats": {
                "pet_disturbances_rejected": self.pet_disturbances_rejected,
                "brief_sit_rejections": self.brief_sit_rejections,
                "single_spike_rejections": self.single_spike_rejections,
            },
            "snapshots": snaps,
            "transitions": transitions,
        }
