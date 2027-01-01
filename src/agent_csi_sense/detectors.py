"""Presence, breathing, heart-rate, motion, fall, and anomaly detectors.

Design patterns absorbed from ruvnet/RuView (MIT) with strict data-source
provenance propagation on every emitted reading and event.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from agent_csi_sense.models import (
    AnalysisReport,
    CsiFrame,
    DataSourceType,
    EventSeverity,
    FrameSnapshot,
    SensingEvent,
    VitalEstimate,
    VitalStatus,
)
from agent_csi_sense.signal import (
    CsiVitalPreprocessor,
    ResonatorBandpass,
    StreamingHampel2D,
    WelfordTracker,
    compute_phase_coherence_signal,
    fuse_weighted_residuals,
    linear_phase_sanitize,
    unwrap_step,
)

HR_PLAUSIBLE_MIN_BPM = 40.0
HR_PLAUSIBLE_MAX_BPM = 180.0


def _count_zero_crossings(signal: np.ndarray) -> int:
    if signal.size < 2:
        return 0
    return int(np.count_nonzero((signal[:-1] * signal[1:]) < 0.0))


def _autocorrelation_at_lag(signal: np.ndarray, lag: int) -> float:
    if signal.size == 0 or lag <= 0 or lag >= signal.size:
        return 0.0
    centered = signal - float(np.mean(signal))
    energy = float(np.dot(centered, centered))
    if not math.isfinite(energy) or energy < 1e-15:
        return 0.0
    corr = float(np.dot(centered[:-lag], centered[lag:])) / energy
    return corr


def _breathing_confidence(history: np.ndarray, freq_hz: float, sample_rate_hz: float) -> float:
    if history.size < 4 or not math.isfinite(freq_hz) or freq_hz <= 0.0 or sample_rate_hz <= 0.0:
        return 0.0
    period = round(sample_rate_hz / freq_hz)
    if period <= 0 or period >= history.size - 1:
        return 0.0
    earlier = history[:-period]
    later = history[period:]
    e_c = earlier - float(np.mean(earlier))
    l_c = later - float(np.mean(later))
    denom = math.sqrt(float(np.dot(e_c, e_c)) * float(np.dot(l_c, l_c)))
    if denom < 1e-15:
        return 0.0
    regularity = max(0.0, min(1.0, float(np.dot(e_c, l_c)) / denom))
    observed_cycles = float(history.size) / float(period)
    cycle_coverage = max(0.0, min(1.0, observed_cycles - 1.0))
    return max(0.0, min(1.0, regularity * cycle_coverage))


def _autocorrelation_peak(
    signal: np.ndarray,
    sample_rate_hz: float,
    freq_low_hz: float,
    freq_high_hz: float,
    *,
    reject_fundamental_hz: float = 0.0,
    harmonic_tol_ratio: float = 0.08,
) -> tuple[int, float]:
    n = signal.size
    if n < 8 or sample_rate_hz <= 0.0 or freq_high_hz <= freq_low_hz:
        return 0, 0.0
    lag_min = max(2, int(math.floor(sample_rate_hz / freq_high_hz)))
    lag_max = min(n - 2, int(math.ceil(sample_rate_hz / freq_low_hz)))
    if lag_max <= lag_min + 1:
        return 0, 0.0

    centered = signal - float(np.mean(signal))
    energy = float(np.dot(centered, centered))
    if not math.isfinite(energy) or energy < 1e-15:
        return 0, 0.0

    best_lag = 0
    best_score = 0.0
    acf_vals: dict[int, float] = {}
    for lag in range(lag_min, lag_max + 1):
        val = float(np.dot(centered[:-lag], centered[lag:])) / energy
        acf_vals[lag] = val

    for lag in range(lag_min, lag_max + 1):
        val = acf_vals[lag]
        # Skip candidate lags that coincide with low-order harmonics (k=1..3) of breathing
        # without masking adult resting HR around 60-90 BPM (4th/5th harmonic overlap).
        if reject_fundamental_hz > 0.0:
            cand_hz = sample_rate_hz / float(lag)
            is_harmonic = False
            for k in range(1, 4):
                harm_hz = reject_fundamental_hz * k
                if abs(cand_hz - harm_hz) <= harm_hz * min(harmonic_tol_ratio, 0.05):
                    is_harmonic = True
                    break
            if is_harmonic:
                continue
        is_peak = (
            val >= acf_vals.get(lag - 1, -math.inf)
            and val >= acf_vals.get(lag + 1, -math.inf)
        )
        if is_peak and val > best_score:
            best_score = val
            best_lag = lag

    if best_lag == 0:
        return 0, 0.0
    return best_lag, max(0.0, min(1.0, best_score))


class PresenceDetector:
    """Adaptive presence detector with Schmitt-trigger hysteresis and clear debounce (RuView #996)."""

    def __init__(
        self,
        *,
        threshold: float = 0.0,
        hyst_ratio: float = 0.5,
        clear_frames: int = 5,
        calib_frames: int = 100,
        calib_sigma_mult: float = 3.0,
        default_threshold: float = 0.015,
        min_adaptive_threshold: float = 0.008,
    ) -> None:
        self.fixed_threshold = float(threshold)
        self.hyst_ratio = max(0.05, min(0.99, float(hyst_ratio)))
        self.clear_frames = max(1, int(clear_frames))
        self.calib_frames = max(5, int(calib_frames))
        self.calib_sigma_mult = float(calib_sigma_mult)
        self.default_threshold = float(default_threshold)
        self.min_adaptive_threshold = float(min_adaptive_threshold)

        self._present = False
        self._below_count = 0
        self._calib = WelfordTracker()
        self._calibrated = False
        self._adaptive_threshold = default_threshold

    @property
    def active_threshold(self) -> float:
        if self.fixed_threshold > 0.0:
            return self.fixed_threshold
        if self._calibrated:
            return self._adaptive_threshold
        return self.default_threshold

    @property
    def is_present(self) -> bool:
        return self._present

    def update(self, score: float) -> tuple[bool, bool, str | None]:
        """Update presence state and return `(is_present, changed, transition)`.

        `transition` is `'entered'`, `'cleared'`, or `None`.
        """
        if self.fixed_threshold <= 0.0 and not self._calibrated:
            self._calib.update(score)
            if self._calib.count >= self.calib_frames:
                sigma = max(self._calib.std_dev, 0.001)
                self._adaptive_threshold = max(
                    self.min_adaptive_threshold,
                    self._calib.mean + self.calib_sigma_mult * sigma,
                )
                self._calibrated = True

        high_thresh = self.active_threshold
        low_thresh = high_thresh * self.hyst_ratio
        prev = self._present

        if score > high_thresh:
            self._below_count = 0
            self._present = True
        elif score >= low_thresh:
            # Dead band: hold state and reset clear counter.
            self._below_count = 0
        else:
            self._below_count += 1
            if self._present and self._below_count >= self.clear_frames:
                self._below_count = 0
                self._present = False

        if self._present and not prev:
            return True, True, "entered"
        if not self._present and prev:
            return False, True, "cleared"
        return self._present, False, None

    def reset(self) -> None:
        self._present = False
        self._below_count = 0
        self._calib.reset()
        self._calibrated = False
        self._adaptive_threshold = self.default_threshold


class BreathingExtractor:
    """Respiratory rate extractor (0.1-0.5 Hz) with ACF confidence and stale-lock reset."""

    def __init__(
        self,
        *,
        sample_rate_hz: float = 20.0,
        window_secs: float = 20.0,
        min_window_secs: float = 10.0,
        freq_low_hz: float = 0.1,
        freq_high_hz: float = 0.5,
        stale_reset_rejections: int = 1,
    ) -> None:
        self.sample_rate_hz = float(sample_rate_hz)
        self.window_secs = float(window_secs)
        self.min_window_secs = float(min_window_secs)
        self.freq_low_hz = float(freq_low_hz)
        self.freq_high_hz = float(freq_high_hz)
        self.stale_reset_rejections = max(1, int(stale_reset_rejections))
        self._filter = ResonatorBandpass(freq_low_hz, freq_high_hz, sample_rate_hz)
        self._history: deque[float] = deque(maxlen=max(16, int(sample_rate_hz * window_secs)))
        self._consecutive_rejections = 0

    def extract(
        self,
        residuals: np.ndarray | list[float],
        weights: np.ndarray | list[float] | None = None,
        *,
        data_source: DataSourceType = DataSourceType.REPLAY_UNKNOWN,
    ) -> VitalEstimate | None:
        fused = fuse_weighted_residuals(residuals, weights)
        filtered, valid = self._filter.process(fused)
        if not valid or not math.isfinite(filtered):
            return None
        self._history.append(filtered)
        min_samples = max(12, int(self.sample_rate_hz * self.min_window_secs))
        if len(self._history) < min_samples:
            return None

        arr = np.fromiter(self._history, dtype=np.float64, count=len(self._history))
        crossings = _count_zero_crossings(arr)
        duration_s = float(arr.size) / self.sample_rate_hz
        freq_hz = crossings / (2.0 * duration_s)

        if freq_hz < self.freq_low_hz or freq_hz > self.freq_high_hz:
            self._consecutive_rejections += 1
            if self._consecutive_rejections >= self.stale_reset_rejections:
                self.reset()
            return None

        self._consecutive_rejections = 0
        bpm = freq_hz * 60.0
        confidence = _breathing_confidence(arr, freq_hz, self.sample_rate_hz)
        if confidence >= 0.7:
            status = VitalStatus.VALID
        elif confidence >= 0.4:
            status = VitalStatus.DEGRADED
        else:
            status = VitalStatus.UNRELIABLE

        return VitalEstimate(
            value_bpm=round(bpm, 2),
            confidence=round(confidence, 4),
            status=status,
            data_source=data_source,
            is_simulated_or_unverified=data_source.is_simulated_or_unverified,
        )

    def reset(self) -> None:
        self._history.clear()
        self._filter.reset()
        self._consecutive_rejections = 0


class HeartRateExtractor:
    """Cardiac rate extractor (0.8-2.0 Hz) with cascaded resonators and harmonic rejection."""

    def __init__(
        self,
        *,
        sample_rate_hz: float = 20.0,
        window_secs: float = 12.0,
        min_window_secs: float = 5.0,
        freq_low_hz: float = 0.8,
        freq_high_hz: float = 2.0,
        min_subcarriers: int = 4,
    ) -> None:
        self.sample_rate_hz = float(sample_rate_hz)
        self.window_secs = float(window_secs)
        self.min_window_secs = float(min_window_secs)
        self.freq_low_hz = float(freq_low_hz)
        self.freq_high_hz = float(freq_high_hz)
        self.min_subcarriers = max(1, int(min_subcarriers))
        self._stage1 = ResonatorBandpass(freq_low_hz, freq_high_hz, sample_rate_hz)
        self._stage2 = ResonatorBandpass(freq_low_hz, freq_high_hz, sample_rate_hz)
        max_len = max(16, int(sample_rate_hz * window_secs))
        self._filtered_history: deque[float] = deque(maxlen=max_len)
        self._single_history: deque[float] = deque(maxlen=max_len)

    def extract(
        self,
        residuals: np.ndarray | list[float],
        phases: np.ndarray | list[float] | None = None,
        *,
        reject_breathing_hz: float = 0.0,
        data_source: DataSourceType = DataSourceType.REPLAY_UNKNOWN,
    ) -> VitalEstimate | None:
        res_arr = np.asarray(residuals, dtype=np.float64)
        n = res_arr.size
        if n == 0:
            return None
        sig = compute_phase_coherence_signal(res_arr, phases)
        s1, ok1 = self._stage1.process(sig)
        if not ok1:
            self._stage2.reset()
            return None
        s2, ok2 = self._stage2.process(s1)
        if not ok2 or not math.isfinite(s2):
            self._stage1.reset()
            return None

        self._single_history.append(s1)
        self._filtered_history.append(s2)
        min_samples = max(12, int(self.sample_rate_hz * self.min_window_secs))
        if len(self._filtered_history) < min_samples:
            return None

        arr2 = np.fromiter(
            self._filtered_history, dtype=np.float64, count=len(self._filtered_history)
        )
        lag, acf_peak = _autocorrelation_peak(
            arr2,
            self.sample_rate_hz,
            self.freq_low_hz,
            self.freq_high_hz,
            reject_fundamental_hz=reject_breathing_hz,
        )
        if lag == 0:
            return None

        arr1 = np.fromiter(self._single_history, dtype=np.float64, count=len(self._single_history))
        corroboration = _autocorrelation_at_lag(arr1, lag)
        acf_peak = min(acf_peak, max(0.0, corroboration))

        bpm = (self.sample_rate_hz / float(lag)) * 60.0
        if not (HR_PLAUSIBLE_MIN_BPM <= bpm <= HR_PLAUSIBLE_MAX_BPM):
            return None

        sc_factor = 1.0 if n >= self.min_subcarriers else float(n) / float(self.min_subcarriers)
        confidence = max(0.0, min(1.0, acf_peak * sc_factor))
        if confidence >= 0.6 and n >= self.min_subcarriers:
            status = VitalStatus.VALID
        elif confidence >= 0.3:
            status = VitalStatus.DEGRADED
        else:
            status = VitalStatus.UNRELIABLE

        return VitalEstimate(
            value_bpm=round(bpm, 2),
            confidence=round(confidence, 4),
            status=status,
            data_source=data_source,
            is_simulated_or_unverified=data_source.is_simulated_or_unverified,
        )

    def reset(self) -> None:
        self._filtered_history.clear()
        self._single_history.clear()
        self._stage1.reset()
        self._stage2.reset()


class FallDetector:
    """Phase-acceleration fall detector with debounce, cooldown, and post-fall stillness."""

    def __init__(
        self,
        *,
        accel_threshold: float = 0.85,
        consec_min: int = 3,
        cooldown_s: float = 5.0,
        stillness_window_s: float = 2.0,
        stillness_motion_threshold: float = 0.08,
    ) -> None:
        self.accel_threshold = float(accel_threshold)
        self.consec_min = max(1, int(consec_min))
        self.cooldown_s = float(cooldown_s)
        self.stillness_window_s = float(stillness_window_s)
        self.stillness_motion_threshold = float(stillness_motion_threshold)

        self._prev_velocity: float | None = None
        self._consec_count = 0
        self._last_alert_ts = -math.inf
        self._pending_fall_ts: float | None = None
        self._still_since_ts: float | None = None
        self._stillness_emitted = False

    def update(
        self,
        timestamp_s: float,
        phase_velocity: float,
        motion_energy: float,
    ) -> tuple[float, bool, bool]:
        """Return `(phase_accel, fall_triggered, post_fall_stillness_triggered)`."""
        if self._prev_velocity is None:
            self._prev_velocity = phase_velocity
            return 0.0, False, False

        accel = abs(phase_velocity - self._prev_velocity)
        self._prev_velocity = phase_velocity

        if accel > self.accel_threshold:
            self._consec_count += 1
        else:
            self._consec_count = 0

        fall_triggered = False
        if (
            self._consec_count >= self.consec_min
            and (timestamp_s - self._last_alert_ts) >= self.cooldown_s
        ):
            fall_triggered = True
            self._last_alert_ts = timestamp_s
            self._consec_count = 0
            self._pending_fall_ts = timestamp_s
            self._still_since_ts = None
            self._stillness_emitted = False

        stillness_triggered = False
        if self._pending_fall_ts is not None and not self._stillness_emitted:
            elapsed_since_fall = timestamp_s - self._pending_fall_ts
            if elapsed_since_fall > 15.0:
                self._pending_fall_ts = None
                self._still_since_ts = None
            elif elapsed_since_fall >= 0.5:
                if motion_energy <= self.stillness_motion_threshold:
                    if self._still_since_ts is None:
                        self._still_since_ts = timestamp_s
                    elif (timestamp_s - self._still_since_ts) >= self.stillness_window_s:
                        stillness_triggered = True
                        self._stillness_emitted = True
                else:
                    self._still_since_ts = None

        return accel, fall_triggered, stillness_triggered

    def reset(self) -> None:
        self._prev_velocity = None
        self._consec_count = 0
        self._last_alert_ts = -math.inf
        self._pending_fall_ts = None
        self._still_since_ts = None
        self._stillness_emitted = False


@dataclass(slots=True)
class VitalAnomalyAlert:
    vital_type: str
    alert_type: str
    severity: EventSeverity
    confidence: float
    message: str


class VitalAnomalyDetector:
    """Welford online z-score + clinical adult-range anomaly alerts (RuView ADR-021)."""

    def __init__(self, *, z_threshold: float = 2.5, warmup_readings: int = 5) -> None:
        self.z_threshold = float(z_threshold)
        self.warmup_readings = max(2, int(warmup_readings))
        self._rr = WelfordTracker()
        self._hr = WelfordTracker()

    def check(self, breathing: VitalEstimate, heart_rate: VitalEstimate) -> list[VitalAnomalyAlert]:
        alerts: list[VitalAnomalyAlert] = []

        if breathing.status != VitalStatus.UNAVAILABLE and breathing.confidence > 0.3:
            rr = breathing.value_bpm
            self._rr.update(rr)
            rr_z = self._rr.z_score(rr)
            if self._rr.count >= self.warmup_readings:
                if rr < 4.0:
                    alerts.append(
                        VitalAnomalyAlert(
                            vital_type="respiratory",
                            alert_type="apnea_alert",
                            severity=EventSeverity.CRITICAL,
                            confidence=breathing.confidence,
                            message=f"Possible apnea pattern: RR={rr:.1f} BPM (unvalidated)",
                        )
                    )
                elif rr > 30.0:
                    alerts.append(
                        VitalAnomalyAlert(
                            vital_type="respiratory",
                            alert_type="tachypnea_alert",
                            severity=EventSeverity.WARNING,
                            confidence=breathing.confidence,
                            message=f"Elevated respiratory rate: RR={rr:.1f} BPM (unvalidated)",
                        )
                    )
                elif rr < 8.0:
                    alerts.append(
                        VitalAnomalyAlert(
                            vital_type="respiratory",
                            alert_type="bradypnea_alert",
                            severity=EventSeverity.WARNING,
                            confidence=breathing.confidence,
                            message=f"Low respiratory rate: RR={rr:.1f} BPM (unvalidated)",
                        )
                    )
                if abs(rr_z) > self.z_threshold:
                    alerts.append(
                        VitalAnomalyAlert(
                            vital_type="respiratory",
                            alert_type="vital_sudden_change",
                            severity=EventSeverity.WARNING,
                            confidence=breathing.confidence,
                            message=f"Sudden RR shift: z={rr_z:.2f}, RR={rr:.1f} BPM (unvalidated)",
                        )
                    )

        if heart_rate.status != VitalStatus.UNAVAILABLE and heart_rate.confidence > 0.3:
            hr = heart_rate.value_bpm
            self._hr.update(hr)
            hr_z = self._hr.z_score(hr)
            if self._hr.count >= self.warmup_readings:
                if hr > 100.0:
                    alerts.append(
                        VitalAnomalyAlert(
                            vital_type="cardiac",
                            alert_type="tachycardia_alert",
                            severity=EventSeverity.WARNING,
                            confidence=heart_rate.confidence,
                            message=f"Elevated heart rate: HR={hr:.1f} BPM (unvalidated)",
                        )
                    )
                elif hr < 50.0:
                    alerts.append(
                        VitalAnomalyAlert(
                            vital_type="cardiac",
                            alert_type="bradycardia_alert",
                            severity=EventSeverity.WARNING,
                            confidence=heart_rate.confidence,
                            message=f"Low heart rate: HR={hr:.1f} BPM (unvalidated)",
                        )
                    )
                if abs(hr_z) > self.z_threshold:
                    alerts.append(
                        VitalAnomalyAlert(
                            vital_type="cardiac",
                            alert_type="vital_sudden_change",
                            severity=EventSeverity.WARNING,
                            confidence=heart_rate.confidence,
                            message=f"Sudden HR shift: z={hr_z:.2f}, HR={hr:.1f} BPM (unvalidated)",
                        )
                    )

        return alerts

    def reset(self) -> None:
        self._rr.reset()
        self._hr.reset()


@dataclass(slots=True)
class PipelineConfig:
    sample_rate_hz: float = 20.0
    top_k_subcarriers: int = 8
    ema_alpha: float = 0.05
    hampel_half_window: int = 3
    hampel_threshold: float = 3.5
    presence_threshold: float = 0.0
    presence_calib_frames: int = 100
    presence_hyst_ratio: float = 0.5
    presence_clear_frames: int = 5
    motion_burst_threshold: float = 0.16
    motion_burst_cooldown_s: float = 3.0
    fall_accel_threshold: float = 0.85
    fall_consec_min: int = 3
    fall_cooldown_s: float = 5.0
    stillness_window_s: float = 2.0
    stillness_motion_threshold: float = 0.08
    inactivity_alert_s: float = 0.0  # >0 enables elderly_inactivity_anomaly
    inactivity_motion_threshold: float = 0.02
    vital_check_interval_s: float = 1.0
    calibration_static_amplitude: tuple[float, ...] | None = None
    calibration_active_mask: tuple[int, ...] | None = None
    calibration_amp_noise_floor: tuple[float, ...] | None = None
    calibration_profile_name: str | None = None


class SensingPipeline:
    """Stateful end-to-end CSI sensing & eldercare event pipeline."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.cfg = config or PipelineConfig()
        self._n_subcarriers: int | None = None
        self._amp_hampel: StreamingHampel2D | None = None
        self._phase_hampel: StreamingHampel2D | None = None
        self._vital_pp: CsiVitalPreprocessor | None = None
        self._prev_unwrapped_phase: np.ndarray | None = None
        self._phase_trackers: list[WelfordTracker] = []
        self._amp_trackers: list[WelfordTracker] = []
        self._motion_phase_hist: deque[float] = deque(maxlen=20)
        self._motion_amp_hist: deque[float] = deque(maxlen=20)

        self._presence = PresenceDetector(
            threshold=self.cfg.presence_threshold,
            hyst_ratio=self.cfg.presence_hyst_ratio,
            clear_frames=self.cfg.presence_clear_frames,
            calib_frames=self.cfg.presence_calib_frames,
        )
        self._breathing = BreathingExtractor(sample_rate_hz=self.cfg.sample_rate_hz)
        self._heart_rate = HeartRateExtractor(sample_rate_hz=self.cfg.sample_rate_hz)
        self._fall = FallDetector(
            accel_threshold=self.cfg.fall_accel_threshold,
            consec_min=self.cfg.fall_consec_min,
            cooldown_s=self.cfg.fall_cooldown_s,
            stillness_window_s=self.cfg.stillness_window_s,
            stillness_motion_threshold=self.cfg.stillness_motion_threshold,
        )
        self._anomaly = VitalAnomalyDetector()

        self._event_seq = 0
        self._last_motion_burst_ts = -math.inf
        self._last_vital_check_ts = -math.inf
        self._last_activity_ts: float | None = None
        self._inactivity_emitted = False
        self._last_seq_by_node: dict[int, int] = {}
        self.dropped_frames = 0
        self.total_outliers_replaced = 0

    def _init_subcarriers(self, n_sc: int) -> None:
        self._n_subcarriers = n_sc
        amp_min_sigma = 0.75
        if (
            self.cfg.calibration_amp_noise_floor is not None
            and len(self.cfg.calibration_amp_noise_floor) == n_sc
        ):
            cal_med_noise = float(np.median(self.cfg.calibration_amp_noise_floor))
            if math.isfinite(cal_med_noise) and cal_med_noise > amp_min_sigma:
                amp_min_sigma = cal_med_noise
        self._amp_hampel = StreamingHampel2D(
            n_sc,
            half_window=self.cfg.hampel_half_window,
            threshold=self.cfg.hampel_threshold,
            min_sigma=amp_min_sigma,  # prevent int8 1-LSB quantization / room noise spikes
        )
        self._phase_hampel = StreamingHampel2D(
            n_sc,
            half_window=self.cfg.hampel_half_window,
            threshold=self.cfg.hampel_threshold,
            min_sigma=0.02,
        )
        init_baseline = (
            self.cfg.calibration_static_amplitude
            if (
                self.cfg.calibration_static_amplitude is not None
                and len(self.cfg.calibration_static_amplitude) == n_sc
            )
            else None
        )
        self._vital_pp = CsiVitalPreprocessor(
            n_sc,
            alpha=self.cfg.ema_alpha,
            initial_baseline=init_baseline,
        )
        self._phase_trackers = [WelfordTracker() for _ in range(n_sc)]
        self._amp_trackers = [WelfordTracker() for _ in range(n_sc)]

    def _new_event(
        self,
        frame: CsiFrame,
        event_type: str,
        severity: EventSeverity,
        confidence: float,
        message: str,
        details: dict[str, object] | None = None,
    ) -> SensingEvent:
        self._event_seq += 1
        return SensingEvent(
            event_id=f"evt-{frame.node_id}-{self._event_seq:04d}",
            timestamp_s=round(frame.timestamp_s, 4),
            node_id=frame.node_id,
            event_type=event_type,
            severity=severity,
            confidence=round(max(0.0, min(1.0, confidence)), 4),
            message=message,
            details=details or {},
            data_source=frame.data_source,
            is_simulated_or_unverified=frame.is_simulated_or_unverified,
        )

    def _top_k_indices(self) -> list[int]:
        if not self._phase_trackers:
            return []
        n_total = len(self._phase_trackers)
        mask = self.cfg.calibration_active_mask
        if mask is not None and len(mask) == n_total:
            candidates = [i for i, flag in enumerate(mask) if flag]
            if not candidates:
                candidates = list(range(n_total))
        else:
            candidates = list(range(n_total))
        k = min(self.cfg.top_k_subcarriers, len(candidates))
        ranked = sorted(
            candidates,
            key=lambda i: self._phase_trackers[i].variance + 0.05 * self._amp_trackers[i].variance,
            reverse=True,
        )
        return ranked[:k]

    def process_frame(self, frame: CsiFrame) -> tuple[FrameSnapshot, list[SensingEvent]]:
        """Process one CSI frame and return its snapshot plus newly emitted events."""
        # Track sequence gaps per node.
        prev_seq = self._last_seq_by_node.get(frame.node_id)
        if prev_seq is not None and frame.seq > prev_seq + 1:
            self.dropped_frames += frame.seq - prev_seq - 1
        self._last_seq_by_node[frame.node_id] = frame.seq

        amp_2d, phase_2d = frame.to_amplitude_phase()
        # Collapse multi-antenna input by antenna mean amplitude and primary antenna phase.
        amp_vec = np.mean(amp_2d, axis=0)
        raw_phase_vec = phase_2d[0]
        n_sc = amp_vec.size

        if self._n_subcarriers != n_sc:
            self._init_subcarriers(n_sc)

        assert self._amp_hampel is not None
        assert self._phase_hampel is not None
        assert self._vital_pp is not None

        # Temporal phase unwrap per subcarrier to preserve continuity across frames.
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
        prev_phase_copy = self._prev_unwrapped_phase.copy() if self._prev_unwrapped_phase is not None else unwrapped.copy()
        self._prev_unwrapped_phase = unwrapped

        # Remove linear phase slope (SFO/CFO) for vital extraction while keeping raw delta for fall impulses.
        sanitized_phase = linear_phase_sanitize(unwrapped)
        amp_clean, out_a = self._amp_hampel.process(amp_vec)
        phase_clean, out_p = self._phase_hampel.process(sanitized_phase)
        outliers = out_a + out_p
        self.total_outliers_replaced += outliers

        for i in range(n_sc):
            self._amp_trackers[i].update(float(amp_clean[i]))
            self._phase_trackers[i].update(float(phase_clean[i]))

        residuals = self._vital_pp.process(amp_clean)
        if residuals is None:
            residuals = np.zeros(n_sc, dtype=np.float64)

        top_k = self._top_k_indices() or list(range(n_sc))
        # Aggregate motion indicator from phase variance + normalized amplitude variance.
        phase_sig = float(np.mean(phase_clean[top_k]))
        amp_res_sig = float(np.mean(residuals[top_k]))
        self._motion_phase_hist.append(phase_sig)
        self._motion_amp_hist.append(amp_res_sig)

        phase_var = float(np.var(list(self._motion_phase_hist))) if len(self._motion_phase_hist) >= 5 else 0.0
        amp_var = float(np.var(list(self._motion_amp_hist))) if len(self._motion_amp_hist) >= 5 else 0.0
        # Combine phase variance (rad^2) with scaled amplitude variance for robust presence & motion.
        motion_energy = phase_var + 0.0025 * amp_var
        presence_score = motion_energy

        events: list[SensingEvent] = []
        present, pres_changed, transition = self._presence.update(presence_score)
        if pres_changed and transition == "entered":
            events.append(
                self._new_event(
                    frame,
                    "presence_entered",
                    EventSeverity.INFO,
                    min(1.0, presence_score / max(self._presence.active_threshold * 2.0, 1e-6)),
                    "Room presence entered (Schmitt trigger high threshold crossed)",
                    {"presence_score": round(presence_score, 5), "threshold": round(self._presence.active_threshold, 5)},
                )
            )
            self._last_activity_ts = frame.timestamp_s
            self._inactivity_emitted = False
        elif pres_changed and transition == "cleared":
            events.append(
                self._new_event(
                    frame,
                    "presence_cleared",
                    EventSeverity.INFO,
                    0.85,
                    "Room presence cleared after debounce window",
                    {"presence_score": round(presence_score, 5), "threshold": round(self._presence.active_threshold, 5)},
                )
            )
            # Clear stale vital windows on confirmed departure.
            self._breathing.reset()
            self._heart_rate.reset()
            self._last_activity_ts = None
            self._inactivity_emitted = False

        if (
            motion_energy >= self.cfg.motion_burst_threshold
            and (frame.timestamp_s - self._last_motion_burst_ts) >= self.cfg.motion_burst_cooldown_s
        ):
            self._last_motion_burst_ts = frame.timestamp_s
            events.append(
                self._new_event(
                    frame,
                    "motion_burst",
                    EventSeverity.INFO,
                    min(1.0, motion_energy / max(self.cfg.motion_burst_threshold * 2.0, 1e-6)),
                    f"Elevated room motion energy ({motion_energy:.4f})",
                    {"motion_energy": round(motion_energy, 5)},
                )
            )

        if present and motion_energy > self.cfg.inactivity_motion_threshold:
            self._last_activity_ts = frame.timestamp_s
            self._inactivity_emitted = False
        elif (
            self.cfg.inactivity_alert_s > 0.0
            and present
            and self._last_activity_ts is not None
            and not self._inactivity_emitted
            and (frame.timestamp_s - self._last_activity_ts) >= self.cfg.inactivity_alert_s
        ):
            self._inactivity_emitted = True
            idle_s = frame.timestamp_s - self._last_activity_ts
            events.append(
                self._new_event(
                    frame,
                    "elderly_inactivity_anomaly",
                    EventSeverity.WARNING,
                    0.7,
                    f"Sustained inactivity ({idle_s:.1f}s) while presence remains asserted",
                    {"inactivity_duration_s": round(idle_s, 2)},
                )
            )

        # Fall detection uses raw unwrapped inter-frame phase step (preserves whole-room impulse).
        step_deltas = np.abs(unwrapped[top_k] - prev_phase_copy[top_k])
        phase_vel = float(np.median(step_deltas))
        phase_accel, fall_triggered, stillness_triggered = self._fall.update(
            frame.timestamp_s, phase_vel, motion_energy
        )
        if fall_triggered:
            events.append(
                self._new_event(
                    frame,
                    "fall_detected",
                    EventSeverity.WARNING,
                    min(1.0, phase_accel / max(self.cfg.fall_accel_threshold * 2.0, 1e-6)),
                    f"Fall candidate triggered by phase acceleration ({phase_accel:.3f} rad/frame^2)",
                    {
                        "phase_acceleration": round(phase_accel, 5),
                        "threshold": self.cfg.fall_accel_threshold,
                        "consec_min": self.cfg.fall_consec_min,
                    },
                )
            )
        if stillness_triggered:
            events.append(
                self._new_event(
                    frame,
                    "post_fall_stillness",
                    EventSeverity.CRITICAL,
                    0.82,
                    "Low motion energy persisted after fall candidate (escalate via voice check)",
                    {
                        "motion_energy": round(motion_energy, 5),
                        "stillness_window_s": self.cfg.stillness_window_s,
                    },
                )
            )

        # Vital extraction on selected sensitive subcarriers (gated by presence to avoid ghosts).
        breathing = VitalEstimate.unavailable(frame.data_source)
        heart_rate = VitalEstimate.unavailable(frame.data_source)
        if present:
            sel_res = residuals[top_k]
            sel_phase = phase_clean[top_k]
            var_weights = [
                max(1e-6, self._amp_trackers[i].variance) for i in top_k
            ]
            br_est = self._breathing.extract(sel_res, var_weights, data_source=frame.data_source)
            if br_est is not None:
                breathing = br_est
            br_hz = breathing.value_bpm / 60.0 if breathing.status != VitalStatus.UNAVAILABLE else 0.0
            hr_est = self._heart_rate.extract(
                sel_res,
                sel_phase,
                reject_breathing_hz=br_hz,
                data_source=frame.data_source,
            )
            if hr_est is not None:
                heart_rate = hr_est

            if (frame.timestamp_s - self._last_vital_check_ts) >= self.cfg.vital_check_interval_s:
                self._last_vital_check_ts = frame.timestamp_s
                for alert in self._anomaly.check(breathing, heart_rate):
                    events.append(
                        self._new_event(
                            frame,
                            alert.alert_type,
                            alert.severity,
                            alert.confidence,
                            alert.message,
                            {"vital_type": alert.vital_type},
                        )
                    )

        snapshot = FrameSnapshot(
            timestamp_s=round(frame.timestamp_s, 4),
            seq=frame.seq,
            node_id=frame.node_id,
            presence_detected=present,
            presence_score=round(presence_score, 6),
            presence_threshold=round(self._presence.active_threshold, 6),
            motion_energy=round(motion_energy, 6),
            phase_acceleration=round(phase_accel, 6),
            fall_detected=fall_triggered,
            breathing=breathing,
            heart_rate=heart_rate,
            outliers_replaced=outliers,
            scenario_label=frame.scenario_label,
            data_source=frame.data_source,
            is_simulated_or_unverified=frame.is_simulated_or_unverified,
        )
        return snapshot, events

    def analyze_frames(
        self,
        frames: list[CsiFrame],
        *,
        include_timeline: bool = False,
        timeline_stride: int = 10,
    ) -> AnalysisReport:
        if not frames:
            raise ValueError("Cannot analyze an empty frame list")

        # Determine dominant honest data source: if mixed, never upgrade to real_hardware.
        sources = {f.data_source for f in frames}
        if len(sources) == 1:
            report_source = next(iter(sources))
        elif DataSourceType.SYNTHETIC in sources or DataSourceType.REPLAY_SYNTHETIC in sources:
            report_source = DataSourceType.REPLAY_SYNTHETIC
        else:
            report_source = DataSourceType.REPLAY_UNKNOWN

        snapshots: list[FrameSnapshot] = []
        all_events: list[SensingEvent] = []
        scenario_counts: dict[str, int] = {}

        for frame in frames:
            snap, evts = self.process_frame(frame)
            snapshots.append(snap)
            all_events.extend(evts)
            if frame.scenario_label:
                scenario_counts[frame.scenario_label] = (
                    scenario_counts.get(frame.scenario_label, 0) + 1
                )

        duration_s = max(0.0, frames[-1].timestamp_s - frames[0].timestamp_s)
        est_fs = (
            (len(frames) - 1) / duration_s
            if duration_s > 1e-6 and len(frames) > 1
            else self.cfg.sample_rate_hz
        )

        presence_hits = sum(1 for s in snapshots if s.presence_detected)
        motion_vals = [s.motion_energy for s in snapshots]
        accel_vals = [s.phase_acceleration for s in snapshots]

        valid_br = [
            s.breathing
            for s in snapshots
            if s.breathing.status in {VitalStatus.VALID, VitalStatus.DEGRADED}
        ]
        if not valid_br:
            valid_br = [s.breathing for s in snapshots if s.breathing.status != VitalStatus.UNAVAILABLE]
        best_br = (
            max(valid_br, key=lambda e: e.confidence)
            if valid_br
            else VitalEstimate.unavailable(report_source)
        )
        br_median = float(np.median([e.value_bpm for e in valid_br])) if valid_br else None

        valid_hr = [
            s.heart_rate
            for s in snapshots
            if s.heart_rate.status in {VitalStatus.VALID, VitalStatus.DEGRADED}
        ]
        if not valid_hr:
            valid_hr = [
                s.heart_rate for s in snapshots if s.heart_rate.status != VitalStatus.UNAVAILABLE
            ]
        best_hr = (
            max(valid_hr, key=lambda e: e.confidence)
            if valid_hr
            else VitalEstimate.unavailable(report_source)
        )
        hr_median = float(np.median([e.value_bpm for e in valid_hr])) if valid_hr else None

        fall_count = sum(1 for e in all_events if e.event_type == "fall_detected")
        timeline = (
            snapshots[:: max(1, timeline_stride)]
            if include_timeline
            else []
        )

        return AnalysisReport(
            data_source=report_source,
            is_simulated_or_unverified=report_source.is_simulated_or_unverified,
            frame_count=len(frames),
            dropped_frames=self.dropped_frames,
            duration_s=round(duration_s, 3),
            estimated_sample_rate_hz=round(est_fs, 3),
            n_subcarriers=self._n_subcarriers or frames[0].n_subcarriers,
            selected_subcarriers=self._top_k_indices(),
            presence_ratio=round(presence_hits / float(len(snapshots)), 4),
            motion_energy_mean=round(float(np.mean(motion_vals)), 6),
            motion_energy_peak=round(float(np.max(motion_vals)), 6),
            phase_accel_peak=round(float(np.max(accel_vals)), 6),
            fall_event_count=fall_count,
            breathing_estimate=best_br,
            heart_rate_estimate=best_hr,
            breathing_median_bpm=round(br_median, 2) if br_median is not None else None,
            heart_rate_median_bpm=round(hr_median, 2) if hr_median is not None else None,
            total_outliers_replaced=self.total_outliers_replaced,
            events=all_events,
            scenario_breakdown=scenario_counts,
            timeline=timeline,
        )
