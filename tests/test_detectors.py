"""Unit tests for presence hysteresis, vitals accuracy, fall debounce, and anomalies."""

from __future__ import annotations

import math

from agent_csi_sense.detectors import (
    BreathingExtractor,
    FallDetector,
    HeartRateExtractor,
    PresenceDetector,
    VitalAnomalyDetector,
)
from agent_csi_sense.models import DataSourceType, VitalEstimate, VitalStatus


def test_presence_schmitt_trigger_prevents_chatter() -> None:
    det = PresenceDetector(threshold=1.0, hyst_ratio=0.5, clear_frames=4, calib_frames=10)
    assert det.update(0.2)[0] is False
    # Enter above high threshold.
    present, changed, trans = det.update(1.2)
    assert present is True and changed is True and trans == "entered"
    # Dither inside dead band [0.5, 1.0]: must stay present.
    for s in [0.9, 0.55, 0.7, 0.51]:
        assert det.update(s)[0] is True
    # Dip below 0.5 for fewer than clear_frames (4): still held.
    for _ in range(3):
        assert det.update(0.2)[0] is True
    # Bounce back into dead band resets debounce counter.
    assert det.update(0.6)[0] is True
    for _ in range(3):
        assert det.update(0.2)[0] is True
    # 4th consecutive frame below low threshold clears presence.
    present, changed, trans = det.update(0.2)
    assert present is False and changed is True and trans == "cleared"


def test_breathing_extractor_accuracy_and_stale_reset() -> None:
    fs = 20.0
    target_bpm = 15.0
    freq_hz = target_bpm / 60.0
    ext = BreathingExtractor(sample_rate_hz=fs, window_secs=20.0, min_window_secs=10.0)

    last_est = None
    for idx in range(int(fs * 22)):
        t = idx / fs
        sig = 2.0 * math.sin(2.0 * math.pi * freq_hz * t)
        est = ext.extract([sig] * 8, data_source=DataSourceType.SYNTHETIC)
        if est is not None:
            last_est = est

    assert last_est is not None
    assert abs(last_est.value_bpm - target_bpm) <= 2.5
    assert last_est.confidence >= 0.5
    assert last_est.is_simulated_or_unverified is True

    # Feed rapid out-of-band signal (~4 Hz = 240 BPM) to trigger stale-lock reset.
    rejected = False
    for idx in range(int(fs * 15)):
        t = idx / fs
        fast = 3.0 * math.sin(2.0 * math.pi * 4.0 * t)
        if ext.extract([fast] * 8, data_source=DataSourceType.SYNTHETIC) is None:
            rejected = True
            break
    assert rejected is True


def test_heart_rate_extractor_accuracy_and_harmonic_rejection() -> None:
    fs = 20.0
    target_hr_bpm = 72.0
    hr_hz = target_hr_bpm / 60.0
    br_hz = 15.0 / 60.0
    ext = HeartRateExtractor(sample_rate_hz=fs, window_secs=12.0, min_window_secs=5.0)

    last_est = None
    for idx in range(int(fs * 16)):
        t = idx / fs
        # Strong breathing + weaker heartbeat component.
        sig = 1.5 * math.sin(2.0 * math.pi * br_hz * t) + 0.6 * math.sin(2.0 * math.pi * hr_hz * t)
        est = ext.extract(
            [sig] * 8,
            phases=[0.1] * 8,
            reject_breathing_hz=br_hz,
            data_source=DataSourceType.SYNTHETIC,
        )
        if est is not None:
            last_est = est

    assert last_est is not None
    assert abs(last_est.value_bpm - target_hr_bpm) <= 8.0
    assert last_est.data_source == DataSourceType.SYNTHETIC
    assert last_est.clinical_grade is False


def test_fall_detector_debounce_cooldown_and_post_fall_stillness() -> None:
    det = FallDetector(
        accel_threshold=1.0,
        consec_min=3,
        cooldown_s=5.0,
        stillness_window_s=1.5,
        stillness_motion_threshold=0.05,
    )
    # Single spike must NOT trigger fall.
    assert det.update(0.0, 0.0, 0.01)[1] is False
    assert det.update(0.05, 2.0, 0.3)[1] is False
    assert det.update(0.10, 2.0, 0.2)[1] is False
    # Return to calm baseline before 3 consecutive high-accel steps.
    assert det.update(0.50, 0.0, 0.01)[1] is False
    assert det.update(0.55, 0.0, 0.01)[1] is False

    # 3 consecutive high-accel steps trigger fall once.
    assert det.update(1.00, 0.0, 0.05)[1] is False
    assert det.update(1.05, 1.8, 0.25)[1] is False
    assert det.update(1.10, 0.0, 0.25)[1] is False
    _, fall, _ = det.update(1.15, 2.0, 0.25)
    assert fall is True

    # Immediate repeat within 5s cooldown must be suppressed.
    for k in range(5):
        _, rep_fall, _ = det.update(1.20 + k * 0.05, 3.0 if k % 2 == 0 else -1.0, 0.2)
        assert rep_fall is False

    # Low motion lasting >= 1.5s after fall emits post_fall_stillness.
    still_seen = False
    for k in range(50):
        ts = 1.7 + k * 0.05
        _, _, still = det.update(ts, 0.01, 0.01)
        if still:
            still_seen = True
            break
    assert still_seen is True


def test_vital_anomaly_detector_clinical_and_zscore() -> None:
    det = VitalAnomalyDetector(z_threshold=2.0, warmup_readings=5)

    def _est(bpm: float) -> VitalEstimate:
        return VitalEstimate(
            value_bpm=bpm,
            confidence=0.85,
            status=VitalStatus.VALID,
            data_source=DataSourceType.SYNTHETIC,
            is_simulated_or_unverified=True,
        )

    for _ in range(12):
        assert det.check(_est(15.0), _est(72.0)) == []

    apnea_alerts = det.check(_est(2.0), _est(130.0))
    types = {a.alert_type for a in apnea_alerts}
    assert "apnea_alert" in types
    assert "tachycardia_alert" in types
    assert "vital_sudden_change" in types
