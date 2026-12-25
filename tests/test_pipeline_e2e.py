"""End-to-end tests across empty, breathing, walking, fall, and eldercare_demo."""

from __future__ import annotations

from agent_csi_sense.detectors import PipelineConfig, SensingPipeline
from agent_csi_sense.models import DataSourceType, VitalStatus
from agent_csi_sense.simulator import SimulatorConfig, generate_synthetic_frames


def test_e2e_empty_has_no_fall_and_low_presence() -> None:
    frames = generate_synthetic_frames(
        SimulatorConfig(scenario="empty", duration_s=15.0, sample_rate_hz=20.0, seed=11)
    )
    report = SensingPipeline(PipelineConfig(sample_rate_hz=20.0)).analyze_frames(frames)
    assert report.data_source == DataSourceType.SYNTHETIC
    assert report.is_simulated_or_unverified is True
    assert report.clinical_grade is False
    assert report.fall_event_count == 0
    assert report.presence_ratio <= 0.1


def test_e2e_breathing_recovers_rate_from_int8_iq() -> None:
    frames = generate_synthetic_frames(
        SimulatorConfig(
            scenario="breathing",
            duration_s=24.0,
            sample_rate_hz=20.0,
            breathing_bpm=15.0,
            heart_rate_bpm=72.0,
            seed=42,
            inject_spikes=True,
        )
    )
    cfg = PipelineConfig(sample_rate_hz=20.0, presence_threshold=0.005)
    report = SensingPipeline(cfg).analyze_frames(frames)
    assert report.presence_ratio >= 0.85
    assert report.total_outliers_replaced > 0
    assert report.breathing_estimate.status in {VitalStatus.VALID, VitalStatus.DEGRADED}
    assert abs(report.breathing_estimate.value_bpm - 15.0) <= 3.0
    assert report.fall_event_count == 0
    if report.heart_rate_estimate.status != VitalStatus.UNAVAILABLE:
        assert 40.0 <= report.heart_rate_estimate.value_bpm <= 180.0


def test_e2e_eldercare_demo_multi_stage_events() -> None:
    frames = generate_synthetic_frames(
        SimulatorConfig(
            scenario="eldercare_demo",
            duration_s=55.0,
            sample_rate_hz=20.0,
            breathing_bpm=15.0,
            heart_rate_bpm=72.0,
            seed=42,
        )
    )
    cfg = PipelineConfig(sample_rate_hz=20.0, presence_calib_frames=100)
    report = SensingPipeline(cfg).analyze_frames(frames, include_timeline=True, timeline_stride=20)
    event_types = [e.event_type for e in report.events]

    assert report.data_source == DataSourceType.SYNTHETIC
    assert report.clinical_grade is False
    assert "presence_entered" in event_types
    assert "motion_burst" in event_types
    assert "fall_detected" in event_types
    assert "post_fall_stillness" in event_types
    assert "presence_cleared" in event_types
    assert report.fall_event_count == 1
    assert len(report.timeline) > 40
    assert all(e.is_simulated_or_unverified is True for e in report.events)
    assert all(e.clinical_grade is False for e in report.events)
