"""Tests for DSP primitives absorbed from ruvnet/RuView."""

from __future__ import annotations

import math

import numpy as np

from agent_csi_sense.signal import (
    CsiVitalPreprocessor,
    ResonatorBandpass,
    StreamingHampel2D,
    WelfordTracker,
    compute_phase_coherence_signal,
    fuse_weighted_residuals,
    hampel_filter,
    linear_phase_sanitize,
    select_sensitive_subcarriers,
    unwrap_phase_1d,
)


def test_hampel_removes_spikes_and_handles_zero_mad_and_contamination() -> None:
    clean = np.sin(np.linspace(0, 6, 100))
    res_clean = hampel_filter(clean)
    assert res_clean.outlier_indices == []
    assert np.allclose(res_clean.filtered, clean)

    spiky = np.ones(50)
    spiky[25] = 100.0
    res_spike = hampel_filter(spiky)
    assert 25 in res_spike.outlier_indices
    assert np.isclose(res_spike.filtered[25], 1.0)

    contam = np.zeros(100)
    contam[::3] = 50.0  # ~33% contamination
    res_contam = hampel_filter(contam, half_window=5, threshold=3.0)
    assert len(res_contam.outlier_indices) > 20
    assert np.allclose(res_contam.filtered, 0.0)


def test_streaming_hampel_replaces_nan_and_spike() -> None:
    h = StreamingHampel2D(4, half_window=2, threshold=3.0)
    total_replaced = 0
    for step in range(12):
        sample = np.array([1.0, 2.0, 3.0, 4.0])
        if step == 8:
            sample[1] = 80.0
        elif step == 10:
            sample[2] = float("nan")
        cleaned, rep = h.process(sample)
        total_replaced += rep
        assert np.all(np.isfinite(cleaned))
        if step == 8:
            assert np.isclose(cleaned[1], 2.0)
    assert total_replaced >= 2


def test_phase_unwrap_and_linear_sanitize() -> None:
    true_phase = np.linspace(0.0, 4.0 * math.pi, 64)
    wrapped = np.angle(np.exp(1j * true_phase))
    unwrapped = unwrap_phase_1d(wrapped)
    assert np.allclose(unwrapped, true_phase, atol=1e-6)

    # Pure linear phase ramp (SFO/CFO) collapses to near-zero residual.
    sanitized = linear_phase_sanitize(wrapped)
    assert np.max(np.abs(sanitized)) < 1e-6


def test_ema_vital_preprocessor_static_suppression_and_step() -> None:
    pp = CsiVitalPreprocessor(2, alpha=0.1)
    first = pp.process(np.array([5.0, 10.0]))
    assert first is not None and np.allclose(first, 0.0)

    last = first
    for _ in range(120):
        last = pp.process(np.array([5.0, 10.0]))
        assert last is not None
    assert np.all(np.abs(last) < 1e-3)

    step = pp.process(np.array([15.0, 10.0]))
    assert step is not None and step[0] > 9.0


def test_subcarrier_sensitivity_selection() -> None:
    rng = np.random.default_rng(1)
    static = rng.normal(50.0, 0.5, size=(100, 16))
    motion = static.copy()
    motion[:, 5] += rng.normal(0.0, 6.0, size=100)
    motion[:, 11] += rng.normal(0.0, 4.0, size=100)

    selected, scores = select_sensitive_subcarriers(motion, static, top_k=2, min_sensitivity=5.0)
    assert selected[0] == 5
    assert selected[1] == 11
    assert scores[5] > scores[11] > 5.0


def test_weighted_fusion_and_phase_coherence_fallbacks() -> None:
    # Partial weights normalize properly with uniform fallback.
    val = fuse_weighted_residuals([1.0, 3.0, 5.0], weights=[1.0])
    assert math.isfinite(val)
    assert np.isclose(fuse_weighted_residuals([2.0, 4.0], weights=[]), 3.0)
    # Missing phases degrade gracefully to equal weights.
    assert np.isclose(compute_phase_coherence_signal([2.0, 6.0], phases=[]), 4.0)


def test_resonator_pole_clamp_and_nan_recovery() -> None:
    # Pathological low sample rate relative to band must stay strictly stable.
    low_fs = ResonatorBandpass(0.8, 2.0, sample_rate_hz=1.0)
    assert 0.0 <= low_fs.pole_radius <= 0.9999

    filt = ResonatorBandpass(0.1, 0.5, sample_rate_hz=20.0)
    out_ok, valid = filt.process(1.0)
    assert valid is True and math.isfinite(out_ok)

    out_nan, valid_nan = filt.process(float("nan"))
    assert valid_nan is False and out_nan == 0.0

    # Immediately recovers on next clean sample.
    out_after, valid_after = filt.process(0.5)
    assert valid_after is True and math.isfinite(out_after)


def test_welford_tracker() -> None:
    wf = WelfordTracker()
    for v in [10.0, 10.0, 10.0, 10.0]:
        wf.update(v)
    assert wf.z_score(20.0) == 0.0  # zero std guard
    wf.update(12.0)
    assert wf.std_dev > 0.0
    assert wf.z_score(20.0) > 2.0
