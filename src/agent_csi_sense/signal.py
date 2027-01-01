"""Signal processing primitives absorbed from ruvnet/RuView (MIT)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

# MAD-to-sigma conversion factor for Gaussian distributions (1 / 0.6745).
MAD_SCALE = 1.4826
# Zero-MAD guard preventing division/masking on constant windows (RuView ADR-154).
ZERO_MAD_EPSILON = 1e-15


@dataclass(slots=True)
class HampelResult:
    filtered: np.ndarray
    outlier_indices: list[int]
    medians: np.ndarray
    sigma_estimates: np.ndarray


def unwrap_phase_1d(phases: np.ndarray) -> np.ndarray:
    """Standard 1D phase unwrapping eliminating +/- pi discontinuities."""
    arr = np.asarray(phases, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    return np.unwrap(arr)


def unwrap_phase_2d(phase_matrix: np.ndarray, *, axis: int = -1) -> np.ndarray:
    """Unwrap a 2D phase array along the specified axis (default: subcarrier axis)."""
    arr = np.asarray(phase_matrix, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    return np.unwrap(arr, axis=axis)


def unwrap_step(prev_phase: float, curr_phase: float) -> float:
    """Incremental single-sample phase unwrap matching RuView edge_processing.c."""
    diff = curr_phase - prev_phase
    while diff > math.pi:
        diff -= 2.0 * math.pi
    while diff < -math.pi:
        diff += 2.0 * math.pi
    return prev_phase + diff


def linear_phase_sanitize(phases: np.ndarray) -> np.ndarray:
    """Remove linear SFO/CFO phase slope and constant offset across subcarriers.

    Fits `a * k + b` across subcarrier indices (excluding DC-centered shift errors
    after unwrapping) and subtracts the fitted line, leaving body-modulated
    nonlinear phase residuals intact.
    """
    arr = np.asarray(phases, dtype=np.float64)
    if arr.size < 2:
        return arr.copy()
    unwrapped = np.unwrap(arr)
    n = unwrapped.size
    idx = np.arange(n, dtype=np.float64)
    # Closed-form linear fit from endpoints + mean shift (robust & O(n))
    slope = (unwrapped[-1] - unwrapped[0]) / float(n - 1)
    offset = float(np.mean(unwrapped))
    centered_idx = idx - float(np.mean(idx))
    return unwrapped - slope * centered_idx - offset


def hampel_filter(
    signal: np.ndarray | list[float],
    *,
    half_window: int = 3,
    threshold: float = 3.0,
) -> HampelResult:
    """Robust Hampel outlier filter using running median and MAD."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Signal is empty")
    if half_window <= 0:
        raise ValueError("half_window must be > 0")
    if threshold <= 0.0:
        raise ValueError("threshold must be > 0")

    n = arr.size
    filtered = arr.copy()
    medians = np.empty(n, dtype=np.float64)
    sigmas = np.empty(n, dtype=np.float64)
    outlier_indices: list[int] = []

    for i in range(n):
        start = max(0, i - half_window)
        end = min(n, i + half_window + 1)
        window = arr[start:end]
        med = float(np.median(window))
        mad = float(np.median(np.abs(window - med)))
        sigma = MAD_SCALE * mad
        medians[i] = med
        sigmas[i] = sigma

        dev = abs(float(arr[i]) - med)
        is_outlier = (
            dev > threshold * sigma if sigma > ZERO_MAD_EPSILON else dev > ZERO_MAD_EPSILON
        )
        if is_outlier:
            filtered[i] = med
            outlier_indices.append(i)

    return HampelResult(
        filtered=filtered,
        outlier_indices=outlier_indices,
        medians=medians,
        sigma_estimates=sigmas,
    )


def hampel_filter_2d(
    matrix: np.ndarray,
    *,
    half_window: int = 3,
    threshold: float = 3.0,
) -> tuple[np.ndarray, list[list[int]]]:
    """Apply Hampel filter row-by-row over a 2D array."""
    arr = np.asarray(matrix, dtype=np.float64)
    out = np.empty_like(arr)
    all_outliers: list[list[int]] = []
    for r in range(arr.shape[0]):
        res = hampel_filter(arr[r], half_window=half_window, threshold=threshold)
        out[r] = res.filtered
        all_outliers.append(res.outlier_indices)
    return out, all_outliers


class StreamingHampel2D:
    """Online Hampel outlier suppressor maintaining a short per-subcarrier history."""

    def __init__(
        self,
        n_channels: int,
        *,
        half_window: int = 3,
        threshold: float = 3.5,
        min_sigma: float = 0.0,
    ) -> None:
        if n_channels <= 0:
            raise ValueError("n_channels must be > 0")
        if half_window <= 0:
            raise ValueError("half_window must be > 0")
        self.n_channels = n_channels
        self.half_window = half_window
        self.threshold = threshold
        self.min_sigma = max(0.0, float(min_sigma))
        self._window_len = 2 * half_window + 1
        self._history: list[deque[float]] = [
            deque(maxlen=self._window_len) for _ in range(n_channels)
        ]

    def process(self, sample: np.ndarray) -> tuple[np.ndarray, int]:
        arr = np.asarray(sample, dtype=np.float64)
        n = min(arr.size, self.n_channels)
        out = arr[:n].copy()
        replaced = 0
        for i in range(n):
            buf = self._history[i]
            val = float(arr[i])
            if not math.isfinite(val):
                out[i] = float(np.median(buf)) if buf else 0.0
                replaced += 1
                continue
            buf.append(val)
            if len(buf) >= self._window_len:
                vals = np.fromiter(buf, dtype=np.float64, count=len(buf))
                med = float(np.median(vals))
                mad = float(np.median(np.abs(vals - med)))
                sigma = max(MAD_SCALE * mad, self.min_sigma)
                dev = abs(val - med)
                is_outlier = (
                    dev > self.threshold * sigma
                    if sigma > ZERO_MAD_EPSILON
                    else dev > ZERO_MAD_EPSILON
                )
                if is_outlier:
                    out[i] = med
                    replaced += 1
        return out, replaced

    def reset(self) -> None:
        for buf in self._history:
            buf.clear()


class CsiVitalPreprocessor:
    """EMA predictive filter suppressing static multipath components (RuView ADR-021)."""

    def __init__(
        self,
        n_subcarriers: int,
        *,
        alpha: float = 0.05,
        initial_baseline: np.ndarray | list[float] | tuple[float, ...] | None = None,
    ) -> None:
        if n_subcarriers <= 0:
            raise ValueError("n_subcarriers must be > 0")
        self.n_subcarriers = n_subcarriers
        self.alpha = max(0.001, min(0.999, float(alpha)))
        self._predictions = np.zeros(n_subcarriers, dtype=np.float64)
        self._initialized = np.zeros(n_subcarriers, dtype=bool)
        if initial_baseline is not None and len(initial_baseline) == n_subcarriers:
            base = np.asarray(initial_baseline, dtype=np.float64)
            if np.all(np.isfinite(base)):
                self._predictions[:] = base
                self._initialized[:] = True

    def process(self, amplitudes: np.ndarray) -> np.ndarray | None:
        arr = np.asarray(amplitudes, dtype=np.float64)
        n = min(arr.size, self.n_subcarriers)
        if n == 0:
            return None
        residuals = np.zeros(n, dtype=np.float64)
        for i in range(n):
            val = float(arr[i])
            if not math.isfinite(val):
                residuals[i] = 0.0
                continue
            if self._initialized[i]:
                residuals[i] = val - self._predictions[i]
                self._predictions[i] = self.alpha * val + (1.0 - self.alpha) * self._predictions[i]
            else:
                self._predictions[i] = val
                self._initialized[i] = True
                residuals[i] = 0.0
        return residuals

    def reset(self) -> None:
        self._predictions.fill(0.0)
        self._initialized.fill(False)


def select_sensitive_subcarriers(
    motion_data: np.ndarray,
    static_data: np.ndarray,
    *,
    top_k: int = 20,
    min_sensitivity: float = 1.5,
) -> tuple[list[int], np.ndarray]:
    """Rank subcarriers by variance ratio `var(motion) / (var(static) + eps)`."""
    m = np.asarray(motion_data, dtype=np.float64)
    s = np.asarray(static_data, dtype=np.float64)
    if m.ndim != 2 or s.ndim != 2:
        raise ValueError("motion_data and static_data must be 2D (samples, subcarriers)")
    if m.shape[1] != s.shape[1]:
        raise ValueError(f"Subcarrier mismatch: motion={m.shape[1]}, static={s.shape[1]}")
    if m.shape[1] == 0:
        raise ValueError("No subcarriers provided")

    motion_var = np.var(m, axis=0, ddof=1) if m.shape[0] > 1 else np.zeros(m.shape[1])
    static_var = np.var(s, axis=0, ddof=1) if s.shape[0] > 1 else np.zeros(s.shape[1])
    scores = motion_var / (static_var + 1e-12)
    ranked = sorted(range(m.shape[1]), key=lambda idx: float(scores[idx]), reverse=True)
    selected = [idx for idx in ranked if float(scores[idx]) >= min_sensitivity][:top_k]
    return selected, scores


def select_subcarriers_by_variance(
    data: np.ndarray,
    *,
    top_k: int = 8,
) -> tuple[list[int], np.ndarray]:
    """Online subcarrier selection using absolute column variance."""
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError("data must be non-empty 2D (samples, subcarriers)")
    scores = np.var(arr, axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros(arr.shape[1])
    ranked = sorted(range(arr.shape[1]), key=lambda idx: float(scores[idx]), reverse=True)
    return ranked[:top_k], scores


def fuse_weighted_residuals(
    residuals: np.ndarray | list[float],
    weights: np.ndarray | list[float] | None = None,
    *,
    n_limit: int | None = None,
) -> float:
    """Normalized weighted subcarrier fusion (RuView ADR-157 §A2).

    Missing or short `weights` fall back cleanly to uniform weight `1 / n`,
    normalized by the sum of effective weights actually applied.
    """
    arr = np.asarray(residuals, dtype=np.float64)
    n = arr.size if n_limit is None else min(arr.size, n_limit)
    if n <= 0:
        return 0.0
    uniform_w = 1.0 / float(n)
    w_list = weights if weights is not None else ()
    w_len = len(w_list)
    weighted_sum = 0.0
    weight_total = 0.0
    for i in range(n):
        r = float(arr[i])
        if not math.isfinite(r):
            continue
        w = float(w_list[i]) if i < w_len else uniform_w
        if not math.isfinite(w):
            w = uniform_w
        weighted_sum += r * w
        weight_total += w
    if abs(weight_total) > 1e-15:
        return weighted_sum / weight_total
    return 0.0


def compute_phase_coherence_signal(
    residuals: np.ndarray | list[float],
    phases: np.ndarray | list[float] | None = None,
) -> float:
    """Fuse amplitude residuals weighted by adjacent-subcarrier phase coherence (RuView #1423)."""
    res_arr = np.asarray(residuals, dtype=np.float64)
    n = res_arr.size
    if n == 0:
        return 0.0
    if n == 1:
        val = float(res_arr[0])
        return val if math.isfinite(val) else 0.0

    ph_len = 0 if phases is None else len(phases)
    weighted_sum = 0.0
    weight_total = 0.0
    for i in range(n):
        r = float(res_arr[i])
        if not math.isfinite(r):
            continue
        neighbor = i + 1 if i + 1 < n else i - 1
        if phases is not None and i < ph_len and neighbor < ph_len:
            pa = float(phases[i])
            pb = float(phases[neighbor])
            coherence = math.exp(-abs(pb - pa)) if (math.isfinite(pa) and math.isfinite(pb)) else 1.0
        else:
            coherence = 1.0
        weighted_sum += r * coherence
        weight_total += coherence
    return weighted_sum / weight_total if weight_total > 1e-15 else 0.0


class ResonatorBandpass:
    """2nd-order IIR resonator bandpass filter with pole clamping and NaN self-healing.

    Matches RuView `wifi-densepose-vitals` (ADR-157 §A3 / ADR-158 §A1):
        y[n] = (1 - r) * (x[n] - x[n-2]) + 2 * r * cos(w0) * y[n-1] - r^2 * y[n-2]
    """

    def __init__(self, freq_low_hz: float, freq_high_hz: float, sample_rate_hz: float) -> None:
        if sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be > 0")
        if freq_low_hz <= 0.0 or freq_high_hz <= freq_low_hz:
            raise ValueError("Invalid bandpass range")
        self.freq_low_hz = float(freq_low_hz)
        self.freq_high_hz = float(freq_high_hz)
        self.sample_rate_hz = float(sample_rate_hz)
        self._x1 = 0.0
        self._x2 = 0.0
        self._y1 = 0.0
        self._y2 = 0.0
        self._update_coeffs()

    def _update_coeffs(self) -> None:
        omega_low = 2.0 * math.pi * self.freq_low_hz / self.sample_rate_hz
        omega_high = 2.0 * math.pi * self.freq_high_hz / self.sample_rate_hz
        bw = omega_high - omega_low
        center = 0.5 * (omega_low + omega_high)
        # Keep pole strictly inside the unit circle for all sample-rate configs.
        self._r = max(0.0, min(0.9999, 1.0 - bw / 2.0))
        self._cos_w0 = math.cos(center)

    def set_sample_rate(self, sample_rate_hz: float) -> None:
        if sample_rate_hz > 0.0 and abs(sample_rate_hz - self.sample_rate_hz) > 1e-6:
            self.sample_rate_hz = float(sample_rate_hz)
            self._update_coeffs()

    @property
    def pole_radius(self) -> float:
        return self._r

    def process(self, sample: float) -> tuple[float, bool]:
        """Process one sample and return `(filtered_value, was_valid)`.

        On non-finite input or overflow, resets state cleanly so future frames recover.
        """
        r = self._r
        output = (
            (1.0 - r) * (sample - self._x2)
            + 2.0 * r * self._cos_w0 * self._y1
            - r * r * self._y2
        )
        if not math.isfinite(output):
            self.reset()
            return 0.0, False
        self._x2 = self._x1
        self._x1 = sample
        self._y2 = self._y1
        self._y1 = output
        return output, True

    def reset(self) -> None:
        self._x1 = 0.0
        self._x2 = 0.0
        self._y1 = 0.0
        self._y2 = 0.0


class WelfordTracker:
    """Numerically stable online mean / variance / z-score tracker."""

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self._m2 = 0.0

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            return
        self.count += 1
        delta = value - self.mean
        self.mean += delta / float(self.count)
        delta2 = value - self.mean
        self._m2 += delta * delta2

    @property
    def variance(self) -> float:
        if self.count < 2:
            return 0.0
        return self._m2 / float(self.count - 1)

    @property
    def std_dev(self) -> float:
        return math.sqrt(max(0.0, self.variance))

    def z_score(self, value: float) -> float:
        sd = self.std_dev
        if sd < 1e-10:
            return 0.0
        return (value - self.mean) / sd

    def reset(self) -> None:
        self.count = 0
        self.mean = 0.0
        self._m2 = 0.0
