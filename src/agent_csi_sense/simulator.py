"""Deterministic physics-inspired synthetic CSI generator (strictly SYNTHETIC)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from agent_csi_sense.models import CsiFrame, DataSourceType

AVAILABLE_SCENARIOS = (
    "empty",
    "breathing",
    "walking",
    "fall",
    "apnea",
    "eldercare_demo",
)


@dataclass(slots=True)
class SimulatorConfig:
    scenario: str = "eldercare_demo"
    sample_rate_hz: float = 20.0
    duration_s: float | None = None
    n_subcarriers: int = 56
    n_antennas: int = 1
    node_id: int = 1
    channel_freq_mhz: int = 2437
    breathing_bpm: float = 15.0
    heart_rate_bpm: float = 72.0
    seed: int = 42
    inject_spikes: bool = False


def _clamp_i8(val: float) -> int:
    return max(-127, min(127, int(round(val))))


def _default_duration(scenario: str) -> float:
    return {
        "empty": 15.0,
        "breathing": 22.0,
        "walking": 15.0,
        "fall": 20.0,
        "apnea": 25.0,
        "eldercare_demo": 55.0,
    }.get(scenario, 20.0)


def _segment_label(scenario: str, t: float, total_s: float) -> str:
    if scenario == "eldercare_demo":
        if t < 10.0:
            return "empty"
        if t < 28.0:
            return "breathing"
        if t < 36.0:
            return "walking"
        if t < 36.45:
            return "fall"
        if t < 45.0:
            return "post_fall_stillness"
        return "empty"
    if scenario == "fall":
        if t < 5.0:
            return "empty"
        if t < 11.0:
            return "breathing"
        if t < 11.45:
            return "fall"
        return "post_fall_stillness"
    if scenario == "apnea":
        if t < 3.0:
            return "empty"
        if t < 16.0:
            return "breathing"
        return "apnea"
    return scenario


def generate_synthetic_frames(config: SimulatorConfig | None = None) -> list[CsiFrame]:
    """Generate deterministic int8 I/Q CSI frames strictly marked `DataSourceType.SYNTHETIC`."""
    cfg = config or SimulatorConfig()
    if cfg.scenario not in AVAILABLE_SCENARIOS:
        raise ValueError(
            f"Unknown scenario '{cfg.scenario}'. Available: {', '.join(AVAILABLE_SCENARIOS)}"
        )

    duration_s = cfg.duration_s if cfg.duration_s is not None else _default_duration(cfg.scenario)
    n_frames = max(1, int(round(duration_s * cfg.sample_rate_hz)))
    rng = np.random.default_rng(cfg.seed)
    n_sc = cfg.n_subcarriers
    n_ant = cfg.n_antennas
    sc_idx = np.arange(n_sc, dtype=np.float64)

    # Spatial sensitivity bell curve across subcarriers (mirroring RuView mock_csi.c).
    center_sc = n_sc / 2.0
    sigma_sc = max(4.0, n_sc / 6.0)
    sc_gain = np.exp(-0.5 * ((sc_idx - center_sc) / sigma_sc) ** 2)
    base_amp = 78.0 + 8.0 * np.sin(sc_idx * 0.22)
    base_phase = np.linspace(-0.8, 0.8, n_sc) + 0.15 * np.cos(sc_idx * 0.35)

    br_hz = cfg.breathing_bpm / 60.0
    hr_hz = cfg.heart_rate_bpm / 60.0
    frames: list[CsiFrame] = []

    for frame_idx in range(n_frames):
        t = frame_idx / cfg.sample_rate_hz
        label = _segment_label(cfg.scenario, t, duration_s)

        amp = base_amp.copy()
        phase = base_phase.copy()

        if label == "empty":
            noise_amp = 0.35
            noise_phase = 0.008
            rssi = -56
        elif label == "breathing":
            # Chest displacement (~1-5 mm) and subtle cardiac modulation (~0.1-0.5 mm).
            br_wave = math.sin(2.0 * math.pi * br_hz * t)
            hr_wave = math.sin(2.0 * math.pi * hr_hz * t)
            amp = amp + sc_gain * (12.0 + 8.5 * br_wave + 2.6 * hr_wave)
            phase = phase + sc_gain * (0.28 * br_wave + 0.08 * hr_wave)
            noise_amp = 0.45
            noise_phase = 0.012
            rssi = -48
        elif label == "apnea":
            # Presence remains (DC body offset + weak HR), breathing wave stops.
            hr_wave = math.sin(2.0 * math.pi * hr_hz * t)
            amp = amp + sc_gain * (10.0 + 1.5 * hr_wave)
            phase = phase + sc_gain * (0.05 * hr_wave)
            noise_amp = 0.45
            noise_phase = 0.012
            rssi = -49
        elif label == "walking":
            # Large multipath displacement with moderate step cadence (~1.2 Hz).
            walk_wave = math.sin(2.0 * math.pi * 1.15 * t)
            walk_env = 0.6 + 0.4 * math.sin(2.0 * math.pi * 0.35 * t)
            amp = amp + sc_gain * (16.0 + 18.0 * walk_env * walk_wave)
            phase = phase + 0.45 * walk_env * np.sin(2.0 * math.pi * 1.15 * t + sc_idx * 0.05)
            noise_amp = 0.9
            noise_phase = 0.025
            rssi = -45
        elif label == "fall":
            # Rapid high-acceleration body-drop impulse across multiple consecutive frames.
            pulse = 2.4 * math.sin(frame_idx * 1.9)
            amp = amp + sc_gain * (28.0 * (1.0 if frame_idx % 2 == 0 else -0.8))
            phase = phase + pulse
            noise_amp = 1.2
            noise_phase = 0.04
            rssi = -42
        elif label == "post_fall_stillness":
            # Lying still near floor: static shift + weak shallow breathing, very low motion.
            shallow_br = math.sin(2.0 * math.pi * br_hz * t)
            amp = amp - 10.0 + sc_gain * (6.0 + 2.5 * shallow_br)
            phase = phase + 0.65 + sc_gain * (0.09 * shallow_br)
            noise_amp = 0.35
            noise_phase = 0.01
            rssi = -52
        else:
            noise_amp = 0.4
            noise_phase = 0.01
            rssi = -50

        i_all: list[int] = []
        q_all: list[int] = []
        for ant in range(n_ant):
            ant_phase_offset = ant * 0.35
            a_noisy = amp + rng.normal(0.0, noise_amp, size=n_sc)
            p_noisy = phase + ant_phase_offset + rng.normal(0.0, noise_phase, size=n_sc)
            i_vec = a_noisy * np.cos(p_noisy)
            q_vec = a_noisy * np.sin(p_noisy)
            if cfg.inject_spikes and frame_idx % 47 == 13 and ant == 0:
                spike_sc = n_sc // 2
                i_vec[spike_sc] = 120.0
                q_vec[spike_sc] = -120.0
            i_all.extend(_clamp_i8(float(v)) for v in i_vec)
            q_all.extend(_clamp_i8(float(v)) for v in q_vec)

        frames.append(
            CsiFrame(
                timestamp_s=round(t, 6),
                node_id=cfg.node_id,
                seq=frame_idx,
                n_antennas=n_ant,
                n_subcarriers=n_sc,
                channel_freq_mhz=cfg.channel_freq_mhz,
                rssi_dbm=rssi,
                noise_floor_dbm=-92,
                i_values=i_all,
                q_values=q_all,
                data_source=DataSourceType.SYNTHETIC,
                scenario_label=label,
            )
        )

    return frames
