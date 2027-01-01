"""Room environment calibration profile and ESP-IDF C header exporter.

Records and persists an empty-room Wi-Fi CSI baseline (`calibration.json`) with
per-subcarrier static clutter amplitude, MAD noise floors, subcarrier SNR mask,
environment SNR grade, and adaptive presence/fall thresholds. Also exports a
zero-warning C11/ESP-IDF header (`csi_calibration_config.h`) matching
`firmware/esp32_csi_udp_sender/main/csi_udp_sender.c` with IEEE CRC32 parity.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from agent_csi_sense.detectors import PipelineConfig, SensingPipeline
from agent_csi_sense.models import (
    DEFAULT_DISCLAIMER,
    CsiFrame,
    DataSourceType,
)
from agent_csi_sense.protocol import ieee_crc32
from agent_csi_sense.signal import MAD_SCALE, linear_phase_sanitize
from agent_csi_sense.transports import ReplayFileSource

CALIBRATION_CRC_STRUCT = struct.Struct("<BBHHfffffff")
CALIBRATION_SCHEMA_INT = 1


def _f32(val: float) -> float:
    """Round-trip a 6-decimal literal through IEEE-754 float32 for exact C/Python parity."""
    return struct.unpack("<f", struct.pack("<f", float(f"{float(val):.6f}")))[0]


def compute_calibration_crc32(
    *,
    node_id: int,
    n_subcarriers: int,
    active_subcarrier_count: int,
    sample_rate_hz: float,
    mean_snr_db: float,
    presence_threshold: float,
    presence_hyst_ratio: float,
    motion_burst_threshold: float,
    fall_accel_threshold: float,
    stillness_motion_threshold: float,
) -> int:
    """Deterministic IEEE CRC32 over core calibration parameters (matches C firmware)."""
    payload = CALIBRATION_CRC_STRUCT.pack(
        CALIBRATION_SCHEMA_INT,
        int(node_id) & 0xFF,
        int(n_subcarriers) & 0xFFFF,
        int(active_subcarrier_count) & 0xFFFF,
        _f32(sample_rate_hz),
        _f32(mean_snr_db),
        _f32(presence_threshold),
        _f32(presence_hyst_ratio),
        _f32(motion_burst_threshold),
        _f32(fall_accel_threshold),
        _f32(stillness_motion_threshold),
    )
    return ieee_crc32(payload)


def grade_environment_snr(mean_snr_db: float) -> str:
    """Classify room RF cleanliness from active-subcarrier mean SNR (dB)."""
    if mean_snr_db >= 25.0:
        return "A"
    if mean_snr_db >= 18.0:
        return "B"
    if mean_snr_db >= 12.0:
        return "C"
    return "D"


class RoomCalibrationProfile(BaseModel):
    """Persisted empty-room Wi-Fi CSI environment calibration profile."""

    schema_version: str = "1.0.0"
    profile_name: str = "default_room"
    room_label: str = "living_room"
    node_id: int = Field(default=1, ge=0, le=255)
    sample_rate_hz: float = Field(default=20.0, gt=0.0)
    n_subcarriers: int = Field(ge=1, le=1024)
    frame_count: int = Field(ge=1)
    duration_s: float = Field(ge=0.0)
    data_source: DataSourceType = DataSourceType.REPLAY_UNKNOWN
    is_simulated_or_unverified: bool = True
    clinical_grade: bool = False
    validation_status: str = "unvalidated_prototype"
    disclaimer: str = DEFAULT_DISCLAIMER

    static_clutter_amplitude: list[float]
    amplitude_noise_floor: list[float]
    phase_noise_floor: list[float]
    subcarrier_snr_db: list[float]
    active_subcarrier_mask: list[int]
    preferred_subcarriers: list[int]

    mean_rssi_dbm: float
    mean_noise_floor_dbm: float
    mean_snr_db: float
    snr_grade: str

    empty_motion_energy_mean: float
    empty_motion_energy_std: float
    empty_motion_energy_p99: float
    empty_phase_accel_p99: float

    recommended_presence_threshold: float
    recommended_presence_hyst_ratio: float = 0.5
    recommended_motion_burst_threshold: float
    recommended_fall_accel_threshold: float
    recommended_stillness_motion_threshold: float
    profile_crc32: int = Field(ge=0, le=0xFFFFFFFF)

    @property
    def active_subcarrier_count(self) -> int:
        return int(sum(1 for flag in self.active_subcarrier_mask if flag))

    def verify_crc32(self) -> bool:
        expected = compute_calibration_crc32(
            node_id=self.node_id,
            n_subcarriers=self.n_subcarriers,
            active_subcarrier_count=self.active_subcarrier_count,
            sample_rate_hz=self.sample_rate_hz,
            mean_snr_db=self.mean_snr_db,
            presence_threshold=self.recommended_presence_threshold,
            presence_hyst_ratio=self.recommended_presence_hyst_ratio,
            motion_burst_threshold=self.recommended_motion_burst_threshold,
            fall_accel_threshold=self.recommended_fall_accel_threshold,
            stillness_motion_threshold=self.recommended_stillness_motion_threshold,
        )
        return self.profile_crc32 == expected


def _dominant_source(frames: list[CsiFrame]) -> DataSourceType:
    sources = {f.data_source for f in frames}
    if len(sources) == 1:
        return next(iter(sources))
    if DataSourceType.SYNTHETIC in sources or DataSourceType.REPLAY_SYNTHETIC in sources:
        return DataSourceType.REPLAY_SYNTHETIC
    return DataSourceType.REPLAY_UNKNOWN


def calibrate_from_frames(
    frames: list[CsiFrame],
    *,
    profile_name: str = "default_room",
    room_label: str = "living_room",
    sample_rate_hz: float | None = None,
    presence_sigma_mult: float = 3.5,
    min_subcarrier_snr_db: float = 6.0,
    presence_hyst_ratio: float = 0.5,
) -> RoomCalibrationProfile:
    """Compute a deterministic room calibration profile from an empty-room capture."""
    if len(frames) < 5:
        raise ValueError(f"Calibration requires at least 5 CSI frames, got {len(frames)}")

    n_sc = frames[0].n_subcarriers
    for idx, frame in enumerate(frames):
        if frame.n_subcarriers != n_sc:
            raise ValueError(
                f"Inconsistent subcarrier count at frame {idx}: expected {n_sc}, got {frame.n_subcarriers}"
            )

    duration_s = max(0.0, frames[-1].timestamp_s - frames[0].timestamp_s)
    if sample_rate_hz is not None and sample_rate_hz > 0.0:
        fs = float(sample_rate_hz)
    elif duration_s > 1e-6 and len(frames) > 1:
        fs = (len(frames) - 1) / duration_s
    else:
        fs = 20.0

    amp_rows: list[np.ndarray] = []
    phase_rows: list[np.ndarray] = []
    rssi_vals: list[float] = []
    nf_vals: list[float] = []

    for frame in frames:
        amp_2d, phase_2d = frame.to_amplitude_phase()
        amp_rows.append(np.mean(amp_2d, axis=0))
        phase_rows.append(linear_phase_sanitize(phase_2d[0]))
        rssi_vals.append(float(frame.rssi_dbm))
        nf_vals.append(float(frame.noise_floor_dbm))

    amp_mat = np.vstack(amp_rows)
    phase_mat = np.vstack(phase_rows)

    clutter = np.median(amp_mat, axis=0)
    amp_mad = np.median(np.abs(amp_mat - clutter), axis=0)
    amp_std = np.std(amp_mat, axis=0, ddof=1)
    amp_noise = np.where(amp_mad > 1e-9, MAD_SCALE * amp_mad, amp_std)
    amp_noise = np.maximum(amp_noise, 1e-4)

    phase_med = np.median(phase_mat, axis=0)
    phase_mad = np.median(np.abs(phase_mat - phase_med), axis=0)
    phase_std = np.std(phase_mat, axis=0, ddof=1)
    phase_noise = np.where(phase_mad > 1e-9, MAD_SCALE * phase_mad, phase_std)
    phase_noise = np.maximum(phase_noise, 1e-4)

    snr_db = 20.0 * np.log10(np.maximum(clutter, 1e-3) / amp_noise)
    snr_db = np.clip(snr_db, 0.0, 60.0)

    mask = [
        1 if (float(clutter[i]) >= 1.0 and float(snr_db[i]) >= min_subcarrier_snr_db) else 0
        for i in range(n_sc)
    ]
    min_active = min(4, n_sc)
    if sum(mask) < min_active:
        ranked_all = sorted(range(n_sc), key=lambda i: (float(snr_db[i]), -i), reverse=True)
        mask = [0] * n_sc
        for i in ranked_all[: min(8, n_sc)]:
            mask[i] = 1

    active_indices = [i for i, flag in enumerate(mask) if flag]
    preferred = sorted(active_indices, key=lambda i: (float(snr_db[i]), -i), reverse=True)[: min(8, len(active_indices))]
    mean_snr = float(np.mean([snr_db[i] for i in active_indices])) if active_indices else float(np.mean(snr_db))

    # Measure empty-room motion_energy & phase_acceleration in exact SensingPipeline units.
    probe_cfg = PipelineConfig(
        sample_rate_hz=fs,
        presence_threshold=1e6,
        calibration_static_amplitude=tuple(float(x) for x in clutter),
        calibration_active_mask=tuple(mask),
        calibration_amp_noise_floor=tuple(float(x) for x in amp_noise),
        calibration_profile_name=profile_name,
    )
    probe_pipe = SensingPipeline(probe_cfg)
    motion_vals: list[float] = []
    accel_vals: list[float] = []
    for idx, frame in enumerate(frames):
        snap, _ = probe_pipe.process_frame(frame)
        if idx >= 5:
            motion_vals.append(snap.motion_energy)
            accel_vals.append(snap.phase_acceleration)

    if not motion_vals:
        motion_vals = [0.001]
        accel_vals = [0.01]

    m_arr = np.asarray(motion_vals, dtype=np.float64)
    a_arr = np.asarray(accel_vals, dtype=np.float64)
    m_mean = float(np.mean(m_arr))
    m_std = float(np.std(m_arr, ddof=1)) if m_arr.size > 1 else 0.001
    m_p99 = float(np.percentile(m_arr, 99))
    a_p99 = float(np.percentile(a_arr, 99))

    rec_pres = max(0.008, m_mean + float(presence_sigma_mult) * max(m_std, 0.001), m_p99 * 1.35)
    rec_hyst = max(0.1, min(0.95, float(presence_hyst_ratio)))
    rec_burst = max(0.16, rec_pres * 4.0)
    rec_fall = max(0.85, a_p99 * 2.5)
    rec_still = max(0.04, min(0.12, rec_pres * 2.5))

    # Quantize exported thresholds to 6 decimals so JSON and float32 C header stay aligned.
    fs_q = round(fs, 3)
    mean_snr_q = round(mean_snr, 3)
    rec_pres_q = round(rec_pres, 6)
    rec_hyst_q = round(rec_hyst, 4)
    rec_burst_q = round(rec_burst, 6)
    rec_fall_q = round(rec_fall, 6)
    rec_still_q = round(rec_still, 6)

    node_id = frames[0].node_id
    active_count = int(sum(mask))
    crc32 = compute_calibration_crc32(
        node_id=node_id,
        n_subcarriers=n_sc,
        active_subcarrier_count=active_count,
        sample_rate_hz=fs_q,
        mean_snr_db=mean_snr_q,
        presence_threshold=rec_pres_q,
        presence_hyst_ratio=rec_hyst_q,
        motion_burst_threshold=rec_burst_q,
        fall_accel_threshold=rec_fall_q,
        stillness_motion_threshold=rec_still_q,
    )

    source = _dominant_source(frames)
    return RoomCalibrationProfile(
        profile_name=profile_name.strip() or "default_room",
        room_label=room_label.strip() or "living_room",
        node_id=node_id,
        sample_rate_hz=fs_q,
        n_subcarriers=n_sc,
        frame_count=len(frames),
        duration_s=round(duration_s, 3),
        data_source=source,
        is_simulated_or_unverified=source.is_simulated_or_unverified,
        static_clutter_amplitude=[round(float(x), 4) for x in clutter],
        amplitude_noise_floor=[round(float(x), 4) for x in amp_noise],
        phase_noise_floor=[round(float(x), 5) for x in phase_noise],
        subcarrier_snr_db=[round(float(x), 2) for x in snr_db],
        active_subcarrier_mask=mask,
        preferred_subcarriers=preferred,
        mean_rssi_dbm=round(float(np.mean(rssi_vals)), 2),
        mean_noise_floor_dbm=round(float(np.mean(nf_vals)), 2),
        mean_snr_db=mean_snr_q,
        snr_grade=grade_environment_snr(mean_snr_q),
        empty_motion_energy_mean=round(m_mean, 6),
        empty_motion_energy_std=round(m_std, 6),
        empty_motion_energy_p99=round(m_p99, 6),
        empty_phase_accel_p99=round(a_p99, 6),
        recommended_presence_threshold=rec_pres_q,
        recommended_presence_hyst_ratio=rec_hyst_q,
        recommended_motion_burst_threshold=rec_burst_q,
        recommended_fall_accel_threshold=rec_fall_q,
        recommended_stillness_motion_threshold=rec_still_q,
        profile_crc32=crc32,
    )


def save_calibration_profile(profile: RoomCalibrationProfile, path: Path | str) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(profile.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return dest


def load_calibration_profile(path: Path | str) -> RoomCalibrationProfile:
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Calibration profile not found: {src}")
    raw = json.loads(src.read_text(encoding="utf-8"))
    profile = RoomCalibrationProfile.model_validate(raw)
    if not profile.verify_crc32():
        raise ValueError(
            f"Calibration profile CRC32 mismatch in {src} (stored=0x{profile.profile_crc32:08X})"
        )
    return profile


def calibrate_file(
    input_path: Path | str,
    *,
    output_path: Path | str | None = None,
    header_output_path: Path | str | None = None,
    sample_rate_hz: float = 20.0,
    declared_source: str | None = None,
    profile_name: str = "default_room",
    room_label: str = "living_room",
    presence_sigma_mult: float = 3.5,
    min_subcarrier_snr_db: float = 6.0,
) -> dict[str, Any]:
    """Compute a room calibration profile from an empty-room capture file."""
    source = ReplayFileSource(
        input_path,
        sample_rate_hz=sample_rate_hz,
        declared_source=declared_source,
    )
    frames = list(source.iter_frames())
    if not frames:
        raise ValueError(f"No valid CSI frames found in {input_path}")

    profile = calibrate_from_frames(
        frames,
        profile_name=profile_name,
        room_label=room_label,
        sample_rate_hz=sample_rate_hz,
        presence_sigma_mult=presence_sigma_mult,
        min_subcarrier_snr_db=min_subcarrier_snr_db,
    )
    payload = profile.model_dump(mode="json")
    payload["input_path"] = str(Path(input_path).resolve())
    payload["active_subcarrier_count"] = profile.active_subcarrier_count
    if output_path is not None:
        saved = save_calibration_profile(profile, output_path)
        payload["calibration_path"] = str(saved.resolve())
    if header_output_path is not None:
        hdr_path = export_firmware_config_header(profile, header_output_path)
        payload["firmware_header_path"] = str(hdr_path.resolve())
    return payload


def build_pipeline_config_from_calibration(
    profile: RoomCalibrationProfile,
    base: PipelineConfig | None = None,
    *,
    override_presence_threshold: float = 0.0,
) -> PipelineConfig:
    """Apply a validated `RoomCalibrationProfile` cleanly onto `PipelineConfig`."""
    src = base or PipelineConfig(sample_rate_hz=profile.sample_rate_hz)
    pres_thresh = (
        float(override_presence_threshold)
        if override_presence_threshold > 0.0
        else profile.recommended_presence_threshold
    )
    return PipelineConfig(
        sample_rate_hz=src.sample_rate_hz,
        top_k_subcarriers=src.top_k_subcarriers,
        ema_alpha=src.ema_alpha,
        hampel_half_window=src.hampel_half_window,
        hampel_threshold=src.hampel_threshold,
        presence_threshold=pres_thresh,
        presence_calib_frames=src.presence_calib_frames,
        presence_hyst_ratio=profile.recommended_presence_hyst_ratio,
        presence_clear_frames=src.presence_clear_frames,
        motion_burst_threshold=profile.recommended_motion_burst_threshold,
        motion_burst_cooldown_s=src.motion_burst_cooldown_s,
        fall_accel_threshold=profile.recommended_fall_accel_threshold,
        fall_consec_min=src.fall_consec_min,
        fall_cooldown_s=src.fall_cooldown_s,
        stillness_window_s=src.stillness_window_s,
        stillness_motion_threshold=profile.recommended_stillness_motion_threshold,
        inactivity_alert_s=src.inactivity_alert_s,
        inactivity_motion_threshold=src.inactivity_motion_threshold,
        vital_check_interval_s=src.vital_check_interval_s,
        calibration_static_amplitude=tuple(profile.static_clutter_amplitude),
        calibration_active_mask=tuple(profile.active_subcarrier_mask),
        calibration_amp_noise_floor=tuple(profile.amplitude_noise_floor),
        calibration_profile_name=profile.profile_name,
    )


def _format_c_float_array(values: list[float], cols: int = 8) -> str:
    rows: list[str] = []
    for i in range(0, len(values), cols):
        chunk = ", ".join(f"{_f32(v):.6f}f" for v in values[i : i + cols])
        rows.append(f"    {chunk}")
    return ",\n".join(rows)


def _format_c_u8_array(values: list[int], cols: int = 16) -> str:
    rows: list[str] = []
    for i in range(0, len(values), cols):
        chunk = ", ".join(f"{int(v) & 0xFF}U" for v in values[i : i + cols])
        rows.append(f"    {chunk}")
    return ",\n".join(rows)


def _sanitize_c_comment(text: str) -> str:
    return text.replace("*/", "* /").replace("\r", " ").replace("\n", " ").strip()


def render_firmware_config_header(profile: RoomCalibrationProfile) -> str:
    """Render a zero-warning C11 / ESP-IDF calibration header matching `csi_udp_sender.c`."""
    if not profile.verify_crc32():
        raise ValueError("Cannot export firmware header: calibration profile CRC32 is invalid.")

    active_count = profile.active_subcarrier_count
    rate_int = max(1, min(50, int(round(profile.sample_rate_hz))))
    grade_char = (profile.snr_grade[:1] or "D").upper()
    if grade_char not in {"A", "B", "C", "D"}:
        grade_char = "D"

    clutter_body = _format_c_float_array(profile.static_clutter_amplitude)
    noise_body = _format_c_float_array(profile.amplitude_noise_floor)
    mask_body = _format_c_u8_array(profile.active_subcarrier_mask)
    safe_name = _sanitize_c_comment(profile.profile_name)
    safe_room = _sanitize_c_comment(profile.room_label)
    safe_src = _sanitize_c_comment(profile.data_source.value)

    return f"""/*
 * Auto-generated by agent-csi-sense export-firmware-config
 * Profile: {safe_name} | Room: {safe_room} | Node: {profile.node_id}
 * Provenance: data_source={safe_src} | is_simulated_or_unverified={str(profile.is_simulated_or_unverified).lower()}
 * Non-clinical research prototype (clinical_grade=false).
 */

#ifndef CSI_CALIBRATION_CONFIG_H
#define CSI_CALIBRATION_CONFIG_H

#include <stddef.h>
#include <stdint.h>

#define CSI_CALIB_SCHEMA_VERSION                {CALIBRATION_SCHEMA_INT}U
#define CSI_CALIB_NODE_ID                       {profile.node_id}U
#define CSI_CALIB_SAMPLE_RATE_HZ_INT            {rate_int}U
#define CSI_CALIB_SAMPLE_RATE_HZ_F              ({float(profile.sample_rate_hz):.6f}f)
#define CSI_CALIB_N_SUBCARRIERS                 {profile.n_subcarriers}U
#define CSI_CALIB_ACTIVE_SUBCARRIER_COUNT       {active_count}U
#define CSI_CALIB_SNR_GRADE_CHAR                '{grade_char}'
#define CSI_CALIB_MEAN_SNR_DB                   ({float(profile.mean_snr_db):.6f}f)
#define CSI_CALIB_PRESENCE_THRESHOLD            ({float(profile.recommended_presence_threshold):.6f}f)
#define CSI_CALIB_PRESENCE_HYST_RATIO           ({float(profile.recommended_presence_hyst_ratio):.6f}f)
#define CSI_CALIB_MOTION_BURST_THRESHOLD        ({float(profile.recommended_motion_burst_threshold):.6f}f)
#define CSI_CALIB_FALL_ACCEL_THRESHOLD          ({float(profile.recommended_fall_accel_threshold):.6f}f)
#define CSI_CALIB_STILLNESS_MOTION_THRESHOLD    ({float(profile.recommended_stillness_motion_threshold):.6f}f)
#define CSI_CALIB_PROFILE_CRC32                 0x{profile.profile_crc32:08X}U

static const float CSI_CALIB_STATIC_CLUTTER_AMP[CSI_CALIB_N_SUBCARRIERS] = {{
{clutter_body}
}};

static const float CSI_CALIB_AMP_NOISE_FLOOR[CSI_CALIB_N_SUBCARRIERS] = {{
{noise_body}
}};

static const uint8_t CSI_CALIB_ACTIVE_SUBCARRIER_MASK[CSI_CALIB_N_SUBCARRIERS] = {{
{mask_body}
}};

typedef struct {{
    uint8_t schema_version;
    uint8_t node_id;
    uint16_t n_subcarriers;
    uint16_t active_subcarrier_count;
    float sample_rate_hz;
    float mean_snr_db;
    float presence_threshold;
    float presence_hyst_ratio;
    float motion_burst_threshold;
    float fall_accel_threshold;
    float stillness_motion_threshold;
    uint32_t profile_crc32;
    const float *static_clutter_amp;
    const float *amp_noise_floor;
    const uint8_t *active_subcarrier_mask;
}} csi_calibration_profile_t;

static inline void csi_calibration_load_default(csi_calibration_profile_t *out)
{{
    if (out == NULL) {{
        return;
    }}
    out->schema_version = (uint8_t)CSI_CALIB_SCHEMA_VERSION;
    out->node_id = (uint8_t)CSI_CALIB_NODE_ID;
    out->n_subcarriers = (uint16_t)CSI_CALIB_N_SUBCARRIERS;
    out->active_subcarrier_count = (uint16_t)CSI_CALIB_ACTIVE_SUBCARRIER_COUNT;
    out->sample_rate_hz = CSI_CALIB_SAMPLE_RATE_HZ_F;
    out->mean_snr_db = CSI_CALIB_MEAN_SNR_DB;
    out->presence_threshold = CSI_CALIB_PRESENCE_THRESHOLD;
    out->presence_hyst_ratio = CSI_CALIB_PRESENCE_HYST_RATIO;
    out->motion_burst_threshold = CSI_CALIB_MOTION_BURST_THRESHOLD;
    out->fall_accel_threshold = CSI_CALIB_FALL_ACCEL_THRESHOLD;
    out->stillness_motion_threshold = CSI_CALIB_STILLNESS_MOTION_THRESHOLD;
    out->profile_crc32 = CSI_CALIB_PROFILE_CRC32;
    out->static_clutter_amp = CSI_CALIB_STATIC_CLUTTER_AMP;
    out->amp_noise_floor = CSI_CALIB_AMP_NOISE_FLOOR;
    out->active_subcarrier_mask = CSI_CALIB_ACTIVE_SUBCARRIER_MASK;
}}

#endif /* CSI_CALIBRATION_CONFIG_H */
"""


def export_firmware_config_header(
    profile: RoomCalibrationProfile,
    output_path: Path | str,
) -> Path:
    """Write `csi_calibration_config.h` ready for ESP-IDF compilation."""
    header = render_firmware_config_header(profile)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(header, encoding="utf-8", newline="\n")
    return dest


def export_firmware_config_from_file(
    calibration_path: Path | str,
    output_path: Path | str,
) -> dict[str, Any]:
    """Load `calibration.json` and export a matching C11/ESP-IDF header."""
    profile = load_calibration_profile(calibration_path)
    dest = export_firmware_config_header(profile, output_path)
    return {
        "calibration_path": str(Path(calibration_path).resolve()),
        "header_path": str(dest.resolve()),
        "bytes_written": dest.stat().st_size,
        "node_id": profile.node_id,
        "n_subcarriers": profile.n_subcarriers,
        "active_subcarrier_count": profile.active_subcarrier_count,
        "snr_grade": profile.snr_grade,
        "profile_crc32": f"0x{profile.profile_crc32:08X}",
        "data_source": profile.data_source.value,
        "is_simulated_or_unverified": profile.is_simulated_or_unverified,
        "clinical_grade": False,
        "disclaimer": DEFAULT_DISCLAIMER,
    }


def is_finite_calibration_array(values: list[float]) -> bool:
    return all(math.isfinite(v) for v in values)
