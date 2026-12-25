"""Core domain models with strict data-source provenance tracking."""

from __future__ import annotations

from enum import IntEnum, StrEnum
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, model_validator

DEFAULT_DISCLAIMER = (
    "Non-clinical research prototype inspired by ruvnet/RuView (MIT). "
    "Do not use for medical diagnosis or as a sole emergency-alert trigger "
    "without paired ground-truth hardware validation."
)


class DataSourceType(StrEnum):
    """Explicit origin classification for every CSI frame and sensing output."""

    REAL_HARDWARE = "real_hardware"
    SYNTHETIC = "synthetic"
    REPLAY_SYNTHETIC = "replay_synthetic"
    REPLAY_HARDWARE = "replay_hardware"
    REPLAY_UNKNOWN = "replay_unknown"

    @property
    def is_simulated_or_unverified(self) -> bool:
        return self != DataSourceType.REAL_HARDWARE


def replay_source_for(raw_source: str | None) -> DataSourceType:
    """Map an offline file's declared source string to an honest replay tag."""
    if not raw_source:
        return DataSourceType.REPLAY_UNKNOWN
    norm = raw_source.strip().lower()
    if norm in {DataSourceType.SYNTHETIC.value, DataSourceType.REPLAY_SYNTHETIC.value}:
        return DataSourceType.REPLAY_SYNTHETIC
    if norm in {DataSourceType.REAL_HARDWARE.value, DataSourceType.REPLAY_HARDWARE.value}:
        return DataSourceType.REPLAY_HARDWARE
    return DataSourceType.REPLAY_UNKNOWN


class PpduType(IntEnum):
    """ADR-110 PPDU type stored in ADR-018 header byte 18."""

    HT_LEGACY = 0
    HE_SU = 1
    HE_MU = 2
    HE_TB = 3
    UNKNOWN = 0xFF

    @classmethod
    def from_byte(cls, value: int) -> PpduType:
        for member in (cls.HT_LEGACY, cls.HE_SU, cls.HE_MU, cls.HE_TB):
            if member.value == value:
                return member
        return cls.UNKNOWN

    @property
    def is_he(self) -> bool:
        return self in {PpduType.HE_SU, PpduType.HE_MU, PpduType.HE_TB}


class Adr018Flags(BaseModel):
    """ADR-110 flag bits stored in ADR-018 header byte 19."""

    bw40: bool = False
    stbc: bool = False
    ldpc: bool = False
    ieee802154_sync_valid: bool = False
    first_word_sanitized: bool = False

    @classmethod
    def from_byte(cls, value: int) -> Adr018Flags:
        return cls(
            bw40=bool(value & 0x01),
            stbc=bool(value & 0x04),
            ldpc=bool(value & 0x08),
            ieee802154_sync_valid=bool(value & 0x10),
            first_word_sanitized=bool(value & 0x20),
        )

    def to_byte(self) -> int:
        out = 0
        if self.bw40:
            out |= 0x01
        if self.stbc:
            out |= 0x04
        if self.ldpc:
            out |= 0x08
        if self.ieee802154_sync_valid:
            out |= 0x10
        if self.first_word_sanitized:
            out |= 0x20
        return out


class CsiFrame(BaseModel):
    """Parsed Wi-Fi CSI frame compatible with ESP32 ADR-018 / ADR-110."""

    timestamp_s: float = 0.0
    node_id: int = Field(default=1, ge=0, le=255)
    seq: int = Field(default=0, ge=0, le=0xFFFFFFFF)
    n_antennas: int = Field(default=1, ge=1, le=4)
    n_subcarriers: int = Field(ge=1, le=1024)
    channel_freq_mhz: int = Field(default=2437, ge=0, le=0xFFFFFFFF)
    rssi_dbm: int = Field(default=-50, ge=-128, le=127)
    noise_floor_dbm: int = Field(default=-92, ge=-128, le=127)
    ppdu_type: PpduType = PpduType.HT_LEGACY
    flags: Adr018Flags = Field(default_factory=Adr018Flags)
    i_values: list[int]
    q_values: list[int]
    data_source: DataSourceType = DataSourceType.REPLAY_UNKNOWN
    scenario_label: str | None = None

    @model_validator(mode="after")
    def _validate_iq_lengths(self) -> CsiFrame:
        expected = self.n_antennas * self.n_subcarriers
        if expected > 1024:
            raise ValueError(f"Total I/Q pairs {expected} exceeds ADR-018 max 1024")
        if len(self.i_values) != expected or len(self.q_values) != expected:
            raise ValueError(
                f"Expected {expected} I/Q values, got len(I)={len(self.i_values)}, len(Q)={len(self.q_values)}"
            )
        for idx, (iv, qv) in enumerate(zip(self.i_values, self.q_values, strict=True)):
            if not (-128 <= iv <= 127) or not (-128 <= qv <= 127):
                raise ValueError(f"I/Q value at index {idx} out of int8 range: ({iv}, {qv})")
        return self

    @property
    def is_simulated_or_unverified(self) -> bool:
        return self.data_source.is_simulated_or_unverified

    @property
    def bandwidth_mhz(self) -> int:
        if self.ppdu_type.is_he:
            return 40 if (self.flags.bw40 or self.n_subcarriers > 256) else 20
        return 20 if self.n_subcarriers <= 64 else 40

    def to_amplitude_phase(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(amplitudes, phases)` shaped `(n_antennas, n_subcarriers)`."""
        i_arr = np.asarray(self.i_values, dtype=np.float64).reshape(
            self.n_antennas, self.n_subcarriers
        )
        q_arr = np.asarray(self.q_values, dtype=np.float64).reshape(
            self.n_antennas, self.n_subcarriers
        )
        amp = np.hypot(i_arr, q_arr)
        phase = np.arctan2(q_arr, i_arr)
        return amp, phase

    def mean_amplitude(self) -> float:
        amp, _ = self.to_amplitude_phase()
        return float(np.mean(amp))


class VitalStatus(StrEnum):
    """Quality/confidence bucket for vital-sign estimates."""

    VALID = "valid"
    DEGRADED = "degraded"
    UNRELIABLE = "unreliable"
    UNAVAILABLE = "unavailable"


class VitalEstimate(BaseModel):
    """Respiratory or cardiac rate estimate with explicit provenance."""

    value_bpm: float = 0.0
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    status: VitalStatus = VitalStatus.UNAVAILABLE
    data_source: DataSourceType = DataSourceType.REPLAY_UNKNOWN
    is_simulated_or_unverified: bool = True
    clinical_grade: bool = False
    validation_status: str = "unvalidated_prototype"

    @classmethod
    def unavailable(cls, data_source: DataSourceType) -> VitalEstimate:
        return cls(
            value_bpm=0.0,
            confidence=0.0,
            status=VitalStatus.UNAVAILABLE,
            data_source=data_source,
            is_simulated_or_unverified=data_source.is_simulated_or_unverified,
        )


class EventSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class SensingEvent(BaseModel):
    """Structured event suitable for Esp32_Yinling_Care / MQTT / Xiaozhi AI."""

    event_id: str
    timestamp_s: float
    node_id: int
    event_type: str
    severity: EventSeverity
    confidence: float = Field(ge=0.0, le=1.0)
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    data_source: DataSourceType
    is_simulated_or_unverified: bool
    clinical_grade: bool = False
    validation_status: str = "unvalidated_prototype"


class FeatureStatePacket(BaseModel):
    """ADR-081 compact 60-byte on-wire feature state packet (`0xC5110006`)."""

    node_id: int = Field(ge=0, le=255)
    mode: int = Field(default=0, ge=0, le=255)
    seq: int = Field(default=0, ge=0, le=65535)
    ts_us: int = Field(default=0, ge=0)
    motion_score: float = 0.0
    presence_score: float = 0.0
    respiration_bpm: float = 0.0
    respiration_conf: float = 0.0
    heartbeat_bpm: float = 0.0
    heartbeat_conf: float = 0.0
    anomaly_score: float = 0.0
    env_shift_score: float = 0.0
    node_coherence: float = 0.0
    quality_flags: int = Field(default=0, ge=0, le=65535)
    reserved: int = Field(default=0, ge=0, le=65535)
    crc32: int = Field(default=0, ge=0, le=0xFFFFFFFF)
    crc_valid: bool = True
    data_source: DataSourceType = DataSourceType.REPLAY_UNKNOWN
    is_simulated_or_unverified: bool = True


class FrameSnapshot(BaseModel):
    """Per-frame sensing state emitted by `SensingPipeline.process_frame()`."""

    timestamp_s: float
    seq: int
    node_id: int
    presence_detected: bool
    presence_score: float
    presence_threshold: float
    motion_energy: float
    phase_acceleration: float
    fall_detected: bool
    breathing: VitalEstimate
    heart_rate: VitalEstimate
    outliers_replaced: int = 0
    scenario_label: str | None = None
    data_source: DataSourceType
    is_simulated_or_unverified: bool


class AnalysisReport(BaseModel):
    """Top-level report returned by CLI/MCP analysis commands."""

    schema_version: str = "1.0.0"
    data_source: DataSourceType
    is_simulated_or_unverified: bool
    clinical_grade: bool = False
    validation_status: str = "unvalidated_prototype"
    disclaimer: str = DEFAULT_DISCLAIMER
    frame_count: int
    dropped_frames: int = 0
    duration_s: float
    estimated_sample_rate_hz: float
    n_subcarriers: int
    selected_subcarriers: list[int]
    presence_ratio: float
    motion_energy_mean: float
    motion_energy_peak: float
    phase_accel_peak: float
    fall_event_count: int
    breathing_estimate: VitalEstimate
    heart_rate_estimate: VitalEstimate
    breathing_median_bpm: float | None = None
    heart_rate_median_bpm: float | None = None
    total_outliers_replaced: int = 0
    events: list[SensingEvent] = Field(default_factory=list)
    scenario_breakdown: dict[str, int] = Field(default_factory=dict)
    timeline: list[FrameSnapshot] = Field(default_factory=list)
