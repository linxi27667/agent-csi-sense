"""Shared orchestration layer used by both the CLI and Stdio MCP server."""

from __future__ import annotations

import importlib.util
import os
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pydantic

from agent_csi_sense import __version__
from agent_csi_sense.calibration import (
    build_pipeline_config_from_calibration,
    load_calibration_profile,
)
from agent_csi_sense.detectors import PipelineConfig, SensingPipeline
from agent_csi_sense.models import DEFAULT_DISCLAIMER, DataSourceType
from agent_csi_sense.protocol import (
    ADR018_HEADER_SIZE,
    ESP32_CSI_MAGIC,
    FEATURE_STATE_SIZE,
    RUVIEW_FEATURE_STATE_MAGIC,
    SIBLING_PACKET_NAMES,
    decode_any_packet,
    write_binary_stream,
    write_csv,
    write_jsonl,
)
from agent_csi_sense.simulator import (
    AVAILABLE_SCENARIOS,
    SimulatorConfig,
    generate_synthetic_frames,
)
from agent_csi_sense.transports import ReplayFileSource


def run_doctor() -> dict[str, Any]:
    """Inspect runtime dependencies, optional serial availability, and protocol metadata."""
    pyserial_spec = importlib.util.find_spec("serial")
    serial_ports: list[str] = []
    if pyserial_spec is not None:
        try:
            from serial.tools import list_ports  # type: ignore[import-untyped]

            serial_ports = [p.device for p in list_ports.comports()]
        except Exception:
            serial_ports = []

    ruview_env = os.environ.get("AGENT_CSI_SENSE_RUVIEW_DIR", "").strip()
    ruview_ref = Path(ruview_env) if ruview_env else None
    ruview_present = bool(ruview_ref and ruview_ref.exists())
    return {
        "package": "agent-csi-sense",
        "version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "dependencies": {
            "numpy": np.__version__,
            "pydantic": pydantic.__version__,
            "pyserial_installed": pyserial_spec is not None,
        },
        "detected_serial_ports": serial_ports,
        "ruview_reference_clone_present": ruview_present,
        "ruview_reference_path": str(ruview_ref) if ruview_present else None,
        "protocol": {
            "adr018_magic": f"0x{ESP32_CSI_MAGIC:08X}",
            "adr018_header_bytes": ADR018_HEADER_SIZE,
            "adr081_magic": f"0x{RUVIEW_FEATURE_STATE_MAGIC:08X}",
            "adr081_size_bytes": FEATURE_STATE_SIZE,
            "sibling_magics": {f"0x{k:08X}": v for k, v in SIBLING_PACKET_NAMES.items()},
        },
        "available_scenarios": list(AVAILABLE_SCENARIOS),
        "data_source_policy": {
            "allowed_tags": [m.value for m in DataSourceType],
            "default_clinical_grade": False,
            "default_validation_status": "unvalidated_prototype",
        },
        "disclaimer": DEFAULT_DISCLAIMER,
    }


def simulate_to_file(
    output_path: Path | str,
    *,
    scenario: str = "eldercare_demo",
    sample_rate_hz: float = 20.0,
    duration_s: float | None = None,
    n_subcarriers: int = 56,
    n_antennas: int = 1,
    node_id: int = 1,
    breathing_bpm: float = 15.0,
    heart_rate_bpm: float = 72.0,
    seed: int = 42,
    inject_spikes: bool = False,
    output_format: str | None = None,
) -> dict[str, Any]:
    """Generate deterministic synthetic CSI frames and write them to disk."""
    cfg = SimulatorConfig(
        scenario=scenario,
        sample_rate_hz=sample_rate_hz,
        duration_s=duration_s,
        n_subcarriers=n_subcarriers,
        n_antennas=n_antennas,
        node_id=node_id,
        breathing_bpm=breathing_bpm,
        heart_rate_bpm=heart_rate_bpm,
        seed=seed,
        inject_spikes=inject_spikes,
    )
    frames = generate_synthetic_frames(cfg)
    dest = Path(output_path)
    fmt = (output_format or dest.suffix.lstrip(".") or "jsonl").lower()
    if fmt in {"jsonl", "ndjson"}:
        written = write_jsonl(dest, frames)
    elif fmt == "csv":
        written = write_csv(dest, frames)
    elif fmt in {"bin", "adr018", "csi"}:
        written = write_binary_stream(dest, frames)
    else:
        raise ValueError(f"Unsupported output format '{fmt}' (expected jsonl, csv, or bin)")

    duration_actual = round(frames[-1].timestamp_s - frames[0].timestamp_s, 3) if len(frames) > 1 else 0.0
    return {
        "output_path": str(dest.resolve()),
        "format": fmt,
        "scenario": scenario,
        "frames_written": written,
        "duration_s": duration_actual,
        "sample_rate_hz": sample_rate_hz,
        "n_subcarriers": n_subcarriers,
        "n_antennas": n_antennas,
        "seed": seed,
        "data_source": DataSourceType.SYNTHETIC.value,
        "is_simulated_or_unverified": True,
        "clinical_grade": False,
        "disclaimer": DEFAULT_DISCLAIMER,
    }


def analyze_file(
    input_path: Path | str,
    *,
    sample_rate_hz: float = 20.0,
    declared_source: str | None = None,
    presence_threshold: float = 0.0,
    include_timeline: bool = False,
    timeline_stride: int = 10,
    pipeline_config: PipelineConfig | None = None,
    calibration_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run the full sensing pipeline on an offline CSI capture or synthetic file."""
    source = ReplayFileSource(
        input_path,
        sample_rate_hz=sample_rate_hz,
        declared_source=declared_source,
    )
    frames = list(source.iter_frames())
    if not frames:
        raise ValueError(f"No valid CSI frames found in {input_path}")

    cal_profile = load_calibration_profile(calibration_path) if calibration_path is not None else None
    base_cfg = pipeline_config or PipelineConfig(
        sample_rate_hz=sample_rate_hz,
        presence_threshold=presence_threshold,
    )
    cfg = (
        build_pipeline_config_from_calibration(
            cal_profile,
            base_cfg,
            override_presence_threshold=presence_threshold,
        )
        if cal_profile is not None
        else base_cfg
    )
    pipeline = SensingPipeline(cfg)
    report = pipeline.analyze_frames(
        frames,
        include_timeline=include_timeline,
        timeline_stride=timeline_stride,
    )
    result = report.model_dump(mode="json")
    result["skipped_sibling_packets"] = len(source.skipped_packets)
    if cal_profile is not None:
        result["calibration_applied"] = True
        result["calibration_profile"] = {
            "profile_name": cal_profile.profile_name,
            "room_label": cal_profile.room_label,
            "snr_grade": cal_profile.snr_grade,
            "mean_snr_db": cal_profile.mean_snr_db,
            "recommended_presence_threshold": cal_profile.recommended_presence_threshold,
            "recommended_fall_accel_threshold": cal_profile.recommended_fall_accel_threshold,
            "profile_crc32": f"0x{cal_profile.profile_crc32:08X}",
        }
    return result


def detect_events_in_file(
    input_path: Path | str,
    *,
    sample_rate_hz: float = 20.0,
    declared_source: str | None = None,
    presence_threshold: float = 0.0,
    min_severity: str = "info",
    inactivity_alert_s: float = 0.0,
    calibration_path: Path | str | None = None,
) -> dict[str, Any]:
    """Extract timestamped events for Esp32_Yinling_Care integration."""
    rank = {"info": 0, "warning": 1, "critical": 2}
    if min_severity not in rank:
        raise ValueError(f"Invalid min_severity '{min_severity}' (expected info, warning, critical)")

    cfg = PipelineConfig(
        sample_rate_hz=sample_rate_hz,
        presence_threshold=presence_threshold,
        inactivity_alert_s=inactivity_alert_s,
    )
    report = analyze_file(
        input_path,
        sample_rate_hz=sample_rate_hz,
        declared_source=declared_source,
        presence_threshold=presence_threshold,
        include_timeline=False,
        pipeline_config=cfg,
        calibration_path=calibration_path,
    )
    threshold_rank = rank[min_severity]
    filtered = [e for e in report["events"] if rank[e["severity"]] >= threshold_rank]
    counts: dict[str, int] = {}
    for ev in filtered:
        counts[ev["event_type"]] = counts.get(ev["event_type"], 0) + 1

    out: dict[str, Any] = {
        "input_path": str(Path(input_path).resolve()),
        "data_source": report["data_source"],
        "is_simulated_or_unverified": report["is_simulated_or_unverified"],
        "clinical_grade": False,
        "validation_status": "unvalidated_prototype",
        "disclaimer": DEFAULT_DISCLAIMER,
        "frame_count": report["frame_count"],
        "duration_s": report["duration_s"],
        "event_count": len(filtered),
        "event_type_counts": counts,
        "events": filtered,
    }
    if "calibration_profile" in report:
        out["calibration_applied"] = True
        out["calibration_profile"] = report["calibration_profile"]
    return out


def decode_hex_frame(hex_payload: str, *, declared_source: str | None = None) -> dict[str, Any]:
    """Decode a hex-encoded ADR-018 / ADR-081 / sibling RuView packet."""
    clean = "".join(hex_payload.split())
    if clean.lower().startswith("0x"):
        clean = clean[2:]
    raw = bytes.fromhex(clean)
    source = (
        DataSourceType(declared_source)
        if declared_source in {m.value for m in DataSourceType}
        else DataSourceType.REPLAY_UNKNOWN
    )
    decoded = decode_any_packet(raw, data_source=source)
    decoded["clinical_grade"] = False
    decoded["disclaimer"] = DEFAULT_DISCLAIMER
    return decoded
