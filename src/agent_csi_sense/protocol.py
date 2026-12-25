"""Wire protocol codecs (RuView ADR-018/110/081) plus JSONL and CSV I/O."""

from __future__ import annotations

import ast
import csv
import json
import struct
import zlib
from pathlib import Path
from typing import Any

from agent_csi_sense.models import (
    Adr018Flags,
    CsiFrame,
    DataSourceType,
    FeatureStatePacket,
    PpduType,
    replay_source_for,
)

# ADR-018 ESP32 raw CSI binary frame magic (little-endian uint32).
ESP32_CSI_MAGIC = 0xC5110001

# Sibling RuView packets multiplexed on the same UDP port.
RUVIEW_VITALS_MAGIC = 0xC5110002
RUVIEW_FEATURE_MAGIC = 0xC5110003
RUVIEW_FUSED_VITALS_MAGIC = 0xC5110004
RUVIEW_COMPRESSED_CSI_MAGIC = 0xC5110005
RUVIEW_FEATURE_STATE_MAGIC = 0xC5110006
RUVIEW_TEMPORAL_MAGIC = 0xC5110007

SIBLING_PACKET_NAMES: dict[int, str] = {
    RUVIEW_VITALS_MAGIC: "ADR-039 edge vitals",
    RUVIEW_FEATURE_MAGIC: "ADR-069 feature vector",
    RUVIEW_FUSED_VITALS_MAGIC: "ADR-063 fused vitals",
    RUVIEW_COMPRESSED_CSI_MAGIC: "ADR-039 compressed CSI",
    RUVIEW_FEATURE_STATE_MAGIC: "ADR-081 feature state",
    RUVIEW_TEMPORAL_MAGIC: "ADR-095 temporal classification",
}

ADR018_HEADER_STRUCT = struct.Struct("<IBBHIIbbBB")
ADR018_HEADER_SIZE = ADR018_HEADER_STRUCT.size  # 20 bytes
MAX_ANTENNAS = 4
MAX_IQ_PAIRS = 1024

FEATURE_STATE_STRUCT = struct.Struct("<IBBHQfffffffffHHI")
FEATURE_STATE_SIZE = FEATURE_STATE_STRUCT.size  # 60 bytes

# ADR-081 quality flag bit definitions.
QFLAG_PRESENCE_VALID = 1 << 0
QFLAG_RESPIRATION_VALID = 1 << 1
QFLAG_HEARTBEAT_VALID = 1 << 2
QFLAG_ANOMALY_TRIGGERED = 1 << 3
QFLAG_ENV_SHIFT_DETECTED = 1 << 4
QFLAG_DEGRADED_MODE = 1 << 5
QFLAG_CALIBRATING = 1 << 6
QFLAG_RECOMMEND_RECAL = 1 << 7

JSONL_CSV_FIELDS = [
    "timestamp_s",
    "node_id",
    "seq",
    "n_antennas",
    "n_subcarriers",
    "channel_freq_mhz",
    "rssi_dbm",
    "noise_floor_dbm",
    "ppdu_type",
    "flags",
    "data_source",
    "scenario_label",
    "iq_pairs",
]


class ProtocolError(ValueError):
    """Base exception for CSI wire-protocol parsing errors."""


class InsufficientDataError(ProtocolError):
    def __init__(self, needed: int, got: int) -> None:
        super().__init__(f"Insufficient data: needed {needed} bytes, got {got}")
        self.needed = needed
        self.got = got


class NonCsiPacketError(ProtocolError):
    def __init__(self, magic: int, kind: str) -> None:
        super().__init__(f"Non-CSI sibling packet 0x{magic:08X} ({kind})")
        self.magic = magic
        self.kind = kind


class InvalidMagicError(ProtocolError):
    def __init__(self, expected: int, got: int) -> None:
        super().__init__(f"Invalid magic: expected 0x{expected:08X}, got 0x{got:08X}")
        self.expected = expected
        self.got = got


class InvalidFrameError(ProtocolError):
    """Raised when header bounds or checksum fields are invalid."""


def sibling_packet_name(magic: int) -> str | None:
    return SIBLING_PACKET_NAMES.get(magic)


def ieee_crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def encode_adr018_frame(frame: CsiFrame) -> bytes:
    """Serialize a `CsiFrame` to ADR-018 / ADR-110 little-endian wire bytes."""
    header = ADR018_HEADER_STRUCT.pack(
        ESP32_CSI_MAGIC,
        frame.node_id,
        frame.n_antennas,
        frame.n_subcarriers,
        frame.channel_freq_mhz,
        frame.seq,
        frame.rssi_dbm,
        frame.noise_floor_dbm,
        int(frame.ppdu_type),
        frame.flags.to_byte(),
    )
    payload = bytearray(len(frame.i_values) * 2)
    for idx, (iv, qv) in enumerate(zip(frame.i_values, frame.q_values, strict=True)):
        payload[idx * 2] = iv & 0xFF
        payload[idx * 2 + 1] = qv & 0xFF
    return header + bytes(payload)


def parse_adr018_frame(
    data: bytes | bytearray | memoryview,
    *,
    timestamp_s: float = 0.0,
    data_source: DataSourceType = DataSourceType.REPLAY_UNKNOWN,
) -> tuple[CsiFrame, int]:
    """Parse one ADR-018 / ADR-110 binary frame and return `(frame, bytes_consumed)`."""
    buf = memoryview(data)
    if len(buf) >= 4:
        magic_peek = struct.unpack_from("<I", buf, 0)[0]
        kind = sibling_packet_name(magic_peek)
        if kind is not None:
            raise NonCsiPacketError(magic_peek, kind)

    if len(buf) < ADR018_HEADER_SIZE:
        raise InsufficientDataError(ADR018_HEADER_SIZE, len(buf))

    (
        magic,
        node_id,
        n_antennas,
        n_subcarriers,
        channel_freq_mhz,
        seq,
        rssi_dbm,
        noise_floor_dbm,
        ppdu_byte,
        flags_byte,
    ) = ADR018_HEADER_STRUCT.unpack_from(buf, 0)

    if magic != ESP32_CSI_MAGIC:
        raise InvalidMagicError(ESP32_CSI_MAGIC, magic)
    if n_antennas == 0 or n_antennas > MAX_ANTENNAS:
        raise InvalidFrameError(f"Invalid antenna count {n_antennas} (expected 1..{MAX_ANTENNAS})")

    max_sc = MAX_IQ_PAIRS // n_antennas
    if n_subcarriers == 0 or n_subcarriers > max_sc:
        raise InvalidFrameError(
            f"Invalid subcarrier count {n_subcarriers} for {n_antennas} antenna(s) (max {max_sc})"
        )

    iq_pairs = n_antennas * n_subcarriers
    total_size = ADR018_HEADER_SIZE + iq_pairs * 2
    if len(buf) < total_size:
        raise InsufficientDataError(total_size, len(buf))

    raw_iq = struct.unpack_from(f"<{iq_pairs * 2}b", buf, ADR018_HEADER_SIZE)
    i_values = list(raw_iq[0::2])
    q_values = list(raw_iq[1::2])

    frame = CsiFrame(
        timestamp_s=timestamp_s,
        node_id=node_id,
        seq=seq,
        n_antennas=n_antennas,
        n_subcarriers=n_subcarriers,
        channel_freq_mhz=channel_freq_mhz,
        rssi_dbm=rssi_dbm,
        noise_floor_dbm=noise_floor_dbm,
        ppdu_type=PpduType.from_byte(ppdu_byte),
        flags=Adr018Flags.from_byte(flags_byte),
        i_values=i_values,
        q_values=q_values,
        data_source=data_source,
    )
    return frame, total_size


def parse_adr018_stream(
    data: bytes,
    *,
    sample_rate_hz: float = 20.0,
    start_timestamp_s: float = 0.0,
    data_source: DataSourceType = DataSourceType.REPLAY_UNKNOWN,
) -> tuple[list[CsiFrame], list[dict[str, Any]], int]:
    """Scan a byte stream for ADR-018 frames, resyncing across noise and sibling packets."""
    frames: list[CsiFrame] = []
    skipped_packets: list[dict[str, Any]] = []
    offset = 0
    dt = 1.0 / sample_rate_hz if sample_rate_hz > 0 else 0.05
    total = len(data)
    csi_magic_bytes = struct.pack("<I", ESP32_CSI_MAGIC)

    while offset < total:
        remaining = data[offset:]
        try:
            frame, consumed = parse_adr018_frame(
                remaining,
                timestamp_s=start_timestamp_s + len(frames) * dt,
                data_source=data_source,
            )
            frames.append(frame)
            offset += consumed
            continue
        except NonCsiPacketError as exc:
            skipped_packets.append(
                {
                    "offset": offset,
                    "magic": f"0x{exc.magic:08X}",
                    "kind": exc.kind,
                }
            )
            # Advance cleanly over known 60-byte ADR-081 packets when possible.
            if exc.magic == RUVIEW_FEATURE_STATE_MAGIC and len(remaining) >= FEATURE_STATE_SIZE:
                offset += FEATURE_STATE_SIZE
                continue
            offset += 4
        except ProtocolError:
            offset += 1

        next_pos = data.find(csi_magic_bytes, offset)
        if next_pos == -1:
            # Check if any sibling packet starts after offset so we still report it.
            found_sibling = False
            for sib_magic in SIBLING_PACKET_NAMES:
                sib_pos = data.find(struct.pack("<I", sib_magic), offset)
                if sib_pos != -1:
                    offset = sib_pos
                    found_sibling = True
                    break
            if not found_sibling:
                offset = total
        else:
            offset = next_pos

    return frames, skipped_packets, offset


def encode_feature_state(pkt: FeatureStatePacket) -> bytes:
    """Serialize an ADR-081 `FeatureStatePacket` into 60 wire bytes with IEEE CRC32."""
    body = FEATURE_STATE_STRUCT.pack(
        RUVIEW_FEATURE_STATE_MAGIC,
        pkt.node_id,
        pkt.mode,
        pkt.seq,
        pkt.ts_us,
        pkt.motion_score,
        pkt.presence_score,
        pkt.respiration_bpm,
        pkt.respiration_conf,
        pkt.heartbeat_bpm,
        pkt.heartbeat_conf,
        pkt.anomaly_score,
        pkt.env_shift_score,
        pkt.node_coherence,
        pkt.quality_flags,
        pkt.reserved,
        0,
    )[:56]
    crc = ieee_crc32(body)
    return body + struct.pack("<I", crc)


def decode_feature_state(
    data: bytes | bytearray | memoryview,
    *,
    data_source: DataSourceType = DataSourceType.REPLAY_UNKNOWN,
) -> FeatureStatePacket:
    """Parse and CRC-verify a 60-byte ADR-081 `rv_feature_state_t` packet."""
    buf = bytes(data)
    if len(buf) < FEATURE_STATE_SIZE:
        raise InsufficientDataError(FEATURE_STATE_SIZE, len(buf))
    unpacked = FEATURE_STATE_STRUCT.unpack_from(buf, 0)
    magic = unpacked[0]
    if magic != RUVIEW_FEATURE_STATE_MAGIC:
        raise InvalidMagicError(RUVIEW_FEATURE_STATE_MAGIC, magic)
    computed_crc = ieee_crc32(buf[:56])
    wire_crc = unpacked[16]
    return FeatureStatePacket(
        node_id=unpacked[1],
        mode=unpacked[2],
        seq=unpacked[3],
        ts_us=unpacked[4],
        motion_score=unpacked[5],
        presence_score=unpacked[6],
        respiration_bpm=unpacked[7],
        respiration_conf=unpacked[8],
        heartbeat_bpm=unpacked[9],
        heartbeat_conf=unpacked[10],
        anomaly_score=unpacked[11],
        env_shift_score=unpacked[12],
        node_coherence=unpacked[13],
        quality_flags=unpacked[14],
        reserved=unpacked[15],
        crc32=wire_crc,
        crc_valid=(computed_crc == wire_crc),
        data_source=data_source,
        is_simulated_or_unverified=data_source.is_simulated_or_unverified,
    )


def decode_any_packet(
    data: bytes,
    *,
    data_source: DataSourceType = DataSourceType.REPLAY_UNKNOWN,
) -> dict[str, Any]:
    """Decode an arbitrary hex/binary RuView packet for diagnostics and MCP tooling."""
    if len(data) < 4:
        raise InsufficientDataError(4, len(data))
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic == ESP32_CSI_MAGIC:
        frame, consumed = parse_adr018_frame(data, data_source=data_source)
        amp, phase = frame.to_amplitude_phase()
        return {
            "packet_type": "adr018_csi_frame",
            "magic": f"0x{magic:08X}",
            "bytes_consumed": consumed,
            "node_id": frame.node_id,
            "seq": frame.seq,
            "n_antennas": frame.n_antennas,
            "n_subcarriers": frame.n_subcarriers,
            "bandwidth_mhz": frame.bandwidth_mhz,
            "channel_freq_mhz": frame.channel_freq_mhz,
            "rssi_dbm": frame.rssi_dbm,
            "noise_floor_dbm": frame.noise_floor_dbm,
            "ppdu_type": frame.ppdu_type.name,
            "flags": frame.flags.model_dump(),
            "mean_amplitude": round(float(amp.mean()), 4),
            "phase_min_rad": round(float(phase.min()), 4),
            "phase_max_rad": round(float(phase.max()), 4),
            "data_source": frame.data_source.value,
            "is_simulated_or_unverified": frame.is_simulated_or_unverified,
        }
    if magic == RUVIEW_FEATURE_STATE_MAGIC:
        pkt = decode_feature_state(data, data_source=data_source)
        return {
            "packet_type": "adr081_feature_state",
            "magic": f"0x{magic:08X}",
            "bytes_consumed": FEATURE_STATE_SIZE,
            **pkt.model_dump(mode="json"),
        }
    kind = sibling_packet_name(magic)
    if kind is not None:
        return {
            "packet_type": "ruview_sibling_packet",
            "magic": f"0x{magic:08X}",
            "kind": kind,
            "length_bytes": len(data),
            "data_source": data_source.value,
            "is_simulated_or_unverified": data_source.is_simulated_or_unverified,
        }
    raise InvalidMagicError(ESP32_CSI_MAGIC, magic)


def frame_to_json_record(frame: CsiFrame) -> dict[str, Any]:
    return {
        "timestamp_s": round(frame.timestamp_s, 6),
        "node_id": frame.node_id,
        "seq": frame.seq,
        "n_antennas": frame.n_antennas,
        "n_subcarriers": frame.n_subcarriers,
        "channel_freq_mhz": frame.channel_freq_mhz,
        "rssi_dbm": frame.rssi_dbm,
        "noise_floor_dbm": frame.noise_floor_dbm,
        "ppdu_type": int(frame.ppdu_type),
        "flags": frame.flags.to_byte(),
        "i_values": frame.i_values,
        "q_values": frame.q_values,
        "data_source": frame.data_source.value,
        "scenario_label": frame.scenario_label,
    }


def frame_from_json_record(record: dict[str, Any], *, is_replay: bool = True) -> CsiFrame:
    raw_source = record.get("data_source")
    source = replay_source_for(raw_source) if is_replay else DataSourceType(raw_source or "replay_unknown")
    flags_raw = record.get("flags", 0)
    flags = Adr018Flags.from_byte(flags_raw) if isinstance(flags_raw, int) else Adr018Flags(**flags_raw)
    ppdu_raw = record.get("ppdu_type", 0)
    ppdu = PpduType.from_byte(int(ppdu_raw)) if isinstance(ppdu_raw, int) else PpduType[ppdu_raw]
    return CsiFrame(
        timestamp_s=float(record.get("timestamp_s", 0.0)),
        node_id=int(record.get("node_id", 1)),
        seq=int(record.get("seq", 0)),
        n_antennas=int(record.get("n_antennas", 1)),
        n_subcarriers=int(record["n_subcarriers"]),
        channel_freq_mhz=int(record.get("channel_freq_mhz", 2437)),
        rssi_dbm=int(record.get("rssi_dbm", -50)),
        noise_floor_dbm=int(record.get("noise_floor_dbm", -92)),
        ppdu_type=ppdu,
        flags=flags,
        i_values=[int(x) for x in record["i_values"]],
        q_values=[int(x) for x in record["q_values"]],
        data_source=source,
        scenario_label=record.get("scenario_label"),
    )


def write_jsonl(path: Path | str, frames: list[CsiFrame]) -> int:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="\n") as fh:
        for frame in frames:
            fh.write(json.dumps(frame_to_json_record(frame), separators=(",", ":")) + "\n")
    return len(frames)


def read_jsonl(path: Path | str) -> list[CsiFrame]:
    src = Path(path)
    frames: list[CsiFrame] = []
    with src.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise InvalidFrameError(f"Invalid JSONL at line {line_no}: {exc}") from exc
            frames.append(frame_from_json_record(record, is_replay=True))
    return frames


def write_csv(path: Path | str, frames: list[CsiFrame]) -> int:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=JSONL_CSV_FIELDS)
        writer.writeheader()
        for frame in frames:
            iq_pairs = ";".join(
                f"{iv}:{qv}" for iv, qv in zip(frame.i_values, frame.q_values, strict=True)
            )
            writer.writerow(
                {
                    "timestamp_s": f"{frame.timestamp_s:.6f}",
                    "node_id": frame.node_id,
                    "seq": frame.seq,
                    "n_antennas": frame.n_antennas,
                    "n_subcarriers": frame.n_subcarriers,
                    "channel_freq_mhz": frame.channel_freq_mhz,
                    "rssi_dbm": frame.rssi_dbm,
                    "noise_floor_dbm": frame.noise_floor_dbm,
                    "ppdu_type": int(frame.ppdu_type),
                    "flags": frame.flags.to_byte(),
                    "data_source": frame.data_source.value,
                    "scenario_label": frame.scenario_label or "",
                    "iq_pairs": iq_pairs,
                }
            )
    return len(frames)


def parse_esp_csi_csv_line(
    line: str,
    *,
    sample_rate_hz: float = 20.0,
    data_source: DataSourceType = DataSourceType.REPLAY_UNKNOWN,
) -> CsiFrame | None:
    """Parse an Espressif `esp-csi` `CSI_DATA,...` line if matched."""
    stripped = line.strip()
    if not stripped.startswith("CSI_DATA,"):
        return None
    bracket_start = stripped.find("[")
    bracket_end = stripped.rfind("]")
    if bracket_start == -1 or bracket_end <= bracket_start:
        raise InvalidFrameError("Malformed CSI_DATA line: missing [I,Q,...] payload")
    prefix = next(csv.reader([stripped[:bracket_start]]))
    # Standard Espressif format: CSI_DATA,type/seq,mac,rssi,...
    seq = 0
    rssi = -50
    noise_floor = -92
    channel_mhz = 2437
    if len(prefix) > 1 and prefix[1].isdigit():
        seq = int(prefix[1])
    if len(prefix) > 3:
        try:
            rssi = int(prefix[3])
        except ValueError:
            rssi = -50
    if len(prefix) > 13:
        try:
            noise_floor = int(prefix[13])
        except ValueError:
            noise_floor = -92
    if len(prefix) > 15:
        try:
            ch = int(prefix[15])
            if 1 <= ch <= 13:
                channel_mhz = 2412 + (ch - 1) * 5
        except ValueError:
            pass
    raw_list = ast.literal_eval(stripped[bracket_start : bracket_end + 1])
    if not isinstance(raw_list, list) or len(raw_list) < 2 or len(raw_list) % 2 != 0:
        raise InvalidFrameError("CSI_DATA payload must be an even-length integer list")
    # Clamp carefully into int8 range.
    i_vals = [max(-128, min(127, int(x))) for x in raw_list[0::2]]
    q_vals = [max(-128, min(127, int(x))) for x in raw_list[1::2]]
    dt = 1.0 / sample_rate_hz if sample_rate_hz > 0 else 0.05
    return CsiFrame(
        timestamp_s=seq * dt,
        node_id=1,
        seq=seq,
        n_antennas=1,
        n_subcarriers=len(i_vals),
        channel_freq_mhz=channel_mhz,
        rssi_dbm=max(-128, min(127, rssi)),
        noise_floor_dbm=max(-128, min(127, noise_floor)),
        i_values=i_vals,
        q_values=q_vals,
        data_source=data_source,
    )


def read_csv(path: Path | str, *, sample_rate_hz: float = 20.0) -> list[CsiFrame]:
    src = Path(path)
    text = src.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    if lines[0].startswith("CSI_DATA,"):
        parsed: list[CsiFrame] = []
        for idx, line in enumerate(lines):
            frame = parse_esp_csi_csv_line(
                line,
                sample_rate_hz=sample_rate_hz,
                data_source=DataSourceType.REPLAY_UNKNOWN,
            )
            if frame is not None:
                if frame.seq == 0 and idx > 0:
                    frame = frame.model_copy(update={"timestamp_s": idx / sample_rate_hz})
                parsed.append(frame)
        return parsed

    frames: list[CsiFrame] = []
    reader = csv.DictReader(lines)
    for row in reader:
        pairs_raw = (row.get("iq_pairs") or "").strip()
        i_vals: list[int] = []
        q_vals: list[int] = []
        for item in pairs_raw.split(";"):
            item = item.strip()
            if not item:
                continue
            iv_s, qv_s = item.split(":", 1)
            i_vals.append(int(iv_s))
            q_vals.append(int(qv_s))
        source = replay_source_for(row.get("data_source"))
        flags = Adr018Flags.from_byte(int(row.get("flags") or 0))
        ppdu = PpduType.from_byte(int(row.get("ppdu_type") or 0))
        label = (row.get("scenario_label") or "").strip() or None
        frames.append(
            CsiFrame(
                timestamp_s=float(row.get("timestamp_s") or 0.0),
                node_id=int(row.get("node_id") or 1),
                seq=int(row.get("seq") or 0),
                n_antennas=int(row.get("n_antennas") or 1),
                n_subcarriers=int(row.get("n_subcarriers") or len(i_vals)),
                channel_freq_mhz=int(row.get("channel_freq_mhz") or 2437),
                rssi_dbm=int(row.get("rssi_dbm") or -50),
                noise_floor_dbm=int(row.get("noise_floor_dbm") or -92),
                ppdu_type=ppdu,
                flags=flags,
                i_values=i_vals,
                q_values=q_vals,
                data_source=source,
                scenario_label=label,
            )
        )
    return frames


def write_binary_stream(path: Path | str, frames: list[CsiFrame]) -> int:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as fh:
        for frame in frames:
            fh.write(encode_adr018_frame(frame))
    return len(frames)


def read_binary_stream(
    path: Path | str,
    *,
    sample_rate_hz: float = 20.0,
    declared_source: str | None = None,
) -> tuple[list[CsiFrame], list[dict[str, Any]]]:
    data = Path(path).read_bytes()
    source = replay_source_for(declared_source)
    frames, skipped, _ = parse_adr018_stream(
        data,
        sample_rate_hz=sample_rate_hz,
        data_source=source,
    )
    return frames, skipped


def load_frames(
    path: Path | str,
    *,
    sample_rate_hz: float = 20.0,
    declared_source: str | None = None,
) -> tuple[list[CsiFrame], list[dict[str, Any]]]:
    """Load frames from `.jsonl`, `.csv`, or `.bin` while preserving honest replay provenance."""
    src = Path(path)
    suffix = src.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        return read_jsonl(src), []
    if suffix == ".csv":
        return read_csv(src, sample_rate_hz=sample_rate_hz), []
    if suffix in {".bin", ".adr018", ".csi"}:
        return read_binary_stream(src, sample_rate_hz=sample_rate_hz, declared_source=declared_source)
    raise InvalidFrameError(f"Unsupported input format '{suffix}' (expected .jsonl, .csv, or .bin)")
