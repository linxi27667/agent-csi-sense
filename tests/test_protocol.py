"""Tests for ADR-018 / ADR-110 / ADR-081 wire codecs and JSONL/CSV I/O."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from agent_csi_sense.models import (
    Adr018Flags,
    CsiFrame,
    DataSourceType,
    FeatureStatePacket,
    PpduType,
)
from agent_csi_sense.protocol import (
    ADR018_HEADER_SIZE,
    FEATURE_STATE_SIZE,
    RUVIEW_FEATURE_STATE_MAGIC,
    RUVIEW_VITALS_MAGIC,
    InsufficientDataError,
    InvalidFrameError,
    InvalidMagicError,
    NonCsiPacketError,
    decode_any_packet,
    decode_feature_state,
    encode_adr018_frame,
    encode_feature_state,
    load_frames,
    parse_adr018_frame,
    parse_adr018_stream,
    parse_esp_csi_csv_line,
    read_csv,
    read_jsonl,
    write_binary_stream,
    write_csv,
    write_jsonl,
)


def _sample_frame(*, node_id: int = 3, n_ant: int = 1, n_sc: int = 56, seq: int = 7) -> CsiFrame:
    i_vals = [((idx * 5) % 80) - 40 for idx in range(n_ant * n_sc)]
    q_vals = [((idx * 3) % 60) - 30 for idx in range(n_ant * n_sc)]
    return CsiFrame(
        timestamp_s=0.35,
        node_id=node_id,
        seq=seq,
        n_antennas=n_ant,
        n_subcarriers=n_sc,
        channel_freq_mhz=2437,
        rssi_dbm=-48,
        noise_floor_dbm=-92,
        ppdu_type=PpduType.HE_SU,
        flags=Adr018Flags(bw40=False, stbc=True, ieee802154_sync_valid=True, first_word_sanitized=True),
        i_values=i_vals,
        q_values=q_vals,
        data_source=DataSourceType.SYNTHETIC,
        scenario_label="breathing",
    )


def test_adr018_roundtrip_and_adr110_flags() -> None:
    frame = _sample_frame(n_ant=2, n_sc=32)
    raw = encode_adr018_frame(frame)
    assert len(raw) == ADR018_HEADER_SIZE + 2 * 32 * 2

    parsed, consumed = parse_adr018_frame(raw, timestamp_s=1.25, data_source=DataSourceType.REPLAY_SYNTHETIC)
    assert consumed == len(raw)
    assert parsed.node_id == 3
    assert parsed.seq == 7
    assert parsed.n_antennas == 2
    assert parsed.n_subcarriers == 32
    assert parsed.channel_freq_mhz == 2437
    assert parsed.rssi_dbm == -48
    assert parsed.noise_floor_dbm == -92
    assert parsed.ppdu_type == PpduType.HE_SU
    assert parsed.flags.stbc is True
    assert parsed.flags.ieee802154_sync_valid is True
    assert parsed.flags.first_word_sanitized is True
    assert parsed.bandwidth_mhz == 20
    assert parsed.i_values == frame.i_values
    assert parsed.q_values == frame.q_values
    assert parsed.is_simulated_or_unverified is True

    amp, phase = parsed.to_amplitude_phase()
    assert amp.shape == (2, 32)
    assert phase.shape == (2, 32)
    assert np.isclose(amp[0, 0], np.hypot(frame.i_values[0], frame.q_values[0]))


def test_adr018_rejects_sibling_bad_magic_and_short_buffer() -> None:
    with pytest.raises(NonCsiPacketError) as exc_info:
        parse_adr018_frame(struct.pack("<I", RUVIEW_VITALS_MAGIC) + b"\x00" * 28)
    assert exc_info.value.magic == RUVIEW_VITALS_MAGIC

    with pytest.raises(InsufficientDataError):
        parse_adr018_frame(b"\x01\x00\x11\xc5" + b"\x00" * 4)

    with pytest.raises(InvalidMagicError):
        parse_adr018_frame(b"\xDE\xAD\xBE\xEF" + b"\x00" * 30)

    bad_ant = bytearray(encode_adr018_frame(_sample_frame(n_sc=4)))
    bad_ant[5] = 9  # exceeds MAX_ANTENNAS=4
    with pytest.raises(InvalidFrameError):
        parse_adr018_frame(bytes(bad_ant))


def test_adr081_feature_state_codec_and_crc_tamper() -> None:
    pkt = FeatureStatePacket(
        node_id=2,
        mode=1,
        seq=42,
        ts_us=123456789,
        motion_score=0.25,
        presence_score=0.8,
        respiration_bpm=15.0,
        respiration_conf=0.88,
        heartbeat_bpm=72.0,
        heartbeat_conf=0.61,
        anomaly_score=0.1,
        env_shift_score=0.05,
        node_coherence=0.92,
        quality_flags=0x0007,
        data_source=DataSourceType.REPLAY_UNKNOWN,
    )
    raw = encode_feature_state(pkt)
    assert len(raw) == FEATURE_STATE_SIZE
    decoded = decode_feature_state(raw)
    assert decoded.crc_valid is True
    assert decoded.node_id == 2
    assert decoded.seq == 42
    assert np.isclose(decoded.respiration_bpm, 15.0, atol=1e-4)

    tampered = bytearray(raw)
    tampered[20] ^= 0xFF
    bad = decode_feature_state(bytes(tampered))
    assert bad.crc_valid is False

    info = decode_any_packet(raw)
    assert info["packet_type"] == "adr081_feature_state"
    assert info["magic"] == f"0x{RUVIEW_FEATURE_STATE_MAGIC:08X}"


def test_stream_resync_and_sibling_demux() -> None:
    f1 = encode_adr018_frame(_sample_frame(seq=1, n_sc=8))
    f2 = encode_adr018_frame(_sample_frame(seq=2, n_sc=8))
    sibling = encode_feature_state(FeatureStatePacket(node_id=1, seq=9))
    stream = b"\xAA\xBB\xCC" + f1 + sibling + b"\x00\xFF" + f2
    frames, skipped, _ = parse_adr018_stream(stream, data_source=DataSourceType.REPLAY_SYNTHETIC)
    assert [f.seq for f in frames] == [1, 2]
    assert len(skipped) == 1
    assert skipped[0]["magic"] == f"0x{RUVIEW_FEATURE_STATE_MAGIC:08X}"


def test_jsonl_csv_bin_roundtrip_preserves_honest_replay_source(tmp_path: Path) -> None:
    frames = [_sample_frame(seq=i) for i in range(4)]

    jsonl_path = tmp_path / "sample.jsonl"
    write_jsonl(jsonl_path, frames)
    loaded_jsonl = read_jsonl(jsonl_path)
    assert len(loaded_jsonl) == 4
    assert all(f.data_source == DataSourceType.REPLAY_SYNTHETIC for f in loaded_jsonl)

    csv_path = tmp_path / "sample.csv"
    write_csv(csv_path, frames)
    loaded_csv = read_csv(csv_path)
    assert len(loaded_csv) == 4
    assert all(f.data_source == DataSourceType.REPLAY_SYNTHETIC for f in loaded_csv)
    assert loaded_csv[2].i_values == frames[2].i_values

    bin_path = tmp_path / "sample.bin"
    write_binary_stream(bin_path, frames)
    loaded_bin, _ = load_frames(bin_path)
    # Without explicit declaration, binary files must be tagged REPLAY_UNKNOWN.
    assert all(f.data_source == DataSourceType.REPLAY_UNKNOWN for f in loaded_bin)


def test_espressif_csi_data_csv_line() -> None:
    line = "CSI_DATA,12,AA:BB:CC:DD:EE:FF,-47,11,1,0,1,1,1,0,0,0,-92,0,6,0,0,0,0,0,0,0,0,[10,-2,12,-4,8,1,5,-3]"
    frame = parse_esp_csi_csv_line(line)
    assert frame is not None
    assert frame.seq == 12
    assert frame.n_subcarriers == 4
    assert frame.rssi_dbm == -47
    assert frame.channel_freq_mhz == 2437
    assert frame.data_source == DataSourceType.REPLAY_UNKNOWN
