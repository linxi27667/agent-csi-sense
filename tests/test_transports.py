"""Tests for UDP loopback, ReplayFileSource, and Serial line parsing."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

from agent_csi_sense.models import DataSourceType, FeatureStatePacket
from agent_csi_sense.protocol import encode_adr018_frame, encode_feature_state, write_jsonl
from agent_csi_sense.simulator import SimulatorConfig, generate_synthetic_frames
from agent_csi_sense.transports import ReplayFileSource, UdpCsiReceiver, parse_serial_line


def test_udp_loopback_demux_and_seq_gap_counting() -> None:
    frames = generate_synthetic_frames(
        SimulatorConfig(scenario="breathing", duration_s=0.5, sample_rate_hz=20.0, seed=7)
    )
    # Deliberately skip seq=2 and seq=3 to verify drop counter (=2).
    to_send = [frames[0], frames[1], frames[4], frames[5]]
    sibling = encode_feature_state(FeatureStatePacket(node_id=1, seq=99))

    receiver = UdpCsiReceiver(
        host="127.0.0.1",
        port=0,
        timeout_s=0.2,
        duration_s=2.0,
        source_override=DataSourceType.SYNTHETIC,
    )
    receiver.open()
    assert receiver.bound_port is not None
    port = receiver.bound_port

    def _sender() -> None:
        time.sleep(0.05)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.sendto(sibling, ("127.0.0.1", port))
            for fr in to_send:
                s.sendto(encode_adr018_frame(fr), ("127.0.0.1", port))

    th = threading.Thread(target=_sender, daemon=True)
    th.start()
    received = list(receiver.iter_frames(max_frames=4))
    th.join(timeout=2.0)

    assert [f.seq for f in received] == [0, 1, 4, 5]
    assert receiver.drop_count == 2
    assert len(receiver.skipped_packets) == 1
    assert all(f.data_source == DataSourceType.SYNTHETIC for f in received)


def test_replay_file_source_marks_synthetic_as_replay(tmp_path: Path) -> None:
    frames = generate_synthetic_frames(
        SimulatorConfig(scenario="empty", duration_s=0.5, sample_rate_hz=20.0)
    )
    out = tmp_path / "empty.jsonl"
    write_jsonl(out, frames)
    src = ReplayFileSource(out)
    replayed = list(src.iter_frames())
    assert len(replayed) == len(frames)
    assert src.data_source == DataSourceType.REPLAY_SYNTHETIC
    assert all(f.is_simulated_or_unverified for f in replayed)


def test_parse_serial_line_json_and_csv() -> None:
    json_line = json.dumps(
        {
            "node_id": 2,
            "seq": 5,
            "n_antennas": 1,
            "n_subcarriers": 4,
            "i_values": [10, 11, 12, 13],
            "q_values": [-1, -2, -3, -4],
        }
    )
    f_json = parse_serial_line(json_line, timestamp_s=0.25)
    assert f_json is not None
    assert f_json.node_id == 2
    assert f_json.data_source == DataSourceType.REPLAY_UNKNOWN

    csv_line = "CSI_DATA,9,AA:BB:CC:DD:EE:FF,-55,11,1,0,1,1,1,0,0,0,-90,0,1,0,0,0,0,0,0,0,0,[20,5,18,6,19,4]"
    f_csv = parse_serial_line(csv_line, timestamp_s=0.45)
    assert f_csv is not None
    assert f_csv.n_subcarriers == 3
    assert f_csv.channel_freq_mhz == 2412
    assert f_csv.timestamp_s == 0.45
    assert parse_serial_line("   ") is None
