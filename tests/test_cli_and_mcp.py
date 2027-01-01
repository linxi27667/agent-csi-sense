"""Tests for CLI subcommands and Stdio MCP JSON-RPC server."""

from __future__ import annotations

import io
import json
from pathlib import Path

from agent_csi_sense.cli import main as cli_main
from agent_csi_sense.mcp_server import handle_rpc_request, serve_stdio
from agent_csi_sense.protocol import encode_adr018_frame
from agent_csi_sense.simulator import SimulatorConfig, generate_synthetic_frames


def test_cli_workflow_doctor_simulate_analyze_events_decode(tmp_path: Path, capsys) -> None:
    # 1. doctor
    assert cli_main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["package"] == "agent-csi-sense"
    assert doc["protocol"]["adr018_magic"] == "0xC5110001"

    # 2. simulate
    out_jsonl = tmp_path / "demo.jsonl"
    assert (
        cli_main(
            [
                "simulate",
                "--scenario",
                "eldercare_demo",
                "--output",
                str(out_jsonl),
                "--seed",
                "42",
            ]
        )
        == 0
    )
    sim_res = json.loads(capsys.readouterr().out)
    assert sim_res["data_source"] == "synthetic"
    assert sim_res["frames_written"] == 1100

    # 3. analyze
    assert cli_main(["analyze", "--input", str(out_jsonl)]) == 0
    ana = json.loads(capsys.readouterr().out)
    assert ana["data_source"] == "replay_synthetic"
    assert ana["is_simulated_or_unverified"] is True
    assert ana["clinical_grade"] is False
    assert ana["fall_event_count"] == 1

    # 4. detect-events
    assert (
        cli_main(
            ["detect-events", "--input", str(out_jsonl), "--min-severity", "warning"]
        )
        == 0
    )
    evt_res = json.loads(capsys.readouterr().out)
    evt_types = {e["event_type"] for e in evt_res["events"]}
    assert "fall_detected" in evt_types
    assert "post_fall_stillness" in evt_types

    # 5. decode-frame
    sample = generate_synthetic_frames(SimulatorConfig(scenario="empty", duration_s=0.1))[0]
    hex_raw = encode_adr018_frame(sample).hex()
    assert cli_main(["decode-frame", "--hex", hex_raw]) == 0
    dec = json.loads(capsys.readouterr().out)
    assert dec["packet_type"] == "adr018_csi_frame"
    assert dec["n_subcarriers"] == 56

    # 6. benchmark
    b_json = tmp_path / "bench.json"
    b_html = tmp_path / "bench.html"
    assert (
        cli_main(
            [
                "benchmark",
                "--scenarios",
                "empty_room,fall_stillness",
                "--out-json",
                str(b_json),
                "--out-html",
                str(b_html),
            ]
        )
        == 0
    )
    bres = json.loads(capsys.readouterr().out)
    assert bres["data_source"] == "synthetic"
    assert bres["is_simulated_or_unverified"] is True
    assert bres["clinical_grade"] is False
    assert bres["summary"]["fall"]["tp"] == 1
    assert b_json.is_file()
    assert b_html.is_file()

    # 7. calibrate + export-firmware-config + analyze --calibration
    empty_jsonl = tmp_path / "empty_room.jsonl"
    assert (
        cli_main(
            [
                "simulate",
                "--scenario",
                "empty",
                "--duration",
                "10",
                "--node-id",
                "1",
                "--output",
                str(empty_jsonl),
                "--seed",
                "42",
            ]
        )
        == 0
    )
    capsys.readouterr()

    cal_json = tmp_path / "calibration.json"
    cal_hdr = tmp_path / "csi_calibration_config.h"
    assert (
        cli_main(
            [
                "calibrate",
                "--input",
                str(empty_jsonl),
                "--output",
                str(cal_json),
                "--export-header",
                str(cal_hdr),
                "--profile-name",
                "bedroom_alpha",
                "--room-label",
                "bedroom",
            ]
        )
        == 0
    )
    cal_res = json.loads(capsys.readouterr().out)
    assert cal_res["profile_name"] == "bedroom_alpha"
    assert cal_res["snr_grade"] in {"A", "B", "C", "D"}
    assert cal_res["clinical_grade"] is False
    assert cal_json.is_file()
    assert cal_hdr.is_file()

    cal_hdr2 = tmp_path / "csi_calibration_config_2.h"
    assert (
        cli_main(
            [
                "export-firmware-config",
                "--calibration",
                str(cal_json),
                "--output",
                str(cal_hdr2),
            ]
        )
        == 0
    )
    exp_res = json.loads(capsys.readouterr().out)
    assert exp_res["n_subcarriers"] == 56
    assert cal_hdr2.is_file()

    assert cli_main(["analyze", "--input", str(out_jsonl), "--calibration", str(cal_json)]) == 0
    ana_cal = json.loads(capsys.readouterr().out)
    assert ana_cal["calibration_applied"] is True
    assert ana_cal["calibration_profile"]["profile_name"] == "bedroom_alpha"

    # 8. fuse across 2 nodes
    node2_jsonl = tmp_path / "node2_demo.jsonl"
    assert (
        cli_main(
            [
                "simulate",
                "--scenario",
                "eldercare_demo",
                "--node-id",
                "2",
                "--seed",
                "43",
                "--output",
                str(node2_jsonl),
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        cli_main(
            [
                "fuse",
                "--inputs",
                str(out_jsonl),
                str(node2_jsonl),
                "--calibration",
                str(cal_json),
                "--min-fall-quorum",
                "2",
            ]
        )
        == 0
    )
    fuse_res = json.loads(capsys.readouterr().out)
    assert fuse_res["node_count"] == 2
    assert fuse_res["node_ids"] == [1, 2]
    assert fuse_res["fused_fall_count"] == 1
    assert fuse_res["clinical_grade"] is False


def test_mcp_stdio_jsonl_and_framed(tmp_path: Path) -> None:
    out_bin = tmp_path / "sim.bin"
    empty_jsonl = tmp_path / "empty.jsonl"
    cal_json = tmp_path / "cal.json"
    cal_hdr = tmp_path / "csi_calibration_config.h"
    node2_jsonl = tmp_path / "node2.jsonl"
    sample = generate_synthetic_frames(SimulatorConfig(scenario="empty", duration_s=0.1))[0]
    sample_hex = encode_adr018_frame(sample).hex()

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "csi_doctor", "arguments": {}}},
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "csi_simulate",
                "arguments": {"output_path": str(out_bin), "scenario": "eldercare_demo", "seed": 42},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "csi_analyze",
                "arguments": {"input_path": str(out_bin), "declared_source": "synthetic"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "csi_detect_events",
                "arguments": {"input_path": str(out_bin), "declared_source": "synthetic"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "csi_decode_frame", "arguments": {"hex_payload": sample_hex}},
        },
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "csi_benchmark",
                "arguments": {"scenarios": ["empty_room", "fall_stillness"], "seeds": [42]},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "csi_simulate",
                "arguments": {"output_path": str(empty_jsonl), "scenario": "empty", "duration_s": 10.0, "seed": 42},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "csi_calibrate",
                "arguments": {
                    "input_path": str(empty_jsonl),
                    "output_path": str(cal_json),
                    "header_output_path": str(cal_hdr),
                    "profile_name": "mcp_room",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "csi_simulate",
                "arguments": {
                    "output_path": str(node2_jsonl),
                    "scenario": "eldercare_demo",
                    "node_id": 2,
                    "seed": 43,
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "csi_fuse_nodes",
                "arguments": {
                    "input_paths": [str(out_bin), str(node2_jsonl)],
                    "declared_source": "synthetic",
                    "calibration_paths": [str(cal_json)],
                    "min_fall_quorum": 2,
                },
            },
        },
    ]

    raw_in = b"".join(json.dumps(r).encode("utf-8") + b"\n" for r in requests)
    stdin = io.BytesIO(raw_in)
    stdout = io.BytesIO()
    assert serve_stdio(stdin=stdin, stdout=stdout) == 0

    lines = [json.loads(ln) for ln in stdout.getvalue().decode("utf-8").splitlines() if ln.strip()]
    by_id = {m["id"]: m for m in lines}
    assert by_id[1]["result"]["serverInfo"]["name"] == "agent-csi-sense"
    tool_names = [t["name"] for t in by_id[2]["result"]["tools"]]
    assert set(tool_names) == {
        "csi_doctor",
        "csi_simulate",
        "csi_calibrate",
        "csi_analyze",
        "csi_detect_events",
        "csi_fuse_nodes",
        "csi_decode_frame",
        "csi_benchmark",
        "csi_eval_detector",
    }
    ana_payload = json.loads(by_id[5]["result"]["content"][0]["text"])
    assert ana_payload["data_source"] == "replay_synthetic"
    assert ana_payload["fall_event_count"] == 1
    dec_payload = json.loads(by_id[7]["result"]["content"][0]["text"])
    assert dec_payload["packet_type"] == "adr018_csi_frame"
    bench_payload = json.loads(by_id[8]["result"]["content"][0]["text"])
    assert bench_payload["data_source"] == "synthetic"
    assert bench_payload["is_simulated_or_unverified"] is True
    assert bench_payload["summary"]["fall"]["tp"] == 1
    cal_payload = json.loads(by_id[12]["result"]["content"][0]["text"])
    assert cal_payload["profile_name"] == "mcp_room"
    assert cal_payload["snr_grade"] in {"A", "B", "C", "D"}
    assert cal_json.is_file()
    assert cal_hdr.is_file()
    fuse_payload = json.loads(by_id[14]["result"]["content"][0]["text"])
    assert fuse_payload["node_count"] == 2
    assert fuse_payload["fused_fall_count"] == 1
    assert fuse_payload["clinical_grade"] is False

    # Also verify Content-Length framed transport.
    msg = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}).encode("utf-8")
    framed_in = io.BytesIO(f"Content-Length: {len(msg)}\r\n\r\n".encode("ascii") + msg)
    framed_out = io.BytesIO()
    assert serve_stdio(stdin=framed_in, stdout=framed_out) == 0
    assert framed_out.getvalue().startswith(b"Content-Length:")

    # Unknown tool returns JSON-RPC error -32601.
    err = handle_rpc_request(
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "no_such_tool"}}
    )
    assert err is not None and err["error"]["code"] == -32601
