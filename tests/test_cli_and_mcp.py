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


def test_mcp_stdio_jsonl_and_framed(tmp_path: Path) -> None:
    out_bin = tmp_path / "sim.bin"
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
        "csi_analyze",
        "csi_detect_events",
        "csi_decode_frame",
        "csi_benchmark",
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
