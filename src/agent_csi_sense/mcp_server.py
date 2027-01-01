"""Minimal, standards-compliant Stdio MCP Server (JSON-RPC 2.0).

Supports both newline-delimited JSON-RPC (current MCP stdio spec) and
`Content-Length` framing automatically.
"""

from __future__ import annotations

import json
import sys
from typing import Any, BinaryIO

from agent_csi_sense import __version__
from agent_csi_sense.benchmark import (
    BENCHMARK_SCENARIOS,
    run_benchmark,
    write_benchmark_outputs,
)
from agent_csi_sense.service import (
    analyze_file,
    decode_hex_frame,
    detect_events_in_file,
    run_doctor,
    simulate_to_file,
)
from agent_csi_sense.simulator import AVAILABLE_SCENARIOS

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "csi_doctor",
        "description": "Inspect agent-csi-sense runtime environment, optional pyserial availability, protocol constants, and provenance policy.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "csi_simulate",
        "description": "Generate deterministic SYNTHETIC Wi-Fi CSI frames (empty, breathing, walking, fall, apnea, eldercare_demo) to a JSONL, CSV, or ADR-018 BIN file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "output_path": {"type": "string", "description": "Destination file path (.jsonl, .csv, or .bin)."},
                "scenario": {"type": "string", "enum": list(AVAILABLE_SCENARIOS), "default": "eldercare_demo"},
                "sample_rate_hz": {"type": "number", "default": 20.0},
                "duration_s": {"type": "number"},
                "n_subcarriers": {"type": "integer", "default": 56},
                "n_antennas": {"type": "integer", "default": 1},
                "node_id": {"type": "integer", "default": 1},
                "breathing_bpm": {"type": "number", "default": 15.0},
                "heart_rate_bpm": {"type": "number", "default": 72.0},
                "seed": {"type": "integer", "default": 42},
                "inject_spikes": {"type": "boolean", "default": False},
            },
            "required": ["output_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "csi_analyze",
        "description": "Analyze a CSI .jsonl, .csv, or .bin file for presence, breathing, heart rate, motion energy, fall detection, and anomaly events with strict data-source labeling.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string", "description": "Path to .jsonl, .csv, or .bin CSI file."},
                "sample_rate_hz": {"type": "number", "default": 20.0},
                "declared_source": {
                    "type": "string",
                    "description": "Optional declared source for raw .bin files (synthetic or real_hardware).",
                },
                "presence_threshold": {"type": "number", "default": 0.0},
                "include_timeline": {"type": "boolean", "default": False},
                "timeline_stride": {"type": "integer", "default": 10},
            },
            "required": ["input_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "csi_detect_events",
        "description": "Extract structured eldercare sensing events (presence, motion_burst, fall_detected, post_fall_stillness, vital anomalies) for Esp32_Yinling_Care.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {"type": "string"},
                "sample_rate_hz": {"type": "number", "default": 20.0},
                "declared_source": {"type": "string"},
                "presence_threshold": {"type": "number", "default": 0.0},
                "min_severity": {"type": "string", "enum": ["info", "warning", "critical"], "default": "info"},
                "inactivity_alert_s": {"type": "number", "default": 0.0},
            },
            "required": ["input_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "csi_decode_frame",
        "description": "Decode a hex-encoded ADR-018 CSI frame (0xC5110001), ADR-081 60-byte feature state (0xC5110006 + CRC32), or classify a sibling RuView packet magic.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "hex_payload": {"type": "string"},
                "declared_source": {"type": "string"},
            },
            "required": ["hex_payload"],
            "additionalProperties": False,
        },
    },
    {
        "name": "csi_benchmark",
        "description": "Run deterministic multi-scenario synthetic offline benchmark (empty_room, static_presence, slow_breathing, fast_breathing, walking, fall_stillness, false_alarm_disturbance) computing Presence Accuracy/F1, Breathing MAE/RMSE/Coverage, and Fall Precision/Recall/F1/FAR/Latency with strict synthetic provenance and optional HTML+SVG/JSON reports.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scenarios": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(BENCHMARK_SCENARIOS)},
                },
                "seeds": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "default": [42],
                },
                "sample_rate_hz": {"type": "number", "default": 20.0},
                "n_subcarriers": {"type": "integer", "default": 56},
                "calib_frames": {"type": "integer", "default": 100},
                "out_json": {"type": "string"},
                "out_html": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
]


def _dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "csi_doctor":
        return run_doctor()
    if name == "csi_simulate":
        return simulate_to_file(
            args["output_path"],
            scenario=args.get("scenario", "eldercare_demo"),
            sample_rate_hz=float(args.get("sample_rate_hz", 20.0)),
            duration_s=float(args["duration_s"]) if args.get("duration_s") is not None else None,
            n_subcarriers=int(args.get("n_subcarriers", 56)),
            n_antennas=int(args.get("n_antennas", 1)),
            node_id=int(args.get("node_id", 1)),
            breathing_bpm=float(args.get("breathing_bpm", 15.0)),
            heart_rate_bpm=float(args.get("heart_rate_bpm", 72.0)),
            seed=int(args.get("seed", 42)),
            inject_spikes=bool(args.get("inject_spikes", False)),
        )
    if name == "csi_analyze":
        return analyze_file(
            args["input_path"],
            sample_rate_hz=float(args.get("sample_rate_hz", 20.0)),
            declared_source=args.get("declared_source"),
            presence_threshold=float(args.get("presence_threshold", 0.0)),
            include_timeline=bool(args.get("include_timeline", False)),
            timeline_stride=int(args.get("timeline_stride", 10)),
        )
    if name == "csi_detect_events":
        return detect_events_in_file(
            args["input_path"],
            sample_rate_hz=float(args.get("sample_rate_hz", 20.0)),
            declared_source=args.get("declared_source"),
            presence_threshold=float(args.get("presence_threshold", 0.0)),
            min_severity=str(args.get("min_severity", "info")),
            inactivity_alert_s=float(args.get("inactivity_alert_s", 0.0)),
        )
    if name == "csi_decode_frame":
        return decode_hex_frame(
            str(args["hex_payload"]),
            declared_source=args.get("declared_source"),
        )
    if name == "csi_benchmark":
        report = run_benchmark(
            scenarios=args.get("scenarios"),
            seeds=args.get("seeds") or [42],
            sample_rate_hz=float(args.get("sample_rate_hz", 20.0)),
            n_subcarriers=int(args.get("n_subcarriers", 56)),
            calib_frames=int(args.get("calib_frames", 100)),
        )
        written = write_benchmark_outputs(
            report,
            out_json=args.get("out_json"),
            out_html=args.get("out_html"),
        )
        if written:
            report["reports_written"] = written
        return report
    raise KeyError(f"Unknown tool: {name}")


def handle_rpc_request(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 message and return a response dict (or None for notifications)."""
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    # Notifications carry no id and expect no reply.
    if msg_id is None:
        return None

    if method == "initialize":
        req_ver = params.get("protocolVersion")
        ver = req_ver if req_ver in {"2024-11-05", "2025-03-26"} else PROTOCOL_VERSION
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": ver,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "agent-csi-sense", "version": __version__},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            payload = _dispatch_tool(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(payload, ensure_ascii=False, indent=2),
                        }
                    ],
                    "isError": False,
                },
            }
        except KeyError as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": str(exc)},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps({"error": str(exc)}, ensure_ascii=False),
                        }
                    ],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _read_message(stream: BinaryIO) -> tuple[dict[str, Any] | None, str | None]:
    while True:
        first_line = stream.readline()
        if not first_line:
            return None, None
        stripped = first_line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            # Consume remaining headers up to blank line.
            while True:
                hdr = stream.readline()
                if not hdr or hdr in {b"\r\n", b"\n"}:
                    break
            body = stream.read(length)
            if len(body) < length:
                return None, None
            return json.loads(body.decode("utf-8")), "framed"
        return json.loads(stripped.decode("utf-8")), "jsonl"


def _write_message(stream: BinaryIO, payload: dict[str, Any], framing: str) -> None:
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if framing == "framed":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header + encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def serve_stdio(stdin: BinaryIO | None = None, stdout: BinaryIO | None = None) -> int:
    in_stream = stdin if stdin is not None else sys.stdin.buffer
    out_stream = stdout if stdout is not None else sys.stdout.buffer
    while True:
        try:
            msg, framing = _read_message(in_stream)
        except Exception as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            _write_message(out_stream, err, "jsonl")
            continue
        if msg is None or framing is None:
            return 0
        resp = handle_rpc_request(msg)
        if resp is not None:
            _write_message(out_stream, resp, framing)
