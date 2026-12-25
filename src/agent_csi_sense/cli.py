"""Command-line interface for agent-csi-sense."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from agent_csi_sense import __version__
from agent_csi_sense.detectors import PipelineConfig, SensingPipeline
from agent_csi_sense.models import DEFAULT_DISCLAIMER, DataSourceType
from agent_csi_sense.protocol import write_jsonl
from agent_csi_sense.service import (
    analyze_file,
    decode_hex_frame,
    detect_events_in_file,
    run_doctor,
    simulate_to_file,
)
from agent_csi_sense.simulator import AVAILABLE_SCENARIOS
from agent_csi_sense.transports import UdpCsiReceiver


def _emit_json(payload: dict[str, Any], *, pretty: bool = True) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2 if pretty else None)
    sys.stdout.write(text + "\n")


def _cmd_doctor(_: argparse.Namespace) -> int:
    _emit_json(run_doctor())
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    res = simulate_to_file(
        args.output,
        scenario=args.scenario,
        sample_rate_hz=args.sample_rate_hz,
        duration_s=args.duration,
        n_subcarriers=args.subcarriers,
        n_antennas=args.antennas,
        node_id=args.node_id,
        breathing_bpm=args.breathing_bpm,
        heart_rate_bpm=args.heart_rate_bpm,
        seed=args.seed,
        inject_spikes=args.inject_spikes,
        output_format=args.format,
    )
    _emit_json(res)
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    res = analyze_file(
        args.input,
        sample_rate_hz=args.sample_rate_hz,
        declared_source=args.declared_source,
        presence_threshold=args.presence_threshold,
        include_timeline=args.include_timeline,
        timeline_stride=args.timeline_stride,
    )
    if args.output:
        Path(args.output).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    _emit_json(res, pretty=not args.compact)
    return 0


def _cmd_detect_events(args: argparse.Namespace) -> int:
    res = detect_events_in_file(
        args.input,
        sample_rate_hz=args.sample_rate_hz,
        declared_source=args.declared_source,
        presence_threshold=args.presence_threshold,
        min_severity=args.min_severity,
        inactivity_alert_s=args.inactivity_alert_s,
    )
    if args.output:
        Path(args.output).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    _emit_json(res, pretty=not args.compact)
    return 0


def _cmd_decode_frame(args: argparse.Namespace) -> int:
    if args.hex:
        payload = args.hex
    elif args.input:
        payload = Path(args.input).read_bytes().hex()
    else:
        raise ValueError("Provide either --hex or --input")
    res = decode_hex_frame(payload, declared_source=args.declared_source)
    _emit_json(res)
    return 0


def _cmd_listen_udp(args: argparse.Namespace) -> int:
    override = DataSourceType.SYNTHETIC if args.synthetic_source else None
    receiver = UdpCsiReceiver(
        host=args.host,
        port=args.port,
        duration_s=args.duration,
        sample_rate_hz=args.sample_rate_hz,
        origin_verified_hardware=args.origin_verified_hardware,
        source_override=override,
    )
    frames = list(receiver.iter_frames(max_frames=args.max_frames))
    if args.output and frames:
        write_jsonl(args.output, frames)
    summary: dict[str, Any] = {
        "host": args.host,
        "port": args.port,
        "frames_received": len(frames),
        "dropped_frames": receiver.drop_count,
        "parse_errors": receiver.parse_errors,
        "skipped_sibling_packets": len(receiver.skipped_packets),
        "data_source": receiver.data_source.value,
        "is_simulated_or_unverified": receiver.data_source.is_simulated_or_unverified,
        "clinical_grade": False,
        "disclaimer": DEFAULT_DISCLAIMER,
    }
    if frames:
        report = SensingPipeline(PipelineConfig(sample_rate_hz=args.sample_rate_hz)).analyze_frames(frames)
        summary["analysis"] = {
            "presence_ratio": report.presence_ratio,
            "fall_event_count": report.fall_event_count,
            "breathing_estimate": report.breathing_estimate.model_dump(mode="json"),
            "heart_rate_estimate": report.heart_rate_estimate.model_dump(mode="json"),
            "event_count": len(report.events),
        }
    _emit_json(summary)
    return 0


def _cmd_mcp(_: argparse.Namespace) -> int:
    from agent_csi_sense.mcp_server import serve_stdio

    return serve_stdio()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-csi-sense",
        description="Wi-Fi CSI spatial sensing & vital-sign toolkit inspired by ruvnet/RuView (MIT).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check runtime environment and protocol metadata.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_sim = sub.add_parser("simulate", help="Generate deterministic SYNTHETIC CSI test sequences.")
    p_sim.add_argument("--scenario", choices=AVAILABLE_SCENARIOS, default="eldercare_demo")
    p_sim.add_argument("--output", required=True, help="Output file path (.jsonl, .csv, or .bin).")
    p_sim.add_argument("--format", choices=["jsonl", "csv", "bin"], default=None)
    p_sim.add_argument("--sample-rate-hz", type=float, default=20.0)
    p_sim.add_argument("--duration", type=float, default=None)
    p_sim.add_argument("--subcarriers", type=int, default=56)
    p_sim.add_argument("--antennas", type=int, default=1)
    p_sim.add_argument("--node-id", type=int, default=1)
    p_sim.add_argument("--breathing-bpm", type=float, default=15.0)
    p_sim.add_argument("--heart-rate-bpm", type=float, default=72.0)
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.add_argument("--inject-spikes", action="store_true")
    p_sim.set_defaults(func=_cmd_simulate)

    p_ana = sub.add_parser("analyze", help="Analyze an offline CSI file (.jsonl, .csv, or .bin).")
    p_ana.add_argument("--input", required=True)
    p_ana.add_argument("--output", default=None)
    p_ana.add_argument("--sample-rate-hz", type=float, default=20.0)
    p_ana.add_argument("--declared-source", default=None, help="Provenance hint for raw .bin files.")
    p_ana.add_argument("--presence-threshold", type=float, default=0.0, help="Fixed threshold (>0 disables initial empty-room calibration).")
    p_ana.add_argument("--include-timeline", action="store_true")
    p_ana.add_argument("--timeline-stride", type=int, default=10)
    p_ana.add_argument("--compact", action="store_true")
    p_ana.set_defaults(func=_cmd_analyze)

    p_evt = sub.add_parser("detect-events", help="Extract structured sensing events.")
    p_evt.add_argument("--input", required=True)
    p_evt.add_argument("--output", default=None)
    p_evt.add_argument("--sample-rate-hz", type=float, default=20.0)
    p_evt.add_argument("--declared-source", default=None)
    p_evt.add_argument("--presence-threshold", type=float, default=0.0)
    p_evt.add_argument("--min-severity", choices=["info", "warning", "critical"], default="info")
    p_evt.add_argument("--inactivity-alert-s", type=float, default=0.0)
    p_evt.add_argument("--compact", action="store_true")
    p_evt.set_defaults(func=_cmd_detect_events)

    p_dec = sub.add_parser("decode-frame", help="Decode an ADR-018, ADR-081, or sibling RuView packet.")
    p_dec.add_argument("--hex", default=None)
    p_dec.add_argument("--input", default=None)
    p_dec.add_argument("--declared-source", default=None)
    p_dec.set_defaults(func=_cmd_decode_frame)

    p_udp = sub.add_parser("listen-udp", help="Listen for ADR-018 CSI UDP packets.")
    p_udp.add_argument("--host", default="127.0.0.1")
    p_udp.add_argument("--port", type=int, default=5005)
    p_udp.add_argument("--duration", type=float, default=5.0)
    p_udp.add_argument("--max-frames", type=int, default=None)
    p_udp.add_argument("--sample-rate-hz", type=float, default=20.0)
    p_udp.add_argument("--output", default=None)
    p_udp.add_argument("--origin-verified-hardware", action="store_true")
    p_udp.add_argument("--synthetic-source", action="store_true")
    p_udp.set_defaults(func=_cmd_listen_udp)

    p_mcp = sub.add_parser("mcp", help="Run the Stdio JSON-RPC MCP server.")
    p_mcp.set_defaults(func=_cmd_mcp)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
