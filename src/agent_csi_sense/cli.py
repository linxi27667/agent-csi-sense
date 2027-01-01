"""Command-line interface for agent-csi-sense."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from agent_csi_sense import __version__
from agent_csi_sense.benchmark import (
    BENCHMARK_SCENARIOS,
    run_benchmark,
    write_benchmark_outputs,
)
from agent_csi_sense.calibration import (
    calibrate_file,
    export_firmware_config_from_file,
)
from agent_csi_sense.detectors import PipelineConfig, SensingPipeline
from agent_csi_sense.eval_detector import evaluate_jsonl_recordings
from agent_csi_sense.fusion import fuse_files
from agent_csi_sense.models import DEFAULT_DISCLAIMER, DataSourceType
from agent_csi_sense.protocol import write_jsonl
from agent_csi_sense.safety_fsm import SafetyFsmConfig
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
        calibration_path=args.calibration,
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
        calibration_path=args.calibration,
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


def _cmd_serve(args: argparse.Namespace) -> int:
    from agent_csi_sense.dashboard import DashboardConfig, DashboardServer

    cfg = DashboardConfig(
        host=args.host,
        port=args.port,
        mode=args.source,
        scenario=args.scenario,
        input_path=args.input,
        udp_host=args.udp_host,
        udp_port=args.udp_port,
        sample_rate_hz=args.sample_rate_hz,
        speed=args.speed,
        loop=not args.no_loop,
        max_frames=args.max_frames,
        declared_source=args.declared_source,
        origin_verified_hardware=args.origin_verified_hardware,
        synthetic_source=args.synthetic_source,
        presence_threshold=args.presence_threshold,
        presence_calib_frames=args.presence_calib_frames,
        inactivity_alert_s=args.inactivity_alert_s,
        calibration_path=args.calibration,
        seed=args.seed,
    )
    server = DashboardServer(cfg)
    server.start()
    st = server.hub.build_status()
    _emit_json(
        {
            "url": server.url,
            "mode": cfg.mode,
            "scenario": cfg.scenario if cfg.mode == "simulate" else None,
            "data_source": st["data_source"],
            "source_badge": st["source_badge"],
            "is_simulated_or_unverified": st["is_simulated_or_unverified"],
            "clinical_grade": False,
            "udp_port": server.udp_bound_port,
            "message": "Dashboard running (press Ctrl+C to stop).",
        }
    )
    sys.stdout.flush()
    try:
        server.serve_forever()
    finally:
        server.stop()
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    scenarios = (
        [s.strip() for s in args.scenarios.split(",") if s.strip()]
        if args.scenarios
        else None
    )
    seeds = (
        [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if args.seeds
        else [42]
    )
    report = run_benchmark(
        scenarios=scenarios,
        seeds=seeds,
        sample_rate_hz=args.sample_rate_hz,
        n_subcarriers=args.subcarriers,
        calib_frames=args.calib_frames,
        calibration_path=args.calibration,
    )
    written = write_benchmark_outputs(report, out_json=args.out_json, out_html=args.out_html)
    if written:
        report["reports_written"] = written
    _emit_json(report, pretty=not args.compact)
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    res = calibrate_file(
        args.input,
        output_path=args.output,
        header_output_path=args.export_header,
        sample_rate_hz=args.sample_rate_hz,
        declared_source=args.declared_source,
        profile_name=args.profile_name,
        room_label=args.room_label,
        presence_sigma_mult=args.presence_sigma_mult,
        min_subcarrier_snr_db=args.min_subcarrier_snr_db,
    )
    _emit_json(res, pretty=not args.compact)
    return 0


def _cmd_fuse(args: argparse.Namespace) -> int:
    raw_inputs: list[str] = []
    for item in args.inputs:
        for part in str(item).split(","):
            clean = part.strip()
            if clean:
                raw_inputs.append(clean)
    cal_paths: list[str] | None = None
    if args.calibration:
        cal_paths = []
        for item in args.calibration:
            for part in str(item).split(","):
                clean = part.strip()
                if clean:
                    cal_paths.append(clean)
    res = fuse_files(
        raw_inputs,
        sample_rate_hz=args.sample_rate_hz,
        declared_source=args.declared_source,
        window_s=args.window_s,
        fall_vote_window_s=args.fall_vote_window_s,
        min_fall_quorum=args.min_fall_quorum,
        presence_vote_threshold=args.presence_vote_threshold,
        presence_threshold=args.presence_threshold,
        calibration_paths=cal_paths,
        include_timeline=args.include_timeline,
    )
    if args.output:
        Path(args.output).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    _emit_json(res, pretty=not args.compact)
    return 0


def _cmd_export_firmware_config(args: argparse.Namespace) -> int:
    res = export_firmware_config_from_file(args.calibration, args.output)
    _emit_json(res)
    return 0


def _cmd_eval_detector(args: argparse.Namespace) -> int:
    raw_inputs: list[str] = []
    for item in args.inputs:
        for part in str(item).split(","):
            clean = part.strip()
            if clean:
                raw_inputs.append(clean)
    cfg = SafetyFsmConfig(
        sample_rate_hz=args.sample_rate_hz,
        fall_doppler_threshold=args.fall_doppler_threshold,
        min_human_subcarrier_spread=args.min_human_spread,
        prolonged_stillness_s=args.stillness_alert_s,
        apnea_duration_s=args.apnea_duration_s,
    )
    report = evaluate_jsonl_recordings(
        raw_inputs,
        annotations_path=args.annotations,
        fsm_config=cfg,
        calibration_path=args.calibration,
        out_json=args.out_json,
        out_html=args.out_html,
    )
    _emit_json(report, pretty=not args.compact)
    if args.fail_min_f1 is not None:
        ev_f1 = float(report["summary"]["episode_metrics"]["f1"])
        if ev_f1 < args.fail_min_f1:
            return 2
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
    p_ana.add_argument("--calibration", default=None, help="Optional calibration.json room baseline profile.")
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
    p_evt.add_argument("--calibration", default=None, help="Optional calibration.json room baseline profile.")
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

    p_srv = sub.add_parser(
        "serve",
        help="Run the zero-CDN local real-time HTTP/SSE waveform and alert dashboard.",
    )
    p_srv.add_argument("--host", default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1).")
    p_srv.add_argument("--port", type=int, default=8765, help="HTTP bind port (default: 8765).")
    p_srv.add_argument(
        "--source",
        choices=["simulate", "replay", "udp"],
        default="simulate",
        help="Frame source mode (default: simulate).",
    )
    p_srv.add_argument("--scenario", choices=AVAILABLE_SCENARIOS, default="eldercare_demo")
    p_srv.add_argument("--input", default=None, help="Offline .jsonl/.csv/.bin file for --source replay.")
    p_srv.add_argument("--udp-host", default="127.0.0.1", help="UDP bind host for --source udp.")
    p_srv.add_argument("--udp-port", type=int, default=5005, help="UDP bind port for --source udp.")
    p_srv.add_argument("--sample-rate-hz", type=float, default=20.0)
    p_srv.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (0 = max speed).")
    p_srv.add_argument("--no-loop", action="store_true", help="Stop after one cycle in simulate/replay mode.")
    p_srv.add_argument("--max-frames", type=int, default=None)
    p_srv.add_argument("--seed", type=int, default=42)
    p_srv.add_argument("--declared-source", default=None, help="Provenance hint for raw .bin replay files.")
    p_srv.add_argument(
        "--origin-verified-hardware",
        action="store_true",
        help="Mark live --source udp stream as LIVE_ESP32 / real_hardware (physical ESP32 ONLY).",
    )
    p_srv.add_argument(
        "--synthetic-source",
        action="store_true",
        help="Mark live --source udp loopback test feed as SIMULATED / synthetic.",
    )
    p_srv.add_argument("--presence-threshold", type=float, default=0.0)
    p_srv.add_argument("--presence-calib-frames", type=int, default=100)
    p_srv.add_argument("--inactivity-alert-s", type=float, default=0.0)
    p_srv.add_argument("--calibration", default=None, help="Optional calibration.json room baseline profile.")
    p_srv.set_defaults(func=_cmd_serve)

    p_ben = sub.add_parser(
        "benchmark",
        help="Run deterministic multi-scenario offline evaluation benchmark (Presence/Breathing/Fall/FAR/Latency) with optional HTML+SVG & JSON reports.",
    )
    p_ben.add_argument(
        "--scenarios",
        default=None,
        help=f"Comma-separated subset of scenarios (default: all 7: {','.join(BENCHMARK_SCENARIOS)}).",
    )
    p_ben.add_argument("--seeds", default="42", help="Comma-separated RNG seeds (default: 42).")
    p_ben.add_argument("--sample-rate-hz", type=float, default=20.0)
    p_ben.add_argument("--subcarriers", type=int, default=56)
    p_ben.add_argument("--calib-frames", type=int, default=100)
    p_ben.add_argument("--calibration", default=None, help="Optional calibration.json room baseline profile.")
    p_ben.add_argument("--out-json", default=None, help="Write full benchmark report JSON to path.")
    p_ben.add_argument("--out-html", default=None, help="Write zero-CDN single-file HTML+SVG report to path.")
    p_ben.add_argument("--compact", action="store_true")
    p_ben.set_defaults(func=_cmd_benchmark)

    p_cal = sub.add_parser(
        "calibrate",
        help="Compute a room environment calibration profile (calibration.json) from an empty-room CSI capture.",
    )
    p_cal.add_argument("--input", required=True, help="Empty-room CSI capture (.jsonl, .csv, or .bin).")
    p_cal.add_argument("--output", default=None, help="Optional path to save calibration.json.")
    p_cal.add_argument(
        "--export-header",
        default=None,
        help="Optional path to also export ready-to-compile C header (csi_calibration_config.h).",
    )
    p_cal.add_argument("--sample-rate-hz", type=float, default=20.0)
    p_cal.add_argument("--declared-source", default=None)
    p_cal.add_argument("--profile-name", default="default_room")
    p_cal.add_argument("--room-label", default="living_room")
    p_cal.add_argument("--presence-sigma-mult", type=float, default=3.5)
    p_cal.add_argument("--min-subcarrier-snr-db", type=float, default=6.0)
    p_cal.add_argument("--compact", action="store_true")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_fuse = sub.add_parser(
        "fuse",
        help="Fuse telemetry from 2+ synchronized ESP32 CSI nodes via window voting & SNR-weighted confidence.",
    )
    p_fuse.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more CSI files containing distinct node_id streams (space or comma separated).",
    )
    p_fuse.add_argument("--output", default=None, help="Optional path to write fused JSON report.")
    p_fuse.add_argument("--sample-rate-hz", type=float, default=20.0)
    p_fuse.add_argument("--declared-source", default=None)
    p_fuse.add_argument("--window-s", type=float, default=1.0)
    p_fuse.add_argument("--fall-vote-window-s", type=float, default=1.5)
    p_fuse.add_argument("--min-fall-quorum", type=int, default=2)
    p_fuse.add_argument("--presence-vote-threshold", type=float, default=0.5)
    p_fuse.add_argument("--presence-threshold", type=float, default=0.0)
    p_fuse.add_argument(
        "--calibration",
        nargs="*",
        default=None,
        help="Optional calibration.json file(s) applied per matching node_id (or shared if 1 file).",
    )
    p_fuse.add_argument("--include-timeline", action="store_true")
    p_fuse.add_argument("--compact", action="store_true")
    p_fuse.set_defaults(func=_cmd_fuse)

    p_exp = sub.add_parser(
        "export-firmware-config",
        help="Export a validated calibration.json profile as a ready-to-compile ESP-IDF C header (csi_calibration_config.h).",
    )
    p_exp.add_argument("--calibration", required=True, help="Input calibration.json path.")
    p_exp.add_argument("--output", required=True, help="Output C header path (e.g. csi_calibration_config.h).")
    p_exp.set_defaults(func=_cmd_export_firmware_config)

    p_eval = sub.add_parser(
        "eval-detector",
        help="Batch-replay ground-truth annotated JSONL CSI recordings through the multi-feature safety FSM and compute Precision/Recall/F1, latency (ms), confusion matrix & offline HTML report.",
    )
    p_eval.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more .jsonl recording files or directories containing *.jsonl recordings.",
    )
    p_eval.add_argument("--annotations", default=None, help="Optional ground-truth interval JSON manifest.")
    p_eval.add_argument("--calibration", default=None, help="Optional calibration.json room baseline profile.")
    p_eval.add_argument("--sample-rate-hz", type=float, default=20.0)
    p_eval.add_argument("--fall-doppler-threshold", type=float, default=1.05)
    p_eval.add_argument("--min-human-spread", type=float, default=0.35)
    p_eval.add_argument("--stillness-alert-s", type=float, default=10.0)
    p_eval.add_argument("--apnea-duration-s", type=float, default=4.5)
    p_eval.add_argument("--out-json", default=None, help="Write full evaluation report JSON to path.")
    p_eval.add_argument("--out-html", default=None, help="Write zero-CDN offline HTML+SVG evaluation report to path.")
    p_eval.add_argument("--fail-min-f1", type=float, default=None, help="Exit with code 2 if overall episode F1 falls below threshold.")
    p_eval.add_argument("--compact", action="store_true")
    p_eval.set_defaults(func=_cmd_eval_detector)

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
