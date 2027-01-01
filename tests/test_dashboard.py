"""Tests for the zero-CDN local HTTP/SSE dashboard and activity state machine."""

from __future__ import annotations

import json
import re
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from agent_csi_sense.cli import build_parser
from agent_csi_sense.dashboard import (
    DASHBOARD_CSP,
    ActivityState,
    ActivityStateMachine,
    DashboardConfig,
    DashboardServer,
    load_dashboard_html,
    source_badge_for,
)
from agent_csi_sense.models import (
    DataSourceType,
    EventSeverity,
    FeatureStatePacket,
    FrameSnapshot,
    SensingEvent,
    VitalEstimate,
    VitalStatus,
)
from agent_csi_sense.protocol import encode_adr018_frame, encode_feature_state, write_jsonl
from agent_csi_sense.simulator import SimulatorConfig, generate_synthetic_frames


def _http_get(url: str, timeout: float = 3.0) -> tuple[int, dict[str, str], str]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
        body = resp.read().decode("utf-8")
        return resp.status, headers, body


def _make_snapshot(
    ts: float,
    *,
    present: bool = False,
    motion: float = 0.0,
    fall: bool = False,
    accel: float = 0.0,
) -> FrameSnapshot:
    return FrameSnapshot(
        timestamp_s=ts,
        seq=int(ts * 20),
        node_id=1,
        presence_detected=present,
        presence_score=motion,
        presence_threshold=0.02,
        motion_energy=motion,
        phase_acceleration=accel,
        fall_detected=fall,
        breathing=VitalEstimate.unavailable(DataSourceType.SYNTHETIC),
        heart_rate=VitalEstimate.unavailable(DataSourceType.SYNTHETIC),
        data_source=DataSourceType.SYNTHETIC,
        is_simulated_or_unverified=True,
    )


def _make_event(ts: float, event_type: str, severity: EventSeverity = EventSeverity.WARNING) -> SensingEvent:
    return SensingEvent(
        event_id=f"evt-1-{int(ts * 100)}",
        timestamp_s=ts,
        node_id=1,
        event_type=event_type,
        severity=severity,
        confidence=0.85,
        message=event_type,
        data_source=DataSourceType.SYNTHETIC,
        is_simulated_or_unverified=True,
    )


def test_source_badge_mapping_is_honest() -> None:
    assert source_badge_for(DataSourceType.REAL_HARDWARE) == "LIVE_ESP32"
    assert source_badge_for(DataSourceType.SYNTHETIC) == "SIMULATED"
    assert source_badge_for(DataSourceType.REPLAY_SYNTHETIC) == "REPLAY"
    assert source_badge_for(DataSourceType.REPLAY_HARDWARE) == "REPLAY"
    assert source_badge_for(DataSourceType.REPLAY_UNKNOWN) == "REPLAY"


def test_dashboard_html_has_zero_external_cdn_references() -> None:
    html = load_dashboard_html()
    assert "SIMULATED" in html
    assert "REPLAY" in html
    assert "LIVE_ESP32" in html
    assert "clinical_grade" in html

    lowered = html.lower()
    assert "<script src=" not in lowered
    assert "<link rel=\"stylesheet\"" not in lowered
    assert "@import" not in lowered
    for banned in ("fonts.googleapis", "fonts.gstatic", "unpkg.com", "jsdelivr.net", "cdnjs."):
        assert banned not in lowered

    # Allow only the standard SVG XML namespace if present; disallow any other http(s) URL.
    urls = re.findall(r"https?://[^\s\"'<>)]+", html)
    external = [u for u in urls if u != "http://www.w3.org/2000/svg"]
    assert external == [], f"Unexpected external URLs in offline dashboard: {external}"


def test_activity_state_machine_transitions_and_recovery() -> None:
    fsm = ActivityStateMachine(walking_threshold=0.14, walking_hold_s=1.0, fall_hold_s=5.0, recovery_walk_frames=3)

    assert fsm.update(_make_snapshot(0.5, present=False), [])["state"] == ActivityState.EMPTY.value
    assert fsm.update(_make_snapshot(1.0, present=True, motion=0.05), [])["state"] == ActivityState.PRESENT.value
    assert fsm.update(_make_snapshot(2.0, present=True, motion=0.22), [])["state"] == ActivityState.WALKING.value

    fall_evt = _make_event(3.0, "fall_detected", EventSeverity.WARNING)
    assert fsm.update(_make_snapshot(3.0, present=True, motion=0.3, fall=True, accel=1.2), [fall_evt])["state"] == ActivityState.FALL_CANDIDATE.value
    # Stillness-induced presence_cleared MUST NOT cancel FALL_CANDIDATE prematurely.
    assert fsm.update(_make_snapshot(4.2, present=False, motion=0.005), [])["state"] == ActivityState.FALL_CANDIDATE.value

    still_evt = _make_event(5.0, "post_fall_stillness", EventSeverity.CRITICAL)
    assert fsm.update(_make_snapshot(5.0, present=False, motion=0.01), [still_evt])["state"] == ActivityState.POST_FALL_STILLNESS.value
    # Remains sticky even when low motion keeps presence_detected=False.
    assert fsm.update(_make_snapshot(6.0, present=False, motion=0.005), [])["state"] == ActivityState.POST_FALL_STILLNESS.value
    # Three consecutive walking frames recover out of POST_FALL_STILLNESS.
    fsm.update(_make_snapshot(7.0, present=True, motion=0.25), [])
    fsm.update(_make_snapshot(7.1, present=True, motion=0.25), [])
    assert fsm.update(_make_snapshot(7.2, present=True, motion=0.25), [])["state"] == ActivityState.WALKING.value
    # Departure clears state.
    assert fsm.update(_make_snapshot(9.5, present=False, motion=0.0), [])["state"] == ActivityState.EMPTY.value
    assert fsm.transition_count >= 5


def test_dashboard_simulate_http_endpoints_and_sse() -> None:
    cfg = DashboardConfig(
        host="127.0.0.1",
        port=0,
        mode="simulate",
        scenario="eldercare_demo",
        sample_rate_hz=20.0,
        speed=0.0,
        loop=False,
        max_frames=1100,
        seed=42,
        history_size=260,
    )
    with DashboardServer(cfg) as srv:
        # Wait until burst completes so fall & stillness events are populated.
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            st = srv.hub.build_status()
            if st["frames_processed"] >= 1100:
                break
            time.sleep(0.05)

        status_code, headers, html = _http_get(f"{srv.url}/")
        assert status_code == 200
        assert headers.get("content-security-policy") == DASHBOARD_CSP
        assert headers.get("x-content-type-options") == "nosniff"
        assert "agent-csi-sense" in html

        code_h, _, health_raw = _http_get(f"{srv.url}/api/health")
        assert code_h == 200
        assert json.loads(health_raw)["ok"] is True

        code_s, _, snap_raw = _http_get(f"{srv.url}/api/snapshot")
        assert code_s == 200
        snap = json.loads(snap_raw)
        st = snap["status"]
        assert st["source_badge"] == "SIMULATED"
        assert st["data_source"] == "synthetic"
        assert st["is_simulated_or_unverified"] is True
        assert st["clinical_grade"] is False
        assert st["frames_processed"] == 1100
        assert len(snap["frames"]) == 260
        assert len(snap["frames"][-1]["amp_row"]) == 56
        # Unavailable breathing stays null instead of fake zero.
        empty_tail = [f for f in snap["frames"] if not f["presence_detected"]]
        assert empty_tail and all(f["breathing_bpm"] is None for f in empty_tail)

        code_e, _, ev_raw = _http_get(f"{srv.url}/api/events?min_severity=warning&limit=50")
        assert code_e == 200
        ev_data = json.loads(ev_raw)
        ev_types = {e["event_type"] for e in ev_data["events"]}
        assert "fall_detected" in ev_types
        assert "post_fall_stillness" in ev_types

        with pytest.raises(urllib.error.HTTPError) as bad_sev:
            _http_get(f"{srv.url}/api/events?min_severity=bogus")
        assert bad_sev.value.code == 400

        with pytest.raises(urllib.error.HTTPError) as not_found:
            _http_get(f"{srv.url}/api/missing")
        assert not_found.value.code == 404

        # Verify SSE emits `event: init` with JSON snapshot.
        req = urllib.request.Request(f"{srv.url}/api/stream", method="GET")
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            assert "text/event-stream" in (resp.headers.get("Content-Type") or "")
            first_line = resp.readline().decode("utf-8").strip()
            data_line = resp.readline().decode("utf-8").strip()
            assert first_line == "event: init"
            assert data_line.startswith("data: ")
            init_obj = json.loads(data_line[6:])
            assert init_obj["status"]["source_badge"] == "SIMULATED"


def test_dashboard_replay_mode_and_provenance_guards(tmp_path: Path) -> None:
    frames = generate_synthetic_frames(SimulatorConfig(scenario="breathing", duration_s=1.0, seed=5))
    jsonl_path = tmp_path / "rec.jsonl"
    write_jsonl(jsonl_path, frames)

    # Honesty guards: simulate and replay may never claim real_hardware/LIVE_ESP32.
    with pytest.raises(ValueError):
        DashboardServer(DashboardConfig(mode="simulate", origin_verified_hardware=True))
    with pytest.raises(ValueError):
        DashboardServer(
            DashboardConfig(mode="replay", input_path=str(jsonl_path), origin_verified_hardware=True)
        )

    cfg = DashboardConfig(
        host="127.0.0.1",
        port=0,
        mode="replay",
        input_path=str(jsonl_path),
        speed=0.0,
        loop=False,
        presence_threshold=0.005,
    )
    with DashboardServer(cfg) as srv:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and srv.hub.build_status()["frames_processed"] < len(frames):
            time.sleep(0.02)
        _, _, raw = _http_get(f"{srv.url}/api/status")
        st = json.loads(raw)
        assert st["source_badge"] == "REPLAY"
        assert st["data_source"] == "replay_synthetic"
        assert st["is_simulated_or_unverified"] is True
        assert st["clinical_grade"] is False
        assert st["frames_processed"] == len(frames)


def test_dashboard_udp_live_esp32_and_unverified_badges() -> None:
    frames = generate_synthetic_frames(SimulatorConfig(scenario="breathing", duration_s=0.4, seed=9))
    sibling = encode_feature_state(FeatureStatePacket(node_id=1, seq=7))

    # Without origin flag, UDP stream MUST stay REPLAY / replay_unknown.
    with DashboardServer(
        DashboardConfig(host="127.0.0.1", port=0, mode="udp", udp_host="127.0.0.1", udp_port=0)
    ) as unverified_srv:
        st_u = unverified_srv.hub.build_status()
        assert st_u["source_badge"] == "REPLAY"
        assert st_u["data_source"] == "replay_unknown"
        assert st_u["is_simulated_or_unverified"] is True

    # With synthetic_source flag -> SIMULATED.
    with DashboardServer(
        DashboardConfig(
            host="127.0.0.1",
            port=0,
            mode="udp",
            udp_host="127.0.0.1",
            udp_port=0,
            synthetic_source=True,
        )
    ) as syn_srv:
        st_syn = syn_srv.hub.build_status()
        assert st_syn["source_badge"] == "SIMULATED"
        assert st_syn["data_source"] == "synthetic"
        assert syn_srv.udp_bound_port is not None
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.sendto(sibling, ("127.0.0.1", syn_srv.udp_bound_port))
            # Skip seq=2 to verify drop counter (=1).
            for fr in (frames[0], frames[1], frames[3]):
                sock.sendto(encode_adr018_frame(fr), ("127.0.0.1", syn_srv.udp_bound_port))
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and syn_srv.hub.build_status()["frames_processed"] < 3:
            time.sleep(0.02)
        st_after = syn_srv.hub.build_status()
        assert st_after["frames_processed"] == 3
        assert st_after["dropped_frames"] == 1
        assert st_after["skipped_sibling_packets"] == 1

    # With explicit hardware confirmation -> LIVE_ESP32 (still non-clinical!).
    with DashboardServer(
        DashboardConfig(
            host="127.0.0.1",
            port=0,
            mode="udp",
            udp_host="127.0.0.1",
            udp_port=0,
            origin_verified_hardware=True,
        )
    ) as hw_srv:
        st_hw = hw_srv.hub.build_status()
        assert st_hw["source_badge"] == "LIVE_ESP32"
        assert st_hw["data_source"] == "real_hardware"
        assert st_hw["is_simulated_or_unverified"] is False
        assert st_hw["clinical_grade"] is False


def test_cli_serve_parser_options() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "serve",
            "--port",
            "9001",
            "--source",
            "udp",
            "--udp-port",
            "5505",
            "--origin-verified-hardware",
        ]
    )
    assert args.command == "serve"
    assert args.port == 9001
    assert args.source == "udp"
    assert args.udp_port == 5505
    assert args.origin_verified_hardware is True


def test_vital_status_enum_smoke() -> None:
    assert VitalStatus.UNAVAILABLE.value == "unavailable"


def _http_request(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, object] | None = None,
    timeout: float = 3.0,
) -> tuple[int, dict[str, str], str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
        body = resp.read().decode("utf-8")
        return resp.status, resp_headers, body


def test_dashboard_ground_truth_labels_crud_and_dataset_export() -> None:
    cfg = DashboardConfig(
        host="127.0.0.1",
        port=0,
        mode="simulate",
        scenario="eldercare_demo",
        sample_rate_hz=20.0,
        speed=0.0,
        loop=False,
        max_frames=300,
        seed=42,
    )
    with DashboardServer(cfg) as srv:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and srv.hub.build_status()["frames_processed"] < 300:
            time.sleep(0.02)

        # 1. GET initial empty labels
        code, _, raw = _http_request(f"{srv.url}/api/labels")
        assert code == 200
        data = json.loads(raw)
        assert data["count"] == 0
        assert set(data["allowed_labels"]) == {"empty", "presence", "walking", "fall", "breathing_ref"}

        # 2. POST two ground-truth intervals
        code1, _, raw1 = _http_request(
            f"{srv.url}/api/labels",
            method="POST",
            payload={"label": "empty", "start_s": 0.0, "end_s": 5.0, "note": "baseline"},
        )
        assert code1 == 201
        lbl1 = json.loads(raw1)["created"]
        assert lbl1["id"] == "lbl-0001"
        assert lbl1["clinical_grade"] is False

        code2, _, raw2 = _http_request(
            f"{srv.url}/api/labels",
            method="POST",
            payload={
                "label": "breathing_ref",
                "start_s": 10.0,
                "end_s": 14.95,
                "breathing_bpm_ref": 15.0,
                "note": "belt ref",
            },
        )
        assert code2 == 201
        lbl2 = json.loads(raw2)["created"]
        assert lbl2["breathing_bpm_ref"] == 15.0

        # Invalid label rejected with 400
        with pytest.raises(urllib.error.HTTPError) as bad_lbl:
            _http_request(
                f"{srv.url}/api/labels",
                method="POST",
                payload={"label": "invalid_class", "start_s": 1.0, "end_s": 2.0},
            )
        assert bad_lbl.value.code == 400

        # 3. Export full annotated JSONL dataset + labeled_only subset
        code_exp, hdrs_exp, ndjson_all = _http_request(f"{srv.url}/api/export-dataset")
        assert code_exp == 200
        assert "application/x-ndjson" in hdrs_exp.get("content-type", "")
        assert "csi_labeled_dataset.jsonl" in hdrs_exp.get("content-disposition", "")
        rows_all = [json.loads(line) for line in ndjson_all.splitlines() if line.strip()]
        assert len(rows_all) == 300
        assert len(rows_all[0]["i_values"]) == 56
        assert rows_all[0]["ground_truth_label"] == "empty"
        assert rows_all[0]["clinical_grade"] is False
        assert rows_all[0]["is_simulated_or_unverified"] is True

        br_rows = [r for r in rows_all if r["ground_truth_label"] == "breathing_ref"]
        assert len(br_rows) >= 90
        assert all(r["ground_truth_breathing_bpm"] == 15.0 for r in br_rows)

        _, _, ndjson_only = _http_request(f"{srv.url}/api/export-dataset?labeled_only=1")
        rows_only = [json.loads(line) for line in ndjson_only.splitlines() if line.strip()]
        assert 0 < len(rows_only) < 300
        assert all(r["ground_truth_label"] is not None for r in rows_only)

        # 4. DELETE single label by ID, then 404 on repeat, then DELETE ?all=1
        code_d1, _, raw_d1 = _http_request(f"{srv.url}/api/labels/{lbl1['id']}", method="DELETE")
        assert code_d1 == 200
        assert json.loads(raw_d1)["count"] == 1

        with pytest.raises(urllib.error.HTTPError) as missing_del:
            _http_request(f"{srv.url}/api/labels/{lbl1['id']}", method="DELETE")
        assert missing_del.value.code == 404

        code_da, _, raw_da = _http_request(f"{srv.url}/api/labels?all=1", method="DELETE")
        assert code_da == 200
        assert json.loads(raw_da)["count"] == 0

