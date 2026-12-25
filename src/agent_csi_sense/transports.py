"""Hardware-decoupled CSI acquisition transports (Simulator, Replay, UDP, Serial)."""

from __future__ import annotations

import json
import socket
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from agent_csi_sense.models import CsiFrame, DataSourceType
from agent_csi_sense.protocol import (
    ProtocolError,
    frame_from_json_record,
    load_frames,
    parse_adr018_stream,
    parse_esp_csi_csv_line,
)
from agent_csi_sense.simulator import SimulatorConfig, generate_synthetic_frames


class CsiSource(ABC):
    """Abstract frame source decoupling DSP/detection from physical hardware."""

    @property
    @abstractmethod
    def data_source(self) -> DataSourceType:
        """Honest provenance tag for frames emitted by this source."""

    @abstractmethod
    def iter_frames(self, *, max_frames: int | None = None) -> Iterator[CsiFrame]:
        """Yield CSI frames until exhaustion, timeout, or `max_frames`."""


class SimulatorSource(CsiSource):
    """In-memory deterministic synthetic CSI generator (always `SYNTHETIC`)."""

    def __init__(self, config: SimulatorConfig | None = None) -> None:
        self.config = config or SimulatorConfig()

    @property
    def data_source(self) -> DataSourceType:
        return DataSourceType.SYNTHETIC

    def iter_frames(self, *, max_frames: int | None = None) -> Iterator[CsiFrame]:
        frames = generate_synthetic_frames(self.config)
        limit = len(frames) if max_frames is None else min(len(frames), max_frames)
        yield from frames[:limit]


class ReplayFileSource(CsiSource):
    """Offline file replay source preserving honest `replay_*` provenance."""

    def __init__(
        self,
        path: Path | str,
        *,
        sample_rate_hz: float = 20.0,
        declared_source: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.sample_rate_hz = sample_rate_hz
        self.declared_source = declared_source
        self.skipped_packets: list[dict[str, Any]] = []
        self._frames, self.skipped_packets = load_frames(
            self.path,
            sample_rate_hz=sample_rate_hz,
            declared_source=declared_source,
        )
        sources = {f.data_source for f in self._frames}
        if len(sources) == 1:
            self._source = next(iter(sources))
        elif DataSourceType.REPLAY_SYNTHETIC in sources:
            self._source = DataSourceType.REPLAY_SYNTHETIC
        else:
            self._source = DataSourceType.REPLAY_UNKNOWN

    @property
    def data_source(self) -> DataSourceType:
        return self._source

    def iter_frames(self, *, max_frames: int | None = None) -> Iterator[CsiFrame]:
        limit = len(self._frames) if max_frames is None else min(len(self._frames), max_frames)
        yield from self._frames[:limit]


class UdpCsiReceiver(CsiSource):
    """Live UDP receiver for ESP32 ADR-018 frames with sibling-packet demux.

    Safety rule: `data_source` defaults to `REPLAY_UNKNOWN` unless the caller
    explicitly sets `origin_verified_hardware=True` (physical ESP32 feed) or
    `source_override=DataSourceType.SYNTHETIC` (loopback test feed).
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5005,
        *,
        timeout_s: float = 1.0,
        duration_s: float | None = None,
        sample_rate_hz: float = 20.0,
        origin_verified_hardware: bool = False,
        source_override: DataSourceType | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self.duration_s = duration_s
        self.sample_rate_hz = float(sample_rate_hz)
        if source_override is not None:
            self._source = source_override
        elif origin_verified_hardware:
            self._source = DataSourceType.REAL_HARDWARE
        else:
            self._source = DataSourceType.REPLAY_UNKNOWN

        self._sock: socket.socket | None = None
        self.bound_port: int | None = None
        self.skipped_packets: list[dict[str, Any]] = []
        self.parse_errors = 0
        self.drop_count = 0
        self._last_seq_by_node: dict[int, int] = {}

    @property
    def data_source(self) -> DataSourceType:
        return self._source

    def open(self) -> None:
        if self._sock is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((self.host, self.port))
        sock.settimeout(self.timeout_s)
        self._sock = sock
        self.bound_port = int(sock.getsockname()[1])

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def __enter__(self) -> UdpCsiReceiver:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def iter_frames(
        self,
        *,
        max_frames: int | None = None,
        stop_event: threading.Event | None = None,
    ) -> Iterator[CsiFrame]:
        self.open()
        assert self._sock is not None
        start = time.monotonic()
        emitted = 0

        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    return
                if max_frames is not None and emitted >= max_frames:
                    return
                if self.duration_s is not None and (time.monotonic() - start) >= self.duration_s:
                    return
                try:
                    data, _addr = self._sock.recvfrom(4096)
                except TimeoutError:
                    if stop_event is not None and stop_event.is_set():
                        return
                    if self.duration_s is not None and (time.monotonic() - start) >= self.duration_s:
                        return
                    continue

                rel_ts = time.monotonic() - start
                frames, skipped, _ = parse_adr018_stream(
                    data,
                    sample_rate_hz=self.sample_rate_hz,
                    start_timestamp_s=rel_ts,
                    data_source=self._source,
                )
                self.skipped_packets.extend(skipped)
                if not frames and not skipped:
                    self.parse_errors += 1
                for frame in frames:
                    prev = self._last_seq_by_node.get(frame.node_id)
                    if prev is not None and frame.seq > prev + 1:
                        self.drop_count += frame.seq - prev - 1
                    self._last_seq_by_node[frame.node_id] = frame.seq
                    yield frame
                    emitted += 1
                    if max_frames is not None and emitted >= max_frames:
                        return
        finally:
            self.close()


def parse_serial_line(
    line: str,
    *,
    timestamp_s: float = 0.0,
    sample_rate_hz: float = 20.0,
    data_source: DataSourceType = DataSourceType.REPLAY_UNKNOWN,
) -> CsiFrame | None:
    """Decode one UART/USB-CDC line (JSON record or Espressif `CSI_DATA,...` CSV)."""
    stripped = line.strip()
    if not stripped:
        return None
    if stripped.startswith("{"):
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ProtocolError(f"Malformed JSON serial line: {exc}") from exc
        if "timestamp_s" not in record:
            record["timestamp_s"] = timestamp_s
        if "data_source" not in record:
            record["data_source"] = data_source.value
        return frame_from_json_record(record, is_replay=False)
    if stripped.startswith("CSI_DATA,"):
        frame = parse_esp_csi_csv_line(
            stripped,
            sample_rate_hz=sample_rate_hz,
            data_source=data_source,
        )
        if frame is not None:
            return frame.model_copy(update={"timestamp_s": timestamp_s})
    return None


class SerialCsiReceiver(CsiSource):
    """Optional pyserial-backed UART/USB-CDC CSI receiver (lazy dependency)."""

    def __init__(
        self,
        port: str,
        baudrate: int = 921600,
        *,
        timeout_s: float = 1.0,
        duration_s: float | None = None,
        sample_rate_hz: float = 20.0,
        origin_verified_hardware: bool = False,
    ) -> None:
        self.port = port
        self.baudrate = int(baudrate)
        self.timeout_s = float(timeout_s)
        self.duration_s = duration_s
        self.sample_rate_hz = float(sample_rate_hz)
        self._source = (
            DataSourceType.REAL_HARDWARE
            if origin_verified_hardware
            else DataSourceType.REPLAY_UNKNOWN
        )

    @property
    def data_source(self) -> DataSourceType:
        return self._source

    def iter_frames(self, *, max_frames: int | None = None) -> Iterator[CsiFrame]:
        try:
            import serial  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "pyserial is not installed. Run `uv sync --extra serial` to enable SerialCsiReceiver."
            ) from exc

        start = time.monotonic()
        emitted = 0
        with serial.Serial(self.port, self.baudrate, timeout=self.timeout_s) as ser:
            while True:
                if max_frames is not None and emitted >= max_frames:
                    return
                if self.duration_s is not None and (time.monotonic() - start) >= self.duration_s:
                    return
                raw = ser.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="ignore")
                try:
                    frame = parse_serial_line(
                        line,
                        timestamp_s=time.monotonic() - start,
                        sample_rate_hz=self.sample_rate_hz,
                        data_source=self._source,
                    )
                except ProtocolError:
                    continue
                if frame is not None:
                    yield frame
                    emitted += 1
