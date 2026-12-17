"""Live / streaming inference: CSI lines -> rolling window -> model -> DSS.

Two interchangeable sources feed :meth:`LiveMonitor.ingest_line`:

* :class:`SerialSource` - reads ``CSI_DATA`` lines from the ESP32 over USB
  serial, exactly like ``record_csi.py`` (default COM4 @ 921600 baud).
  Requires the hardware; not verifiable without it.
* :class:`ReplaySource` - replays a recorded CSV in (scaled) real time using
  the device timestamps. For recordings used in training, the CV fold model
  that never saw that recording is used, so the replay is an honest preview.

All state is guarded by a lock because sources run in background threads
while the API reads snapshots.
"""

from __future__ import annotations

import csv
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import config
from .dss import DecisionEngine, DSSConfig
from .parsing import CsiParseError, csi_amplitude, parse_csi_line
from .predict import RoomStateClassifier

DEFAULT_PORT = "COM4"
DEFAULT_BAUD = 921600


class LiveMonitor:
    """Thread-safe rolling-window inference engine."""

    def __init__(self, classifier: RoomStateClassifier | None = None, dss_config: DSSConfig | None = None,
                 history: int = 900, max_alerts: int = 200) -> None:
        self.default_classifier = classifier or RoomStateClassifier()
        self.classifier = self.default_classifier
        self.dss_config = dss_config or DSSConfig()
        self.engine = DecisionEngine(self.dss_config)
        self.size = self.classifier.window_size
        self.step = self.classifier.window_step
        self._lock = threading.RLock()
        self._amp: deque[np.ndarray] = deque(maxlen=self.size)
        self._rssi: deque[int] = deque(maxlen=self.size)
        self._ts: deque[int] = deque(maxlen=self.size)
        self._arrivals: deque[float] = deque(maxlen=2000)
        self._since_last = 0
        self._last_raw_ts: int | None = None
        self._wrap_offset = 0
        self.decisions: deque[dict] = deque(maxlen=history)
        self.alerts: deque[dict] = deque(maxlen=max_alerts)
        self.packets_valid = 0
        self.packets_malformed = 0
        self.source = None
        self.source_info: dict = {"mode": "idle"}
        self.last_error: str | None = None

    # ------------------------------------------------------------------ data path
    def reset(self, classifier: RoomStateClassifier | None = None) -> None:
        with self._lock:
            self.classifier = classifier or self.default_classifier
            self.engine = DecisionEngine(self.dss_config)
            for d in (self._amp, self._rssi, self._ts, self._arrivals, self.decisions, self.alerts):
                d.clear()
            self._since_last = 0
            self._last_raw_ts: int | None = None
            self._wrap_offset = 0
            self.packets_valid = self.packets_malformed = 0
            self.last_error = None

    def ingest_line(self, line: str, now: float | None = None) -> dict | None:
        """Feed one raw line; returns a decision dict when a new window completes."""
        now = time.time() if now is None else now
        try:
            pkt = parse_csi_line(line)
        except CsiParseError:
            with self._lock:
                if line.startswith("CSI_DATA"):
                    self.packets_malformed += 1
            return None
        amp = csi_amplitude(pkt.csi)
        with self._lock:
            # Unwrap the uint32 microsecond counter (wraps every ~71.6 min).
            raw_ts = pkt.local_timestamp_us
            if self._last_raw_ts is not None and raw_ts < self._last_raw_ts - config.LOCAL_TIMESTAMP_MODULUS // 2:
                self._wrap_offset += config.LOCAL_TIMESTAMP_MODULUS
            self._last_raw_ts = raw_ts
            ts = raw_ts + self._wrap_offset
            if self._ts and ts <= self._ts[-1]:
                # device restarted / out of order: start a fresh window
                self._amp.clear(); self._rssi.clear(); self._ts.clear(); self._since_last = 0  # noqa: E702
            self._amp.append(amp)
            self._rssi.append(pkt.rssi)
            self._ts.append(ts)
            self._arrivals.append(now)
            self.packets_valid += 1
            self._since_last += 1
            if len(self._amp) < self.size or self._since_last < self.step:
                return None
            self._since_last = 0
            span = (self._ts[-1] - self._ts[0]) / 1e6
            if span <= 0 or span > config.MAX_WINDOW_DURATION_S:
                return None
            window = np.stack(self._amp)
            rssi = np.asarray(self._rssi, dtype=np.float64)
            fs = (self.size - 1) / span
            result = self.classifier.predict_window(window, rssi, fs)
            decision = self.engine.update(result["probabilities"], now).to_dict()
            record = {"t": now, "raw_label": result["label"], "raw_confidence": result["confidence"],
                      "probabilities": result["probabilities"], **{k: decision[k] for k in (
                          "state", "state_confidence", "status", "occupancy", "occupancy_probability",
                          "smoothed_probabilities", "message", "reasons", "candidate", "state_since")}}
            self.decisions.append(record)
            for a in decision["alerts"]:
                self.alerts.append(a)
            return record

    # ------------------------------------------------------------------ sources
    def start(self, source: "BaseSource", classifier: RoomStateClassifier | None = None) -> None:
        self.stop()
        self.reset(classifier)
        with self._lock:
            self.source = source
            self.source_info = source.info()
        source.start(self)

    def stop(self) -> None:
        src = self.source
        if src is not None:
            src.stop()
        with self._lock:
            self.source = None
            # keep the last source description so the UI can show what was running
            self.source_info = {**self.source_info, "mode": "idle"}

    def snapshot(self, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        with self._lock:
            # Only a running source can be "stale"; a replay that ended normally is not an outage.
            stale = self.engine.check_stale(now) if self.source is not None and self.source.running else None
            if stale is not None:
                self.alerts.append(asdict(stale))
            recent = [t for t in self._arrivals if now - t <= 2.0]
            running = self.source is not None and self.source.running
            info = dict(self.source_info)
            if self.source is not None:
                info.update(self.source.progress())
            return {
                "server_time": now,
                "source": {**info, "running": running, "error": self.last_error},
                "packets": {"valid": self.packets_valid, "malformed": self.packets_malformed,
                            "rate_hz": round(len(recent) / 2.0, 1), "buffered": len(self._amp),
                            "window_size": self.size},
                "latest": self.decisions[-1] if self.decisions else None,
                "n_decisions": len(self.decisions),
                "dss_config": self.dss_config.__dict__,
            }

    def history(self, limit: int = 300) -> list[dict]:
        with self._lock:
            return list(self.decisions)[-limit:]

    def recent_alerts(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return list(self.alerts)[-limit:][::-1]


class BaseSource:
    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.running = False

    def info(self) -> dict:  # pragma: no cover - overridden
        return {}

    def progress(self) -> dict:
        return {}

    def start(self, monitor: LiveMonitor) -> None:
        self._stop.clear()
        self.running = True
        self._thread = threading.Thread(target=self._safe_run, args=(monitor,), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=3)
        self.running = False

    def _safe_run(self, monitor: LiveMonitor) -> None:
        try:
            self.run(monitor)
        except Exception as err:  # surface errors in the API instead of dying silently
            monitor.last_error = f"{type(err).__name__}: {err}"
        finally:
            self.running = False

    def run(self, monitor: LiveMonitor) -> None:  # pragma: no cover - overridden
        raise NotImplementedError


class ReplaySource(BaseSource):
    """Replays a recorder CSV at ``speed`` x real time (device-clock pacing)."""

    def __init__(self, path: Path, speed: float = 1.0, loop: bool = False, model_note: str = "") -> None:
        super().__init__()
        if speed <= 0:
            raise ValueError("speed must be > 0")
        self.path = Path(path)
        self.speed = speed
        self.loop = loop
        self.model_note = model_note
        with self.path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            if "raw_csi_data" not in (reader.fieldnames or []):
                raise ValueError(f"{self.path.name} has no raw_csi_data column")
            self.lines = [row["raw_csi_data"] or "" for row in reader]
        self.position = 0

    def info(self) -> dict:
        return {"mode": "replay", "file": self.path.name, "speed": self.speed, "loop": self.loop,
                "model": self.model_note, "total_packets": len(self.lines)}

    def progress(self) -> dict:
        return {"position": self.position}

    def run(self, monitor: LiveMonitor) -> None:
        while not self._stop.is_set():
            t_wall0 = time.monotonic()
            t_dev0 = None
            for i, line in enumerate(self.lines):
                if self._stop.is_set():
                    return
                self.position = i + 1
                try:
                    dev = int(line.split(",", 19)[18])
                except (ValueError, IndexError):
                    dev = None
                if dev is not None:
                    if t_dev0 is None:
                        t_dev0 = dev
                    delay = (dev - t_dev0) / 1e6 / self.speed - (time.monotonic() - t_wall0)
                    if delay > 0:
                        self._stop.wait(min(delay, 1.0))
                monitor.ingest_line(line)
            if not self.loop:
                return


class SerialSource(BaseSource):
    """Reads CSI_DATA lines from the ESP32 serial port (csi_recv_router firmware)."""

    def __init__(self, port: str = DEFAULT_PORT, baud: int = DEFAULT_BAUD) -> None:
        super().__init__()
        self.port = port
        self.baud = baud
        self.lines_read = 0

    def info(self) -> dict:
        return {"mode": "serial", "port": self.port, "baud": self.baud,
                "model": "final model (trained on all 15 recordings)"}

    def progress(self) -> dict:
        return {"lines_read": self.lines_read}

    def run(self, monitor: LiveMonitor) -> None:
        import serial  # imported lazily so the API works without hardware

        with serial.Serial(self.port, self.baud, timeout=0.2) as esp:
            esp.reset_input_buffer()
            while not self._stop.is_set():
                raw = esp.readline()
                if not raw:
                    continue
                self.lines_read += 1
                line = raw.decode("utf-8", errors="replace").strip()
                if line.startswith("CSI_DATA,"):
                    monitor.ingest_line(line)


def list_serial_ports() -> list[dict]:
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    return [{"device": p.device, "description": p.description} for p in list_ports.comports()]
