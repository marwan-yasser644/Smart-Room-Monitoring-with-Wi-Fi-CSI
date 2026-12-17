"""Prediction interface: new CSI data -> per-window class probabilities (+ DSS).

Accepted inputs:

* a recorder CSV (``received_at,label,raw_csi_data`` - the label column is
  ignored for prediction, and is optional),
* a raw serial log / text file whose lines start with ``CSI_DATA,``,
* in code: a list of raw ``CSI_DATA`` lines, or amplitude windows.

Usage::

    python -m csi_pipeline.predict path/to/file.csv [--json] [--windows]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from . import config
from .dss import DecisionEngine, DSSConfig
from .features import FEATURE_NAMES, extract_windows, window_features
from .parsing import CsiParseError, csi_amplitude, parse_csi_line
from .preprocess import unwrap_timestamps


@dataclass
class PacketBatch:
    """Parsed packets from an input source (malformed lines counted, not used)."""

    amplitude: np.ndarray
    rssi: np.ndarray
    device_ts_us: np.ndarray
    n_lines: int
    n_malformed: int

    @property
    def n_valid(self) -> int:
        return len(self.amplitude)


def packets_from_lines(lines) -> PacketBatch:
    """Parse raw CSI_DATA lines; non-CSI or malformed lines are skipped and counted."""
    csi, rssi, ts = [], [], []
    n_lines = n_bad = 0
    for line in lines:
        n_lines += 1
        try:
            pkt = parse_csi_line(line)
        except CsiParseError:
            n_bad += 1
            continue
        csi.append(pkt.csi)
        rssi.append(pkt.rssi)
        ts.append(pkt.local_timestamp_us)
    if csi:
        amp = csi_amplitude(np.stack(csi))
        ts_arr = unwrap_timestamps(np.asarray(ts, dtype=np.int64))
    else:
        amp, ts_arr = np.empty((0, len(config.USABLE_SLOTS)), np.float32), np.empty(0, np.int64)
    return PacketBatch(amp, np.asarray(rssi, dtype=np.float64), ts_arr, n_lines, n_bad)


def read_csi_text(text: str) -> PacketBatch:
    """Parse recorder-CSV text or raw CSI_DATA log text."""
    if text.startswith("﻿"):
        text = text[1:]
    if text.startswith("received_at"):
        reader = csv.DictReader(io.StringIO(text, newline=""))
        if "raw_csi_data" not in (reader.fieldnames or []):
            raise ValueError("CSV has no 'raw_csi_data' column")
        return packets_from_lines(row["raw_csi_data"] or "" for row in reader)
    return packets_from_lines(line for line in text.splitlines() if line.strip())


def read_csi_file(path: Path) -> PacketBatch:
    """Read a recorder CSV or a raw CSI_DATA log."""
    return read_csi_text(Path(path).read_text(encoding="utf-8", errors="replace"))


class RoomStateClassifier:
    """Loads the trained pipeline + its configuration and predicts windows."""

    def __init__(self, model_path: Path = config.MODEL_PATH, config_path: Path = config.MODEL_CONFIG_PATH) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} not found - run `python -m csi_pipeline.train` first")
        self.model = joblib.load(model_path)
        self.config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.feature_names: list[str] = self.config["feature_names"]
        self.labels: list[str] = self.config["labels"]
        self.window_size: int = self.config["window_size_packets"]
        self.window_step: int = self.config["window_step_packets"]
        if list(config.USABLE_SLOTS) != self.config["usable_slots"]:
            raise ValueError("model was trained with a different sub-carrier selection")
        self._cols = [FEATURE_NAMES.index(f) for f in self.feature_names]
        self._class_idx = [list(self.model.classes_).index(lbl) for lbl in self.labels]

    def predict_features(self, X_full: np.ndarray) -> np.ndarray:
        """Probabilities ``(n, 3)`` in ``self.labels`` order from full feature rows."""
        X = np.atleast_2d(X_full)[:, self._cols]
        return self.model.predict_proba(X)[:, self._class_idx]

    def predict_window(self, amplitude: np.ndarray, rssi: np.ndarray,
                       fs: float = config.NOMINAL_PACKET_RATE_HZ) -> dict:
        """Predict one window of consecutive packets."""
        proba = self.predict_features(window_features(amplitude, rssi, fs)[None, :])[0]
        return self._result(proba)

    def predict_batch(self, batch: PacketBatch) -> list[dict]:
        """Sliding-window predictions over a continuous packet stream."""
        X, starts = extract_windows(batch.amplitude, batch.rssi, batch.device_ts_us,
                                    self.window_size, self.window_step)
        if not len(X):
            return []
        t0 = batch.device_ts_us[0]
        out = []
        for s, proba in zip(starts, self.predict_features(X)):
            r = self._result(proba)
            r["start_packet"] = int(s)
            r["t_start_s"] = round(float((batch.device_ts_us[s] - t0) / 1e6), 3)
            r["t_end_s"] = round(float((batch.device_ts_us[s + self.window_size - 1] - t0) / 1e6), 3)
            out.append(r)
        return out

    def _result(self, proba: np.ndarray) -> dict:
        i = int(np.argmax(proba))
        return {"label": self.labels[i], "confidence": round(float(proba[i]), 4),
                "probabilities": {lbl: round(float(p), 4) for lbl, p in zip(self.labels, proba)}}


def analyze_file(path: Path, classifier: RoomStateClassifier | None = None,
                 dss_config: DSSConfig | None = None) -> dict:
    """Full offline analysis: parse -> windows -> predictions -> DSS timeline + summary."""
    return analyze_batch(read_csi_file(path), Path(path).name, classifier, dss_config)


def analyze_batch(batch: PacketBatch, name: str, classifier: RoomStateClassifier | None = None,
                  dss_config: DSSConfig | None = None) -> dict:
    """Same as :func:`analyze_file` for already-parsed packets."""
    clf = classifier or RoomStateClassifier()
    windows = clf.predict_batch(batch)
    engine = DecisionEngine(dss_config)
    timeline = []
    for w in windows:
        d = engine.update(w["probabilities"], w["t_end_s"])
        w["dss"] = d.to_dict()
        timeline.append(d)
    counts = {lbl: sum(w["label"] == lbl for w in windows) for lbl in clf.labels}
    mean_proba = ({lbl: round(float(np.mean([w["probabilities"][lbl] for w in windows])), 4) for lbl in clf.labels}
                  if windows else {})
    final = timeline[-1].to_dict() if timeline else None
    return {
        "file": name,
        "packets": {"lines": batch.n_lines, "valid": batch.n_valid, "malformed": batch.n_malformed},
        "n_windows": len(windows),
        "window_label_counts": counts,
        "mean_probabilities": mean_proba,
        "overall_label": max(mean_proba, key=mean_proba.get) if mean_proba else None,
        "final_decision": final,
        "alerts": [a for d in timeline for a in d.to_dict()["alerts"]],
        "windows": windows,
        "warning": None if windows else f"fewer than {clf.window_size} valid packets - no window to classify",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Classify room state from a CSI recording.")
    ap.add_argument("file", type=Path)
    ap.add_argument("--json", action="store_true", help="print the full JSON result")
    ap.add_argument("--windows", action="store_true", help="print every window prediction")
    args = ap.parse_args(argv)
    try:
        res = analyze_file(args.file)
    except (FileNotFoundError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    p = res["packets"]
    print(f"File: {res['file']}")
    print(f"Packets: {p['valid']} valid, {p['malformed']} malformed/non-CSI of {p['lines']} lines")
    print(f"Windows: {res['n_windows']}  per-window labels: {res['window_label_counts']}")
    if res["warning"]:
        print("WARNING:", res["warning"])
        return 0
    if args.windows:
        for w in res["windows"]:
            print(f"  {w['t_start_s']:6.1f}-{w['t_end_s']:6.1f}s  {w['label']:14s} conf={w['confidence']:.2f}  "
                  f"DSS={w['dss']['state']} ({w['dss']['status']})")
    print(f"Mean probabilities: {res['mean_probabilities']}  -> overall: {res['overall_label']}")
    fd = res["final_decision"]
    print(f"DSS final state: {fd['state']} ({fd['status']}, conf {fd['state_confidence']:.2f}) - {fd['message']}")
    print(f"DSS occupancy: {fd['occupancy']} (P={fd['occupancy_probability']:.2f})")
    for a in res["alerts"]:
        print(f"  ALERT [{a['level']}] t={a['timestamp']:.1f}s {a['title']}: {a['message']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
