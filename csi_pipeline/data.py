"""Loading processed recordings (output of :mod:`csi_pipeline.preprocess`)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config


@dataclass
class Recording:
    """One processed labeled recording held in memory."""

    recording_id: str
    label: str
    amplitude: np.ndarray      # (n_packets, 51) float32
    device_ts_us: np.ndarray   # (n_packets,) int64, unwrapped
    rssi: np.ndarray           # (n_packets,) int16
    seq: np.ndarray            # (n_packets,) int64

    @property
    def start_time(self) -> datetime:
        """Recording start parsed from the record_csi.py filename timestamp."""
        stamp = self.recording_id[len(self.label) + 1:]
        return datetime.strptime(stamp, "%Y%m%d_%H%M%S")

    @property
    def t_seconds(self) -> np.ndarray:
        return (self.device_ts_us - self.device_ts_us[0]) / 1e6


def load_recordings(processed_dir: Path = config.PROCESSED_DIR) -> list[Recording]:
    """Load every recording listed in the manifest, sorted by label then start time."""
    manifest_path = processed_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} not found - run `python -m csi_pipeline.preprocess` first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recs = []
    for entry in manifest["recordings"]:
        with np.load(processed_dir / entry["file"]) as d:
            recs.append(Recording(
                recording_id=str(d["recording_id"]), label=str(d["label"]),
                amplitude=d["amplitude"], device_ts_us=d["device_ts_us"],
                rssi=d["rssi"], seq=d["seq"],
            ))
    recs.sort(key=lambda r: (config.LABELS.index(r.label), r.recording_id))
    return recs
