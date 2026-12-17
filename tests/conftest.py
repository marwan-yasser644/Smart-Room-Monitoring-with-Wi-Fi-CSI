"""Shared test helpers: build synthetic CSI_DATA lines / CSV recordings in tmp dirs.

Synthetic data is used only to test code behaviour; it is never mixed with,
nor written next to, the real recordings in data/raw.
"""

from __future__ import annotations

import csv
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from csi_pipeline import config  # noqa: E402

MAC = "72:d3:c2:b9:d1:52"


def make_csi_values(rng: np.random.Generator, motion: float = 0.0, t: int = 0) -> list[int]:
    """128 int8 values with the real layout: invalid first word, zero guard bands."""
    vals = np.zeros(128, dtype=int)
    vals[:4] = [83, -80, 4, 0]
    for slot in config.USABLE_SLOTS:
        base = 15 + 3 * np.sin(slot / 5)
        mod = motion * np.sin(0.2 * t + slot / 7) + rng.normal(0, 0.5)
        mag = max(base + mod, 0)
        vals[2 * slot] = int(round(mag * 0.6))      # imag
        vals[2 * slot + 1] = int(round(mag * 0.8))  # real
    return vals.tolist()


def make_csi_line(seq: int, ts_us: int, values: list[int], rssi: int = -53) -> str:
    meta = [seq, MAC, rssi, 11, 1, 7, 0, 1, 1, 0, 0, 0, 1, -97, 0, 12, 0, ts_us, 0, 83, 1, len(values), 1]
    arr = "[" + ",".join(str(v) for v in values) + "]"
    return "CSI_DATA," + ",".join(str(m) for m in meta) + ',"' + arr + '"'


def write_recording(path: Path, label: str | None, n: int, motion: float = 0.0,
                    seed: int = 0, corrupt_rows: tuple[int, ...] = ()) -> Path:
    """Write a recorder-format CSV (``label=None`` -> unlabeled 2-column capture)."""
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 12, 17, 0, 0, 0)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["received_at", "label", "raw_csi_data"] if label else ["received_at", "raw_csi_data"])
        for i in range(n):
            line = make_csi_line(i, 1_000_000 + i * 10_000, make_csi_values(rng, motion, i))
            if i in corrupt_rows:
                line = line[:200] + "��" + line[210:]
            ts = (t0 + timedelta(milliseconds=10 * i)).isoformat(timespec="milliseconds")
            w.writerow([ts, label, line] if label else [ts, line])
    return path


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)
