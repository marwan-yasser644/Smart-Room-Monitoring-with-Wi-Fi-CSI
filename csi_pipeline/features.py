"""Phase D: windowing and feature extraction.

Individual packets are *not* treated as independent observations: features
are computed over sliding windows of ``config.WINDOW_SIZE`` consecutive
packets (~3 s at ~100 Hz) taken from a single recording, advanced by
``config.WINDOW_STEP`` packets (~1 s).

Signal facts that drove the design (see reports/eda_summary.md and figures):

* The amplitude stream contains frequent **common-mode dips**: single packets
  where all 51 sub-carriers drop together (ESP32 AGC / frame scaling). They
  dominate plain standard deviations, so robust variants exclude them.
* A walking person mostly produces **slow (0.2-2 Hz) changes of the overall
  level and of the sub-carrier shape**; a still person mostly changes the
  **static attenuation / multipath profile**.

Notation per window: ``A[t, k]`` = |H| of packet t, sub-carrier k (51 usable);
``p[t] = mean_k A[t, k]`` (packet level); dip packets = ``p < 0.75 * median(p)``;
``S[t, k] = A[t, k] / p[t]`` (per-packet normalized shape, removes gain scaling).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from . import config

DIP_THRESHOLD = 0.75
SMOOTH_PACKETS = 25           # ~0.25 s median filter for the "slow level" series
N_PROFILE_BANDS = 6
LOW_BAND_HZ = (0.2, 2.0)      # typical body-motion band
TOTAL_BAND_HZ = (0.2, 10.0)


@dataclass(frozen=True)
class FeatureDef:
    name: str
    group: str   # "static" depends on absolute level/profile; "dynamic" on change over time
    description: str
    rationale: str


FEATURES: tuple[FeatureDef, ...] = (
    FeatureDef("level_median", "static", "median of packet level p",
               "a body in the room absorbs/reflects energy and changes the received level"),
    FeatureDef("level_iqr", "dynamic", "inter-quartile range of p", "robust spread of the level"),
    FeatureDef("level_min", "dynamic", "minimum of p", "captures deepest dips / fades"),
    FeatureDef("level_max", "dynamic", "maximum of p", "upper envelope of the level"),
    FeatureDef("level_range", "dynamic", "max(p) - min(p)", "total level excursion in the window"),
    FeatureDef("amp_std_mean", "dynamic", "mean over k of std_t A[t,k]",
               "classic CSI variability measure (sensitive to dips)"),
    FeatureDef("amp_var_mean", "dynamic", "mean over k of var_t A[t,k]", "variance form of the above"),
    FeatureDef("amp_range_mean", "dynamic", "mean over k of (max_t - min_t) A[t,k]",
               "per-sub-carrier excursion"),
    FeatureDef("dip_fraction", "dynamic", "fraction of packets with p < 0.75*median(p)",
               "rate of common-mode drops; body motion can trigger gain/fade events"),
    FeatureDef("slow_level_std_rel", "dynamic", "std of 25-packet median-filtered p, / median(p)",
               "slow (sub-second+) level changes from a moving body; robust to single-packet dips"),
    FeatureDef("slow_level_range_rel", "dynamic", "range of median-filtered p, / median(p)",
               "largest slow level change in the window"),
    FeatureDef("level_diff_rel", "dynamic", "mean |p[t]-p[t-1]| over non-dip packets, / median(p)",
               "packet-to-packet level change (temporal derivative)"),
    FeatureDef("shape_std_mean", "dynamic", "mean over k of std_t S[t,k] (non-dip packets)",
               "multipath-shape change independent of overall gain"),
    FeatureDef("shape_iqr_mean", "dynamic", "mean over k of IQR_t S[t,k] (non-dip packets)",
               "robust multipath-shape change"),
    FeatureDef("shape_diff_mean", "dynamic", "mean |S[t]-S[t-1]| (non-dip packets)",
               "fast shape change (temporal derivative of shape)"),
    FeatureDef("pc1_ratio", "dynamic", "explained-variance ratio of the 1st principal component of "
               "centered non-dip A", "motion produces correlated changes across sub-carriers"),
    FeatureDef("lowfreq_energy_ratio", "dynamic", "share of spectral power of the dip-clipped, "
               "de-meaned p in 0.2-2 Hz relative to 0.2-10 Hz",
               "walking modulates the channel at body-motion frequencies"),
    FeatureDef("rssi_mean", "static", "mean RSSI (dBm)", "received power, affected by body presence"),
    FeatureDef("rssi_std", "dynamic", "std of RSSI", "power fluctuation from motion"),
) + tuple(
    FeatureDef(f"profile_band_{i}", "static", f"time-mean of S over sub-carrier band {i} of {N_PROFILE_BANDS}",
               "static frequency-selective multipath pattern; a body changes which paths add/cancel")
    for i in range(N_PROFILE_BANDS)
)

FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in FEATURES)
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "all": FEATURE_NAMES,
    "dynamic_only": tuple(f.name for f in FEATURES if f.group == "dynamic"),
}


def _band_power_ratio(x: np.ndarray, fs: float) -> float:
    """Power share of ``LOW_BAND_HZ`` within ``TOTAL_BAND_HZ`` (uniform-sampling approximation)."""
    x = x - x.mean()
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    total = spec[(freqs >= TOTAL_BAND_HZ[0]) & (freqs <= TOTAL_BAND_HZ[1])].sum()
    low = spec[(freqs >= LOW_BAND_HZ[0]) & (freqs <= LOW_BAND_HZ[1])].sum()
    return float(low / total) if total > 0 else 0.0


def window_features(amp: np.ndarray, rssi: np.ndarray, fs: float = config.NOMINAL_PACKET_RATE_HZ) -> np.ndarray:
    """Compute the feature vector (order = ``FEATURE_NAMES``) for one window.

    Args:
        amp: ``(W, 51)`` amplitudes of consecutive packets.
        rssi: ``(W,)`` RSSI values of the same packets.
        fs: packet rate used for the spectral feature.
    """
    amp = np.asarray(amp, dtype=np.float64)
    if amp.ndim != 2 or amp.shape[1] != len(config.USABLE_SLOTS) or len(amp) < 10:
        raise ValueError(f"expected (W>=10, {len(config.USABLE_SLOTS)}) amplitudes, got {amp.shape}")
    p = amp.mean(axis=1)
    med = float(np.median(p))
    if med <= 0:
        raise ValueError("window has zero median amplitude (no signal)")
    good = p >= DIP_THRESHOLD * med
    if good.sum() < 10:  # degenerate: almost all packets are dips
        good = np.ones_like(good)
    shape = amp / np.maximum(p[:, None], 1e-9)
    sg, ag = shape[good], amp[good]
    smooth = median_filter(p, size=SMOOTH_PACKETS, mode="nearest")
    pg = p[good]

    centered = ag - ag.mean(axis=0)
    sv = np.linalg.svd(centered, compute_uv=False) ** 2
    pc1 = float(sv[0] / sv.sum()) if sv.sum() > 0 else 0.0

    q25, q75 = np.percentile(sg, [25, 75], axis=0)
    mean_shape = shape.mean(axis=0)
    bands = np.array_split(mean_shape, N_PROFILE_BANDS)

    values = {
        "level_median": med,
        "level_iqr": float(np.subtract(*np.percentile(p, [75, 25]))),
        "level_min": float(p.min()),
        "level_max": float(p.max()),
        "level_range": float(p.max() - p.min()),
        "amp_std_mean": float(amp.std(axis=0).mean()),
        "amp_var_mean": float(amp.var(axis=0).mean()),
        "amp_range_mean": float((amp.max(axis=0) - amp.min(axis=0)).mean()),
        "dip_fraction": float(1 - good.mean()),
        "slow_level_std_rel": float(smooth.std() / med),
        "slow_level_range_rel": float((smooth.max() - smooth.min()) / med),
        "level_diff_rel": float(np.abs(np.diff(pg)).mean() / med) if len(pg) > 1 else 0.0,
        "shape_std_mean": float(sg.std(axis=0).mean()),
        "shape_iqr_mean": float((q75 - q25).mean()),
        "shape_diff_mean": float(np.abs(np.diff(sg, axis=0)).mean()) if len(sg) > 1 else 0.0,
        "pc1_ratio": pc1,
        "lowfreq_energy_ratio": _band_power_ratio(np.maximum(p, DIP_THRESHOLD * med), fs),
        "rssi_mean": float(np.mean(rssi)),
        "rssi_std": float(np.std(rssi)),
    }
    for i, b in enumerate(bands):
        values[f"profile_band_{i}"] = float(b.mean())
    return np.array([values[n] for n in FEATURE_NAMES], dtype=np.float64)


def window_starts(n_packets: int, size: int = config.WINDOW_SIZE, step: int = config.WINDOW_STEP) -> list[int]:
    """Start indices of all complete windows in a stream of ``n_packets``."""
    return list(range(0, n_packets - size + 1, step)) if n_packets >= size else []


def extract_windows(amp: np.ndarray, rssi: np.ndarray, device_ts_us: np.ndarray | None = None,
                    size: int = config.WINDOW_SIZE, step: int = config.WINDOW_STEP) -> tuple[np.ndarray, list[int]]:
    """Feature matrix for every valid window of one continuous recording.

    Windows whose device-clock span exceeds ``config.MAX_WINDOW_DURATION_S``
    (heavy packet loss) are skipped. Returns ``(X, starts)``.
    """
    rows, starts = [], []
    for s in window_starts(len(amp), size, step):
        fs = config.NOMINAL_PACKET_RATE_HZ
        if device_ts_us is not None:
            span = (device_ts_us[s + size - 1] - device_ts_us[s]) / 1e6
            if span <= 0 or span > config.MAX_WINDOW_DURATION_S:
                continue
            fs = (size - 1) / span
        rows.append(window_features(amp[s:s + size], rssi[s:s + size], fs))
        starts.append(s)
    X = np.vstack(rows) if rows else np.empty((0, len(FEATURE_NAMES)))
    return X, starts


def build_dataset(recordings, size: int = config.WINDOW_SIZE,
                  step: int = config.WINDOW_STEP) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Windows from all recordings -> ``(X, y, groups, meta)``; groups = recording id."""
    Xs, ys, gs, meta = [], [], [], []
    for rec in recordings:
        X, starts = extract_windows(rec.amplitude, rec.rssi, rec.device_ts_us, size, step)
        Xs.append(X)
        ys += [rec.label] * len(X)
        gs += [rec.recording_id] * len(X)
        meta += [{"recording_id": rec.recording_id, "start_packet": s,
                  "t_start_s": float((rec.device_ts_us[s] - rec.device_ts_us[0]) / 1e6)} for s in starts]
    return np.vstack(Xs), np.asarray(ys), np.asarray(gs), meta
