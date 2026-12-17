import numpy as np
import pytest

from csi_pipeline import config
from csi_pipeline.features import (FEATURE_NAMES, FEATURE_SETS, FEATURES, extract_windows,
                                   window_features, window_starts)


def _static(n=300, level=20.0, seed=0):
    rng = np.random.default_rng(seed)
    base = level + 3 * np.sin(np.arange(51) / 6)
    return base + rng.normal(0, 0.3, size=(n, 51)), np.full(n, -50.0)


def test_feature_vector_shape_and_finite():
    amp, rssi = _static()
    f = window_features(amp, rssi)
    assert f.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(f))


def test_every_feature_documented():
    assert len({f.name for f in FEATURES}) == len(FEATURES)
    assert all(f.description and f.rationale and f.group in ("static", "dynamic") for f in FEATURES)
    assert set(FEATURE_SETS["dynamic_only"]) < set(FEATURE_SETS["all"])


def test_motion_increases_dynamic_features():
    amp, rssi = _static()
    t = np.arange(300)[:, None]
    moving = amp * (1 + 0.15 * np.sin(2 * np.pi * 1.0 * t / 100 + np.arange(51) / 8))
    f_s, f_m = window_features(amp, rssi), window_features(moving, rssi)
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    for name in ("slow_level_std_rel", "shape_std_mean", "amp_std_mean"):
        assert f_m[idx[name]] > 2 * f_s[idx[name]], name
    assert f_m[idx["lowfreq_energy_ratio"]] > 0.5


def test_dips_counted_and_excluded_from_robust_features():
    amp, rssi = _static()
    dipped = amp.copy()
    dipped[::20] *= 0.4  # 5% common-mode dips
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    f0, f1 = window_features(amp, rssi), window_features(dipped, rssi)
    assert f1[idx["dip_fraction"]] == pytest.approx(0.05)
    assert f1[idx["amp_std_mean"]] > 3 * f0[idx["amp_std_mean"]]  # plain std is hit by dips
    assert f1[idx["shape_std_mean"]] == pytest.approx(f0[idx["shape_std_mean"]], rel=0.1)  # robust one is not


def test_gain_scaling_does_not_change_shape_features():
    amp, rssi = _static()
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    f1, f2 = window_features(amp, rssi), window_features(amp * 1.7, rssi)
    for name in ("shape_std_mean", "shape_iqr_mean", "slow_level_std_rel", "profile_band_0", "pc1_ratio"):
        assert f1[idx[name]] == pytest.approx(f2[idx[name]], rel=1e-6), name


def test_window_starts():
    assert window_starts(299) == []
    assert window_starts(300) == [0]
    assert window_starts(650, 300, 100) == [0, 100, 200, 300]


def test_extract_windows_skips_large_time_gaps():
    amp, rssi = _static(n=700)
    ts = np.arange(700) * 10_000
    ts[350:] += 20_000_000  # 20 s gap
    X, starts = extract_windows(amp, rssi, ts)
    assert starts == [0, 400]
    assert X.shape == (2, len(FEATURE_NAMES))


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        window_features(np.ones((300, 10)), np.zeros(300))
    with pytest.raises(ValueError):
        window_features(np.zeros((300, 51)), np.zeros(300))
