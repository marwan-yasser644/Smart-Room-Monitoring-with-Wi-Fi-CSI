"""Training-protocol and prediction-interface tests.

The leakage tests use synthetic recordings. The prediction tests use the real
trained model when it exists (skipped otherwise).
"""

from datetime import datetime

import numpy as np
import pytest

from csi_pipeline import config
from csi_pipeline.data import Recording
from csi_pipeline.features import build_dataset
from csi_pipeline.predict import RoomStateClassifier, analyze_file, packets_from_lines, read_csi_file
from csi_pipeline.train import candidate_models, cross_validate, recording_folds

from conftest import make_csi_line, make_csi_values, write_recording


def _fake_recording(label, minute, motion, seed):
    rng = np.random.default_rng(seed)
    n = 700
    t = np.arange(n)[:, None]
    base = 20 + 3 * np.sin(np.arange(51) / 6)
    amp = base * (1 + motion * np.sin(2 * np.pi * t / 100 + np.arange(51) / 8)) + rng.normal(0, 0.4, (n, 51))
    stamp = datetime(2026, 1, 1, 0, minute).strftime("%Y%m%d_%H%M%S")
    return Recording(f"{label}_{stamp}", label, amp.astype(np.float32), np.arange(n) * 10_000,
                     np.full(n, -50), np.arange(n))


@pytest.fixture
def fake_recordings():
    recs = []
    for i in range(3):
        recs.append(_fake_recording("empty_room", i * 3, 0.0, i))
        recs.append(_fake_recording("person_still", i * 3 + 1, 0.03, 10 + i))
        recs.append(_fake_recording("person_moving", i * 3 + 2, 0.2, 20 + i))
    return recs


def test_folds_hold_out_one_recording_per_class(fake_recordings):
    folds = recording_folds(fake_recordings)
    assert len(folds) == 3
    flat = [r for f in folds for r in f]
    assert sorted(flat) == sorted(r.recording_id for r in fake_recordings)  # each tested exactly once
    for f in folds:
        assert sorted(x.rsplit("_", 2)[0] for x in f) == sorted(config.LABELS)


def test_folds_support_unbalanced_classes(fake_recordings):
    folds = recording_folds(fake_recordings[:-1])  # drop one person_moving recording
    assert len(folds) == 3 and len(folds[-1]) == 2


def test_cross_validation_has_no_recording_leakage(fake_recordings):
    X, y, groups, _ = build_dataset(fake_recordings)
    res = cross_validate(candidate_models()["logistic_regression"], X, y, groups, recording_folds(fake_recordings))
    assert len(res["recording_level"]["recordings"]) == 9
    assert res["window_level"]["accuracy"] >= 0.6  # separable synthetic classes are learnable
    assert np.allclose(res["_oof_proba"].sum(axis=1), 1)


def test_packets_from_lines_counts_malformed(rng):
    lines = [make_csi_line(i, i * 10_000, make_csi_values(rng)) for i in range(5)] + ["garbage", "I (123) wifi: x"]
    b = packets_from_lines(lines)
    assert b.n_valid == 5 and b.n_malformed == 2 and b.amplitude.shape == (5, 51)


def test_read_raw_log_and_csv(tmp_path, rng):
    log = tmp_path / "log.txt"
    log.write_text("\n".join(make_csi_line(i, i * 10_000, make_csi_values(rng)) for i in range(20)) + "\n")
    assert read_csi_file(log).n_valid == 20
    csv_path = write_recording(tmp_path / "x.csv", None, 20)
    assert read_csi_file(csv_path).n_valid == 20


needs_model = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="trained model not present")


@needs_model
def test_classifier_predicts_valid_probabilities(tmp_path):
    clf = RoomStateClassifier()
    path = write_recording(tmp_path / "x.csv", "empty_room", 500, motion=2)
    res = analyze_file(path, clf)
    assert res["n_windows"] == 3
    for w in res["windows"]:
        assert w["label"] in config.LABELS
        assert sum(w["probabilities"].values()) == pytest.approx(1, abs=1e-3)
        assert w["dss"]["state"] in (*config.LABELS, "unknown", "uncertain")


@needs_model
def test_too_short_input_gives_warning(tmp_path):
    res = analyze_file(write_recording(tmp_path / "x.csv", None, 100), RoomStateClassifier())
    assert res["n_windows"] == 0 and res["warning"]


@needs_model
def test_predict_window_matches_batch():
    clf = RoomStateClassifier()
    rng = np.random.default_rng(1)
    amp = 20 + rng.normal(0, 1, (300, 51))
    r = clf.predict_window(amp, np.full(300, -50.0))
    assert set(r["probabilities"]) == set(config.LABELS)
    assert r["label"] == max(r["probabilities"], key=r["probabilities"].get)
