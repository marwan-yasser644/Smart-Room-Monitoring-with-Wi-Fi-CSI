import pytest

from csi_pipeline.dss import STATE_MESSAGES, DecisionEngine, DSSConfig

EMPTY = {"empty_room": 0.9, "person_still": 0.05, "person_moving": 0.05}
STILL = {"empty_room": 0.05, "person_still": 0.85, "person_moving": 0.10}
MOVING = {"empty_room": 0.05, "person_still": 0.10, "person_moving": 0.85}
FLAT = {"empty_room": 0.34, "person_still": 0.33, "person_moving": 0.33}


def feed(engine, probs, n, t0=0.0):
    return [engine.update(probs, t0 + i) for i in range(n)]


def test_warming_up_then_confirmed():
    eng = DecisionEngine(DSSConfig(smoothing_windows=3, min_consecutive=3))
    ds = feed(eng, EMPTY, 3)
    assert [d.state for d in ds[:2]] == ["unknown", "unknown"]
    assert ds[0].status == "warming_up"
    assert ds[2].state == "empty_room" and ds[2].status == "stable"
    assert ds[2].message == STATE_MESSAGES["empty_room"]


def test_single_outlier_does_not_flip_state():
    eng = DecisionEngine(DSSConfig(smoothing_windows=5, min_consecutive=3))
    feed(eng, EMPTY, 6)
    d = eng.update(MOVING, 6)
    assert d.state == "empty_room"
    assert d.raw_label == "person_moving"
    assert not d.alerts
    d = eng.update(EMPTY, 7)
    assert d.state == "empty_room"


def test_low_confidence_marked_uncertain():
    eng = DecisionEngine(DSSConfig(min_consecutive=2))
    ds = feed(eng, FLAT, 4)
    assert ds[-1].raw_label == "uncertain"
    assert ds[-1].state == "uncertain" and ds[-1].status == "uncertain"
    assert any("top probability" in r for r in ds[-1].reasons)


def test_sustained_change_confirmed_with_alerts():
    eng = DecisionEngine(DSSConfig(smoothing_windows=3, min_consecutive=3))
    feed(eng, EMPTY, 5)
    ds = feed(eng, MOVING, 8, t0=5)
    assert ds[-1].state == "person_moving"
    codes = [a.code for d in ds for a in d.alerts]
    assert "movement_detected" in codes and "presence_detected" in codes
    assert codes.count("movement_detected") == 1  # no repeated alerts


def test_room_vacated_alert():
    eng = DecisionEngine(DSSConfig(smoothing_windows=2, min_consecutive=2))
    feed(eng, STILL, 5)
    ds = feed(eng, EMPTY, 6, t0=5)
    assert ds[-1].state == "empty_room" and ds[-1].occupancy == "unoccupied"
    assert "room_vacated" in [a.code for d in ds for a in d.alerts]


def test_prolonged_stillness_notice_once():
    eng = DecisionEngine(DSSConfig(smoothing_windows=1, min_consecutive=1, prolonged_still_s=10))
    ds = feed(eng, STILL, 30)
    codes = [a.code for d in ds for a in d.alerts]
    assert codes.count("prolonged_stillness") == 1
    msg = next(a.message for d in ds for a in d.alerts if a.code == "prolonged_stillness")
    assert "not a health" in msg


def test_stale_data_warning():
    eng = DecisionEngine(DSSConfig(stale_after_s=5))
    assert eng.check_stale(100) is None  # nothing received yet
    eng.update(EMPTY, 0)
    assert eng.check_stale(3) is None
    a = eng.check_stale(6)
    assert a is not None and a.code == "no_data"
    assert eng.check_stale(7) is None  # only once


def test_occupancy_uses_sum_of_presence_classes():
    eng = DecisionEngine(DSSConfig(smoothing_windows=1, min_consecutive=1))
    d = eng.update({"empty_room": 0.2, "person_still": 0.45, "person_moving": 0.35}, 0)
    assert d.state == "uncertain"           # no class >= 0.6 ...
    assert d.occupancy == "occupied"        # ... but P(occupied)=0.8 >= 0.7
    assert d.occupancy_probability == pytest.approx(0.8)


def test_input_validation():
    eng = DecisionEngine()
    with pytest.raises(ValueError):
        eng.update({"empty_room": 1.0}, 0)
    with pytest.raises(ValueError):
        eng.update({"empty_room": 0, "person_still": 0, "person_moving": 0}, 0)
    with pytest.raises(ValueError):
        DSSConfig(confidence_threshold=0)


def test_decision_never_mentions_identity():
    eng = DecisionEngine(DSSConfig(smoothing_windows=1, min_consecutive=1))
    texts = []
    for p in (EMPTY, STILL, MOVING, FLAT):
        d = eng.update(p, 0)
        texts += [d.message] + [a.message for a in d.alerts]
    joined = " ".join(texts).lower()
    for word in ("identity", "who ", "name", "heart", "breath"):
        assert word not in joined
