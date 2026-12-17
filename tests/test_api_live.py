"""Backend API and live-monitor tests (need the trained model; use synthetic inputs)."""

import time

import numpy as np
import pytest

from csi_pipeline import config

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="trained model not present")

from fastapi.testclient import TestClient  # noqa: E402

from csi_pipeline.api import create_app  # noqa: E402
from csi_pipeline.live import LiveMonitor, ReplaySource  # noqa: E402

from conftest import make_csi_line, make_csi_values, write_recording  # noqa: E402


@pytest.fixture
def raw_dir(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    write_recording(d / "person_moving_20260101_000000.csv", "person_moving", 700, motion=3)
    return d


@pytest.fixture
def client(raw_dir):
    with TestClient(create_app(raw_dir=raw_dir)) as c:
        yield c


def test_monitor_emits_decision_every_step(rng):
    mon = LiveMonitor()
    out = [mon.ingest_line(make_csi_line(i, i * 10_000, make_csi_values(rng, 2, i)), now=i * 0.01)
           for i in range(500)]
    decisions = [o for o in out if o]
    assert len(decisions) == 3  # windows ending at packets 300, 400, 500
    assert decisions[0]["state"] == "unknown" and decisions[0]["status"] == "warming_up"
    snap = mon.snapshot(now=5.0)
    assert snap["packets"]["valid"] == 500 and snap["latest"] is not None


def test_monitor_counts_malformed_and_ignores_noise(rng):
    mon = LiveMonitor()
    mon.ingest_line("I (1234) wifi: connected")
    mon.ingest_line("CSI_DATA,broken")
    assert mon.packets_malformed == 1 and mon.packets_valid == 0


def test_monitor_handles_timestamp_wrap(rng):
    mon = LiveMonitor()
    start = 2 ** 32 - 1_000_000  # wraps after 100 packets
    out = [mon.ingest_line(make_csi_line(i, (start + i * 10_000) % 2 ** 32, make_csi_values(rng)), now=i)
           for i in range(400)]
    assert sum(o is not None for o in out) == 2


def test_replay_source_runs(raw_dir):
    mon = LiveMonitor()
    mon.start(ReplaySource(raw_dir / "person_moving_20260101_000000.csv", speed=50))
    deadline = time.time() + 10
    while mon.source.running and time.time() < deadline:
        time.sleep(0.05)
    assert mon.packets_valid == 700
    assert len(mon.history()) == 5
    # a replay that finished normally must not raise a "no sensor data" alert
    mon.snapshot(now=time.time() + 100)
    assert "no_data" not in [a["code"] for a in mon.recent_alerts()]
    mon.stop()


def test_running_source_without_data_raises_stale_alert():
    class Silent(ReplaySource):
        def __init__(self):  # no file; never produces data
            from csi_pipeline.live import BaseSource
            BaseSource.__init__(self)
            self.position = 0

        def info(self):
            return {"mode": "replay"}

        def run(self, monitor):
            self._stop.wait(10)

    mon = LiveMonitor()
    mon.start(Silent())
    mon.engine.update({"empty_room": 1, "person_still": 0, "person_moving": 0}, time.time())
    mon.snapshot(now=time.time() + 30)
    assert "no_data" in [a["code"] for a in mon.recent_alerts()]
    mon.stop()


def test_health_and_status(client):
    assert client.get("/api/health").json()["model_loaded"] is True
    s = client.get("/api/status").json()
    assert s["source"]["mode"] == "idle" and s["latest"] is None


def test_recordings_and_path_traversal(client):
    recs = client.get("/api/recordings").json()
    assert [r["file"] for r in recs] == ["person_moving_20260101_000000.csv"]
    r = client.post("/api/source/replay", json={"recording": "../../README.md"})
    assert r.status_code == 404


def test_replay_endpoint_and_stop(client):
    r = client.post("/api/source/replay", json={"recording": "person_moving_20260101_000000.csv", "speed": 50})
    assert r.status_code == 200 and r.json()["source"]["mode"] == "replay"
    deadline = time.time() + 10
    while client.get("/api/status").json()["packets"]["valid"] < 700 and time.time() < deadline:
        time.sleep(0.05)
    assert len(client.get("/api/history").json()) == 5
    assert client.post("/api/source/stop").json()["source"]["running"] is False


def test_analyze_endpoint(client, raw_dir):
    body = (raw_dir / "person_moving_20260101_000000.csv").read_bytes()
    r = client.post("/api/analyze?filename=x.csv", content=body, headers={"content-type": "text/csv"})
    assert r.status_code == 200
    res = r.json()
    assert res["n_windows"] == 5 and res["packets"]["valid"] == 700
    assert abs(sum(res["mean_probabilities"].values()) - 1) < 1e-3
    assert client.post("/api/analyze", content=b"").status_code == 400


def test_serial_with_missing_port_reports_error(client):
    client.post("/api/source/serial", json={"port": "COM_DOES_NOT_EXIST"})
    deadline = time.time() + 5
    err = None
    while time.time() < deadline and not err:
        err = client.get("/api/status").json()["source"]["error"]
        time.sleep(0.05)
    assert err and "COM_DOES_NOT_EXIST" in err


def test_model_and_dataset_endpoints(client):
    m = client.get("/api/model")
    assert m.status_code == 200 and m.json()["config"]["labels"] == list(config.LABELS)
    d = client.get("/api/dataset")
    assert d.status_code == 200 and d.json()["preprocessing"]["totals"]["recordings_processed"] >= 1
    assert client.get("/figures/01_class_counts.png").status_code == 200
