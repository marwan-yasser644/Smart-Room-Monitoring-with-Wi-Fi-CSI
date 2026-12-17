import json

import numpy as np

from csi_pipeline import preprocess

from conftest import write_recording


def _run(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_recording(raw / "empty_room_20260101_000000.csv", "empty_room", 400)
    write_recording(raw / "person_moving_20260101_000100.csv", "person_moving", 400,
                    motion=3, corrupt_rows=(5, 17))
    write_recording(raw / "csi_capture_20260101_000200.csv", None, 400)
    before = {p.name: p.read_bytes() for p in raw.iterdir()}
    report = preprocess.run(raw, tmp_path / "processed", tmp_path / "reports")
    return raw, before, report


def test_report_counts_and_exclusions(tmp_path):
    raw, _, report = _run(tmp_path)
    t = report["totals"]
    assert t["files_found"] == 3
    assert t["recordings_processed"] == 2
    assert t["valid_packets"] == 798
    assert t["excluded_packets"] == 2
    assert report["class_distribution"]["person_moving"] == {"recordings": 1, "valid_packets": 398}
    assert report["missing_classes"] == ["person_still"]
    excluded = {x["file"] for x in report["excluded_files"]}
    assert excluded == {"csi_capture_20260101_000200.csv"}
    moving = next(f for f in report["files"] if f["file"].startswith("person_moving"))
    assert [e["csv_row"] for e in moving["row_errors"]] == [7, 19]
    assert moving["seq_gaps"] == 2


def test_raw_files_are_not_modified(tmp_path):
    raw, before, _ = _run(tmp_path)
    assert {p.name: p.read_bytes() for p in raw.iterdir()} == before


def test_outputs_written(tmp_path):
    _, _, report = _run(tmp_path)
    d = np.load(tmp_path / "processed" / "empty_room_20260101_000000.npz")
    assert d["csi_raw"].shape == (400, 128) and d["csi_raw"].dtype == np.int8
    assert d["amplitude"].shape == (400, 51)
    assert str(d["label"]) == "empty_room"
    manifest = json.loads((tmp_path / "processed" / "manifest.json").read_text())
    assert len(manifest["recordings"]) == 2
    assert (tmp_path / "reports" / "preprocessing_report.md").exists()
    assert report["subcarrier_layout_check"]["layout_consistent"]


def test_label_mismatch_rows_excluded(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    p = write_recording(raw / "person_still_20260101_000000.csv", "person_still", 350)
    text = p.read_text(encoding="utf-8").splitlines()
    text[3] = text[3].replace("person_still", "empty_room", 1)
    p.write_text("\n".join(text) + "\n", encoding="utf-8")
    report = preprocess.run(raw, tmp_path / "processed", tmp_path / "reports")
    f = report["files"][0]
    assert f["excluded_packets"] == 1 and "label" in f["row_errors"][0]["reason"]


def test_unwrap_timestamps():
    ts = np.array([2**32 - 20, 2**32 - 10, 5, 15])
    assert np.all(np.diff(preprocess.unwrap_timestamps(ts)) > 0)
