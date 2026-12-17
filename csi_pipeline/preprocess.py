"""Phase B: reproducible preprocessing of raw CSI recordings.

Reads every CSV in ``data/raw`` (read-only), validates schema / labels /
timestamps / CSI arrays, excludes malformed packets with a logged reason, and
writes one compressed ``.npz`` per labeled recording to ``data/processed``
plus a JSON + Markdown processing report in ``reports``.

No normalization or filtering of CSI values is applied here: the processed
files keep the raw int8 CSI (lossless) and the derived amplitude |H| of the 51
usable sub-carriers. Any scaling decisions are made later, inside the model
pipeline, where they are fitted on training data only.

Usage::

    python -m csi_pipeline.preprocess
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config
from .parsing import CsiParseError, csi_amplitude, csi_to_complex, parse_csi_line

MAX_LOGGED_ROW_ERRORS = 50  # per file, to keep reports readable


@dataclass
class FileResult:
    """Outcome of processing one raw CSV file."""

    file: str
    sha256: str
    status: str  # "processed" | "excluded"
    label: str | None = None
    rows_read: int = 0
    valid_packets: int = 0
    excluded_packets: int = 0
    exclusion_reasons: dict[str, int] = field(default_factory=dict)
    row_errors: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    seq_gaps: int = 0
    missing_packets_from_gaps: int = 0
    duration_s: float | None = None
    packet_rate_hz: float | None = None
    output: str | None = None


def sha256_of(path: Path) -> str:
    """Hash a file so the report proves which exact raw bytes were processed."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def label_from_filename(path: Path) -> str | None:
    """Return the label encoded by record_csi.py as ``<label>_<YYYYmmdd>_<HHMMSS>.csv``."""
    for label in config.LABELS:
        if path.stem.startswith(label + "_"):
            return label
    return None


def unwrap_timestamps(ts_us: np.ndarray) -> np.ndarray:
    """Undo uint32 wrap-around of the ESP32 microsecond counter (~71.6 min period)."""
    ts = ts_us.astype(np.int64)
    d = np.diff(ts)
    wraps = np.concatenate([[0], np.cumsum(d < -(config.LOCAL_TIMESTAMP_MODULUS // 2))])
    return ts + wraps * config.LOCAL_TIMESTAMP_MODULUS


def process_file(path: Path, out_dir: Path) -> FileResult:
    """Validate one raw CSV and, if it is a labeled recording, write its ``.npz``."""
    result = FileResult(file=path.name, sha256=sha256_of(path), status="excluded")
    expected_label = label_from_filename(path)

    with path.open("r", newline="", encoding="utf-8", errors="strict") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != config.EXPECTED_COLUMNS:
            if reader.fieldnames and "label" not in reader.fieldnames:
                result.warnings.append(
                    f"no 'label' column (columns={reader.fieldnames}); unlabeled "
                    "exploratory capture - excluded from supervised data"
                )
            else:
                result.warnings.append(f"unexpected columns {reader.fieldnames}")
            result.rows_read = sum(1 for _ in reader)
            return result
        if expected_label is None:
            result.warnings.append("filename does not start with a known label; excluded")
            result.rows_read = sum(1 for _ in reader)
            return result

        result.label = expected_label
        reasons: Counter[str] = Counter()
        csi_rows, seq, ts_dev, rssi, noise, sig_mode, recv = [], [], [], [], [], [], []
        macs: Counter[str] = Counter()
        channels: Counter[int] = Counter()

        for row_number, row in enumerate(reader, start=2):  # row 1 is the header
            result.rows_read += 1
            reason = None
            if row.get("label") != expected_label:
                reason = f"label {row.get('label')!r} != filename label"
            else:
                try:
                    received = datetime.fromisoformat(row.get("received_at") or "")
                except ValueError:
                    reason = "invalid received_at timestamp"
            if reason is None:
                try:
                    pkt = parse_csi_line(row.get("raw_csi_data") or "")
                except CsiParseError as err:
                    reason = str(err)
            if reason is not None:
                reasons[reason] += 1
                if len(result.row_errors) < MAX_LOGGED_ROW_ERRORS:
                    raw = row.get("raw_csi_data") or ""
                    result.row_errors.append(
                        {"csv_row": row_number, "reason": reason,
                         "raw_preview": raw[:60].encode("ascii", "replace").decode()}
                    )
                continue
            csi_rows.append(pkt.csi)
            seq.append(pkt.seq)
            ts_dev.append(pkt.local_timestamp_us)
            rssi.append(pkt.rssi)
            noise.append(pkt.noise_floor)
            sig_mode.append(pkt.sig_mode)
            recv.append(received.timestamp())
            macs[pkt.mac] += 1
            channels[pkt.channel] += 1

    result.valid_packets = len(csi_rows)
    result.excluded_packets = result.rows_read - result.valid_packets
    result.exclusion_reasons = dict(reasons)
    if result.valid_packets < config.WINDOW_SIZE:
        result.warnings.append(
            f"only {result.valid_packets} valid packets (< one window of "
            f"{config.WINDOW_SIZE}); excluded"
        )
        return result

    csi = np.stack(csi_rows).astype(np.int8)
    seq_arr = np.asarray(seq, dtype=np.int64)
    ts = unwrap_timestamps(np.asarray(ts_dev, dtype=np.int64))
    recv_arr = np.asarray(recv, dtype=np.float64)

    gaps = np.diff(seq_arr)
    result.seq_gaps = int(np.sum(gaps != 1))
    result.missing_packets_from_gaps = int(np.sum(gaps[gaps > 1] - 1))
    if np.any(gaps <= 0):
        result.warnings.append(f"{int(np.sum(gaps <= 0))} non-increasing sequence numbers")
    if np.any(np.diff(ts) <= 0):
        result.warnings.append(f"{int(np.sum(np.diff(ts) <= 0))} non-increasing device timestamps")
    if np.any(np.diff(recv_arr) < 0):
        result.warnings.append("received_at timestamps are not monotonic")
    if len(macs) != 1:
        result.warnings.append(f"multiple transmitter MACs: {dict(macs)}")
    if len(channels) != 1:
        result.warnings.append(f"multiple channels: {dict(channels)}")
    if result.excluded_packets:
        result.warnings.append(f"{result.excluded_packets} malformed packet(s) excluded")

    result.duration_s = float((ts[-1] - ts[0]) / 1e6)
    result.packet_rate_hz = float((len(ts) - 1) / result.duration_s) if result.duration_s > 0 else None

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{path.stem}.npz"
    np.savez_compressed(
        out_path,
        csi_raw=csi,
        amplitude=csi_amplitude(csi),
        seq=seq_arr,
        device_ts_us=ts,
        received_at_unix=recv_arr,
        rssi=np.asarray(rssi, dtype=np.int16),
        noise_floor=np.asarray(noise, dtype=np.int16),
        sig_mode=np.asarray(sig_mode, dtype=np.int8),
        label=np.array(expected_label),
        recording_id=np.array(path.stem),
    )
    result.output = out_path.name  # relative to the processed directory
    result.status = "processed"
    return result


def verify_subcarrier_layout(processed: list[Path]) -> dict:
    """Check the documented null / usable slots against actual recorded amplitudes."""
    sums = np.zeros(config.N_SUBCARRIER_SLOTS)
    first_word = []
    n = 0
    for p in processed:
        with np.load(p) as d:
            amp = np.abs(csi_to_complex(d["csi_raw"]))
            sums += amp.sum(axis=0)
            n += len(amp)
            first_word.append(d["csi_raw"][:, :4])
    mean_amp = sums / max(n, 1)
    fw = np.concatenate(first_word)
    null_max = float(mean_amp[list(config.NULL_SLOTS)].max())
    usable_min = float(mean_amp[list(config.USABLE_SLOTS)].min())
    # Sub-carriers +-27 sit right next to the band edge: the hardware channel
    # filter (channel_filter_en=true) leaks a little energy into them, so they
    # are low but not exactly zero. |sc| >= 28 must be exactly zero.
    edge_slots = [s for s in config.NULL_SLOTS if abs(config.slot_to_subcarrier(s)) == 27]
    zero_slots = [s for s in config.NULL_SLOTS if s not in edge_slots]
    zero_max = float(mean_amp[zero_slots].max())
    return {
        "mean_amplitude_per_slot": [round(float(v), 3) for v in mean_amp],
        "null_slots": list(config.NULL_SLOTS),
        "usable_slots": list(config.USABLE_SLOTS),
        "max_mean_amplitude_in_null_slots": round(null_max, 4),
        "min_mean_amplitude_in_usable_slots": round(usable_min, 4),
        "first_word_unique_values": len(np.unique(fw, axis=0)),
        "first_word_most_common": np.unique(fw, axis=0, return_counts=True)[0][0].tolist(),
        "max_mean_amplitude_in_zero_slots_|sc|>=28": round(zero_max, 4),
        "edge_slots_+-27_mean_amplitude": [round(float(mean_amp[s]), 3) for s in edge_slots],
        # Criteria: guard/DC slots exactly zero; +-27 edge leakage clearly below
        # every usable sub-carrier; invalid first word constant across packets.
        "layout_consistent": bool(zero_max == 0.0 and null_max < 0.5 * usable_min
                                  and len(np.unique(fw, axis=0)) == 1),
    }


def run(raw_dir: Path = config.RAW_DIR, out_dir: Path = config.PROCESSED_DIR,
        reports_dir: Path = config.REPORTS_DIR) -> dict:
    """Process every ``*.csv`` in ``raw_dir``; return the report dictionary."""
    files = sorted(raw_dir.glob("*.csv"))
    results = [process_file(p, out_dir) for p in files]
    processed = [r for r in results if r.status == "processed"]

    class_dist: dict[str, dict[str, int]] = {
        lbl: {"recordings": 0, "valid_packets": 0} for lbl in config.LABELS
    }
    for r in processed:
        class_dist[r.label]["recordings"] += 1
        class_dist[r.label]["valid_packets"] += r.valid_packets

    warnings = [f"{r.file}: {w}" for r in results for w in r.warnings]
    # Excluded files are reported (never silently dropped) but are not errors.
    errors: list[str] = []
    excluded_files = [{"file": r.file, "reasons": r.warnings} for r in results if r.status != "processed"]
    layout = verify_subcarrier_layout([out_dir / r.output for r in processed]) if processed else {}
    if layout and not layout["layout_consistent"]:
        errors.append("sub-carrier layout check FAILED: null/usable slots do not match data")

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "raw_dir": str(raw_dir),
        "input_files": [r.file for r in results],
        "totals": {
            "files_found": len(results),
            "recordings_processed": len(processed),
            "files_excluded": len(results) - len(processed),
            "rows_read": sum(r.rows_read for r in results),
            "rows_read_in_processed_files": sum(r.rows_read for r in processed),
            "valid_packets": sum(r.valid_packets for r in processed),
            "excluded_packets": sum(r.excluded_packets for r in processed),
        },
        "class_distribution": class_dist,
        "missing_classes": [lbl for lbl, v in class_dist.items() if v["recordings"] == 0],
        "excluded_files": excluded_files,
        "subcarrier_layout_check": layout,
        "errors": errors,
        "warnings": warnings,
        "files": [asdict(r) for r in results],
    }

    manifest = {
        "recordings": [
            {"recording_id": Path(r.file).stem, "label": r.label, "file": r.output,
             "raw_file": r.file, "raw_sha256": r.sha256, "valid_packets": r.valid_packets,
             "duration_s": r.duration_s, "packet_rate_hz": r.packet_rate_hz}
            for r in processed
        ]
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "preprocessing_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (reports_dir / "preprocessing_report.md").write_text(_to_markdown(report), encoding="utf-8")
    return report


def _to_markdown(report: dict) -> str:
    t = report["totals"]
    lines = [
        "# Preprocessing report", "",
        f"Generated: {report['generated_at']}  ", f"Raw directory: `{report['raw_dir']}`", "",
        "## Totals", "",
        f"- Files found: {t['files_found']}",
        f"- Labeled recordings processed: {t['recordings_processed']}",
        f"- Files excluded: {t['files_excluded']}",
        f"- Rows read (processed files): {t['rows_read_in_processed_files']}",
        f"- Valid packets: {t['valid_packets']}",
        f"- Excluded packets: {t['excluded_packets']}", "",
        "## Class distribution", "", "| Class | Recordings | Valid packets |", "|---|---|---|",
    ]
    for lbl, v in report["class_distribution"].items():
        lines.append(f"| {lbl} | {v['recordings']} | {v['valid_packets']} |")
    lines += ["", "## Excluded files", ""]
    lines += [f"- `{x['file']}`: {'; '.join(x['reasons'])}" for x in report["excluded_files"]] or ["- none"]
    lines += ["", "## Per-file results", "",
              "| File | Status | Label | Rows | Valid | Excluded | Seq gaps | Duration (s) | Rate (Hz) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for f in report["files"]:
        dur = f"{f['duration_s']:.1f}" if f["duration_s"] else "-"
        rate = f"{f['packet_rate_hz']:.1f}" if f["packet_rate_hz"] else "-"
        lines.append(f"| {f['file']} | {f['status']} | {f['label'] or '-'} | {f['rows_read']} | "
                     f"{f['valid_packets']} | {f['excluded_packets']} | {f['seq_gaps']} | {dur} | {rate} |")
    lines += ["", "## Excluded packets (row-level)", ""]
    any_err = False
    for f in report["files"]:
        for e in f["row_errors"]:
            any_err = True
            lines.append(f"- `{f['file']}` CSV row {e['csv_row']}: {e['reason']}")
    if not any_err:
        lines.append("- none")
    layout = report["subcarrier_layout_check"]
    if layout:
        lines += ["", "## Sub-carrier layout verification", "",
                  f"- Null slots (DC + guard bands): {layout['null_slots']}",
                  f"- Max mean |H| in slots with |sub-carrier| >= 28: "
                  f"{layout['max_mean_amplitude_in_zero_slots_|sc|>=28']} (must be exactly 0)",
                  f"- Mean |H| at edge sub-carriers +-27 (channel-filter leakage, excluded): "
                  f"{layout['edge_slots_+-27_mean_amplitude']}",
                  f"- Min mean |H| in the {len(layout['usable_slots'])} usable slots: "
                  f"{layout['min_mean_amplitude_in_usable_slots']}",
                  f"- First 4 bytes (first_word_invalid) most common value: {layout['first_word_most_common']} "
                  f"({layout['first_word_unique_values']} distinct values)",
                  f"- Layout consistent with ESP-IDF documentation: **{layout['layout_consistent']}**"]
    lines += ["", "## Errors", ""] + ([f"- {e}" for e in report["errors"]] or ["- none"])
    lines += ["", "## Warnings", ""] + ([f"- {w}" for w in report["warnings"]] or ["- none"])
    return "\n".join(lines) + "\n"


def main() -> None:
    report = run()
    t = report["totals"]
    print(f"Files found: {t['files_found']}  processed: {t['recordings_processed']}  "
          f"excluded files: {t['files_excluded']}")
    print(f"Valid packets: {t['valid_packets']}  excluded packets: {t['excluded_packets']}")
    for lbl, v in report["class_distribution"].items():
        print(f"  {lbl:14s} recordings={v['recordings']}  packets={v['valid_packets']}")
    print("Layout consistent:", report["subcarrier_layout_check"].get("layout_consistent"))
    for e in report["errors"]:
        print("ERROR:", e)
    for w in report["warnings"]:
        print("WARN:", w)


if __name__ == "__main__":
    main()
