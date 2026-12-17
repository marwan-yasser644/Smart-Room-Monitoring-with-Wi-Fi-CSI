"""Evaluate DSS settings by replaying *out-of-fold* window probabilities.

Each recording's out-of-fold probabilities (produced by ``train.py`` with the
recording held out) are fed through a fresh :class:`DecisionEngine` in time
order. Because every recording has a single true state, we can measure:

* ``decided_accuracy`` - share of windows with a confirmed state (not
  unknown/uncertain) whose state is correct,
* ``coverage`` - share of windows with a confirmed state,
* ``wrong_rate`` - share of all windows showing a confirmed *wrong* state,
* ``state_changes_per_min`` - confirmed state flips (flicker),
* the same for occupancy.

Usage::

    python -m csi_pipeline.dss_eval
"""

from __future__ import annotations

import itertools
import json
from collections import defaultdict

from . import config
from .dss import LABELS, DecisionEngine, DSSConfig


def replay(rows: list[dict], cfg: DSSConfig) -> dict:
    by_rec = defaultdict(list)
    for r in rows:
        by_rec[r["recording_id"]].append(r)
    n = decided = correct = changes = 0
    occ_decided = occ_correct = 0
    minutes = 0.0
    for rec_rows in by_rec.values():
        rec_rows.sort(key=lambda r: r["t_start_s"])
        eng = DecisionEngine(cfg)
        prev_state = None
        for r in rec_rows:
            d = eng.update(r["probabilities"], r["t_start_s"])
            n += 1
            if d.state in LABELS:
                decided += 1
                correct += d.state == r["true"]
                if prev_state in LABELS and d.state != prev_state:
                    changes += 1
                prev_state = d.state
            if d.occupancy in ("occupied", "unoccupied"):
                occ_decided += 1
                occ_correct += (d.occupancy == "occupied") == (r["true"] != "empty_room")
        minutes += (rec_rows[-1]["t_start_s"] - rec_rows[0]["t_start_s"]) / 60
    return {
        "coverage": decided / n, "decided_accuracy": correct / decided if decided else None,
        "wrong_rate": (decided - correct) / n, "state_changes_per_min": changes / minutes if minutes else 0,
        "occupancy_coverage": occ_decided / n,
        "occupancy_decided_accuracy": occ_correct / occ_decided if occ_decided else None,
    }


def run() -> list[dict]:
    path = config.REPORTS_DIR / "oof_predictions.json"
    if not path.exists():
        raise FileNotFoundError("run `python -m csi_pipeline.train` first")
    rows = json.loads(path.read_text(encoding="utf-8"))
    results = []
    for thr, smooth, consec in itertools.product((0.5, 0.55, 0.6), (1, 5, 10), (1, 3)):
        cfg = DSSConfig(confidence_threshold=thr, smoothing_windows=smooth, min_consecutive=consec)
        results.append({"confidence_threshold": thr, "smoothing_windows": smooth, "min_consecutive": consec,
                        **replay(rows, cfg)})
    default = DSSConfig()
    fmt = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    lines = ["# DSS evaluation (replay of out-of-fold probabilities)", "",
             "Each recording's out-of-fold window probabilities are replayed in time order through a fresh "
             "DecisionEngine. Occupancy threshold fixed at "
             f"{default.occupancy_threshold}. Choosing the default from this grid is mildly optimistic "
             "(same 15 recordings).", "",
             f"Current defaults: threshold={default.confidence_threshold}, smoothing={default.smoothing_windows}, "
             f"min_consecutive={default.min_consecutive}.", "",
             "| Threshold | Smoothing | Consecutive | Coverage | Decided acc | Wrong (all windows) | Flips/min "
             "| Occ. coverage | Occ. decided acc |", "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        mark = " **(default)**" if (r["confidence_threshold"], r["smoothing_windows"], r["min_consecutive"]) == (
            default.confidence_threshold, default.smoothing_windows, default.min_consecutive) else ""
        lines.append(f"| {r['confidence_threshold']}{mark} | {r['smoothing_windows']} | {r['min_consecutive']} | "
                     f"{r['coverage']:.3f} | {fmt(r['decided_accuracy'])} | {r['wrong_rate']:.3f} | "
                     f"{r['state_changes_per_min']:.2f} | {r['occupancy_coverage']:.3f} | "
                     f"{fmt(r['occupancy_decided_accuracy'])} |")
    (config.REPORTS_DIR / "dss_evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (config.REPORTS_DIR / "dss_evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    for r in run():
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
