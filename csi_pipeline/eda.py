"""Phase C: exploratory data analysis on the processed recordings.

Every figure is computed from ``data/processed`` (i.e. the real recordings);
nothing is simulated. Figures go to ``reports/figures``; numeric summaries to
``reports/eda_summary.json`` and ``reports/eda_summary.md``.

Usage::

    python -m csi_pipeline.eda
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import config  # noqa: E402
from .data import Recording, load_recordings  # noqa: E402

# Validated categorical palette, slots 1-3 (pass all-pairs CVD checks).
CLASS_COLORS = {"empty_room": "#2a78d6", "person_still": "#eb6834", "person_moving": "#1baf7a"}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SEQ_CMAP = "Blues"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2,
})


def _save(fig, name: str, out: Path) -> str:
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / name, dpi=130)
    plt.close(fig)
    return name


def _short(rec: Recording) -> str:
    return rec.start_time.strftime("%H:%M")


def _window_temporal_std(amp: np.ndarray, size: int = config.WINDOW_SIZE,
                         step: int = config.WINDOW_STEP) -> np.ndarray:
    """Mean (over sub-carriers) of the per-sub-carrier std inside each window."""
    starts = range(0, len(amp) - size + 1, step)
    return np.array([amp[s:s + size].std(axis=0).mean() for s in starts])


def fig_counts(recs: list[Recording], out: Path) -> list[str]:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    n_rec = [sum(r.label == lbl for r in recs) for lbl in config.LABELS]
    n_pkt = [sum(len(r.amplitude) for r in recs if r.label == lbl) for lbl in config.LABELS]
    for a, vals, title, fmt in ((ax[0], n_rec, "Recordings per class", "{:d}"),
                                (ax[1], n_pkt, "Valid CSI packets per class", "{:,}")):
        bars = a.bar(config.LABELS, vals, color=[CLASS_COLORS[c] for c in config.LABELS], width=0.55)
        a.bar_label(bars, labels=[fmt.format(v) for v in vals], padding=3, color=INK)
        a.set_title(title)
        a.set_ylim(0, max(vals) * 1.18)
        a.grid(axis="x", visible=False)
    names = [_save(fig, "01_class_counts.png", out)]

    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, r in enumerate(recs):
        ax.bar(i, len(r.amplitude), color=CLASS_COLORS[r.label], width=0.75)
    ax.set_xticks(range(len(recs)), [f"{r.label}\n{_short(r)}" for r in recs], rotation=60, fontsize=7.5, ha="right")
    ax.set_ylabel("valid packets")
    ax.set_title("Valid packets per recording (60 s each)")
    ax.set_ylim(5000, 6300)
    ax.grid(axis="x", visible=False)
    _legend(ax)
    names.append(_save(fig, "02_packets_per_recording.png", out))
    return names


def _legend(ax, loc: str = "best") -> None:
    handles = [plt.Line2D([], [], color=CLASS_COLORS[c], lw=6) for c in config.LABELS]
    ax.legend(handles, config.LABELS, loc=loc, fontsize=8)


def _example(recs: list[Recording], label: str) -> Recording:
    """First recording (chronologically) of a class, used for example plots."""
    return min((r for r in recs if r.label == label), key=lambda r: r.start_time)


def fig_heatmaps(recs: list[Recording], out: Path) -> str:
    seconds = 20
    examples = [_example(recs, lbl) for lbl in config.LABELS]
    vmax = np.percentile(np.concatenate([e.amplitude.ravel() for e in examples]), 99)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    for ax, rec in zip(axes, examples):
        m = rec.t_seconds <= seconds
        im = ax.pcolormesh(rec.t_seconds[m], config.USABLE_SUBCARRIERS, rec.amplitude[m].T,
                           cmap=SEQ_CMAP, vmin=0, vmax=vmax, shading="nearest", rasterized=True)
        ax.set_title(f"{rec.label}  ({rec.recording_id})", loc="left")
        ax.set_ylabel("sub-carrier")
        ax.grid(False)
    axes[-1].set_xlabel("time since recording start (s, device clock)")
    fig.colorbar(im, ax=axes, label="|H| amplitude (raw units)", shrink=0.8)
    fig.savefig(out / "03_amplitude_heatmaps.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return "03_amplitude_heatmaps.png"


def fig_timeseries(recs: list[Recording], out: Path) -> str:
    """One sub-carrier and the all-sub-carrier mean over the whole 60 s, per class."""
    sc = 10
    col = config.USABLE_SUBCARRIERS.index(sc)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, sharey=True)
    for ax, lbl in zip(axes, config.LABELS):
        rec = _example(recs, lbl)
        ax.plot(rec.t_seconds, rec.amplitude[:, col], color=CLASS_COLORS[lbl], lw=0.8, label=f"sub-carrier {sc}")
        ax.plot(rec.t_seconds, rec.amplitude.mean(axis=1), color=INK, lw=1.2, label="mean of 51 sub-carriers")
        ax.set_title(f"{lbl}  ({rec.recording_id})", loc="left")
        ax.set_ylabel("|H|")
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("time (s, device clock)")
    return _save(fig, "04_amplitude_over_time.png", out)


def fig_distributions(recs: list[Recording], out: Path) -> str:
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    bins = np.arange(0, 61, 1)
    for lbl in config.LABELS:
        vals = np.concatenate([r.amplitude.ravel() for r in recs if r.label == lbl])
        ax[0].hist(vals, bins=bins, density=True, histtype="step", color=CLASS_COLORS[lbl], lw=2, label=lbl)
    ax[0].set_title("Amplitude distribution (all packets, 51 sub-carriers)")
    ax[0].set_xlabel("|H|")
    ax[0].set_ylabel("density")
    ax[0].legend(fontsize=8)
    bins2 = np.linspace(0, 4, 41)
    for lbl in config.LABELS:
        vals = np.concatenate([_window_temporal_std(r.amplitude) for r in recs if r.label == lbl])
        ax[1].hist(vals, bins=bins2, density=True, histtype="step", color=CLASS_COLORS[lbl], lw=2, label=lbl)
    ax[1].set_title(f"Temporal std per {config.WINDOW_SIZE}-packet window")
    ax[1].set_xlabel("mean over sub-carriers of std(|H|) inside window")
    ax[1].set_ylabel("density")
    ax[1].legend(fontsize=8)
    return _save(fig, "05_value_distributions.png", out)


def fig_window_std_per_recording(recs: list[Recording], out: Path) -> str:
    fig, ax = plt.subplots(figsize=(10, 4))
    data = [_window_temporal_std(r.amplitude) for r in recs]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                    medianprops={"color": INK, "lw": 1.5})
    for patch, r in zip(bp["boxes"], recs):
        patch.set_facecolor(CLASS_COLORS[r.label])
        patch.set_edgecolor(SURFACE)
    ax.set_xticks(range(1, len(recs) + 1), [f"{r.label}\n{_short(r)}" for r in recs], rotation=60, fontsize=7.5, ha="right")
    ax.set_ylabel("window temporal std of |H|")
    ax.set_title("Signal variability per recording (each box = ~58 windows of 3 s)")
    ax.grid(axis="x", visible=False)
    _legend(ax, "upper left")
    return _save(fig, "06_variability_per_recording.png", out)


def fig_profiles(recs: list[Recording], out: Path) -> str:
    fig, ax = plt.subplots(figsize=(10, 4))
    for r in recs:
        ax.plot(config.USABLE_SUBCARRIERS, r.amplitude.mean(axis=0), color=CLASS_COLORS[r.label], lw=1.4, alpha=0.9)
    ax.set_xlabel("sub-carrier index")
    ax.set_ylabel("mean |H| over recording")
    ax.set_title("Mean amplitude profile across sub-carriers (one line per recording)")
    _legend(ax, "lower center")
    return _save(fig, "07_subcarrier_profiles.png", out)


def fig_session_drift(recs: list[Recording], out: Path) -> str:
    """Per-recording mean |H| and RSSI against wall-clock start time (confounding check)."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for r in recs:
        x = r.start_time
        ax[0].scatter(x, r.amplitude.mean(), s=60, color=CLASS_COLORS[r.label], edgecolor=SURFACE, lw=2, zorder=3)
        ax[1].scatter(x, r.rssi.mean(), s=60, color=CLASS_COLORS[r.label], edgecolor=SURFACE, lw=2, zorder=3)
    ax[0].set_title("Mean |H| per recording vs. start time")
    ax[0].set_ylabel("mean |H|")
    ax[1].set_title("Mean RSSI per recording vs. start time")
    ax[1].set_ylabel("RSSI (dBm)")
    for a in ax:
        a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
        a.set_xlabel("recording start (17 Dec, local time)")
    _legend(ax[0])
    return _save(fig, "08_session_drift.png", out)


def fig_packet_intervals(recs: list[Recording], out: Path) -> str:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    dt = np.concatenate([np.diff(r.device_ts_us) / 1000 for r in recs])
    ax.hist(np.clip(dt, 0, 60), bins=120, color=CLASS_COLORS["empty_room"])
    ax.set_yscale("log")
    ax.set_xlabel("inter-packet interval (ms, device clock; clipped at 60)")
    ax.set_ylabel("count (log)")
    ax.set_title(f"Packet timing - median {np.median(dt):.1f} ms (~{1000 / np.median(dt):.0f} Hz)")
    return _save(fig, "09_packet_intervals.png", out)


def summary_stats(recs: list[Recording]) -> dict:
    per_rec = []
    for r in recs:
        wstd = _window_temporal_std(r.amplitude)
        per_rec.append({
            "recording_id": r.recording_id, "label": r.label, "start": r.start_time.strftime("%H:%M:%S"),
            "packets": int(len(r.amplitude)),
            "mean_amplitude": round(float(r.amplitude.mean()), 3),
            "std_amplitude_all": round(float(r.amplitude.std()), 3),
            "window_temporal_std_median": round(float(np.median(wstd)), 3),
            "window_temporal_std_p90": round(float(np.percentile(wstd, 90)), 3),
            "rssi_mean": round(float(r.rssi.mean()), 2), "rssi_std": round(float(r.rssi.std()), 2),
            "median_interval_ms": round(float(np.median(np.diff(r.device_ts_us)) / 1000), 2),
        })
    per_class = {}
    for lbl in config.LABELS:
        rows = [p for p in per_rec if p["label"] == lbl]
        per_class[lbl] = {k: round(float(np.mean([p[k] for p in rows])), 3) for k in
                          ("mean_amplitude", "window_temporal_std_median", "rssi_mean", "rssi_std")}
    return {"per_recording": per_rec, "per_class_mean_of_recordings": per_class}


def run(out: Path = config.FIGURES_DIR, reports: Path = config.REPORTS_DIR) -> dict:
    recs = load_recordings()
    figures = fig_counts(recs, out)
    figures += [fig_heatmaps(recs, out), fig_timeseries(recs, out), fig_distributions(recs, out),
                fig_window_std_per_recording(recs, out), fig_profiles(recs, out),
                fig_session_drift(recs, out), fig_packet_intervals(recs, out)]
    stats = summary_stats(recs)
    stats["figures"] = figures
    (reports / "eda_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    lines = ["# EDA summary", "", "Computed from `data/processed` (real recordings).", "",
             "## Per recording", "",
             "| Recording | Label | Start | Packets | Mean |H| | Window std (median) | Window std (p90) | RSSI mean | RSSI std |",
             "|---|---|---|---|---|---|---|---|---|"]
    for p in stats["per_recording"]:
        lines.append(f"| {p['recording_id']} | {p['label']} | {p['start']} | {p['packets']} | {p['mean_amplitude']} | "
                     f"{p['window_temporal_std_median']} | {p['window_temporal_std_p90']} | {p['rssi_mean']} | {p['rssi_std']} |")
    lines += ["", "## Per class (mean of recording-level values)", "",
              "| Class | Mean |H| | Window std (median) | RSSI mean | RSSI std |", "|---|---|---|---|---|"]
    for lbl, v in stats["per_class_mean_of_recordings"].items():
        lines.append(f"| {lbl} | {v['mean_amplitude']} | {v['window_temporal_std_median']} | {v['rssi_mean']} | {v['rssi_std']} |")
    lines += ["", "## Figures", ""] + [f"- ![{f}](figures/{f})" for f in figures]
    (reports / "eda_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return stats


if __name__ == "__main__":
    s = run()
    for p in s["per_recording"]:
        print(f"{p['recording_id']:36s} meanH={p['mean_amplitude']:6.2f} wstd_med={p['window_temporal_std_median']:5.2f} "
              f"p90={p['window_temporal_std_p90']:5.2f} rssi={p['rssi_mean']:6.1f}±{p['rssi_std']:.1f}")
    print("figures:", len(s["figures"]))
