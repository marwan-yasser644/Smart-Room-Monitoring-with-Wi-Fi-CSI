"""Phase E: train, compare and evaluate classifiers with recording-level CV.

Evaluation design (leakage prevention):

* A *recording* (one 60 s capture) is the unit of independence. All windows of
  a recording are always on the same side of a split.
* 5 folds; fold *i* holds out the *i*-th recording (chronological) of **each**
  class, so every test fold has exactly one unseen recording per class
  (stratified at recording level) and each recording is tested exactly once.
* Feature scaling (StandardScaler) is inside the sklearn Pipeline, so it is
  fitted on training folds only.
* Reported numbers are pooled out-of-fold predictions plus per-fold mean/std,
  at window level and at recording level (majority vote of a recording's windows).

Caveat: choosing the best of several models/feature sets on the same CV is a
mild optimistic bias; with 15 recordings there is no room for a separate
held-out test set. This is documented in the report.

Usage::

    python -m csi_pipeline.train
"""

from __future__ import annotations

import json
import platform
from collections import Counter, defaultdict
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import sklearn  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_recall_fscore_support)
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from . import __version__, config  # noqa: E402
from .data import Recording, load_recordings  # noqa: E402
from .eda import CLASS_COLORS, INK, INK_2, SURFACE  # noqa: E402  (also applies plot style)
from .features import FEATURE_SETS, FEATURES, build_dataset  # noqa: E402

LABELS = list(config.LABELS)


def candidate_models() -> dict[str, Pipeline]:
    """Lightweight, well-understood baselines (fixed hyper-parameters, no tuning)."""
    s = config.RANDOM_SEED
    return {
        "majority_baseline": Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]),
        "logistic_regression": Pipeline([("scale", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=s))]),
        "knn_k15": Pipeline([("scale", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=15))]),
        # Platt-scaled probabilities via an explicit calibration wrapper (replaces the
        # deprecated SVC(probability=True)); calibration CV runs inside the training fold only.
        "svm_rbf": Pipeline([("scale", StandardScaler()),
                             ("clf", CalibratedClassifierCV(SVC(kernel="rbf", C=1.0, gamma="scale",
                                                                random_state=s),
                                                            method="sigmoid", cv=5, ensemble=False))]),
        "random_forest": Pipeline([("scale", StandardScaler()),
                                   ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                                  random_state=s, n_jobs=-1))]),
    }


def recording_folds(recordings: list[Recording]) -> list[list[str]]:
    """Fold i = the i-th recording (by start time) of every class.

    Works for any number of recordings per class (classes with fewer
    recordings simply contribute to fewer folds); n_folds = max per class.
    """
    by_class = defaultdict(list)
    for r in sorted(recordings, key=lambda r: r.start_time):
        by_class[r.label].append(r.recording_id)
    n_folds = max(len(v) for v in by_class.values())
    return [[ids[i] for ids in by_class.values() if i < len(ids)] for i in range(n_folds)]


def _metrics(y_true, y_pred) -> dict:
    p, r, f, sup = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "per_class": {lbl: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(sup[i])}
                      for i, lbl in enumerate(LABELS)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def cross_validate(model: Pipeline, X, y, groups, folds) -> dict:
    """Out-of-fold predictions with recording-level folds."""
    oof_pred = np.empty(len(y), dtype=object)
    oof_proba = np.zeros((len(y), len(LABELS)))
    fold_scores = []
    for test_ids in folds:
        test = np.isin(groups, test_ids)
        train = ~test
        assert not set(groups[train]) & set(groups[test]), "recording leakage"
        m = clone(model).fit(X[train], y[train])
        proba = np.zeros((test.sum(), len(LABELS)))
        proba[:, [LABELS.index(c) for c in m.classes_]] = m.predict_proba(X[test])
        oof_proba[test] = proba
        oof_pred[test] = np.array(LABELS)[proba.argmax(axis=1)]
        fold_scores.append({"test_recordings": test_ids,
                            "accuracy": float(accuracy_score(y[test], oof_pred[test])),
                            "macro_f1": float(f1_score(y[test], oof_pred[test], labels=LABELS,
                                                       average="macro", zero_division=0))})
    # Recording level: majority vote over the recording's out-of-fold window predictions.
    rec_true, rec_pred, rec_rows = [], [], []
    for g in dict.fromkeys(groups):
        m = groups == g
        votes = Counter(oof_pred[m])
        pred = votes.most_common(1)[0][0]
        rec_true.append(y[m][0])
        rec_pred.append(pred)
        rec_rows.append({"recording_id": g, "true": y[m][0], "predicted": pred,
                         "window_accuracy": float(np.mean(oof_pred[m] == y[m])),
                         "mean_proba": dict(zip(LABELS, np.round(oof_proba[m].mean(axis=0), 3).tolist()))})
    occ_true = y != "empty_room"
    occ_pred = oof_pred != "empty_room"
    return {
        "window_level": _metrics(y, oof_pred),
        "occupancy_window_accuracy": float(np.mean(occ_true == occ_pred)),
        "occupancy_recording_accuracy": float(np.mean(
            [(t != "empty_room") == (p != "empty_room") for t, p in zip(rec_true, rec_pred)])),
        "fold_accuracy_mean": float(np.mean([f["accuracy"] for f in fold_scores])),
        "fold_accuracy_std": float(np.std([f["accuracy"] for f in fold_scores])),
        "fold_macro_f1_mean": float(np.mean([f["macro_f1"] for f in fold_scores])),
        "fold_macro_f1_std": float(np.std([f["macro_f1"] for f in fold_scores])),
        "folds": fold_scores,
        "recording_level": {**_metrics(rec_true, rec_pred), "recordings": rec_rows},
        "_oof_pred": oof_pred, "_oof_proba": oof_proba,
    }


def _plot_confusion(cm, title, path):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n({norm[i, j]:.0%})", ha="center", va="center",
                    color="white" if norm[i, j] > 0.55 else INK, fontsize=9)
    ax.set_xticks(range(3), LABELS, rotation=20)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_comparison(results, path):
    names = list(results)
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(names))
    for k, (fs, color) in enumerate((("all", CLASS_COLORS["empty_room"]), ("dynamic_only", CLASS_COLORS["person_still"]))):
        means = [results[n][fs]["fold_macro_f1_mean"] for n in names]
        stds = [results[n][fs]["fold_macro_f1_std"] for n in names]
        ax.bar(x + (k - 0.5) * 0.38, means, 0.36, yerr=stds, color=color, label=f"features: {fs}",
               error_kw={"ecolor": INK_2, "capsize": 3, "lw": 1})
    ax.axhline(1 / 3, color=INK_2, ls="--", lw=1)
    ax.text(len(names) - 0.5, 1 / 3 + 0.01, "chance (3 balanced classes)", ha="right", color=INK_2, fontsize=8)
    ax.set_xticks(x, names, rotation=15)
    ax.set_ylim(0, 1)
    ax.set_ylabel("macro-F1 (mean ± std over 5 folds)")
    ax.set_title("Model comparison - recording-level 5-fold CV (window-level scores)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_importance(pipe, feature_names, path):
    imp = pipe.named_steps["clf"].feature_importances_
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(order) + 1))
    ax.barh(np.array(feature_names)[order], imp[order], color=CLASS_COLORS["empty_room"], height=0.6)
    ax.set_xlabel("impurity importance")
    ax.set_title("Random forest feature importance (final model)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_recording_probs(rows, title, path):
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(rows))
    bottom = np.zeros(len(rows))
    for lbl in LABELS:
        v = np.array([r["mean_proba"][lbl] for r in rows])
        ax.bar(x, v, 0.7, bottom=bottom, color=CLASS_COLORS[lbl], label=f"P({lbl})", edgecolor=SURFACE, lw=1)
        bottom += v
    ax.set_xticks(x, [f"{r['recording_id'].rsplit('_', 2)[0]}\n{r['recording_id'][-6:-2]}"
                      + (" ✓" if r["true"] == r["predicted"] else " ✗") for r in rows],
                  rotation=60, fontsize=7.5, ha="right")
    ax.set_ylabel("mean out-of-fold probability")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run() -> dict:
    recordings = load_recordings()
    X_all, y, groups, meta = build_dataset(recordings)
    folds = recording_folds(recordings)
    names_all = list(FEATURE_SETS["all"])

    results: dict[str, dict[str, dict]] = {}
    for model_name, model in candidate_models().items():
        results[model_name] = {}
        for fs_name, fs in FEATURE_SETS.items():
            cols = [names_all.index(f) for f in fs]
            results[model_name][fs_name] = cross_validate(model, X_all[:, cols], y, groups, folds)
            r = results[model_name][fs_name]
            print(f"{model_name:20s} {fs_name:13s} acc={r['fold_accuracy_mean']:.3f}±{r['fold_accuracy_std']:.3f} "
                  f"macroF1={r['fold_macro_f1_mean']:.3f}±{r['fold_macro_f1_std']:.3f} "
                  f"rec_acc={r['recording_level']['accuracy']:.3f}")

    # Select by mean fold macro-F1 (excluding the baseline); ties -> earlier (simpler) model.
    best_name, best_fs = max(((m, fs) for m in results if m != "majority_baseline" for fs in FEATURE_SETS),
                             key=lambda k: results[k[0]][k[1]]["fold_macro_f1_mean"])
    best = results[best_name][best_fs]
    feature_list = list(FEATURE_SETS[best_fs])
    cols = [names_all.index(f) for f in feature_list]
    final = clone(candidate_models()[best_name]).fit(X_all[:, cols], y)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, config.MODEL_PATH)
    # Fold models (each trained WITHOUT the recordings of its fold) let the demo
    # replay a known recording with a model that never saw it (honest replay).
    fold_dir = config.MODELS_DIR / "cv_folds"
    fold_dir.mkdir(exist_ok=True)
    heldout_model_for = {}
    for i, test_ids in enumerate(folds):
        train_mask = ~np.isin(groups, test_ids)
        fm = clone(candidate_models()[best_name]).fit(X_all[train_mask][:, cols], y[train_mask])
        joblib.dump(fm, fold_dir / f"fold_{i + 1}.joblib")
        heldout_model_for.update({rid: f"cv_folds/fold_{i + 1}.joblib" for rid in test_ids})
    _plot_comparison(results, config.FIGURES_DIR / "10_model_comparison.png")
    _plot_confusion(best["window_level"]["confusion_matrix"],
                    f"{best_name} ({best_fs}) - out-of-fold windows", config.FIGURES_DIR / "11_confusion_windows.png")
    _plot_confusion(best["recording_level"]["confusion_matrix"],
                    f"{best_name} ({best_fs}) - recordings (majority vote)", config.FIGURES_DIR / "12_confusion_recordings.png")
    _plot_recording_probs(best["recording_level"]["recordings"],
                          f"Out-of-fold class probabilities per recording - {best_name} ({best_fs})",
                          config.FIGURES_DIR / "13_recording_probabilities.png")
    rf = clone(candidate_models()["random_forest"]).fit(X_all[:, cols], y)
    _plot_importance(rf, feature_list, config.FIGURES_DIR / "14_feature_importance.png")

    # Sensitivity check (reported only; the window length is NOT re-selected from it).
    sensitivity = []
    for size in (200, 300, 500):
        Xs, ys, gs, _ = build_dataset(recordings, size=size, step=config.WINDOW_STEP)
        cols_s = [names_all.index(f) for f in feature_list]
        r = cross_validate(candidate_models()[best_name], Xs[:, cols_s], ys, gs, folds)
        sensitivity.append({"window_size_packets": size, "n_windows": int(len(ys)),
                            "fold_macro_f1_mean": r["fold_macro_f1_mean"], "fold_macro_f1_std": r["fold_macro_f1_std"],
                            "recording_accuracy": r["recording_level"]["accuracy"],
                            "occupancy_window_accuracy": r["occupancy_window_accuracy"]})
        print(f"  sensitivity window={size}: macroF1={r['fold_macro_f1_mean']:.3f}±{r['fold_macro_f1_std']:.3f} "
              f"rec_acc={r['recording_level']['accuracy']:.3f}")

    # Confidence vs. accuracy of out-of-fold windows: used to choose the DSS threshold.
    conf = best["_oof_proba"].max(axis=1)
    correct = best["_oof_pred"] == y
    occ_conf = np.maximum(best["_oof_proba"][:, 0], 1 - best["_oof_proba"][:, 0])
    occ_correct = (best["_oof_proba"][:, 0] < 0.5) == (y != "empty_room")
    confidence_table = []
    for t in (0.0, 0.4, 0.5, 0.6, 0.7, 0.8):
        m, mo = conf >= t, occ_conf >= t
        confidence_table.append({
            "threshold": t, "class_coverage": float(m.mean()),
            "class_accuracy": float(correct[m].mean()) if m.any() else None,
            "occupancy_coverage": float(mo.mean()),
            "occupancy_accuracy": float(occ_correct[mo].mean()) if mo.any() else None})

    oof_rows = [{"recording_id": m["recording_id"], "t_start_s": round(m["t_start_s"], 3), "true": str(t),
                 "probabilities": dict(zip(LABELS, np.round(pr, 4).tolist()))}
                for m, t, pr in zip(meta, y, best["_oof_proba"])]
    (config.REPORTS_DIR / "oof_predictions.json").write_text(json.dumps(oof_rows), encoding="utf-8")

    class_windows = {lbl: int(np.sum(y == lbl)) for lbl in LABELS}
    clean = {m: {fs: {k: v for k, v in r.items() if not k.startswith("_")} for fs, r in d.items()}
             for m, d in results.items()}
    evaluation = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_recordings": len(recordings), "n_windows": int(len(y)), "windows_per_class": class_windows,
        "folds": folds, "selected_model": best_name, "selected_feature_set": best_fs,
        "selection_criterion": "highest mean fold macro-F1 (window level), baseline excluded",
        "window_size_sensitivity": sensitivity,
        "confidence_vs_accuracy": confidence_table,
        "results": clean,
    }
    model_config = {
        "pipeline_version": __version__, "created_at": evaluation["generated_at"],
        "model_name": best_name, "feature_set": best_fs, "feature_names": feature_list,
        "labels": LABELS, "classes_order_in_model": [str(c) for c in final.classes_],
        "window_size_packets": config.WINDOW_SIZE, "window_step_packets": config.WINDOW_STEP,
        "nominal_packet_rate_hz": config.NOMINAL_PACKET_RATE_HZ,
        "usable_slots": list(config.USABLE_SLOTS), "usable_subcarriers": list(config.USABLE_SUBCARRIERS),
        "amplitude": "sqrt(real^2 + imag^2), int8 pairs stored (imag, real)",
        "trained_on_recordings": sorted({r.recording_id for r in recordings}),
        "n_training_windows": int(len(y)),
        "heldout_model_for_recording": heldout_model_for,
        "cv_summary": {
            "window_accuracy_mean": best["fold_accuracy_mean"], "window_accuracy_std": best["fold_accuracy_std"],
            "window_macro_f1_mean": best["fold_macro_f1_mean"], "window_macro_f1_std": best["fold_macro_f1_std"],
            "recording_accuracy": best["recording_level"]["accuracy"],
            "occupancy_window_accuracy": best["occupancy_window_accuracy"],
            "occupancy_recording_accuracy": best["occupancy_recording_accuracy"],
            "confidence_vs_accuracy": confidence_table,
            "per_class_window": best["window_level"]["per_class"],
            "confusion_matrix_window": best["window_level"]["confusion_matrix"],
            "confusion_matrix_recording": best["recording_level"]["confusion_matrix"],
        },
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__},
    }
    config.MODEL_CONFIG_PATH.write_text(json.dumps(model_config, indent=2), encoding="utf-8")
    (config.REPORTS_DIR / "evaluation_report.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    (config.REPORTS_DIR / "evaluation_report.md").write_text(_markdown(evaluation, best), encoding="utf-8")
    (config.REPORTS_DIR / "features.md").write_text(_features_md(), encoding="utf-8")
    print(f"\nSelected: {best_name} / {best_fs}; saved {config.MODEL_PATH}")
    return evaluation


def _features_md() -> str:
    lines = ["# Feature definitions", "",
             f"Window: {config.WINDOW_SIZE} consecutive packets (~{config.WINDOW_SIZE / config.NOMINAL_PACKET_RATE_HZ:.0f} s), "
             f"step {config.WINDOW_STEP} packets (~{config.WINDOW_STEP / config.NOMINAL_PACKET_RATE_HZ:.0f} s). "
             "A = |H| (51 usable sub-carriers), p = per-packet mean of A, S = A / p, "
             "dip packets = p < 0.75·median(p).", "",
             "| Feature | Group | Definition | Why it may separate room states |", "|---|---|---|---|"]
    lines += [f"| `{f.name}` | {f.group} | {f.description} | {f.rationale} |" for f in FEATURES]
    return "\n".join(lines) + "\n"


def _markdown(ev: dict, best: dict) -> str:
    L = ["# Model evaluation report", "",
         f"Generated: {ev['generated_at']}  ",
         f"Recordings: {ev['n_recordings']} · windows: {ev['n_windows']} {ev['windows_per_class']}", "",
         "## Protocol", "",
         "- Recording-level 5-fold CV: fold *i* holds out the *i*-th recording (chronological) of each class.",
         "- No window of a test recording is ever used for training; scaling is fitted inside each training fold.",
         "- Window-level scores = pooled out-of-fold predictions; recording-level = majority vote per recording.",
         f"- Selection: {ev['selection_criterion']}. Selecting among {len(ev['results']) - 1} models × 2 feature sets "
         "on the same CV is slightly optimistic.", "",
         "Folds:", ""] + [f"- Fold {i + 1}: {', '.join(f)}" for i, f in enumerate(ev["folds"])] + [
         "", "## Model comparison", "",
         "| Model | Features | Window acc (mean ± std) | Window macro-F1 (mean ± std) | Recording acc (n=15) "
         "| Occupancy acc (windows) |",
         "|---|---|---|---|---|---|"]
    for m, d in ev["results"].items():
        for fs, r in d.items():
            L.append(f"| {m} | {fs} | {r['fold_accuracy_mean']:.3f} ± {r['fold_accuracy_std']:.3f} | "
                     f"{r['fold_macro_f1_mean']:.3f} ± {r['fold_macro_f1_std']:.3f} | "
                     f"{r['recording_level']['accuracy']:.3f} | {r['occupancy_window_accuracy']:.3f} |")
    w = best["window_level"]
    L += ["", f"## Selected: `{ev['selected_model']}` with `{ev['selected_feature_set']}` features", "",
          f"Pooled out-of-fold window accuracy: **{w['accuracy']:.3f}**, macro-F1: **{w['macro_f1']:.3f}**  ",
          f"Occupancy (empty vs. occupied) window accuracy: **{best['occupancy_window_accuracy']:.3f}**, "
          f"recording accuracy: **{best['occupancy_recording_accuracy']:.3f}**", "",
          "| Class | Precision | Recall | F1 | Windows |", "|---|---|---|---|---|"]
    for lbl, v in w["per_class"].items():
        L.append(f"| {lbl} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']} |")
    L += ["", "Window confusion matrix (rows = true, cols = predicted; order " + ", ".join(LABELS) + "):", "", "```"]
    L += [str(row) for row in w["confusion_matrix"]] + ["```", "", "### Per-recording out-of-fold results", "",
          "| Recording | True | Predicted (majority) | Window accuracy |", "|---|---|---|---|"]
    for r in best["recording_level"]["recordings"]:
        L.append(f"| {r['recording_id']} | {r['true']} | {r['predicted']} | {r['window_accuracy']:.2f} |")
    L += ["", "### Per-fold scores", "", "| Fold | Accuracy | Macro-F1 |", "|---|---|---|"]
    L += [f"| {i + 1} | {f['accuracy']:.3f} | {f['macro_f1']:.3f} |" for i, f in enumerate(best["folds"])]
    L += ["", "## Window-length sensitivity (selected model; reported, not used for selection)", "",
          "| Window (packets) | Windows | Macro-F1 (mean ± std) | Recording acc | Occupancy acc |", "|---|---|---|---|---|"]
    L += [f"| {s['window_size_packets']} | {s['n_windows']} | {s['fold_macro_f1_mean']:.3f} ± {s['fold_macro_f1_std']:.3f} | "
          f"{s['recording_accuracy']:.3f} | {s['occupancy_window_accuracy']:.3f} |" for s in ev["window_size_sensitivity"]]
    L += ["", "## Confidence vs. accuracy (out-of-fold windows, selected model)", "",
          "Class confidence = max class probability; occupancy confidence = max(P(empty), 1 − P(empty)).", "",
          "| Threshold | Class coverage | Class accuracy | Occupancy coverage | Occupancy accuracy |",
          "|---|---|---|---|---|"]
    fmt = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    L += [f"| ≥ {c['threshold']:.1f} | {c['class_coverage']:.3f} | {fmt(c['class_accuracy'])} | "
          f"{c['occupancy_coverage']:.3f} | {fmt(c['occupancy_accuracy'])} |" for c in ev["confidence_vs_accuracy"]]
    L += ["", "## Limitations", "",
          "- Only 15 recordings (5 per class), one person, one room, one ~45-minute session. "
          "The effective sample size is the number of recordings, not the number of windows.",
          "- Fold-to-fold variance is large; a single held-out recording can flip a fold's score.",
          "- These numbers do not show generalization to other rooms, people, days, device placements "
          "or Wi-Fi conditions.",
          "- Labels describe the protocol followed during recording (e.g. 'person_moving' = walking a path); "
          "they were not independently verified per packet.",
          "", "## Figures", "",
          "- ![comparison](figures/10_model_comparison.png)",
          "- ![cm windows](figures/11_confusion_windows.png)",
          "- ![cm recordings](figures/12_confusion_recordings.png)",
          "- ![recording probabilities](figures/13_recording_probabilities.png)",
          "- ![importance](figures/14_feature_importance.png)"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    run()
