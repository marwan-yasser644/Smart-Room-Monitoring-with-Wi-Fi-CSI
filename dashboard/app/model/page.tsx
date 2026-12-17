"use client";

import { useEffect, useState } from "react";
import ConfusionMatrix from "@/components/ConfusionMatrix";
import { api } from "@/lib/api";
import { LABEL_TEXT, LABELS, num, pct, prettyRecording } from "@/lib/format";
import type { ModelInfo } from "@/lib/types";

export default function ModelPage() {
  const [m, setM] = useState<ModelInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.model().then(setM).catch((e) => setError(e.message)); }, []);

  if (error) return <div className="notice critical"><strong>Error:</strong>&nbsp;{error}</div>;
  if (!m) return <p className="skeleton">Loading model information…</p>;
  const cv = m.config.cv_summary;
  const sel = m.selected;

  return (
    <>
      <div className="page-head">
        <h1>Model & evaluation</h1>
        <p>All numbers are out-of-fold results from <strong>recording-level 5-fold cross-validation</strong>: each fold
          holds out one complete recording per class, so no window of a test recording is ever seen in training.</p>
      </div>

      <div className="notice warning">
        <span><strong>Read with care:</strong> only 15 recordings (5 per class), one person, one room, one ~45-minute
          session. The effective sample size is 15, the fold-to-fold spread is large, and these results do not show that
          the system works in other rooms, with other people or on other days.</span>
      </div>

      <div className="grid grid-4">
        <section className="card tile"><span className="tile-label">3-class window accuracy</span>
          <span className="tile-value">{pct(cv.window_accuracy_mean, 1)}</span>
          <span className="tile-sub">± {pct(cv.window_accuracy_std, 1)} across folds · chance 33%</span></section>
        <section className="card tile"><span className="tile-label">Macro-F1 (windows)</span>
          <span className="tile-value">{num(cv.window_macro_f1_mean, 2)}</span>
          <span className="tile-sub">± {num(cv.window_macro_f1_std, 2)} across folds</span></section>
        <section className="card tile"><span className="tile-label">Recordings correct (majority vote)</span>
          <span className="tile-value">{Math.round(cv.recording_accuracy * 15)}/15</span>
          <span className="tile-sub">{pct(cv.recording_accuracy)} of held-out recordings</span></section>
        <section className="card tile"><span className="tile-label">Occupancy (empty vs. occupied)</span>
          <span className="tile-value">{pct(cv.occupancy_window_accuracy, 1)}</span>
          <span className="tile-sub">of windows · {pct(cv.occupancy_recording_accuracy)} of recordings</span></section>
      </div>

      <section className="card">
        <div className="card-head"><h2>Model comparison</h2>
          <p>selected: {sel.model} · {sel.feature_set} features (highest mean fold macro-F1)</p></div>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Model</th><th>Features</th><th className="num">Accuracy</th><th className="num">Macro-F1</th>
              <th className="num">Recordings</th><th className="num">Occupancy</th></tr></thead>
            <tbody>
              {m.comparison.map((r) => (
                <tr key={r.model + r.feature_set}
                    className={r.model === sel.model && r.feature_set === sel.feature_set ? "highlight" : ""}>
                  <td>{r.model}</td><td>{r.feature_set}</td>
                  <td className="num">{pct(r.accuracy_mean, 1)} ± {pct(r.accuracy_std, 1)}</td>
                  <td className="num">{num(r.macro_f1_mean, 3)} ± {num(r.macro_f1_std, 3)}</td>
                  <td className="num">{pct(r.recording_accuracy)}</td>
                  <td className="num">{pct(r.occupancy_accuracy, 1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted">Static features (absolute level, RSSI, sub-carrier profile) made every model worse: they
          mostly capture slow drift between recordings rather than room state, so the selected model uses only
          dynamic (change-over-time) features.</p>
      </section>

      <div className="grid grid-2">
        <section className="card">
          <div className="card-head"><h2>Confusion matrix - windows</h2></div>
          <ConfusionMatrix matrix={cv.confusion_matrix_window} caption="Rows: true class; columns: predicted. Out-of-fold windows." />
        </section>
        <section className="card">
          <div className="card-head"><h2>Confusion matrix - recordings</h2></div>
          <ConfusionMatrix matrix={cv.confusion_matrix_recording} caption="Majority vote of each held-out recording's windows (n = 15)." />
        </section>
      </div>

      <div className="grid grid-2">
        <section className="card">
          <div className="card-head"><h2>Per-class metrics (windows)</h2></div>
          <div className="table-wrap"><table>
            <thead><tr><th>Class</th><th className="num">Precision</th><th className="num">Recall</th>
              <th className="num">F1</th><th className="num">Windows</th></tr></thead>
            <tbody>{LABELS.map((l) => { const c = cv.per_class_window[l]; return (
              <tr key={l}><td>{LABEL_TEXT[l]}</td><td className="num">{num(c.precision)}</td>
                <td className="num">{num(c.recall)}</td><td className="num">{num(c.f1)}</td>
                <td className="num">{c.support}</td></tr>); })}</tbody>
          </table></div>
          <h3>Per fold</h3>
          <div className="table-wrap"><table>
            <thead><tr><th>Fold</th><th>Held-out recordings</th><th className="num">Accuracy</th><th className="num">Macro-F1</th></tr></thead>
            <tbody>{sel.per_fold.map((f, i) => (
              <tr key={i}><td>{i + 1}</td><td style={{ whiteSpace: "normal" }}>{f.test_recordings.map(prettyRecording).join(", ")}</td>
                <td className="num">{pct(f.accuracy, 1)}</td><td className="num">{num(f.macro_f1)}</td></tr>))}</tbody>
          </table></div>
        </section>
        <section className="card">
          <div className="card-head"><h2>Per recording (held out)</h2></div>
          <div className="table-wrap"><table>
            <thead><tr><th>Recording</th><th>Predicted</th><th className="num">Windows correct</th></tr></thead>
            <tbody>{sel.recordings.map((r) => (
              <tr key={r.recording_id}><td>{prettyRecording(r.recording_id)}</td>
                <td className={r.true === r.predicted ? "ok" : "bad"}>{r.true === r.predicted ? "✓ " : "✗ "}{LABEL_TEXT[r.predicted]}</td>
                <td className="num">{pct(r.window_accuracy)}</td></tr>))}</tbody>
          </table></div>
        </section>
      </div>

      <section className="card">
        <div className="card-head"><h2>Decision Support System - effect of smoothing and confirmation</h2>
          <p>replay of out-of-fold probabilities</p></div>
        <div className="table-wrap"><table>
          <thead><tr><th className="num">Threshold</th><th className="num">Smoothing</th><th className="num">Confirm</th>
            <th className="num">Coverage</th><th className="num">Accuracy when decided</th><th className="num">Wrong (all windows)</th>
            <th className="num">State flips / min</th><th className="num">Occupancy acc.</th></tr></thead>
          <tbody>{m.dss_evaluation.map((d) => {
            const isDefault = d.confidence_threshold === 0.6 && d.smoothing_windows === 5 && d.min_consecutive === 3;
            const isRaw = d.confidence_threshold === 0.5 && d.smoothing_windows === 1 && d.min_consecutive === 1;
            return (
              <tr key={`${d.confidence_threshold}-${d.smoothing_windows}-${d.min_consecutive}`} className={isDefault ? "highlight" : ""}>
                <td className="num">{d.confidence_threshold}{isDefault ? " (default)" : isRaw ? " (≈ raw)" : ""}</td>
                <td className="num">{d.smoothing_windows}</td><td className="num">{d.min_consecutive}</td>
                <td className="num">{pct(d.coverage)}</td><td className="num">{pct(d.decided_accuracy, 1)}</td>
                <td className="num">{pct(d.wrong_rate, 1)}</td><td className="num">{d.state_changes_per_min.toFixed(2)}</td>
                <td className="num">{pct(d.occupancy_decided_accuracy, 1)}</td></tr>);
          })}</tbody>
        </table></div>
        <p className="muted">The DSS trades coverage for reliability: it says "uncertain" more often, but the states it does
          report are right more often and flicker far less. Choosing defaults on the same 15 recordings is mildly optimistic.</p>
      </section>

      <section className="card">
        <div className="card-head"><h2>Figures</h2></div>
        <div className="figures">
          {[["10_model_comparison.png", "Model comparison (macro-F1, mean ± std over folds)"],
            ["13_recording_probabilities.png", "Mean out-of-fold probabilities per recording"],
            ["14_feature_importance.png", "Random-forest feature importance (dynamic features)"]].map(([f, c]) => (
            <figure className="figure" key={f}><img src={`/figures/${f}`} alt={c} loading="lazy" /><figcaption>{c}</figcaption></figure>
          ))}
        </div>
        <p className="muted">Model: {m.config.model_name} · {m.config.feature_names.length} features · window{" "}
          {m.config.window_size_packets} packets, step {m.config.window_step_packets} · trained {m.config.created_at} on{" "}
          {m.config.n_training_windows} windows from {m.config.trained_on_recordings.length} recordings.</p>
      </section>
    </>
  );
}
