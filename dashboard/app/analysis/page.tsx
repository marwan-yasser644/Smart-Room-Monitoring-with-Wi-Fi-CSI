"use client";

import { useRef, useState } from "react";
import AlertList from "@/components/AlertList";
import ProbabilityBars from "@/components/ProbabilityBars";
import StateIcon from "@/components/StateIcon";
import Timeline from "@/components/Timeline";
import { api } from "@/lib/api";
import { LABEL_TEXT, LABELS, pct, stateColor } from "@/lib/format";
import type { AnalysisResult } from "@/lib/types";

const secs = (s: number) => `${s.toFixed(0)} s`;

export default function AnalysisPage() {
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [drag, setDrag] = useState(false);
  const [showAll, setShowAll] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const run = async (file: File | undefined) => {
    if (!file) return;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      setResult(await api.analyze(file));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const fd = result?.final_decision;
  const windows = result ? (showAll ? result.windows : result.windows.slice(0, 20)) : [];

  return (
    <>
      <div className="page-head">
        <h1>Offline analysis</h1>
        <p>Upload a CSI recording (the <code>record_csi.py</code> CSV format, with or without a label column) or a raw
          serial log with <code>CSI_DATA</code> lines. The file is windowed, classified and passed through the DSS
          exactly as in live mode. Nothing is stored.</p>
      </div>

      <section className="card">
        <div className={`dropzone ${drag ? "drag" : ""}`}
             onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
             onDragLeave={() => setDrag(false)}
             onDrop={(e) => { e.preventDefault(); setDrag(false); run(e.dataTransfer.files[0]); }}>
          <strong>Drop a .csv / .txt file here</strong>
          <span className="muted">or</span>
          <input ref={input} type="file" accept=".csv,.txt,.log" style={{ maxWidth: 360 }}
                 onChange={(e) => run(e.target.files?.[0])} />
          {busy && <span className="muted">Analysing…</span>}
        </div>
        {error && <div className="notice critical"><strong>Error:</strong>&nbsp;{error}</div>}
      </section>

      {result && (
        <>
          {result.warning && <div className="notice warning"><strong>Warning:</strong>&nbsp;{result.warning}</div>}
          <div className="notice info"><span>{result.note}</span></div>
          <div className="grid grid-3">
            <section className="card">
              <div className="card-head"><h2>File</h2></div>
              <p><strong>{result.file}</strong></p>
              <p className="secondary">{result.packets.valid.toLocaleString()} valid packets ·{" "}
                {result.packets.malformed} malformed / non-CSI lines skipped · {result.n_windows} windows</p>
              <div className="legend">
                {LABELS.map((l) => (
                  <span key={l}><i className="swatch block" style={{ ["--c" as string]: stateColor(l) }} />
                    {LABEL_TEXT[l]}: {result.window_label_counts[l]} windows</span>
                ))}
              </div>
            </section>
            <section className="card">
              <div className="card-head"><h2>Mean probabilities</h2>
                <p>overall: {result.overall_label ? LABEL_TEXT[result.overall_label] : "–"}</p></div>
              <ProbabilityBars probs={result.n_windows ? result.mean_probabilities : null} />
            </section>
            <section className="card" style={{ ["--state-color" as string]: stateColor(fd?.state ?? "unknown") }}>
              <div className="card-head"><h2>DSS at end of file</h2></div>
              {fd ? (
                <div className="hero-state">
                  <div className="hero-icon"><StateIcon state={fd.state} /></div>
                  <div>
                    <div className="hero-label" style={{ fontSize: "1.4rem" }}>{LABEL_TEXT[fd.state]}</div>
                    <div className="hero-msg">{fd.message}</div>
                    <div className="muted">Occupancy: {fd.occupancy} (P = {pct(fd.occupancy_probability)})</div>
                  </div>
                </div>
              ) : <p className="skeleton">No decision.</p>}
            </section>
          </div>

          <section className="card">
            <div className="card-head"><h2>DSS timeline</h2><p>smoothed probabilities · seconds from file start</p></div>
            <Timeline points={result.windows.map((w) => ({ x: w.t_end_s, probs: w.dss.smoothed_probabilities, state: w.dss.state }))}
                      threshold={0.6} formatX={secs} emptyText="Not enough windows to plot." />
          </section>

          <div className="grid grid-2">
            <section className="card">
              <div className="card-head"><h2>DSS alerts</h2></div>
              <AlertList alerts={result.alerts} formatTime={secs} empty="No alerts were raised for this file." />
            </section>
            <section className="card">
              <div className="card-head"><h2>Window predictions</h2>
                <button className="btn ghost" onClick={() => setShowAll(!showAll)}>
                  {showAll ? "Show first 20" : `Show all ${result.windows.length}`}</button></div>
              <div className="table-wrap" style={{ maxHeight: 420, overflowY: "auto" }}>
                <table>
                  <thead><tr><th>Window</th><th>Raw label</th><th className="num">Conf.</th><th>DSS state</th></tr></thead>
                  <tbody>
                    {windows.map((w) => (
                      <tr key={w.t_start_s}>
                        <td>{w.t_start_s.toFixed(1)}–{w.t_end_s.toFixed(1)} s</td>
                        <td>{LABEL_TEXT[w.label]}</td>
                        <td className="num">{pct(w.confidence)}</td>
                        <td>{LABEL_TEXT[w.dss.state]}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        </>
      )}
    </>
  );
}
