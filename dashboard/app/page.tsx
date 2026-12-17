"use client";

import { useEffect, useState } from "react";
import AlertList from "@/components/AlertList";
import ProbabilityBars from "@/components/ProbabilityBars";
import StateIcon from "@/components/StateIcon";
import Timeline from "@/components/Timeline";
import { api } from "@/lib/api";
import { clock, duration, LABEL_TEXT, pct, prettyRecording, stateColor } from "@/lib/format";
import type { Alert, DecisionRecord, RecordingInfo, StatusSnapshot } from "@/lib/types";
import { usePoll } from "@/lib/usePoll";

const STATUS_TEXT: Record<string, string> = {
  warming_up: "Warming up", stable: "Stable", pending_change: "Change pending confirmation",
  uncertain: "Low confidence", no_data: "No data",
};
const OCC_TEXT: Record<string, string> = {
  occupied: "Occupied", unoccupied: "Unoccupied", uncertain: "Occupancy uncertain", unknown: "Occupancy unknown",
};

export default function LivePage() {
  const [status, setStatus] = useState<StatusSnapshot | null>(null);
  const [history, setHistory] = useState<DecisionRecord[]>([]);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [error, setError] = useState<string | null>(null);

  usePoll(async () => {
    try {
      const [s, h, a] = await Promise.all([api.status(), api.history(180), api.alerts(30)]);
      setStatus(s);
      setHistory(h);
      setAlerts(a);
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    }
  }, 1000);

  const latest = status?.latest ?? null;
  const state = latest?.state ?? "unknown";
  const threshold = status?.dss_config?.confidence_threshold;

  return (
    <>
      <div className="page-head">
        <h1>Live room monitor</h1>
        <p>
          The ESP32 streams Wi-Fi Channel State Information; every ~1 s a 3-second window is classified and the
          Decision Support System smooths and confirms the result before reporting a room state. It detects room
          states only, not who is in the room or how many people.
        </p>
      </div>

      {error && <div className="notice critical"><strong>Backend:</strong>&nbsp;{error}</div>}

      <div className="grid grid-live">
        <section className="card" aria-live="polite">
          <div className="card-head"><h2>Current decision</h2>
            {latest && <p>updated {clock(latest.t)}</p>}</div>
          <div className="hero" style={{ ["--state-color" as string]: stateColor(state) }}>
            <div className="hero-state">
              <div className="hero-icon"><StateIcon state={state} /></div>
              <div>
                <div className="hero-label">{LABEL_TEXT[state]}</div>
                <div className="hero-msg">{latest?.message ?? "Start a source to begin monitoring."}</div>
              </div>
            </div>
            {latest && (
              <div className="chips">
                <span className="chip"><i className="dot" style={{ ["--dot" as string]: latest.status === "stable"
                  ? "var(--good)" : latest.status === "uncertain" ? "var(--warning)" : "var(--text-muted)" }} />
                  {STATUS_TEXT[latest.status] ?? latest.status}</span>
                <span className="chip">{OCC_TEXT[latest.occupancy]} · P(occupied) {pct(latest.occupancy_probability)}</span>
                {latest.state_since && status && (
                  <span className="chip">for {duration(status.server_time - latest.state_since)}</span>)}
                <span className="chip">latest window: {LABEL_TEXT[latest.raw_label]} ({pct(latest.raw_confidence)})</span>
              </div>
            )}
          </div>
          <div>
            <h3 style={{ marginBottom: 8 }}>Smoothed class probabilities</h3>
            <ProbabilityBars probs={latest?.smoothed_probabilities ?? null} threshold={threshold} />
          </div>
          {latest && latest.reasons.length > 0 && (
            <ul className="list">{latest.reasons.map((r) => <li key={r}>{r}</li>)}</ul>
          )}
        </section>

        <SourcePanel status={status} onError={setError} />
      </div>

      <section className="card">
        <div className="card-head">
          <h2>Probability timeline</h2>
          <p>last {history.length} windows · hover for values</p>
        </div>
        <Timeline
          points={history.map((d) => ({ x: d.t, probs: d.smoothed_probabilities, state: d.state }))}
          threshold={threshold}
          formatX={clock}
          emptyText="No windows yet - start a replay or the serial source. The first decision needs 300 packets (~3 s)."
        />
      </section>

      <div className="grid grid-2">
        <section className="card">
          <div className="card-head"><h2>DSS alerts</h2><p>confirmed transitions only</p></div>
          <AlertList alerts={alerts} formatTime={clock} empty="No alerts yet." />
        </section>
        <section className="card">
          <div className="card-head"><h2>Signal</h2></div>
          <div className="grid grid-2" style={{ gap: 14 }}>
            <Tile label="Packet rate" value={status ? `${status.packets.rate_hz.toFixed(0)} Hz` : "–"} sub="expected ≈ 100 Hz" />
            <Tile label="Valid packets" value={status ? status.packets.valid.toLocaleString() : "–"}
                  sub={status ? `${status.packets.malformed} malformed excluded` : ""} />
            <Tile label="Window buffer" value={status ? `${status.packets.buffered}/${status.packets.window_size}` : "–"}
                  sub="packets per decision window" />
            <Tile label="Decisions" value={status ? String(status.n_decisions) : "–"} sub="one per ~1 s" />
          </div>
          {status && (
            <p className="muted">DSS: threshold {status.dss_config.confidence_threshold}, smoothing{" "}
              {status.dss_config.smoothing_windows} windows, confirmation after {status.dss_config.min_consecutive}{" "}
              consecutive windows, occupancy threshold {status.dss_config.occupancy_threshold}.</p>
          )}
        </section>
      </div>
    </>
  );
}

function Tile({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="tile">
      <span className="tile-label">{label}</span>
      <span className="tile-value">{value}</span>
      {sub && <span className="tile-sub">{sub}</span>}
    </div>
  );
}

function SourcePanel({ status, onError }: { status: StatusSnapshot | null; onError: (e: string | null) => void }) {
  const [mode, setMode] = useState<"replay" | "serial">("replay");
  const [recordings, setRecordings] = useState<RecordingInfo[]>([]);
  const [ports, setPorts] = useState<{ device: string; description: string }[]>([]);
  const [rec, setRec] = useState("");
  const [speed, setSpeed] = useState(1);
  const [loop, setLoop] = useState(false);
  const [port, setPort] = useState("COM4");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api.recordings().then((r) => {
      setRecordings(r);
      setRec((cur) => cur || r.find((x) => x.label)?.file || r[0]?.file || "");
    }).catch(() => undefined);
    api.serialPorts().then((p) => {
      setPorts(p);
      if (p.length && !p.some((x) => x.device === "COM4")) setPort(p[0].device);
    }).catch(() => undefined);
  }, []);

  const src = status?.source;
  const running = !!src?.running;
  const act = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    try {
      await fn();
      onError(null);
    } catch (e) {
      onError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const serialNoCsi = src?.mode === "serial" && running && (src.lines_read ?? 0) > 50 && (status?.packets.valid ?? 0) === 0;

  return (
    <section className="card">
      <div className="card-head">
        <h2>Data source</h2>
        <span className="chip"><i className="dot" style={{ ["--dot" as string]: running ? "var(--good)" : "var(--text-muted)" }} />
          {running ? `Running: ${src?.mode}` : "Idle"}</span>
      </div>
      <div className="tabs" role="tablist">
        <button role="tab" aria-selected={mode === "replay"} className={mode === "replay" ? "on" : ""}
                onClick={() => setMode("replay")}>Replay recording</button>
        <button role="tab" aria-selected={mode === "serial"} className={mode === "serial" ? "on" : ""}
                onClick={() => setMode("serial")}>Live ESP32 (serial)</button>
      </div>

      {mode === "replay" ? (
        <div className="form">
          <label className="field">Recording
            <select value={rec} onChange={(e) => setRec(e.target.value)}>
              {recordings.map((r) => (
                <option key={r.file} value={r.file}>
                  {r.label ? prettyRecording(r.file) : `${r.file} (unlabeled)`}
                </option>
              ))}
            </select>
          </label>
          <div className="row">
            <label className="field" style={{ flex: 1 }}>Speed
              <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
                {[1, 2, 5, 10].map((s) => <option key={s} value={s}>{s}× real time</option>)}
              </select>
            </label>
            <label className="row" style={{ fontSize: "0.85rem", marginTop: 18 }}>
              <input type="checkbox" checked={loop} onChange={(e) => setLoop(e.target.checked)} /> loop
            </label>
          </div>
          <p className="muted">Training recordings are replayed through the cross-validation model that did
            not see them, so the replay shows honest (held-out) behaviour.</p>
          <div className="row">
            <button className="btn" disabled={busy || !rec} onClick={() => act(() => api.startReplay(rec, speed, loop))}>
              Start replay</button>
            <button className="btn ghost" disabled={busy || !running} onClick={() => act(api.stop)}>Stop</button>
          </div>
        </div>
      ) : (
        <div className="form">
          <label className="field">Serial port
            <select value={port} onChange={(e) => setPort(e.target.value)}>
              {!ports.some((p) => p.device === port) && <option value={port}>{port}</option>}
              {ports.map((p) => <option key={p.device} value={p.device}>{p.device} - {p.description}</option>)}
            </select>
          </label>
          <p className="muted">921600 baud, firmware <code>csi_recv_router</code>. Close ESP-IDF Monitor and
            <code>record_csi.py</code> first. Opening the port resets the board; allow ~5–10 s for Wi-Fi to connect.</p>
          <div className="row">
            <button className="btn" disabled={busy} onClick={() => act(() => api.startSerial(port))}>Connect</button>
            <button className="btn ghost" disabled={busy || !running} onClick={() => act(api.stop)}>Disconnect</button>
          </div>
        </div>
      )}

      {src && src.mode !== "idle" && (
        <div className="form">
          {src.mode === "replay" && src.total_packets ? (
            <>
              <div className="row" style={{ justifyContent: "space-between", fontSize: "0.85rem" }}>
                <span>{src.file}</span>
                <span className="muted">{(src.position ?? 0).toLocaleString()} / {src.total_packets.toLocaleString()} packets</span>
              </div>
              <div className="progress"><div style={{ width: `${((src.position ?? 0) / src.total_packets) * 100}%` }} /></div>
            </>
          ) : null}
          {src.mode === "serial" && <p className="muted">{src.port} · {src.lines_read ?? 0} serial lines read</p>}
          {src.model && <p className="muted">Model: {src.model}</p>}
        </div>
      )}
      {src && !running && src.mode === "idle" && src.file && <p className="muted">Last source: {src.file}</p>}
      {src?.error && <div className="notice critical"><strong>Source error:</strong>&nbsp;{src.error}</div>}
      {serialNoCsi && (
        <div className="notice warning">
          <span><strong>Serial data, but no CSI packets.</strong> The ESP32 is talking but not producing
            <code>CSI_DATA</code> lines - usually it cannot join its Wi-Fi hotspot. Turn the hotspot on and
            keep the board and hotspot in their recording positions.</span>
        </div>
      )}
    </section>
  );
}
