const STEPS = ["ESP32 (csi_recv_router)", "USB serial 921600", "Parser & validation", "Amplitude |H| (51 sub-carriers)",
  "3 s windows, 1 s step", "17 dynamic features", "SVM classifier", "DSS: threshold · smoothing · confirmation",
  "API (FastAPI)", "Dashboard (Next.js)"];

export default function AboutPage() {
  return (
    <>
      <div className="page-head">
        <h1>How it works</h1>
        <p>Smart room monitoring using Wi-Fi Channel State Information (CSI), pattern recognition and a decision support
          system.</p>
      </div>

      <section className="card">
        <h2>Data flow</h2>
        <div className="pipeline">
          {STEPS.map((s, i) => (
            <span key={s} style={{ display: "contents" }}>
              <span className="step">{s}</span>{i < STEPS.length - 1 && <span className="arrow">→</span>}
            </span>
          ))}
        </div>
      </section>

      <div className="grid grid-2">
        <section className="card">
          <h2>1 · Sensing</h2>
          <p className="secondary">An ESP32 connected to a Wi-Fi hotspot pings the router about 100 times per second.
            For every received packet the Wi-Fi chip estimates the channel: how each of 64 OFDM sub-carriers was
            attenuated and phase-shifted on its way. A human body changes those multipath reflections; moving bodies
            change them over time.</p>
        </section>
        <section className="card">
          <h2>2 · Pattern recognition</h2>
          <p className="secondary">Packets are grouped into 3-second windows. For each window, 17 features describe how
            much and how the signal changes (robust variability, slow level changes, sub-carrier shape changes,
            correlated motion, low-frequency energy). An RBF support-vector machine maps them to probabilities for
            empty room, person still and person moving.</p>
        </section>
        <section className="card">
          <h2>3 · Decision support</h2>
          <p className="secondary">The DSS never acts on a single window. It averages the last 5 windows, requires a
            probability of at least 60%, and only changes the reported state after 3 consecutive agreeing windows.
            Alerts are raised only for confirmed changes (presence detected, room vacated, movement detected,
            prolonged stillness, no sensor data).</p>
        </section>
        <section className="card">
          <h2>What it cannot do</h2>
          <ul className="list">
            <li>It cannot identify people, count them, or tell anything about health or vital signs.</li>
            <li>It was trained and tested on one person, one room and one session; another room, another device
              placement or another day will need new recordings and retraining.</li>
            <li>Telling "still" from "moving" is much less reliable than telling empty from occupied.</li>
          </ul>
        </section>
      </div>
    </>
  );
}
