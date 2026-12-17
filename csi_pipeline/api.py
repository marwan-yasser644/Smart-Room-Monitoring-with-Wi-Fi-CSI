"""Backend API (FastAPI) for inference, live status and project reports.

Run::

    python -m csi_pipeline.api            # http://127.0.0.1:8000  (docs at /docs)

Endpoints (all JSON unless noted):

=========================  ====================================================
GET  /api/health           liveness + whether a model is loaded
GET  /api/status           current source, packet rate, latest DSS decision
GET  /api/history          recent window decisions (for the timeline chart)
GET  /api/alerts           recent DSS alerts, newest first
GET  /api/recordings       raw recordings available for replay
POST /api/source/replay    replay a recording {recording, speed, loop}
POST /api/source/serial    start live ESP32 serial input {port, baud}
POST /api/source/stop      stop the active source
GET  /api/serial/ports     serial ports visible to the backend
POST /api/analyze          offline analysis of uploaded CSV/log text (body)
GET  /api/model            model configuration + CV evaluation + DSS evaluation
GET  /api/dataset          preprocessing report + EDA summary
GET  /figures/<name>.png   EDA / evaluation figures (static)
=========================  ====================================================
"""

from __future__ import annotations

import argparse
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, config
from .live import DEFAULT_BAUD, DEFAULT_PORT, LiveMonitor, ReplaySource, SerialSource, list_serial_ports
from .predict import RoomStateClassifier, analyze_batch, read_csi_text
from .preprocess import label_from_filename

MAX_UPLOAD_BYTES = 50 * 1024 * 1024


class ReplayRequest(BaseModel):
    recording: str
    speed: float = Field(1.0, gt=0, le=50)
    loop: bool = False
    use_heldout_model: bool = True


class SerialRequest(BaseModel):
    port: str = DEFAULT_PORT
    baud: int = DEFAULT_BAUD


def _read_json(path: Path) -> dict | list | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def create_app(raw_dir: Path = config.RAW_DIR, monitor: LiveMonitor | None = None) -> FastAPI:
    state: dict = {"monitor": monitor, "model_error": None}
    if state["monitor"] is None:
        try:
            state["monitor"] = LiveMonitor()
        except (FileNotFoundError, ValueError) as err:
            state["model_error"] = str(err)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        if state["monitor"] is not None:  # stop serial/replay threads on shutdown
            state["monitor"].stop()

    app = FastAPI(title="Smart Room CSI Monitor API", version=__version__, lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
                       allow_methods=["*"], allow_headers=["*"])

    def mon() -> LiveMonitor:
        if state["monitor"] is None:
            raise HTTPException(503, f"model not available: {state['model_error']}")
        return state["monitor"]

    def _raw_file(name: str) -> Path:
        path = (raw_dir / name).resolve()
        if path.parent != raw_dir.resolve() or path.suffix != ".csv" or not path.exists():
            raise HTTPException(404, f"recording not found: {name}")
        return path

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__, "model_loaded": state["monitor"] is not None,
                "model_error": state["model_error"]}

    @app.get("/api/status")
    def status():
        return mon().snapshot()

    @app.get("/api/history")
    def history(limit: int = Query(300, ge=1, le=900)):
        return mon().history(limit)

    @app.get("/api/alerts")
    def alerts(limit: int = Query(50, ge=1, le=200)):
        return mon().recent_alerts(limit)

    @app.get("/api/recordings")
    def recordings():
        manifest = _read_json(config.MANIFEST_PATH) or {"recordings": []}
        trained = {r["raw_file"] for r in manifest["recordings"]}
        cfg = mon().classifier.config if state["monitor"] else {}
        heldout = cfg.get("heldout_model_for_recording", {})
        out = []
        for p in sorted(raw_dir.glob("*.csv")):
            out.append({"file": p.name, "label": label_from_filename(p), "size_bytes": p.stat().st_size,
                        "used_in_training": p.name in trained, "heldout_model_available": p.stem in heldout})
        return out

    @app.post("/api/source/replay")
    def start_replay(req: ReplayRequest):
        m = mon()
        path = _raw_file(req.recording)
        heldout = m.default_classifier.config.get("heldout_model_for_recording", {})
        clf, note = None, "final model (recording NOT used in training)"
        if path.stem in heldout:
            if req.use_heldout_model:
                clf = RoomStateClassifier(config.MODELS_DIR / heldout[path.stem], config.MODEL_CONFIG_PATH)
                note = f"held-out CV model ({heldout[path.stem]}) - this recording was not in its training data"
            else:
                note = "final model - WARNING: this recording was in its training data (in-sample)"
        try:
            src = ReplaySource(path, req.speed, req.loop, note)
        except ValueError as err:
            raise HTTPException(400, str(err)) from err
        m.start(src, clf)
        return m.snapshot()

    @app.post("/api/source/serial")
    def start_serial(req: SerialRequest):
        m = mon()
        m.start(SerialSource(req.port, req.baud))
        return m.snapshot()

    @app.post("/api/source/stop")
    def stop_source():
        m = mon()
        m.stop()
        return m.snapshot()

    @app.get("/api/serial/ports")
    def serial_ports():
        return list_serial_ports()

    @app.post("/api/analyze")
    async def analyze(request: Request, filename: str = Query("upload.csv")):
        m = mon()
        body = await request.body()
        if not body:
            raise HTTPException(400, "empty body - send the CSV / log text as the request body")
        if len(body) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "file too large (max 50 MB)")
        try:
            batch = read_csi_text(body.decode("utf-8", errors="replace"))
        except ValueError as err:
            raise HTTPException(400, str(err)) from err
        res = analyze_batch(batch, filename, m.default_classifier)
        res["note"] = ("Predictions use the final model. If this file is one of the 15 training recordings, "
                       "results are in-sample and optimistic.")
        return res

    @app.get("/api/model")
    def model_info():
        cfg = _read_json(config.MODEL_CONFIG_PATH)
        ev = _read_json(config.REPORTS_DIR / "evaluation_report.json")
        if cfg is None or ev is None:
            raise HTTPException(404, "model/evaluation not found - run training first")
        comparison = [{"model": m, "feature_set": fs, "accuracy_mean": r["fold_accuracy_mean"],
                       "accuracy_std": r["fold_accuracy_std"], "macro_f1_mean": r["fold_macro_f1_mean"],
                       "macro_f1_std": r["fold_macro_f1_std"], "recording_accuracy": r["recording_level"]["accuracy"],
                       "occupancy_accuracy": r["occupancy_window_accuracy"]}
                      for m, d in ev["results"].items() for fs, r in d.items()]
        sel = ev["results"][ev["selected_model"]][ev["selected_feature_set"]]
        return {"config": cfg, "comparison": comparison, "folds": ev["folds"],
                "selected": {"model": ev["selected_model"], "feature_set": ev["selected_feature_set"],
                             "per_fold": sel["folds"], "recordings": sel["recording_level"]["recordings"],
                             "window_metrics": sel["window_level"]},
                "confidence_vs_accuracy": ev.get("confidence_vs_accuracy"),
                "window_size_sensitivity": ev.get("window_size_sensitivity"),
                "dss_evaluation": _read_json(config.REPORTS_DIR / "dss_evaluation.json")}

    @app.get("/api/dataset")
    def dataset():
        pre = _read_json(config.REPORTS_DIR / "preprocessing_report.json")
        eda = _read_json(config.REPORTS_DIR / "eda_summary.json")
        if pre is None:
            raise HTTPException(404, "preprocessing report not found")
        return {"preprocessing": {k: pre[k] for k in ("generated_at", "totals", "class_distribution",
                                                      "excluded_files", "warnings", "errors")},
                "subcarrier_layout_check": {k: v for k, v in pre["subcarrier_layout_check"].items()
                                            if k != "mean_amplitude_per_slot"},
                "files": [{k: f[k] for k in ("file", "status", "label", "rows_read", "valid_packets",
                                             "excluded_packets", "seq_gaps", "duration_s", "packet_rate_hz")}
                          for f in pre["files"]],
                "eda": eda}

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/figures", StaticFiles(directory=config.FIGURES_DIR), name="figures")

    return app


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="Run the Smart Room CSI backend API.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
