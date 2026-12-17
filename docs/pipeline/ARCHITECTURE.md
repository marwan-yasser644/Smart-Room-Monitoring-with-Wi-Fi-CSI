# Architecture and data flow

![System architecture](architecture.png)

(Editable source: [`architecture.svg`](architecture.svg).)

## Layers

| Layer | Code | Responsibility |
|---|---|---|
| Hardware (unchanged) | `examples/get-started/csi_recv_router` (ESP32), `record_csi.py` | Produce `CSI_DATA` lines; record labeled 60 s CSVs into `data/raw` |
| Parsing | `csi_pipeline/parsing.py` | Strict, all-or-nothing validation of one `CSI_DATA` line; complex/amplitude conversion |
| Preprocessing | `csi_pipeline/preprocess.py` | Read raw CSVs read-only, exclude malformed packets with reasons, write `data/processed/*.npz`, manifest and report; verify the sub-carrier layout against the data |
| EDA | `csi_pipeline/eda.py`, `csi_pipeline/data.py` | Figures and summary statistics from processed data |
| Features | `csi_pipeline/features.py` | Sliding windows, 25 documented features, feature sets |
| Training / evaluation | `csi_pipeline/train.py` | Recording-level CV, model comparison, final model, fold models, reports |
| DSS | `csi_pipeline/dss.py`, `csi_pipeline/dss_eval.py` | Confidence threshold, smoothing, confirmation, occupancy, alerts; evaluation by replay |
| Prediction | `csi_pipeline/predict.py` | Offline CLI/API: file or lines → windows → probabilities → DSS timeline |
| Live | `csi_pipeline/live.py` | Thread-safe rolling buffer; `SerialSource` (ESP32) and `ReplaySource` (CSV) |
| API | `csi_pipeline/api.py` | FastAPI on :8000 (JSON + figure files) |
| Dashboard | `dashboard/` | Next.js 16 + React 19 on :3000; proxies `/api/*` and `/figures/*` to the API |

## Data flow (offline)

```mermaid
flowchart LR
  raw[data/raw/*.csv<br/>read-only] --> pre[preprocess<br/>validate + exclude]
  pre --> npz[data/processed/*.npz<br/>+ manifest.json]
  pre --> rep1[reports/preprocessing_report]
  npz --> eda[eda] --> figs[reports/figures/01-09]
  npz --> feat[features<br/>300-packet windows] --> train[train<br/>recording-level 5-fold CV]
  train --> model[models/room_state_model.joblib<br/>model_config.json<br/>cv_folds/fold_1..5]
  train --> rep2[reports/evaluation_report<br/>oof_predictions.json<br/>figures 10-14]
  rep2 --> dsse[dss_eval] --> rep3[reports/dss_evaluation]
```

## Data flow (online)

```mermaid
sequenceDiagram
  participant ESP as ESP32 / replay CSV
  participant LM as LiveMonitor
  participant M as SVM model
  participant D as DecisionEngine (DSS)
  participant API as FastAPI
  participant UI as Next.js dashboard
  ESP->>LM: CSI_DATA line (~100/s)
  LM->>LM: parse, |H| of 51 sub-carriers, append to 300-packet buffer
  Note over LM: every 100 new packets (~1 s)
  LM->>M: 17 window features
  M-->>LM: P(empty), P(still), P(moving)
  LM->>D: probabilities
  D-->>LM: state, occupancy, status, alerts
  UI->>API: GET /api/status, /history, /alerts (every 1 s)
  API->>LM: snapshot()
  API-->>UI: JSON
```

## Key design decisions

1. **Raw data are immutable.** Preprocessing only reads `data/raw`; the report records a SHA-256 of every input file. All outputs go to `data/processed`, `models` and `reports`.
2. **Strict parsing, no repair.** A packet is used only if all 25 fields, the MAC, the `len` field and all 128 int8 values are valid. Excluded rows are logged with their CSV row number and reason.
3. **Verified CSI layout.** The 128 values are 64 LLTF sub-carriers stored as (imaginary, real), ordered 0..31, −32..−1, with the first 4 bytes invalid (ESP-IDF v5.3.1 `wifi.rst` plus the firmware's `wifi_csi_config_t`). `preprocess.py` checks the null/usable slots against the recorded data.
4. **Amplitude only.** ESP32 raw phase contains carrier- and sampling-frequency offsets. The pipeline does not use phase.
5. **No global normalisation in preprocessing.** Scaling (`StandardScaler`) sits inside the sklearn pipeline, so it is fitted on training folds only. Gain effects are handled by the features themselves (relative and shape features).
6. **Windows, not packets, are the observations.** The recording is the unit of independence for evaluation.
7. **Honest replay.** For a training recording, the replay uses the CV fold model that did not see that recording.
8. **The DSS is separate from the model.** It can be re-tuned (`DSSConfig`) without retraining, and it is evaluated on out-of-fold probabilities.
9. **The frontend has no ML logic.** The dashboard only displays API results. All decisions happen in Python, so the same logic is tested once.

## Generated artifacts

| Path | Produced by | Content |
|---|---|---|
| `data/processed/*.npz`, `manifest.json` | preprocess | int8 CSI, amplitude, seq, device time, RSSI per recording |
| `reports/preprocessing_report.{json,md}` | preprocess | files, rows, valid/excluded packets, class distribution, warnings, layout check |
| `reports/eda_summary.{json,md}`, `reports/figures/01–09` | eda | statistics and figures |
| `reports/features.md` | train | feature definitions and rationale |
| `reports/evaluation_report.{json,md}`, `figures/10–14`, `oof_predictions.json` | train | CV results |
| `models/room_state_model.joblib`, `models/model_config.json`, `models/cv_folds/` | train | final model, configuration, held-out fold models |
| `reports/dss_evaluation.{json,md}` | dss_eval | DSS settings vs. accuracy/coverage/flicker |
