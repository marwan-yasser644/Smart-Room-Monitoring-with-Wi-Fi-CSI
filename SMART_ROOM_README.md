# Smart Room Monitoring with Wi-Fi CSI, Pattern Recognition and a Decision Support System

An ESP32 measures Wi-Fi **Channel State Information (CSI)**. A Python pipeline turns it into features, a classifier
recognises three room states (`empty_room`, `person_still`, `person_moving`), and a **Decision Support System (DSS)**
turns the noisy per-window predictions into stable, confidence-aware decisions and alerts. A FastAPI backend serves
everything to a **Next.js + React dashboard**.

> The root `README.md` is Espressif's original esp-csi README and is unchanged. This file documents the smart-room project.

![Architecture](docs/pipeline/architecture.png)

## Results at a glance (honest, recording-level cross-validation)

| | Result |
|---|---|
| Data | 15 labeled 60 s recordings (5 per class), 90,356 valid CSI packets, 3 corrupted packets excluded |
| 3-class window accuracy | **60.0% ± 12.5%** (chance 33%) - selected model: RBF-SVM on 17 dynamic features |
| Occupancy (empty vs. occupied) | **82.1%** of windows, **13/15** recordings |
| DSS effect | accuracy of reported states 60% → **80%**, wrong states 39% → **8.7%** of windows, flicker 11.4 → **0.6** flips/min (cost: "uncertain" more often) |
| Tests | 55 automated tests, all passing |

**Limitations:** one person, one room, one ~45-minute session, so only 15 independent recordings. These numbers do not
show generalisation to other rooms, people or days. See [`docs/pipeline/TECHNICAL_NOTES.md`](docs/pipeline/TECHNICAL_NOTES.md).

## Repository layout (project files)

```
record_csi.py, audit_dataset.py, inspect_bad_csi.py   existing recording/audit scripts (unchanged)
data/raw/                 raw recordings - never modified
data/processed/           generated: one .npz per recording + manifest.json
csi_pipeline/             Python package
  config.py               paths, labels, verified CSI layout, window parameters
  parsing.py              strict CSI_DATA parser, complex/amplitude conversion
  preprocess.py           validation, exclusion log, processed data, report
  data.py, eda.py         loading + exploratory analysis figures
  features.py             windowing + 25 documented features
  train.py                recording-level CV, model comparison, model + fold models
  dss.py, dss_eval.py     decision support system + its evaluation
  predict.py              offline prediction CLI
  live.py                 live serial / replay streaming inference
  api.py                  FastAPI backend
models/                   room_state_model.joblib, model_config.json, cv_folds/
reports/                  *.md / *.json reports, figures/
tests/                    pytest suite
dashboard/                Next.js 16 + React 19 frontend
docs/pipeline/            ARCHITECTURE.md, TECHNICAL_NOTES.md, architecture.svg/png, slides
requirements-ml.txt       Python dependencies (for .venv)
```

## Data availability (read this after cloning)

The raw CSI recordings (`data/raw/*.csv`, ~47 MB) and the derived `data/processed/*.npz` files are **not in this
repository**: they are raw measurement data and stay local. What *is* included:

- the trained model, its configuration and the 5 cross-validation fold models (`models/`),
- every generated report, evaluation result and figure (`reports/`),
- all code, tests, the dashboard and the documentation.

So after cloning you can run the tests, the backend, the dashboard (model, dataset and EDA pages) and offline
prediction on any CSI file you have. To **re-run preprocessing/training or use the replay demo**, put recordings made
with `record_csi.py` into `data/raw/` (file names `<label>_<YYYYmmdd>_<HHMMSS>.csv`) and run step 2.

## 1. Installation

Prerequisites: Python 3.11, Node.js ≥ 20 (tested with 24.14) and npm.
The ML environment is separate from the ESP-IDF Python environment, and nothing is installed into ESP-IDF.

```powershell
git clone https://github.com/marwan-yasser644/Smart-Room-Monitoring-with-Wi-Fi-CSI.git
cd Smart-Room-Monitoring-with-Wi-Fi-CSI
py -3.11 -m venv .venv          # Linux/macOS: python3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements-ml.txt

cd dashboard
npm install
cd ..

.venv\Scripts\python.exe -m pytest   # 55 tests; works on a fresh clone (no raw data needed)
```

On Linux/macOS use `.venv/bin/python` wherever this README writes `.venv\Scripts\python.exe`.

## 2. Reproduce the pipeline (about 1 minute; needs recordings in `data/raw/`)

```powershell
.venv\Scripts\python.exe -m csi_pipeline.preprocess   # data/processed + reports/preprocessing_report.md
.venv\Scripts\python.exe -m csi_pipeline.eda          # reports/figures/01-09 + reports/eda_summary.md
.venv\Scripts\python.exe -m csi_pipeline.train        # models/ + reports/evaluation_report.md + figures 10-14
.venv\Scripts\python.exe -m csi_pipeline.dss_eval     # reports/dss_evaluation.md
.venv\Scripts\python.exe -m pytest                    # 55 tests
```

New recordings made with `record_csi.py` (`data/raw/<label>_<YYYYmmdd>_<HHMMSS>.csv`) are picked up automatically
when you re-run these commands. Files without a label column or a known label prefix are reported and excluded.

## 3. Offline prediction (no hardware)

```powershell
.venv\Scripts\python.exe -m csi_pipeline.predict path\to\recording.csv
.venv\Scripts\python.exe -m csi_pipeline.predict some_file.csv --windows   # every window
.venv\Scripts\python.exe -m csi_pipeline.predict some_file.csv --json      # machine-readable
```

Accepts recorder CSVs (with or without the label column) or raw serial logs containing `CSI_DATA` lines.
Predicting one of the 15 training recordings with the final model is in-sample. Use the dashboard replay for a held-out view.

## 4. Run the system

Terminal 1 - backend (http://127.0.0.1:8000, API docs at `/docs`):

```powershell
# from the repository root
.venv\Scripts\python.exe -m csi_pipeline.api
```

Terminal 2 - dashboard (http://localhost:3000):

```powershell
cd dashboard
npm run build      # once, or after frontend changes
npm start          # production server; or `npm run dev` for development
```

The dashboard proxies `/api/*` and `/figures/*` to `http://127.0.0.1:8000`. Set `BACKEND_URL` to change that.

## 5. Demonstration script

Behaviour below was checked by replaying the held-out (out-of-fold) predictions through the DSS. Counts are DSS
states over the recording's ~55 windows.

1. **Live monitor → Replay recording**: choose *Empty room · 00:43*, speed 1×, and press **Start replay**. The first decision
   appears after ~3 s (300 packets). The state settles on **Empty room / Unoccupied / Stable** (56 of 58 windows; the rest
   is warm-up). The panel shows that the **held-out CV model** is used, meaning the model never saw this recording.
2. Replay *Person still · 00:57*: mostly **Person still** (42 of 58 windows, otherwise Uncertain) and **Occupied** throughout.
3. Replay *Person moving · 00:28*: the class state is mostly **Uncertain** (44 of 52), with short confirmed
   *Person moving* periods, while occupancy is **Occupied** (44 of 52). This illustrates the main finding: occupancy is reliable,
   still-vs-moving is not, and the DSS reports uncertainty instead of guessing.
4. Replay *Person still · 00:54* (a recording the model gets wrong at window level). The DSS mostly reports **Uncertain**
   (47 of 58) and shows the wrong *Empty room* state in only 3 windows.
5. **Offline analysis**: upload `data/raw/csi_capture_20261217_001141.csv` (the unlabeled capture) to show inference on
   data that was never used in training.
6. **Model & evaluation**: the CV protocol, confusion matrices, per-recording results, and the DSS trade-off table.
7. **Dataset & EDA**: data quality, the verified CSI format, and the EDA figures.

### Live ESP32 demo (hardware)

1. Turn on the Wi-Fi hotspot the firmware joins (SSID **`team`**, as in the firmware's sdkconfig). Place the ESP32 and the
   hotspot in the same positions as during recording.
2. Close ESP-IDF Monitor and `record_csi.py` (only one program can open COM4).
3. Dashboard → **Live ESP32 (serial)** → port COM4 → **Connect**. Opening the port resets the board, so allow ~5–10 s for
   boot and Wi-Fi.
4. If the panel says *"Serial data, but no CSI packets"*, the board is not connected to the hotspot.

## 6. Status of each deliverable

| Deliverable | Status |
|---|---|
| Preprocessing pipeline + report | Done, tested |
| EDA figures + statistics | Done (9 figures from real data) |
| Feature extraction (documented) | Done, tested; see `reports/features.md` |
| Models trained, compared, evaluated | Done; recording-level CV |
| Prediction CLI | Done, tested |
| DSS (confidence, smoothing, confirmation, alerts) | Done, tested, evaluated by replay |
| Backend API | Done, tested (unit + HTTP) |
| Next.js dashboard | Done; production build passes; checked end-to-end against the running backend |
| Live serial input | Implemented; port I/O and error handling verified on COM4; **live CSI inference not yet verified** (the ESP32 could not join hotspot `team` during testing) |
| Documentation, diagrams | `docs/pipeline/` |
| Presentation slides (19) | https://claude.ai/artifact/HLoU6anXSdcAWuvp5FQ6pw (private until shared; export PPTX/PDF from the deck page via Share › Export). Slide source: `docs/pipeline/presentation/` |

## 7. Further documentation

- [`docs/pipeline/ARCHITECTURE.md`](docs/pipeline/ARCHITECTURE.md) - components, data flow, design decisions
- [`docs/pipeline/TECHNICAL_NOTES.md`](docs/pipeline/TECHNICAL_NOTES.md) - explanation, results, limitations, likely questions
- `reports/preprocessing_report.md`, `reports/eda_summary.md`, `reports/features.md`, `reports/evaluation_report.md`,
  `reports/dss_evaluation.md`
