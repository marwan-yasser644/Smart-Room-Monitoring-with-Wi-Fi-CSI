# Smart Room Monitoring with Wi-Fi CSI

University project: an **ESP32** measures Wi-Fi **Channel State Information (CSI)**, a **pattern-recognition** model
classifies the room as `empty_room`, `person_still` or `person_moving`, and a **Decision Support System (DSS)** turns the
predictions into stable, confidence-aware room-status decisions. A **FastAPI** backend serves a **Next.js + React**
dashboard.

**Instructor:** Dr. Fatma Mohamed
**Team:** Mahmoud Ahmed Elkadeem · Marwan Yasser Lotfy · Saeed Mohamed Elrweny · Ahmed Azmy Hemeda · Rabea Mohamed Fawzy

![System architecture](../docs/pipeline/architecture.png)

## Results (recording-level 5-fold cross-validation, no data leakage)

| | Result |
|---|---|
| Data | 15 recordings (5 per class), 90,356 valid CSI packets, 3 malformed packets excluded, 51 usable sub-carriers |
| Model | RBF-SVM on 17 dynamic features (3-second windows) |
| 3-class window accuracy | **60.0% ± 12.5%** (chance 33%); macro-F1 **0.561 ± 0.143**; 9/15 recordings correct |
| Empty vs. occupied | **82.1%** of windows |
| DSS | correct reported states 60.4% → **80.1%**; state flips 11.35 → **0.64** per minute (reports "uncertain" more often) |
| Tests | 55 automated tests passing |

**Limitations:** one person, one room, one recording session (15 independent recordings). Live ESP32 inference is
implemented but **not yet verified** with live CSI.

## Quick start

```powershell
git clone https://github.com/marwan-yasser644/Smart-Room-Monitoring-with-Wi-Fi-CSI.git
cd Smart-Room-Monitoring-with-Wi-Fi-CSI
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
.venv\Scripts\python.exe -m pytest                 # 55 tests
.venv\Scripts\python.exe -m csi_pipeline.api       # backend  -> http://127.0.0.1:8000
cd dashboard && npm install && npm run build && npm start   # dashboard -> http://localhost:3000
```

Raw CSI recordings are **not** included in the repository (see *Data availability* in the full README).

## Documentation

- **[Full project README](../SMART_ROOM_README.md)**: installation, pipeline, backend, dashboard, demo script, structure
- [Architecture & data flow](../docs/pipeline/ARCHITECTURE.md)
- [Technical notes & discussion preparation](../docs/pipeline/TECHNICAL_NOTES.md)
- Reports: [preprocessing](../reports/preprocessing_report.md) · [EDA](../reports/eda_summary.md) ·
  [features](../reports/features.md) · [evaluation](../reports/evaluation_report.md) · [DSS](../reports/dss_evaluation.md)
- Presentation source: [`docs/pipeline/presentation/`](../docs/pipeline/presentation/)

## Repository layout

| Path | Content |
|---|---|
| `csi_pipeline/` | Python package: parsing, preprocessing, EDA, features, training, DSS, prediction, live input, API |
| `dashboard/` | Next.js 16 + React 19 dashboard |
| `tests/` | pytest suite |
| `models/` | trained model, configuration, cross-validation fold models |
| `reports/` | generated reports, evaluation results and figures |
| `docs/pipeline/` | architecture, technical notes, diagrams, presentation source |
| `record_csi.py`, `audit_dataset.py`, `inspect_bad_csi.py` | recording and audit scripts |
| `examples/`, `docs/en`, `docs/zh_CN`, `README.md` | the original Espressif esp-csi repository (firmware `examples/get-started/csi_recv_router` used unchanged) |

This repository builds on [espressif/esp-csi](https://github.com/espressif/esp-csi) (Apache-2.0, see `LICENSE`).
