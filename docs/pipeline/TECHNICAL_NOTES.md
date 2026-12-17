# Technical notes (for the project discussion)

All numbers below come from the generated reports in `reports/`. Re-running the pipeline regenerates them.

## 1. What CSI is and why it can sense a room

The ESP32 receives about 100 packets per second from the hotspot. For each packet the Wi-Fi chip estimates the
channel frequency response H(f) on 64 OFDM sub-carriers. Radio waves reach the receiver over many paths
(walls, furniture, people). A body adds, blocks and moves reflections, which changes |H| on each
sub-carrier. A **moving** body changes it continuously over time. CSI is a much richer signal than RSSI (one number per packet).

## 2. Verified data format

- Firmware: `csi_recv_router` on an ESP32 (`CONFIG_IDF_TARGET="esp32"`). CSI config `lltf_en=true`, `htltf_en=false`,
  so only the legacy long training field (LLTF) is captured: **128 int8 values = 64 sub-carriers × (imaginary, real)**.
- Order 0…31, −32…−1 (ESP-IDF v5.3.1 docs). `first_word_invalid=1`: bytes 0–3 are invalid; they are the constant
  `[83, −80, 4, 0]` in all 90,356 packets.
- Measured: sub-carriers with |k| ≥ 28 are exactly 0. ±27 show slight channel-filter leakage (mean 3.2 and 4.4, against
  ≥ 12.9 on every used sub-carrier). The model uses **51 sub-carriers (−26…−1, 2…26)**.
- Amplitude |H| = √(real² + imag²). Phase is not used: on ESP32 it is corrupted by carrier/sampling frequency offsets
  and would need calibration.

## 3. Dataset

| | Recordings | Valid packets |
|---|---|---|
| empty_room | 5 | 30,392 |
| person_still | 5 | 30,285 |
| person_moving | 5 | 29,679 |
| **Total** | **15** | **90,356** |

- Each recording lasts 60 s at ≈ 100 Hz. All were recorded on 17 Dec 2026 between 00:21 and 01:06, with the classes interleaved.
- 3 packets were excluded. Each had bytes corrupted on the serial link (`�` characters inside the array); they are logged with their row numbers.
- `csi_capture_20261217_001141.csv` has no label column, so it was excluded from training and is documented in the report.
  It can still be analysed with the offline tool (prediction only).

## 4. What the EDA showed (and why it shaped the features)

1. **Common-mode dips**: single packets in which all sub-carriers drop together (ESP32 gain/AGC effects). They
   dominate the plain standard deviation, which is the "textbook" CSI feature. That is why robust variants
   exclude dip packets and normalise per packet (shape S = A / mean(A)).
2. Walking produces **slow (sub-second to seconds) level and shape changes**. Hence a median-filtered level and a
   0.2–2 Hz energy-ratio feature.
3. The absolute level and the sub-carrier profile differ between recordings in ways that do not follow the class
   (session drift; two empty-room recordings show large RSSI-correlated swings). **Static features hurt every model in
   cross-validation** (e.g. SVM macro-F1 0.428 with them vs. 0.561 without), so the final model uses only the 17
   dynamic features.

## 5. Evaluation protocol: why it is trustworthy (and its limits)

- A window overlaps its neighbours and shares the recording's conditions. Randomly splitting windows would put
  near-copies of test data into training and inflate accuracy. Instead, **each fold holds out one complete recording
  of each class** (5 folds, each recording tested exactly once).
- Scaling happens inside the pipeline, so it is fit on training folds only.
- Models compared with fixed hyper-parameters: majority baseline, logistic regression, k-NN (k=15), RBF-SVM (Platt-calibrated
  probabilities), random forest. Each was run with all features and with dynamic-only features.

## 6. Results (out-of-fold)

| Metric (selected: RBF-SVM, dynamic features) | Value |
|---|---|
| 3-class window accuracy | **0.600 ± 0.125** over folds (chance 0.33; majority baseline 0.336) |
| Macro-F1 | 0.561 ± 0.143 over folds (pooled 0.602) |
| Per-class F1 | empty 0.718 · still 0.554 · moving 0.534 |
| Recordings correct (majority vote) | 9 / 15 |
| **Occupancy** (empty vs. occupied), windows | **0.821** |
| Occupancy, recordings | 13 / 15 |
| Fold accuracy range | 0.420 – 0.759 |

Random forest (dynamic) is statistically tied with the SVM: macro-F1 0.561 ± 0.156, occupancy 0.850. The SVM was
selected by the pre-declared rule (highest mean fold macro-F1). The difference is in the third decimal and should not be read as meaningful.

Main confusions: person_moving → person_still (125 of 284 windows), and two empty-room recordings
(00:35 and 00:47) look "occupied". The probe showed those two recordings had unusual RSSI-correlated level changes.
The protocol cannot tell whether something happened in the environment during those recordings.

Window length 200 / 300 / 500 packets gives macro-F1 0.574 / 0.561 / 0.558. The result does not depend on that choice.

## 7. Decision Support System

Rules (`csi_pipeline/dss.py`): top probability ≥ 0.6, moving average over 5 windows, state change only after 3 agreeing
windows, occupancy = P(still)+P(moving) with threshold 0.7. Alerts are raised only on confirmed transitions (presence detected,
room vacated, movement detected, low confidence, prolonged stillness, no sensor data).

Evidence from replaying the out-of-fold probabilities (`reports/dss_evaluation.md`):

| | Raw model (≈ no DSS) | DSS defaults |
|---|---|---|
| Accuracy of reported states | 60.4% | **80.1%** |
| Windows showing a wrong state | 39.1% | **8.7%** |
| State flips per minute | 11.35 | **0.64** |
| Coverage (windows with a decided state) | 98.7% | 43.6% |

The trade-off: the DSS says "uncertain" more often, but what it does say is right far more often and does not flicker.
For a monitoring application, that is usually the correct trade. The thresholds were chosen on the same 15 recordings, so these
numbers are mildly optimistic.

What the DSS does **not** do: identify or count people, or assess health, falls or vital signs. The
"prolonged stillness" message says so explicitly.

## 8. Limitations (say these before being asked)

1. **15 recordings, one person, one room, one ~45-minute session.** The effective sample size is 15, not 865 windows.
2. Folds vary from 42% to 76%. One recording can swing a fold's score.
3. No evidence yet for other rooms, people, days, furniture layouts, device positions or Wi-Fi conditions.
4. Labels describe the protocol followed during recording; they were not verified per packet (e.g. how much the
   "still" person moved).
5. Model and DSS settings were selected on the same CV, which is a mild optimistic bias. There is no separate test set yet.
6. Live serial inference is implemented and its error paths are tested, but it has **not been verified with live CSI**,
   because the ESP32 could not join its hotspot ("team") during testing.

## 9. Smallest useful next steps

1. **Record a second session on a different day** (e.g. 3 × 3 recordings) and use it as a true held-out test set.
2. Record transitions (walk in, sit, leave) to test the DSS on real state changes rather than on single-state recordings.
3. Run the live demo once the hotspot is on, and record the result.
4. Optionally enable HT-LTF (more sub-carriers) or ESP32-S3 gain control. Both are firmware changes, so they were deliberately not made.

## 10. Likely questions

- **Why not deep learning?** 15 recordings are far too few. Simple models with interpretable features are the honest choice here,
  and they can be validated.
- **Why is accuracy "only" 60%?** Still vs. moving is genuinely hard with one ESP32 and these recordings. Occupancy is 82%.
  We report the numbers that a leakage-free protocol gives, not inflated window-level random-split numbers.
- **What would a random split give?** It would mix windows from the same recording into train and test, so it measures
  memorisation of recordings. We deliberately did not report it.
- **Why calibrated SVM probabilities?** The DSS needs probabilities, not just labels. Platt scaling is fitted inside each training fold.
- **Is the replay demo cheating?** No. Each training recording is replayed through the fold model that never saw it.
