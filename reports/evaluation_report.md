# Model evaluation report

Generated: 2026-12-17T01:34:25  
Recordings: 15 · windows: 865 {'empty_room': 291, 'person_still': 290, 'person_moving': 284}

## Protocol

- Recording-level 5-fold CV: fold *i* holds out the *i*-th recording (chronological) of each class.
- No window of a test recording is ever used for training; scaling is fitted inside each training fold.
- Window-level scores = pooled out-of-fold predictions; recording-level = majority vote per recording.
- Selection: highest mean fold macro-F1 (window level), baseline excluded. Selecting among 4 models × 2 feature sets on the same CV is slightly optimistic.

Folds:

- Fold 1: empty_room_20261217_002127, person_still_20261217_002645, person_moving_20261217_002855
- Fold 2: empty_room_20261217_003556, person_still_20261217_003348, person_moving_20261217_003137
- Fold 3: empty_room_20261217_004342, person_still_20261217_005455, person_moving_20261217_003940
- Fold 4: empty_room_20261217_004747, person_still_20261217_005732, person_moving_20261217_010143
- Fold 5: empty_room_20261217_005149, person_still_20261217_005939, person_moving_20261217_010516

## Model comparison

| Model | Features | Window acc (mean ± std) | Window macro-F1 (mean ± std) | Recording acc (n=15) | Occupancy acc (windows) |
|---|---|---|---|---|---|
| majority_baseline | all | 0.336 ± 0.006 | 0.168 ± 0.002 | 0.333 | 0.336 |
| majority_baseline | dynamic_only | 0.336 ± 0.006 | 0.168 ± 0.002 | 0.333 | 0.336 |
| logistic_regression | all | 0.497 ± 0.169 | 0.430 ± 0.209 | 0.467 | 0.706 |
| logistic_regression | dynamic_only | 0.556 ± 0.153 | 0.505 ± 0.186 | 0.733 | 0.717 |
| knn_k15 | all | 0.540 ± 0.147 | 0.473 ± 0.187 | 0.600 | 0.792 |
| knn_k15 | dynamic_only | 0.546 ± 0.128 | 0.502 ± 0.146 | 0.600 | 0.815 |
| svm_rbf | all | 0.494 ± 0.149 | 0.428 ± 0.185 | 0.467 | 0.712 |
| svm_rbf | dynamic_only | 0.600 ± 0.125 | 0.561 ± 0.143 | 0.600 | 0.821 |
| random_forest | all | 0.493 ± 0.253 | 0.429 ± 0.287 | 0.400 | 0.797 |
| random_forest | dynamic_only | 0.601 ± 0.119 | 0.561 ± 0.156 | 0.600 | 0.850 |

## Selected: `svm_rbf` with `dynamic_only` features

Pooled out-of-fold window accuracy: **0.600**, macro-F1: **0.602**  
Occupancy (empty vs. occupied) window accuracy: **0.821**, recording accuracy: **0.867**

| Class | Precision | Recall | F1 | Windows |
|---|---|---|---|---|
| empty_room | 0.764 | 0.677 | 0.718 | 291 |
| person_still | 0.483 | 0.648 | 0.554 | 290 |
| person_moving | 0.615 | 0.472 | 0.534 | 284 |

Window confusion matrix (rows = true, cols = predicted; order empty_room, person_still, person_moving):

```
[197, 76, 18]
[36, 188, 66]
[25, 125, 134]
```

### Per-recording out-of-fold results

| Recording | True | Predicted (majority) | Window accuracy |
|---|---|---|---|
| empty_room_20261217_002127 | empty_room | empty_room | 0.88 |
| empty_room_20261217_003556 | empty_room | person_still | 0.10 |
| empty_room_20261217_004342 | empty_room | empty_room | 1.00 |
| empty_room_20261217_004747 | empty_room | person_still | 0.41 |
| empty_room_20261217_005149 | empty_room | empty_room | 0.98 |
| person_still_20261217_002645 | person_still | person_still | 0.40 |
| person_still_20261217_003348 | person_still | person_still | 0.90 |
| person_still_20261217_005455 | person_still | person_moving | 0.17 |
| person_still_20261217_005732 | person_still | person_still | 0.93 |
| person_still_20261217_005939 | person_still | person_still | 0.84 |
| person_moving_20261217_002855 | person_moving | person_moving | 0.79 |
| person_moving_20261217_003137 | person_moving | person_still | 0.26 |
| person_moving_20261217_003940 | person_moving | person_moving | 0.76 |
| person_moving_20261217_010143 | person_moving | person_still | 0.14 |
| person_moving_20261217_010516 | person_moving | person_still | 0.45 |

### Per-fold scores

| Fold | Accuracy | Macro-F1 |
|---|---|---|
| 1 | 0.686 | 0.669 |
| 2 | 0.420 | 0.354 |
| 3 | 0.644 | 0.589 |
| 4 | 0.494 | 0.450 |
| 5 | 0.759 | 0.746 |

## Window-length sensitivity (selected model; reported, not used for selection)

| Window (packets) | Windows | Macro-F1 (mean ± std) | Recording acc | Occupancy acc |
|---|---|---|---|---|
| 200 | 880 | 0.574 ± 0.141 | 0.667 | 0.842 |
| 300 | 865 | 0.561 ± 0.143 | 0.600 | 0.821 |
| 500 | 821 | 0.558 ± 0.194 | 0.667 | 0.823 |

## Confidence vs. accuracy (out-of-fold windows, selected model)

Class confidence = max class probability; occupancy confidence = max(P(empty), 1 − P(empty)).

| Threshold | Class coverage | Class accuracy | Occupancy coverage | Occupancy accuracy |
|---|---|---|---|---|
| ≥ 0.0 | 1.000 | 0.600 | 1.000 | 0.829 |
| ≥ 0.4 | 0.995 | 0.603 | 1.000 | 0.829 |
| ≥ 0.5 | 0.987 | 0.604 | 1.000 | 0.829 |
| ≥ 0.6 | 0.673 | 0.636 | 0.991 | 0.830 |
| ≥ 0.7 | 0.155 | 0.799 | 0.701 | 0.860 |
| ≥ 0.8 | 0.000 | - | 0.562 | 0.848 |

## Limitations

- Only 15 recordings (5 per class), one person, one room, one ~45-minute session. The effective sample size is the number of recordings, not the number of windows.
- Fold-to-fold variance is large; a single held-out recording can flip a fold's score.
- These numbers do not show generalization to other rooms, people, days, device placements or Wi-Fi conditions.
- Labels describe the protocol followed during recording (e.g. 'person_moving' = walking a path); they were not independently verified per packet.

## Figures

- ![comparison](figures/10_model_comparison.png)
- ![cm windows](figures/11_confusion_windows.png)
- ![cm recordings](figures/12_confusion_recordings.png)
- ![recording probabilities](figures/13_recording_probabilities.png)
- ![importance](figures/14_feature_importance.png)
