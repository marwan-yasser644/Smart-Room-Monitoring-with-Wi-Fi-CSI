# EDA summary

Computed from `data/processed` (real recordings).

## Per recording

| Recording | Label | Start | Packets | Mean |H| | Window std (median) | Window std (p90) | RSSI mean | RSSI std |
|---|---|---|---|---|---|---|---|---|
| empty_room_20261217_002127 | empty_room | 00:21:27 | 6124 | 20.941 | 2.061 | 2.685 | -53.19 | 3.12 |
| empty_room_20261217_003556 | empty_room | 00:35:56 | 6079 | 20.218 | 2.613 | 3.426 | -50.48 | 0.5 |
| empty_room_20261217_004342 | empty_room | 00:43:42 | 6045 | 20.504 | 1.958 | 2.187 | -51.96 | 0.24 |
| empty_room_20261217_004747 | empty_room | 00:47:47 | 6070 | 20.408 | 3.014 | 3.21 | -51.33 | 0.47 |
| empty_room_20261217_005149 | empty_room | 00:51:49 | 6074 | 20.902 | 2.075 | 2.539 | -51.38 | 0.49 |
| person_still_20261217_002645 | person_still | 00:26:45 | 6042 | 19.422 | 2.893 | 3.967 | -50.84 | 1.01 |
| person_still_20261217_003348 | person_still | 00:33:48 | 6033 | 17.073 | 4.429 | 4.961 | -49.08 | 0.77 |
| person_still_20261217_005455 | person_still | 00:54:55 | 6055 | 19.949 | 2.641 | 2.844 | -50.8 | 0.65 |
| person_still_20261217_005732 | person_still | 00:57:32 | 6070 | 18.299 | 3.045 | 3.969 | -49.88 | 0.46 |
| person_still_20261217_005939 | person_still | 00:59:39 | 6085 | 18.641 | 2.827 | 4.376 | -49.87 | 0.87 |
| person_moving_20261217_002855 | person_moving | 00:28:55 | 5444 | 20.24 | 3.461 | 4.843 | -51.56 | 3.69 |
| person_moving_20261217_003137 | person_moving | 00:31:37 | 6048 | 20.802 | 2.69 | 2.868 | -49.75 | 0.45 |
| person_moving_20261217_003940 | person_moving | 00:39:40 | 6068 | 19.784 | 3.061 | 3.982 | -50.2 | 3.22 |
| person_moving_20261217_010143 | person_moving | 01:01:43 | 6063 | 19.892 | 2.668 | 2.811 | -50.79 | 0.63 |
| person_moving_20261217_010516 | person_moving | 01:05:16 | 6056 | 19.056 | 3.424 | 4.663 | -50.75 | 2.18 |

## Per class (mean of recording-level values)

| Class | Mean |H| | Window std (median) | RSSI mean | RSSI std |
|---|---|---|---|---|
| empty_room | 20.595 | 2.344 | -51.668 | 0.964 |
| person_still | 18.677 | 3.167 | -50.094 | 0.752 |
| person_moving | 19.955 | 3.061 | -50.61 | 2.034 |

## Figures

- ![01_class_counts.png](figures/01_class_counts.png)
- ![02_packets_per_recording.png](figures/02_packets_per_recording.png)
- ![03_amplitude_heatmaps.png](figures/03_amplitude_heatmaps.png)
- ![04_amplitude_over_time.png](figures/04_amplitude_over_time.png)
- ![05_value_distributions.png](figures/05_value_distributions.png)
- ![06_variability_per_recording.png](figures/06_variability_per_recording.png)
- ![07_subcarrier_profiles.png](figures/07_subcarrier_profiles.png)
- ![08_session_drift.png](figures/08_session_drift.png)
- ![09_packet_intervals.png](figures/09_packet_intervals.png)
