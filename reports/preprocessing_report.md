# Preprocessing report

Generated: 2026-12-17T01:24:07  
Raw directory: `D:\esp-csi\data\raw`

## Totals

- Files found: 16
- Labeled recordings processed: 15
- Files excluded: 1
- Rows read (processed files): 90359
- Valid packets: 90356
- Excluded packets: 3

## Class distribution

| Class | Recordings | Valid packets |
|---|---|---|
| empty_room | 5 | 30392 |
| person_still | 5 | 30285 |
| person_moving | 5 | 29679 |

## Excluded files

- `csi_capture_20261217_001141.csv`: no 'label' column (columns=['received_at', 'raw_csi_data']); unlabeled exploratory capture - excluded from supervised data

## Per-file results

| File | Status | Label | Rows | Valid | Excluded | Seq gaps | Duration (s) | Rate (Hz) |
|---|---|---|---|---|---|---|---|---|
| csi_capture_20261217_001141.csv | excluded | - | 4643 | 0 | 0 | 0 | - | - |
| empty_room_20261217_002127.csv | processed | empty_room | 6124 | 6124 | 0 | 0 | 60.0 | 102.1 |
| empty_room_20261217_003556.csv | processed | empty_room | 6080 | 6079 | 1 | 1 | 60.0 | 101.3 |
| empty_room_20261217_004342.csv | processed | empty_room | 6045 | 6045 | 0 | 0 | 60.0 | 100.8 |
| empty_room_20261217_004747.csv | processed | empty_room | 6070 | 6070 | 0 | 0 | 60.0 | 101.1 |
| empty_room_20261217_005149.csv | processed | empty_room | 6074 | 6074 | 0 | 0 | 60.0 | 101.2 |
| person_moving_20261217_002855.csv | processed | person_moving | 5444 | 5444 | 0 | 0 | 60.0 | 90.7 |
| person_moving_20261217_003137.csv | processed | person_moving | 6048 | 6048 | 0 | 0 | 60.0 | 100.8 |
| person_moving_20261217_003940.csv | processed | person_moving | 6068 | 6068 | 0 | 0 | 59.8 | 101.5 |
| person_moving_20261217_010143.csv | processed | person_moving | 6064 | 6063 | 1 | 1 | 60.0 | 101.0 |
| person_moving_20261217_010516.csv | processed | person_moving | 6056 | 6056 | 0 | 1 | 60.0 | 100.9 |
| person_still_20261217_002645.csv | processed | person_still | 6042 | 6042 | 0 | 0 | 60.0 | 100.7 |
| person_still_20261217_003348.csv | processed | person_still | 6033 | 6033 | 0 | 1 | 60.0 | 100.5 |
| person_still_20261217_005455.csv | processed | person_still | 6056 | 6055 | 1 | 1 | 60.0 | 100.9 |
| person_still_20261217_005732.csv | processed | person_still | 6070 | 6070 | 0 | 0 | 60.0 | 101.2 |
| person_still_20261217_005939.csv | processed | person_still | 6085 | 6085 | 0 | 0 | 60.0 | 101.4 |

## Excluded packets (row-level)

- `empty_room_20261217_003556.csv` CSV row 3608: CSI array contains non-integer values (corrupted bytes)
- `person_moving_20261217_010143.csv` CSV row 3090: CSI array contains non-integer values (corrupted bytes)
- `person_still_20261217_005455.csv` CSV row 5711: CSI array contains non-integer values (corrupted bytes)

## Sub-carrier layout verification

- Null slots (DC + guard bands): [27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37]
- Max mean |H| in slots with |sub-carrier| >= 28: 0.0 (must be exactly 0)
- Mean |H| at edge sub-carriers +-27 (channel-filter leakage, excluded): [3.238, 4.385]
- Min mean |H| in the 51 usable slots: 12.9245
- First 4 bytes (first_word_invalid) most common value: [83, -80, 4, 0] (1 distinct values)
- Layout consistent with ESP-IDF documentation: **True**

## Errors

- none

## Warnings

- csi_capture_20261217_001141.csv: no 'label' column (columns=['received_at', 'raw_csi_data']); unlabeled exploratory capture - excluded from supervised data
- empty_room_20261217_003556.csv: 1 malformed packet(s) excluded
- person_moving_20261217_010143.csv: 1 malformed packet(s) excluded
- person_still_20261217_005455.csv: 1 malformed packet(s) excluded
