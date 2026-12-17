
import csv
from pathlib import Path
from datetime import datetime
from collections import Counter

DATA_DIR = Path(__file__).resolve().parent / "data" / "raw"

LABELS = [
    "empty_room",
    "person_still",
    "person_moving",
]


def audit_file(path, expected_label):
    rows = 0
    valid_packets = 0
    bad_labels = 0
    bad_packets = 0
    bad_timestamps = 0
    array_lengths = Counter()

    with path.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)

        expected_columns = [
            "received_at",
            "label",
            "raw_csi_data",
        ]

        if reader.fieldnames != expected_columns:
            print(f"\nINVALID HEADER: {path.name}")
            print("Found:", reader.fieldnames)
            return None

        for row in reader:
            rows += 1

            if row["label"] != expected_label:
                bad_labels += 1

            try:
                datetime.fromisoformat(row["received_at"])
            except (ValueError, TypeError):
                bad_timestamps += 1

            raw = row["raw_csi_data"] or ""

            if not raw.startswith("CSI_DATA,"):
                bad_packets += 1
                continue

            try:
                fields = next(csv.reader([raw]))
                payload = fields[-1].strip()

                if not (
                    payload.startswith("[")
                    and payload.endswith("]")
                ):
                    raise ValueError("Invalid CSI array")

                values = [
                    int(value.strip())
                    for value in payload[1:-1].split(",")
                ]

                if not values:
                    raise ValueError("Empty CSI array")

                array_lengths[len(values)] += 1
                valid_packets += 1

            except (ValueError, IndexError, csv.Error):
                bad_packets += 1

    return {
        "rows": rows,
        "valid": valid_packets,
        "bad_labels": bad_labels,
        "bad_packets": bad_packets,
        "bad_timestamps": bad_timestamps,
        "array_lengths": array_lengths,
    }


def main():
    print("=" * 55)
    print("CSI DATASET QUALITY AUDIT")
    print("=" * 55)

    total_files = 0
    total_packets = 0
    total_errors = 0

    for label in LABELS:
        files = sorted(DATA_DIR.glob(f"{label}_*.csv"))

        print(f"\n--- {label} ---")

        if not files:
            print("No files found.")
            continue

        for path in files:
            total_files += 1
            result = audit_file(path, label)

            if result is None:
                total_errors += 1
                continue

            total_packets += result["valid"]

            errors = (
                result["bad_labels"]
                + result["bad_packets"]
                + result["bad_timestamps"]
            )

            total_errors += errors

            print(f"\nFile: {path.name}")
            print(f"Rows: {result['rows']}")
            print(f"Valid CSI packets: {result['valid']}")
            print(f"Bad labels: {result['bad_labels']}")
            print(f"Bad CSI packets: {result['bad_packets']}")
            print(f"Bad timestamps: {result['bad_timestamps']}")
            print(
                "CSI array lengths:",
                dict(result["array_lengths"])
            )

            print("Status:", "PASS" if errors == 0 else "CHECK")

    print("\n" + "=" * 55)
    print("AUDIT SUMMARY")
    print("=" * 55)
    print(f"Files checked: {total_files}")
    print(f"Valid CSI packets: {total_packets}")
    print(f"Total detected errors: {total_errors}")

    if total_errors == 0 and total_files > 0:
        print("Result: STRUCTURAL CHECK PASSED")
    else:
        print("Result: REVIEW REQUIRED")


if __name__ == "__main__":
    main()
