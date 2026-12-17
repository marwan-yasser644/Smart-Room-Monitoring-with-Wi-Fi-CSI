
import csv
from pathlib import Path

path = Path(
    r"D:\esp-csi\data\raw\empty_room_20261217_003556.csv"
)

with path.open("r", encoding="utf-8", newline="") as file:
    reader = csv.DictReader(file)

    for row_number, row in enumerate(reader, start=2):
        raw = row["raw_csi_data"] or ""

        try:
            if not raw.startswith("CSI_DATA,"):
                raise ValueError("Line does not start with CSI_DATA")

            fields = next(csv.reader([raw]))
            payload = fields[-1].strip()

            if not (
                payload.startswith("[")
                and payload.endswith("]")
            ):
                raise ValueError("Invalid CSI array format")

            values = [
                int(value.strip())
                for value in payload[1:-1].split(",")
            ]

            if not values:
                raise ValueError("Empty CSI array")

        except (ValueError, IndexError, csv.Error) as error:
            print(f"Bad packet at CSV row: {row_number}")
            print(f"Reason: {error}")
            print(f"Raw data: {raw[:500]!r}")
            print("-" * 50)
