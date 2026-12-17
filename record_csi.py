
import csv
import time
import serial

from pathlib import Path
from datetime import datetime


# ESP32 serial settings
PORT = "COM4"
BAUD_RATE = 921600

# Recording settings
PREP_SECONDS = 30
RECORD_SECONDS = 60

# Dataset output directory
OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "raw"

# Supported experiment labels
VALID_LABELS = {
    "empty_room",
    "person_still",
    "person_moving",
}


def print_experiment_instructions(label):
    """Print instructions for the selected experiment."""

    if label == "empty_room":
        print("\nExperiment: EMPTY ROOM")
        print("Leave the room during the 30-second countdown.")

    elif label == "person_still":
        print("\nExperiment: PERSON STILL")
        print("Sit at the desk during the countdown.")
        print("Stay seated and avoid typing or unnecessary movement.")

    elif label == "person_moving":
        print("\nExperiment: PERSON MOVING")
        print("Stand at your starting point during the countdown.")
        print("You will walk along the same path during recording.")


def print_recording_message(label):
    """Print the message shown when actual recording begins."""

    if label == "empty_room":
        print("\nRecording started. Stay outside the room.")

    elif label == "person_still":
        print("\nRecording started. Stay seated and still.")

    elif label == "person_moving":
        print("\nRecording started. Walk along your planned path.")


def countdown(esp):
    """Wait for the preparation period and discard old serial data."""

    print(f"\nRecording starts in {PREP_SECONDS} seconds.")

    end_time = time.monotonic() + PREP_SECONDS
    last_countdown = PREP_SECONDS + 1

    while time.monotonic() < end_time:
        # Discard CSI data collected during preparation.
        esp.readline()

        remaining = max(
            0,
            int(end_time - time.monotonic()) + 1
        )

        if remaining != last_countdown and (
            remaining % 5 == 0 or remaining <= 5
        ):
            print(f"Starting in {remaining} seconds...")
            last_countdown = remaining

    # Remove any data still waiting in the serial buffer.
    esp.reset_input_buffer()


def record_csi(esp, label, output_file):
    """Record CSI_DATA packets into a CSV file."""

    packet_count = 0
    start_time = time.monotonic()

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        # CSV header
        writer.writerow([
            "received_at",
            "label",
            "raw_csi_data",
        ])

        while time.monotonic() - start_time < RECORD_SECONDS:
            raw_line = esp.readline()

            if not raw_line:
                continue

            line = raw_line.decode(
                "utf-8",
                errors="replace"
            ).strip()

            # Save only CSI packets.
            if not line.startswith("CSI_DATA,"):
                continue

            received_at = datetime.now().isoformat(
                timespec="milliseconds"
            )

            writer.writerow([
                received_at,
                label,
                line,
            ])

            packet_count += 1

            if packet_count % 100 == 0:
                file.flush()
                print(f"Captured {packet_count} packets")

        # Make sure all recorded data is written to disk.
        file.flush()

    return packet_count


def main():
    print("=" * 55)
    print("ESP32 WI-FI CSI DATA RECORDER")
    print("=" * 55)

    print("\nAvailable experiment labels:")
    print("1. empty_room")
    print("2. person_still")
    print("3. person_moving")

    label = input(
        "\nEnter experiment label: "
    ).strip().lower()

    if label not in VALID_LABELS:
        print("\nInvalid label. Recording cancelled.")
        return

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_file = OUTPUT_DIR / f"{label}_{timestamp}.csv"

    print_experiment_instructions(label)

    print(f"\nConnecting to ESP32 on {PORT}...")

    try:
        with serial.Serial(
            PORT,
            BAUD_RATE,
            timeout=0.2
        ) as esp:

            print("Connected to ESP32.")
            print("Keep the mobile hotspot enabled.")
            print("Keep the ESP32 and hotspot in fixed positions.")

            countdown(esp)

            print_recording_message(label)

            packet_count = record_csi(
                esp,
                label,
                output_file
            )

        print("\n" + "=" * 55)
        print("RECORDING FINISHED")
        print("=" * 55)

        print(f"Label: {label}")
        print(f"Duration: {RECORD_SECONDS} seconds")
        print(f"Total CSI packets: {packet_count}")
        print(f"Saved file: {output_file}")

        if packet_count == 0:
            print("\nWARNING: No CSI_DATA packets were received.")

    except serial.SerialException as error:
        print(f"\nSerial connection error: {error}")
        print("Check COM4 and close ESP-IDF Monitor if it is open.")

    except OSError as error:
        print(f"\nFile error: {error}")


if __name__ == "__main__":
    main()
