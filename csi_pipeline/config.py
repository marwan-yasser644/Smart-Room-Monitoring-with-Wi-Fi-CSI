"""Central configuration: paths, labels, CSI layout and windowing parameters.

Every value that affects reproducibility lives here so that preprocessing,
training, prediction and the live backend all agree on the same settings.

CSI layout facts (verified, not assumed):

* Firmware: ``examples/get-started/csi_recv_router`` built for ``esp32``
  (``CONFIG_IDF_TARGET="esp32"``). Its CSI config is ``lltf_en=true,
  htltf_en=false``, so each packet carries the Legacy Long Training Field only.
* ESP-IDF v5.3.1 ``docs/en/api-guides/wifi.rst``: each sub-carrier is stored as
  two signed bytes, **imaginary part first, then real part**. For a 20 MHz
  channel with no secondary channel the LLTF sub-carrier order is
  ``0..31, -32..-1`` (64 sub-carriers -> 128 bytes).
* ``first_word_invalid=1`` on every recorded packet: the first four bytes
  (sub-carrier slots 0 and 1) are invalid due to an ESP32 hardware limitation.
* 802.11 LLTF (20 MHz) only uses sub-carriers -26..-1 and 1..26; DC (0) and
  the guard bands are null. Removing slot 1 (invalid first word) leaves 51
  usable sub-carriers. ``preprocess.py`` re-verifies this against the data.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths (relative to the project root, which is the parent of this package)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODEL_PATH = MODELS_DIR / "room_state_model.joblib"
MODEL_CONFIG_PATH = MODELS_DIR / "model_config.json"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"

# --------------------------------------------------------------------------
# Labels and CSV schema (must match record_csi.py)
# --------------------------------------------------------------------------
LABELS: tuple[str, ...] = ("empty_room", "person_still", "person_moving")
EXPECTED_COLUMNS: list[str] = ["received_at", "label", "raw_csi_data"]

# --------------------------------------------------------------------------
# CSI_DATA line format (classic ESP32 branch of csi_recv_router/app_main.c)
# --------------------------------------------------------------------------
CSI_FIELD_NAMES: tuple[str, ...] = (
    "type", "id", "mac", "rssi", "rate", "sig_mode", "mcs", "bandwidth",
    "smoothing", "not_sounding", "aggregation", "stbc", "fec_coding", "sgi",
    "noise_floor", "ampdu_cnt", "channel", "secondary_channel",
    "local_timestamp", "ant", "sig_len", "rx_format", "len", "first_word",
    "data",
)
N_CSI_FIELDS = len(CSI_FIELD_NAMES)  # 25
N_CSI_VALUES = 128                   # 64 sub-carriers x (imag, real)
N_SUBCARRIER_SLOTS = N_CSI_VALUES // 2
LOCAL_TIMESTAMP_MODULUS = 2 ** 32    # rx_ctrl->timestamp is a uint32 in us


def slot_to_subcarrier(slot: int) -> int:
    """Map a buffer slot (0..63) to its LLTF sub-carrier index (-32..31)."""
    if not 0 <= slot < N_SUBCARRIER_SLOTS:
        raise ValueError(f"slot out of range: {slot}")
    return slot if slot < 32 else slot - 64


# Sub-carriers carrying data/pilots in a 20 MHz LLTF.
_ACTIVE_SUBCARRIERS = set(range(-26, 0)) | set(range(1, 27))
# Slots 0 and 1 are invalid when first_word_invalid=1 (true for all our data).
INVALID_FIRST_WORD_SLOTS = (0, 1)

#: Buffer slots used for features, ordered by sub-carrier index (-26..26).
USABLE_SLOTS: tuple[int, ...] = tuple(
    sorted(
        (s for s in range(N_SUBCARRIER_SLOTS)
         if slot_to_subcarrier(s) in _ACTIVE_SUBCARRIERS
         and s not in INVALID_FIRST_WORD_SLOTS),
        key=slot_to_subcarrier,
    )
)
USABLE_SUBCARRIERS: tuple[int, ...] = tuple(slot_to_subcarrier(s) for s in USABLE_SLOTS)
#: Slots expected to be (near) zero: DC and guard bands.
NULL_SLOTS: tuple[int, ...] = tuple(
    s for s in range(N_SUBCARRIER_SLOTS)
    if slot_to_subcarrier(s) not in _ACTIVE_SUBCARRIERS
    and s not in INVALID_FIRST_WORD_SLOTS
)

# --------------------------------------------------------------------------
# Windowing (packets arrive at ~100 Hz; see preprocessing report)
# --------------------------------------------------------------------------
NOMINAL_PACKET_RATE_HZ = 100.0
WINDOW_SIZE = 300        # packets (~3 s): long enough to see walking/breathing-scale changes
WINDOW_STEP = 100        # packets (~1 s): one new decision per second
#: Reject windows whose device-time span exceeds this (big packet loss inside window).
MAX_WINDOW_DURATION_S = 6.0

RANDOM_SEED = 42
