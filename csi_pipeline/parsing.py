"""Strict parsing and validation of ``CSI_DATA`` lines.

A line is accepted only if *every* check passes; otherwise a
:class:`CsiParseError` with a human-readable reason is raised so the caller can
log and exclude it. Nothing is repaired or guessed.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass

import numpy as np

from . import config

_MAC_RE = re.compile(r"^[0-9a-f]{2}(:[0-9a-f]{2}){5}$", re.IGNORECASE)
# Integer metadata fields (everything except type, mac and data).
_INT_FIELDS = tuple(
    name for name in config.CSI_FIELD_NAMES if name not in ("type", "mac", "data")
)


class CsiParseError(ValueError):
    """Raised when a CSI_DATA line is malformed. ``str(err)`` is the reason."""


@dataclass(frozen=True)
class CsiPacket:
    """One validated CSI packet."""

    seq: int
    mac: str
    rssi: int
    noise_floor: int
    channel: int
    sig_mode: int
    local_timestamp_us: int
    first_word_invalid: bool
    csi: np.ndarray  # int8, shape (128,), interleaved (imag, real)


def parse_csi_line(raw: str) -> CsiPacket:
    """Parse one ``CSI_DATA,...`` line produced by ``csi_recv_router``.

    Raises:
        CsiParseError: if the line does not exactly match the firmware format.
    """
    if not isinstance(raw, str) or not raw.startswith("CSI_DATA,"):
        raise CsiParseError("line does not start with 'CSI_DATA,'")
    try:
        fields = next(csv.reader([raw.strip()]))
    except csv.Error as err:
        raise CsiParseError(f"csv error: {err}") from err
    if len(fields) != config.N_CSI_FIELDS:
        raise CsiParseError(f"expected {config.N_CSI_FIELDS} fields, got {len(fields)}")

    meta = dict(zip(config.CSI_FIELD_NAMES, fields))
    if not _MAC_RE.match(meta["mac"]):
        raise CsiParseError(f"invalid MAC address {meta['mac']!r}")
    ints: dict[str, int] = {}
    for name in _INT_FIELDS:
        try:
            ints[name] = int(meta[name])
        except ValueError as err:
            raise CsiParseError(f"non-integer field {name}={meta[name]!r}") from err

    payload = meta["data"].strip()
    if not (payload.startswith("[") and payload.endswith("]")):
        raise CsiParseError("CSI array is not enclosed in [ ]")
    try:
        values = [int(v) for v in payload[1:-1].split(",")]
    except ValueError as err:
        raise CsiParseError("CSI array contains non-integer values (corrupted bytes)") from err
    if len(values) != config.N_CSI_VALUES:
        raise CsiParseError(f"CSI array length {len(values)} != {config.N_CSI_VALUES}")
    if ints["len"] != len(values):
        raise CsiParseError(f"len field {ints['len']} != array length {len(values)}")
    if min(values) < -128 or max(values) > 127:
        raise CsiParseError("CSI value outside int8 range")

    return CsiPacket(
        seq=ints["id"],
        mac=meta["mac"].lower(),
        rssi=ints["rssi"],
        noise_floor=ints["noise_floor"],
        channel=ints["channel"],
        sig_mode=ints["sig_mode"],
        local_timestamp_us=ints["local_timestamp"],
        first_word_invalid=bool(ints["first_word"]),
        csi=np.asarray(values, dtype=np.int8),
    )


def csi_to_complex(csi: np.ndarray) -> np.ndarray:
    """Convert interleaved (imag, real) int8 values to complex sub-carrier responses.

    Accepts shape ``(128,)`` or ``(n, 128)`` and returns ``(64,)`` / ``(n, 64)``
    complex64, indexed by buffer slot (see :func:`config.slot_to_subcarrier`).
    """
    arr = np.asarray(csi, dtype=np.float32)
    if arr.shape[-1] != config.N_CSI_VALUES:
        raise ValueError(f"last dimension must be {config.N_CSI_VALUES}")
    imag = arr[..., 0::2]
    real = arr[..., 1::2]
    return (real + 1j * imag).astype(np.complex64)


def csi_amplitude(csi: np.ndarray, slots: tuple[int, ...] = config.USABLE_SLOTS) -> np.ndarray:
    """|H| for the selected slots (default: the 51 usable sub-carriers), float32."""
    return np.abs(csi_to_complex(csi))[..., list(slots)].astype(np.float32)
