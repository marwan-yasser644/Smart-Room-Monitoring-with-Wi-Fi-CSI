"""Phase F: confidence-aware Decision Support System (DSS).

The DSS consumes the classifier's per-window class probabilities (one window
every ~1 s) and turns them into room-status decisions and alerts. It never
claims more than the sensor supports: it reports *room state* (unoccupied /
presence with little movement / movement), not who is present, how many
people, or any health condition.

Decision logic (all thresholds in :class:`DSSConfig`):

1. **Raw window** - argmax of the model probabilities; if the top probability
   is below ``confidence_threshold`` the window is marked *uncertain*.
2. **Smoothing** - the last ``smoothing_windows`` probability vectors are
   averaged (moving average). A single unstable window cannot dominate.
3. **Candidate** - argmax of the smoothed probabilities, or *uncertain* if the
   smoothed top probability is below ``confidence_threshold``.
4. **Confirmation (hysteresis)** - the reported state changes only after the
   same candidate has been seen for ``min_consecutive`` consecutive windows.
   Until the first confirmation the state is ``unknown`` (warming up).
5. **Occupancy** - P(occupied) = P(person_still) + P(person_moving), smoothed
   the same way, decided with ``occupancy_threshold`` (+ the same
   confirmation rule). Cross-validation showed occupancy is far more reliable
   than the still/moving distinction, so it is reported separately.
6. **Alerts** are raised only on *confirmed* transitions, plus a configurable
   "prolonged stillness" notice and a "no sensor data" warning.

Default thresholds were chosen from the out-of-fold confidence/accuracy table
in ``reports/evaluation_report.md``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field

LABELS = ("empty_room", "person_still", "person_moving")
UNCERTAIN = "uncertain"
UNKNOWN = "unknown"

STATE_MESSAGES = {
    "empty_room": "Room appears unoccupied.",
    "person_still": "A person appears present with little detected movement.",
    "person_moving": "Movement/activity detected.",
    UNCERTAIN: "Uncertain - the model is not confident enough to decide.",
    UNKNOWN: "Collecting data - not enough confirmed windows yet.",
}


@dataclass(frozen=True)
class DSSConfig:
    confidence_threshold: float = 0.6
    occupancy_threshold: float = 0.7
    smoothing_windows: int = 5
    min_consecutive: int = 3
    prolonged_still_s: float = 600.0
    stale_after_s: float = 5.0

    def __post_init__(self) -> None:
        if not 0 < self.confidence_threshold <= 1 or not 0.5 <= self.occupancy_threshold <= 1:
            raise ValueError("thresholds out of range")
        if self.smoothing_windows < 1 or self.min_consecutive < 1:
            raise ValueError("smoothing_windows and min_consecutive must be >= 1")


@dataclass
class Alert:
    level: str      # "info" | "notice" | "warning"
    code: str
    title: str
    message: str
    timestamp: float


@dataclass
class Decision:
    timestamp: float
    raw_label: str
    raw_confidence: float
    smoothed_probabilities: dict[str, float]
    candidate: str
    state: str
    state_confidence: float
    message: str
    occupancy: str              # "occupied" | "unoccupied" | "uncertain" | "unknown"
    occupancy_probability: float
    status: str                 # "warming_up" | "stable" | "pending_change" | "uncertain" | "no_data"
    state_since: float | None
    alerts: list[Alert] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class _Confirmer:
    """Hysteresis: accept a new value only after N consecutive identical candidates."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.confirmed = UNKNOWN
        self._pending: str | None = None
        self._count = 0

    def push(self, candidate: str) -> bool:
        """Feed a candidate; return True if the confirmed value changed."""
        if candidate == self.confirmed:
            self._pending, self._count = None, 0
            return False
        if candidate == self._pending:
            self._count += 1
        else:
            self._pending, self._count = candidate, 1
        if self._count >= self.n:
            self.confirmed, self._pending, self._count = candidate, None, 0
            return True
        return False

    @property
    def pending(self) -> str | None:
        return self._pending


class DecisionEngine:
    """Stateful DSS; call :meth:`update` once per model window."""

    def __init__(self, config: DSSConfig | None = None) -> None:
        self.config = config or DSSConfig()
        self._history: deque[list[float]] = deque(maxlen=self.config.smoothing_windows)
        self._state = _Confirmer(self.config.min_consecutive)
        self._occ = _Confirmer(self.config.min_consecutive)
        self._state_since: float | None = None
        self._still_alerted = False
        self._last_update: float | None = None
        self._stale_alerted = False

    def reset(self) -> None:
        self.__init__(self.config)

    def update(self, probabilities: dict[str, float], timestamp: float) -> Decision:
        """Process one window's class probabilities (must cover all three labels)."""
        missing = set(LABELS) - set(probabilities)
        if missing:
            raise ValueError(f"missing probabilities for {sorted(missing)}")
        probs = [float(probabilities[lbl]) for lbl in LABELS]
        total = sum(probs)
        if total <= 0 or any(p < 0 for p in probs):
            raise ValueError("probabilities must be non-negative and not all zero")
        probs = [p / total for p in probs]
        cfg = self.config
        self._last_update = timestamp
        self._stale_alerted = False
        reasons: list[str] = []
        alerts: list[Alert] = []

        raw_idx = max(range(3), key=probs.__getitem__)
        raw_label = LABELS[raw_idx] if probs[raw_idx] >= cfg.confidence_threshold else UNCERTAIN
        if raw_label == UNCERTAIN:
            reasons.append(f"latest window top probability {probs[raw_idx]:.2f} < {cfg.confidence_threshold}")

        self._history.append(probs)
        n = len(self._history)
        smooth = [sum(h[i] for h in self._history) / n for i in range(3)]
        s_idx = max(range(3), key=smooth.__getitem__)
        candidate = LABELS[s_idx] if smooth[s_idx] >= cfg.confidence_threshold else UNCERTAIN
        if candidate == UNCERTAIN and raw_label != UNCERTAIN:
            reasons.append(f"smoothed top probability {smooth[s_idx]:.2f} < {cfg.confidence_threshold}")

        previous = self._state.confirmed
        if self._state.push(candidate):
            self._state_since = timestamp
            self._still_alerted = False
            alerts += self._transition_alerts(previous, candidate, timestamp)
            reasons.append(f"state confirmed after {cfg.min_consecutive} consecutive windows")

        p_occ = smooth[1] + smooth[2]
        if p_occ >= cfg.occupancy_threshold:
            occ_candidate = "occupied"
        elif p_occ <= 1 - cfg.occupancy_threshold:
            occ_candidate = "unoccupied"
        else:
            occ_candidate = UNCERTAIN
        prev_occ = self._occ.confirmed
        if self._occ.push(occ_candidate):
            if prev_occ == "unoccupied" and occ_candidate == "occupied":
                alerts.append(Alert("notice", "presence_detected", "Presence detected",
                                    "The room appears to have become occupied.", timestamp))
            elif prev_occ == "occupied" and occ_candidate == "unoccupied":
                alerts.append(Alert("info", "room_vacated", "Room vacated",
                                    "The room appears to have become unoccupied.", timestamp))

        state = self._state.confirmed
        if (state == "person_still" and not self._still_alerted and self._state_since is not None
                and timestamp - self._state_since >= cfg.prolonged_still_s):
            self._still_alerted = True
            alerts.append(Alert(
                "notice", "prolonged_stillness", "Prolonged stillness",
                f"Presence with little movement for over {cfg.prolonged_still_s / 60:.0f} min. "
                "This is an occupancy observation, not a health or fall assessment.", timestamp))

        if n < cfg.min_consecutive and state == UNKNOWN:
            status = "warming_up"
        elif state == UNCERTAIN:
            status = "uncertain"
        elif self._state.pending is not None:
            status = "pending_change"
            reasons.append(f"candidate '{self._state.pending}' awaiting confirmation")
        else:
            status = "stable"

        state_conf = smooth[LABELS.index(state)] if state in LABELS else max(smooth)
        return Decision(
            timestamp=timestamp, raw_label=raw_label, raw_confidence=round(probs[raw_idx], 4),
            smoothed_probabilities={lbl: round(v, 4) for lbl, v in zip(LABELS, smooth)},
            candidate=candidate, state=state, state_confidence=round(state_conf, 4),
            message=STATE_MESSAGES[state], occupancy=self._occ.confirmed,
            occupancy_probability=round(p_occ, 4), status=status, state_since=self._state_since,
            alerts=alerts, reasons=reasons,
        )

    def check_stale(self, now: float) -> Alert | None:
        """Return a one-off warning if no window has arrived for ``stale_after_s``."""
        if self._last_update is None or self._stale_alerted:
            return None
        if now - self._last_update >= self.config.stale_after_s:
            self._stale_alerted = True
            return Alert("warning", "no_data", "No sensor data",
                         f"No CSI windows for {now - self._last_update:.0f} s - check the ESP32 and serial link.", now)
        return None

    @staticmethod
    def _transition_alerts(prev: str, new: str, ts: float) -> list[Alert]:
        if new == "person_moving":
            return [Alert("info", "movement_detected", "Movement detected", STATE_MESSAGES[new], ts)]
        if new == UNCERTAIN and prev in LABELS:
            return [Alert("info", "low_confidence", "Low confidence",
                          "Predictions have been uncertain for several windows; decisions are on hold.", ts)]
        return []
