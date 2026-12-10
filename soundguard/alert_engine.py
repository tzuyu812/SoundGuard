"""Context-aware alert decisions for SoundGuard (module C).

The engine turns ``ClassificationResult`` values into ``AlertEvent`` values.
It applies the thresholds of the current mode, requires a run of consecutive
hits before alerting (false-alarm guard), suppresses repeats of the same label
during its cooldown, and records user acknowledgements.

A higher level that holds for a full run may break through the cooldown of a
lower-level alert. Results are expected in time order: a repeated
``chunk_id`` or a result older than the newest one already seen is ignored
without changing any state. ``break_continuity`` clears the runs after an
audio gap while keeping cooldowns.

Rules are read from ``config/sound_rules.json``. The module-level
``evaluate`` and ``acknowledge`` functions use one shared engine, matching
the interface in ``docs/interfaces.md``. They expect to be called from one
worker thread, but a lock keeps the state consistent if they are not.
"""

from __future__ import annotations

import json
import math
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

from soundguard.contracts import (
    AlertEvent,
    AlertLevel,
    ClassificationResult,
    LabelId,
    Mode,
)

DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent / "config" / "sound_rules.json"

LABELS: tuple[LabelId, ...] = get_args(LabelId)
LEVELS: tuple[AlertLevel, ...] = get_args(AlertLevel)  # ordered low -> high
MODES: tuple[Mode, ...] = get_args(Mode)

MAX_STORED_EVENTS = 1000
MAX_SEEN_CHUNKS = 1000


@dataclass(frozen=True)
class LabelRule:
    min_consecutive: int
    cooldown_seconds: float


@dataclass(frozen=True)
class Rules:
    max_gap_seconds: float
    labels: dict[LabelId, LabelRule]
    # mode -> label -> ((level, min_score), ...) sorted by ascending score
    thresholds: dict[Mode, dict[LabelId, tuple[tuple[AlertLevel, float], ...]]]

    def level_for(self, mode: Mode, label: LabelId, score: float) -> AlertLevel | None:
        """Return the highest level whose threshold ``score`` reaches."""
        level: AlertLevel | None = None
        for candidate, min_score in self.thresholds[mode][label]:
            if score >= min_score:
                level = candidate
        return level


# ---------------------------------------------------------------- rule loading


def _positive_number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{where} must be a finite number above 0")
    return number


def parse_rules(data: Any) -> Rules:
    """Validate a decoded rules document and build ``Rules``."""
    if not isinstance(data, dict):
        raise ValueError("rules must be a JSON object")
    if data.get("version") != 1:
        raise ValueError("unsupported rules version")

    max_gap = _positive_number(data.get("max_gap_seconds"), "max_gap_seconds")

    raw_labels = data.get("labels")
    if not isinstance(raw_labels, dict) or set(raw_labels) != set(LABELS):
        raise ValueError(f"labels must define exactly {list(LABELS)}")
    labels: dict[LabelId, LabelRule] = {}
    for label in LABELS:
        entry = raw_labels[label]
        if not isinstance(entry, dict):
            raise ValueError(f"labels.{label} must be an object")
        count = entry.get("min_consecutive")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"labels.{label}.min_consecutive must be an integer >= 1")
        cooldown = _positive_number(
            entry.get("cooldown_seconds"), f"labels.{label}.cooldown_seconds"
        )
        labels[label] = LabelRule(min_consecutive=count, cooldown_seconds=cooldown)

    raw_modes = data.get("modes")
    if not isinstance(raw_modes, dict) or set(raw_modes) != set(MODES):
        raise ValueError(f"modes must define exactly {list(MODES)}")
    thresholds: dict[Mode, dict[LabelId, tuple[tuple[AlertLevel, float], ...]]] = {}
    for mode in MODES:
        per_label = raw_modes[mode]
        if not isinstance(per_label, dict) or set(per_label) != set(LABELS):
            raise ValueError(f"modes.{mode} must define exactly {list(LABELS)}")
        thresholds[mode] = {}
        for label in LABELS:
            levels = per_label[label]
            where = f"modes.{mode}.{label}"
            if not isinstance(levels, dict) or not levels:
                raise ValueError(f"{where} must be a non-empty object")
            unknown = set(levels) - set(LEVELS)
            if unknown:
                raise ValueError(f"{where} has unknown levels {sorted(unknown)}")
            ordered: list[tuple[AlertLevel, float]] = []
            for level in LEVELS:
                if level not in levels:
                    continue
                value = levels[level]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"{where}.{level} must be a number")
                score = float(value)
                if not (0.0 < score <= 1.0):
                    raise ValueError(f"{where}.{level} must be in (0, 1]")
                if ordered and score <= ordered[-1][1]:
                    raise ValueError(f"{where} thresholds must increase with level")
                ordered.append((level, score))
            thresholds[mode][label] = tuple(ordered)

    return Rules(max_gap_seconds=max_gap, labels=labels, thresholds=thresholds)


def load_rules(path: str | Path | None = None) -> Rules:
    """Read and validate a rules file (``config/sound_rules.json`` by default)."""
    rules_path = Path(path) if path is not None else DEFAULT_RULES_PATH
    with rules_path.open(encoding="utf-8") as handle:
        return parse_rules(json.load(handle))


# ------------------------------------------------------------ input checking


def _as_utc(value: Any, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(UTC)


def _check_result(result: Any) -> dict[LabelId, float]:
    """Validate a classification result and return its scores by label."""
    if not isinstance(result, dict):
        raise TypeError("result must be a ClassificationResult dict")
    chunk_id = result.get("chunk_id")
    if not isinstance(chunk_id, str) or not chunk_id:
        raise ValueError("result.chunk_id must be a non-empty str")
    predictions = result.get("predictions")
    if not isinstance(predictions, list):
        raise TypeError("result.predictions must be a list")
    scores: dict[LabelId, float] = {}
    for prediction in predictions:
        if not isinstance(prediction, dict):
            raise TypeError("each prediction must be a dict")
        label = prediction.get("label_id")
        if label not in LABELS:
            raise ValueError(f"unknown label_id {label!r}")
        if label in scores:
            raise ValueError(f"duplicate prediction for {label!r}")
        score = prediction.get("score")
        if isinstance(score, bool) or not isinstance(score, float):
            raise TypeError("prediction score must be a float")
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("prediction score must be finite and within [0, 1]")
        scores[label] = score
    return scores


# ------------------------------------------------------------------ engine


@dataclass
class _Streak:
    count: int
    last_at: datetime
    mode: Mode
    # Levels of the most recent windows in this run (at most min_consecutive).
    levels: list[AlertLevel]


@dataclass(frozen=True)
class _LastAlert:
    at: datetime
    level: AlertLevel


def _rank(level: AlertLevel) -> int:
    return LEVELS.index(level)


class AlertEngine:
    """Stateful alert decisions. Create a new engine for a fresh session."""

    def __init__(self, rules: Rules | None = None) -> None:
        self._rules = rules if rules is not None else load_rules()
        self._lock = threading.Lock()
        self._streaks: dict[LabelId, _Streak] = {}
        self._last_alert: dict[LabelId, _LastAlert] = {}
        self._events: OrderedDict[str, AlertEvent] = OrderedDict()
        self._seen_chunks: OrderedDict[str, None] = OrderedDict()
        self._latest_at: datetime | None = None

    @property
    def rules(self) -> Rules:
        return self._rules

    def evaluate(
        self, result: ClassificationResult, mode: Mode, detected_at: datetime
    ) -> list[AlertEvent]:
        """Return the new events that ``result`` triggers (possibly none)."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        now = _as_utc(detected_at, "detected_at")
        scores = _check_result(result)
        chunk_id = result["chunk_id"]

        new_events: list[AlertEvent] = []
        with self._lock:
            if chunk_id in self._seen_chunks:
                return []  # the same window again: count it only once
            if self._latest_at is not None and now < self._latest_at:
                return []  # out of order: keep the newer state as it is
            self._remember_chunk(chunk_id)
            self._latest_at = now
            for label in LABELS:
                score = scores.get(label)
                level = None if score is None else self._rules.level_for(mode, label, score)
                if level is None:
                    # A window without a hit breaks the run of consecutive hits.
                    self._streaks.pop(label, None)
                    continue
                streak = self._extend_streak(label, mode, now, level)
                if streak.count < self._rules.labels[label].min_consecutive:
                    continue
                if self._in_cooldown(label, now):
                    # Only a higher level held for a whole run breaks through.
                    sustained = min(streak.levels, key=_rank)
                    if _rank(sustained) <= _rank(self._last_alert[label].level):
                        continue
                    level = sustained
                event: AlertEvent = {
                    "event_id": uuid.uuid4().hex,
                    "chunk_id": chunk_id,
                    "detected_at": now,
                    "label_id": label,
                    "score": score,
                    "level": level,
                    "mode": mode,
                    "status": "active",
                    "acknowledged_at": None,
                }
                self._last_alert[label] = _LastAlert(at=now, level=level)
                self._store(event)
                new_events.append(dict(event))  # type: ignore[arg-type]

        new_events.sort(key=lambda e: e["score"], reverse=True)
        return new_events

    def acknowledge(self, event_id: str, at: datetime) -> AlertEvent | None:
        """Mark an event as seen. Unknown IDs return ``None``."""
        when = _as_utc(at, "at")
        with self._lock:
            event = self._events.get(event_id)
            if event is None:
                return None
            if event["status"] != "acknowledged":
                event["status"] = "acknowledged"
                event["acknowledged_at"] = when
            return dict(event)  # type: ignore[return-value]

    def break_continuity(self) -> None:
        """Clear the runs of consecutive hits after an audio gap.

        Cooldowns, stored events and the record of seen windows are kept.
        """
        with self._lock:
            self._streaks.clear()

    def reset(self) -> None:
        """Forget streaks, cooldowns, stored events and seen windows."""
        with self._lock:
            self._streaks.clear()
            self._last_alert.clear()
            self._events.clear()
            self._seen_chunks.clear()
            self._latest_at = None

    # -- helpers (call with the lock held)

    def _extend_streak(
        self, label: LabelId, mode: Mode, now: datetime, level: AlertLevel
    ) -> _Streak:
        """Count this hit and return the updated run."""
        streak = self._streaks.get(label)
        gap = None if streak is None else (now - streak.last_at).total_seconds()
        contiguous = (
            streak is not None
            and streak.mode == mode
            and gap is not None
            and 0 < gap <= self._rules.max_gap_seconds
        )
        if contiguous:
            streak.count += 1
            streak.last_at = now
            streak.levels.append(level)
            del streak.levels[: -self._rules.labels[label].min_consecutive]
        else:
            streak = _Streak(count=1, last_at=now, mode=mode, levels=[level])
            self._streaks[label] = streak
        return streak

    def _in_cooldown(self, label: LabelId, now: datetime) -> bool:
        last = self._last_alert.get(label)
        if last is None:
            return False
        elapsed = (now - last.at).total_seconds()
        return 0 <= elapsed < self._rules.labels[label].cooldown_seconds

    def _remember_chunk(self, chunk_id: str) -> None:
        self._seen_chunks[chunk_id] = None
        while len(self._seen_chunks) > MAX_SEEN_CHUNKS:
            self._seen_chunks.popitem(last=False)

    def _store(self, event: AlertEvent) -> None:
        self._events[event["event_id"]] = event
        while len(self._events) > MAX_STORED_EVENTS:
            self._events.popitem(last=False)


# ------------------------------------------------------- module-level API

_engine: AlertEngine | None = None
_engine_lock = threading.Lock()


def get_engine() -> AlertEngine:
    """Return the shared engine, creating it from the default rules once."""
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = AlertEngine()
        return _engine


def set_engine(engine: AlertEngine | None) -> None:
    """Replace the shared engine (``None`` rebuilds it on next use)."""
    global _engine
    with _engine_lock:
        _engine = engine


def evaluate(
    result: ClassificationResult, mode: Mode, detected_at: datetime
) -> list[AlertEvent]:
    """Return zero or more new events for one classification result."""
    return get_engine().evaluate(result, mode, detected_at)


def acknowledge(event_id: str, at: datetime) -> AlertEvent | None:
    """Acknowledge an event by ID. Unknown IDs return ``None``."""
    return get_engine().acknowledge(event_id, at)
