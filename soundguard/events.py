"""事件紀錄模組（E）：以 SQLite 儲存警示事件。

- 只存事件中繼資料，不存原始錄音。
- 時間以 UTC 字串（如 2026-12-10T12:00:01.000000Z）儲存，讀回為帶時區 datetime。
- 同一 event_id 不重複寫入；已確認的事件保留第一次確認時間，且不會退回 active。
- 確認時間（acknowledged_at）不可早於偵測時間（detected_at）。
- load_event_snapshot 在同一個讀取交易內取得歷史紀錄與待確認事件，兩者一致。
"""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict, get_args

from soundguard.contracts import (
    AlertEvent,
    AlertLevel,
    AlertStatus,
    LabelId,
    Mode,
)

DEFAULT_DB_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "local" / "soundguard.db"
)

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"

_LABELS: tuple[str, ...] = get_args(LabelId)
_LEVELS: tuple[str, ...] = get_args(AlertLevel)
_MODES: tuple[str, ...] = get_args(Mode)
_STATUSES: tuple[str, ...] = get_args(AlertStatus)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_id        TEXT PRIMARY KEY NOT NULL,
    chunk_id        TEXT NOT NULL,
    detected_at     TEXT NOT NULL,
    label_id        TEXT NOT NULL,
    score           REAL NOT NULL,
    level           TEXT NOT NULL,
    mode            TEXT NOT NULL,
    status          TEXT NOT NULL,
    acknowledged_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_detected_at ON events (detected_at);
"""

_COLUMNS = (
    "event_id",
    "chunk_id",
    "detected_at",
    "label_id",
    "score",
    "level",
    "mode",
    "status",
    "acknowledged_at",
)


# ---------- 時間轉換 ----------
def format_time(value: datetime) -> str:
    """帶時區 datetime 轉為 UTC 字串。"""
    if not isinstance(value, datetime):
        raise ValueError("time value must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("time value must be timezone-aware")
    return value.astimezone(UTC).strftime(TIME_FORMAT)


def parse_time(text: str) -> datetime:
    """UTC 字串轉回帶時區 datetime。"""
    return datetime.strptime(text, TIME_FORMAT).replace(tzinfo=UTC)


# ---------- 資料檢查與轉換 ----------
def _require_text(event: dict[str, Any], key: str) -> str:
    value = event[key]
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _require_choice(event: dict[str, Any], key: str, choices: tuple[str, ...]) -> str:
    value = event[key]
    if value not in choices:
        raise ValueError(f"{key} must be one of {choices}, got {value!r}")
    return value


def _event_to_row(event: AlertEvent) -> dict[str, Any]:
    """檢查外部傳入的事件，並轉成資料表欄位值。"""
    if not isinstance(event, dict):
        raise TypeError("event must be a dict (AlertEvent)")
    missing = [key for key in _COLUMNS if key not in event]
    if missing:
        raise ValueError(f"event is missing fields: {missing}")

    score = event["score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError("score must be a number")
    score = float(score)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("score must be a finite number between 0 and 1")

    status = _require_choice(event, "status", _STATUSES)
    acknowledged_at = event["acknowledged_at"]
    if status == "acknowledged" and acknowledged_at is None:
        raise ValueError("an acknowledged event needs acknowledged_at")
    if status == "active" and acknowledged_at is not None:
        raise ValueError("an active event must not have acknowledged_at")

    detected_text = format_time(event["detected_at"])
    acknowledged_text = (
        None if acknowledged_at is None else format_time(acknowledged_at)
    )
    # 固定長度 UTC 字串可直接比較先後
    if acknowledged_text is not None and acknowledged_text < detected_text:
        raise ValueError("acknowledged_at must not be earlier than detected_at")

    return {
        "event_id": _require_text(event, "event_id"),
        "chunk_id": _require_text(event, "chunk_id"),
        "detected_at": detected_text,
        "label_id": _require_choice(event, "label_id", _LABELS),
        "score": score,
        "level": _require_choice(event, "level", _LEVELS),
        "mode": _require_choice(event, "mode", _MODES),
        "status": status,
        "acknowledged_at": acknowledged_text,
    }


def _row_to_event(row: sqlite3.Row) -> AlertEvent:
    acknowledged_at = row["acknowledged_at"]
    return {
        "event_id": row["event_id"],
        "chunk_id": row["chunk_id"],
        "detected_at": parse_time(row["detected_at"]),
        "label_id": row["label_id"],
        "score": float(row["score"]),
        "level": row["level"],
        "mode": row["mode"],
        "status": row["status"],
        "acknowledged_at": (
            None if acknowledged_at is None else parse_time(acknowledged_at)
        ),
    }


# ---------- 資料庫連線 ----------
def _open(db_path: str | Path | None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    # isolation_level=None：由下方程式明確控制交易
    conn = sqlite3.connect(path, timeout=10.0, isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        conn.executescript(_SCHEMA)
    except Exception:
        conn.close()
        raise
    return conn


@contextmanager
def _connection(db_path: str | Path | None) -> Iterator[sqlite3.Connection]:
    """每次呼叫開新連線，用完即關（連線只屬於呼叫的執行緒）。"""
    conn = _open(db_path)
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def _transaction(db_path: str | Path | None) -> Iterator[sqlite3.Connection]:
    """交易：成功就 COMMIT；內容、SQL 或 COMMIT 任一步失敗都會 ROLLBACK。"""
    with _connection(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass  # 回滾失敗時關閉連線也會放棄未提交的變更，仍拋出原本的錯誤
            raise


@contextmanager
def _read_transaction(db_path: str | Path | None) -> Iterator[sqlite3.Connection]:
    """唯讀交易：交易內的多次查詢看到同一份資料，結束時一律放開。"""
    with _connection(db_path) as conn:
        conn.execute("BEGIN")  # 第一次查詢時取得讀取鎖，直到結束才釋放
        try:
            yield conn
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")


class EventSnapshot(TypedDict):
    """同一時間點的事件快照。"""

    history: list[AlertEvent]  # 最新 limit 筆，由新到舊
    unacknowledged: list[AlertEvent]  # 全部 active 事件，由新到舊，不限筆數


# ---------- 對外介面 ----------
def init_db(db_path: str | Path | None = None) -> None:
    """建立資料庫檔案與 events 資料表（已存在則不動）。"""
    with _connection(db_path):
        pass


def save_event(event: AlertEvent, db_path: str | Path | None = None) -> None:
    """儲存事件。

    新的 event_id 直接寫入；已存在的不會重複，只有 active 收到
    acknowledged 版本時才升級（確認時間不可早於已存的偵測時間），其餘情況保持原狀。
    """
    row = _event_to_row(event)
    with _transaction(db_path) as conn:
        existing = conn.execute(
            "SELECT status, detected_at FROM events WHERE event_id = ?",
            (row["event_id"],),
        ).fetchone()
        if existing is None:
            conn.execute(
                "INSERT INTO events (event_id, chunk_id, detected_at, label_id,"
                " score, level, mode, status, acknowledged_at)"
                " VALUES (:event_id, :chunk_id, :detected_at, :label_id,"
                " :score, :level, :mode, :status, :acknowledged_at)",
                row,
            )
        elif existing["status"] == "active" and row["status"] == "acknowledged":
            if row["acknowledged_at"] < existing["detected_at"]:
                raise ValueError("acknowledged_at must not be earlier than detected_at")
            conn.execute(
                "UPDATE events SET status = 'acknowledged', acknowledged_at = ?"
                " WHERE event_id = ?",
                (row["acknowledged_at"], row["event_id"]),
            )


def acknowledge_event(
    event_id: str, at: datetime, db_path: str | Path | None = None
) -> AlertEvent | None:
    """確認事件並回傳；event_id 不存在回傳 None，重複確認沿用第一次時間。

    確認時間早於偵測時間會拋出 ValueError，事件維持原狀。
    """
    at_text = format_time(at)
    with _transaction(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM events WHERE event_id = ?", (event_id,)
        ).fetchone()
        if row is None:
            return None
        if at_text < row["detected_at"]:
            raise ValueError("acknowledged_at must not be earlier than detected_at")
        if row["status"] == "active":
            conn.execute(
                "UPDATE events SET status = 'acknowledged', acknowledged_at = ?"
                " WHERE event_id = ?",
                (at_text, event_id),
            )
            row = conn.execute(
                "SELECT * FROM events WHERE event_id = ?", (event_id,)
            ).fetchone()
        return _row_to_event(row)


def get_event(event_id: str, db_path: str | Path | None = None) -> AlertEvent | None:
    """查詢單一事件，不存在回傳 None。"""
    with _connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM events WHERE event_id = ?", (event_id,)
        ).fetchone()
    return None if row is None else _row_to_event(row)


def list_events(
    limit: int = 100, db_path: str | Path | None = None
) -> list[AlertEvent]:
    """依偵測時間由新到舊回傳最多 limit 筆事件。"""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    with _connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM events ORDER BY detected_at DESC, event_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_event(row) for row in rows]


def list_unacknowledged(db_path: str | Path | None = None) -> list[AlertEvent]:
    """回傳所有未確認（active）的事件，由新到舊，不受 100 筆限制。"""
    with _connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM events WHERE status = 'active'"
            " ORDER BY detected_at DESC, event_id DESC"
        ).fetchall()
    return [_row_to_event(row) for row in rows]


def load_event_snapshot(
    limit: int = 100, db_path: str | Path | None = None
) -> EventSnapshot:
    """在同一個讀取交易內取得歷史紀錄與待確認事件。

    history 最多 limit 筆（與 list_events 相同），unacknowledged 不限筆數
    （與 list_unacknowledged 相同）。兩者來自同一份資料，不會因為中途有人
    確認事件而不同步。
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    with _read_transaction(db_path) as conn:
        history_rows = conn.execute(
            "SELECT * FROM events ORDER BY detected_at DESC, event_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        active_rows = conn.execute(
            "SELECT * FROM events WHERE status = 'active'"
            " ORDER BY detected_at DESC, event_id DESC"
        ).fetchall()
    return {
        "history": [_row_to_event(row) for row in history_rows],
        "unacknowledged": [_row_to_event(row) for row in active_rows],
    }