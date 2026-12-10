"""事件紀錄（events.py）的測試，使用暫存資料庫。"""

import sqlite3
import threading
from datetime import UTC, datetime, timedelta, timezone

import pytest

from soundguard import events
from tests.fixtures import mock_alert_event

T0 = datetime(2026, 12, 10, 12, tzinfo=UTC)


@pytest.fixture
def db(tmp_path):
    return tmp_path / "nested" / "test.db"


def make_event(n=1, **changes):
    event = mock_alert_event()
    event["event_id"] = f"event-{n:03d}"
    event["detected_at"] = T0 + timedelta(seconds=n)
    event.update(changes)
    return event


def test_creates_database_and_table(db):
    events.init_db(db)
    assert db.exists()
    with sqlite3.connect(db) as conn:
        columns = [r[1] for r in conn.execute("PRAGMA table_info(events)")]
    assert columns == list(events._COLUMNS)


def test_save_and_read_back_matches_contract(db):
    event = mock_alert_event()
    events.save_event(event, db)
    assert events.list_events(db_path=db) == [event]


def test_times_are_stored_as_fixed_length_utc_text(db):
    taiwan = timezone(timedelta(hours=8))
    event = make_event(1, detected_at=datetime(2026, 12, 10, 20, 0, 1, tzinfo=taiwan))
    events.save_event(event, db)
    with sqlite3.connect(db) as conn:
        (text,) = conn.execute("SELECT detected_at FROM events").fetchone()
    assert text == "2026-12-10T12:00:01.000000Z"
    loaded = events.list_events(db_path=db)[0]
    assert loaded["detected_at"] == event["detected_at"]
    assert loaded["detected_at"].utcoffset() == timedelta(0)


def test_duplicate_event_id_is_not_duplicated(db):
    event = make_event(1)
    events.save_event(event, db)
    events.save_event(event, db)
    assert len(events.list_events(db_path=db)) == 1


def test_list_events_newest_first_and_limit(db):
    for n in (2, 5, 1, 4, 3):
        events.save_event(make_event(n), db)
    ids = [e["event_id"] for e in events.list_events(db_path=db)]
    assert ids == ["event-005", "event-004", "event-003", "event-002", "event-001"]
    assert [e["event_id"] for e in events.list_events(2, db_path=db)] == [
        "event-005",
        "event-004",
    ]


def test_list_events_empty(db):
    assert events.list_events(db_path=db) == []


@pytest.mark.parametrize("limit", [0, -1, 1.5, "3", None, True])
def test_list_events_rejects_bad_limit(db, limit):
    with pytest.raises(ValueError):
        events.list_events(limit, db_path=db)


def test_acknowledge_event(db):
    events.save_event(make_event(1), db)
    at = T0 + timedelta(seconds=30)
    updated = events.acknowledge_event("event-001", at, db)
    assert updated["status"] == "acknowledged"
    assert updated["acknowledged_at"] == at
    assert events.get_event("event-001", db) == updated


def test_acknowledge_keeps_first_time(db):
    events.save_event(make_event(1), db)
    first = T0 + timedelta(seconds=30)
    events.acknowledge_event("event-001", first, db)
    again = events.acknowledge_event("event-001", first + timedelta(minutes=5), db)
    assert again["acknowledged_at"] == first


def test_acknowledge_unknown_id_returns_none(db):
    assert events.acknowledge_event("missing", T0, db) is None


def test_acknowledged_copy_upgrades_active_row(db):
    events.save_event(make_event(1), db)
    ack = make_event(1, status="acknowledged", acknowledged_at=T0 + timedelta(seconds=9))
    events.save_event(ack, db)
    assert events.get_event("event-001", db) == ack


def test_older_active_resend_does_not_revert(db):
    ack = make_event(1, status="acknowledged", acknowledged_at=T0 + timedelta(seconds=9))
    events.save_event(ack, db)
    events.save_event(make_event(1), db)
    assert events.get_event("event-001", db) == ack


def test_second_ack_copy_keeps_original_time(db):
    first = make_event(1, status="acknowledged", acknowledged_at=T0 + timedelta(seconds=9))
    later = make_event(1, status="acknowledged", acknowledged_at=T0 + timedelta(seconds=99))
    events.save_event(first, db)
    events.save_event(later, db)
    assert events.get_event("event-001", db)["acknowledged_at"] == first["acknowledged_at"]


def test_get_event_unknown_returns_none(db):
    assert events.get_event("missing", db) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"label_id": "dog_bark"},
        {"level": "extreme"},
        {"mode": "space"},
        {"status": "pending"},
        {"score": 1.5},
        {"score": -0.1},
        {"score": float("nan")},
        {"score": "0.8"},
        {"event_id": ""},
        {"detected_at": datetime(2026, 12, 10, 12)},
        {"detected_at": "2026-12-10"},
        {"status": "acknowledged"},
        {"acknowledged_at": T0},
        {"status": "acknowledged", "acknowledged_at": T0},  # 早於 detected_at
    ],
)
def test_invalid_event_is_rejected_and_not_stored(db, changes):
    with pytest.raises(ValueError):
        events.save_event(make_event(1, **changes), db)
    assert events.list_events(db_path=db) == []


def test_missing_field_and_wrong_type_rejected(db):
    event = make_event(1)
    del event["level"]
    with pytest.raises(ValueError):
        events.save_event(event, db)
    with pytest.raises(TypeError):
        events.save_event("not an event", db)


def test_concurrent_saves_from_threads(db):
    errors = []

    def worker(start):
        try:
            for n in range(start, start + 10):
                events.save_event(make_event(n), db)
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i * 10,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert len(events.list_events(100, db_path=db)) == 40


def test_failed_transaction_rolls_back(db, monkeypatch):
    events.save_event(make_event(1), db)
    real = events._event_to_row

    def boom(event):
        raise RuntimeError("boom")

    monkeypatch.setattr(events, "_event_to_row", boom)
    with pytest.raises(RuntimeError):
        events.save_event(make_event(2), db)
    monkeypatch.setattr(events, "_event_to_row", real)
    assert [e["event_id"] for e in events.list_events(db_path=db)] == ["event-001"]


# ---------- list_unacknowledged ----------
def test_list_unacknowledged_returns_all_active_without_limit(db):
    for n in range(1, 121):
        events.save_event(make_event(n), db)
    ack = make_event(121, status="acknowledged", acknowledged_at=T0 + timedelta(seconds=500))
    events.save_event(ack, db)
    events.acknowledge_event("event-001", T0 + timedelta(seconds=600), db)

    active = events.list_unacknowledged(db_path=db)
    assert len(active) == 119
    assert all(e["status"] == "active" for e in active)
    assert active[0]["event_id"] == "event-120"
    assert active[-1]["event_id"] == "event-002"
    assert len(events.list_events(db_path=db)) == 100


def test_list_unacknowledged_empty(db):
    assert events.list_unacknowledged(db_path=db) == []
    events.save_event(
        make_event(1, status="acknowledged", acknowledged_at=T0 + timedelta(seconds=5)), db
    )
    assert events.list_unacknowledged(db_path=db) == []


# ---------- 確認時間驗證 ----------
def test_acknowledged_at_equal_to_detected_at_is_allowed(db):
    event = make_event(1, status="acknowledged", acknowledged_at=T0 + timedelta(seconds=1))
    events.save_event(event, db)
    assert events.get_event("event-001", db) == event


def test_acknowledge_before_detected_at_is_rejected(db):
    events.save_event(make_event(1), db)
    with pytest.raises(ValueError):
        events.acknowledge_event("event-001", T0, db)
    stored = events.get_event("event-001", db)
    assert stored["status"] == "active"
    assert stored["acknowledged_at"] is None


def test_acknowledge_at_detected_at_is_allowed(db):
    event = make_event(1)
    events.save_event(event, db)
    updated = events.acknowledge_event("event-001", event["detected_at"], db)
    assert updated["acknowledged_at"] == event["detected_at"]


def test_acknowledge_requires_aware_time(db):
    events.save_event(make_event(1), db)
    with pytest.raises(ValueError):
        events.acknowledge_event("event-001", datetime(2026, 12, 10, 13), db)


def test_ack_copy_earlier_than_stored_detected_at_is_rejected(db):
    events.save_event(make_event(10), db)  # detected_at = T0 + 10s
    copy = make_event(
        10,
        detected_at=T0 + timedelta(seconds=1),
        status="acknowledged",
        acknowledged_at=T0 + timedelta(seconds=5),
    )
    with pytest.raises(ValueError):
        events.save_event(copy, db)
    stored = events.get_event("event-010", db)
    assert stored["status"] == "active"
    assert stored["acknowledged_at"] is None


def test_first_acknowledged_time_kept_after_reack(db):
    events.save_event(make_event(1), db)
    first = T0 + timedelta(seconds=20)
    events.acknowledge_event("event-001", first, db)
    events.acknowledge_event("event-001", first + timedelta(minutes=1), db)
    events.save_event(make_event(1), db)
    assert events.get_event("event-001", db)["acknowledged_at"] == first


# ---------- 交易回滾 ----------
def _count(db):
    with sqlite3.connect(db) as conn:
        return conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]


def _insert_sql(event_id):
    return (
        "INSERT INTO events VALUES "
        f"('{event_id}', 'c', '2026-12-10T12:00:01.000000Z', 'car_horn', 0.9,"
        " 'high', 'outdoor', 'active', NULL)"
    )


def test_sql_failure_rolls_back_whole_transaction(db):
    with pytest.raises(sqlite3.IntegrityError):
        with events._transaction(db) as conn:
            conn.execute(_insert_sql("a"))
            conn.execute(_insert_sql("a"))  # 主鍵重複，SQL 失敗
    assert _count(db) == 0


def test_error_inside_transaction_rolls_back(db):
    with pytest.raises(RuntimeError):
        with events._transaction(db) as conn:
            conn.execute(_insert_sql("a"))
            raise RuntimeError("boom")
    assert _count(db) == 0


class _CommitFails:
    """包裝連線，COMMIT 時拋出錯誤，並記錄是否執行過 ROLLBACK。"""

    def __init__(self, conn):
        self._conn = conn
        self.rolled_back = False

    def execute(self, sql, *args):
        if sql.strip().upper() == "COMMIT":
            raise sqlite3.OperationalError("disk I/O error")
        if sql.strip().upper() == "ROLLBACK":
            self.rolled_back = True
        return self._conn.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self._conn, name)


def test_commit_failure_rolls_back(db, monkeypatch):
    wrappers = []
    real_open = events._open

    def fake_open(path):
        wrapper = _CommitFails(real_open(path))
        wrappers.append(wrapper)
        return wrapper

    monkeypatch.setattr(events, "_open", fake_open)
    with pytest.raises(sqlite3.OperationalError):
        events.save_event(make_event(1), db)
    assert wrappers[0].rolled_back
    monkeypatch.undo()
    assert _count(db) == 0
    events.save_event(make_event(2), db)  # 資料庫仍可正常使用
    assert _count(db) == 1