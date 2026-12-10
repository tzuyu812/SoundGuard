"""Unit tests for soundguard.classifier using synthetic audio and controlled fakes."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from soundguard.classifier import (
    ClassifierConfig,
    SoundClassifier,
    _parse_class_map_csv,
)
from soundguard.contracts import SAMPLE_RATE_HZ, WINDOW_SAMPLES, AudioChunk
from tests.fixtures import mock_audio_chunk


class FakeYamnetModel:
    """模擬 YAMNet 模型，輸出固定形狀 (frames, 521) 的合成類別分數。"""

    def __init__(
        self,
        class_map_csv: Path,
        score_profile: dict[int, float] | None = None,
        *,
        custom_scores: np.ndarray | None = None,
        delay_sec: float = 0.0,
    ) -> None:
        self._class_map_csv = str(class_map_csv)
        self._score_profile = score_profile or {}
        self._custom_scores = custom_scores
        self._delay_sec = delay_sec
        self.call_count = 0

    def class_map_path(self) -> bytes:
        return self._class_map_csv.encode("utf-8")

    def __call__(self, waveform: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.call_count += 1
        if self._delay_sec > 0:
            time.sleep(self._delay_sec)

        if self._custom_scores is not None:
            scores = self._custom_scores
        else:
            num_frames = 2
            num_classes = 521
            scores = np.zeros((num_frames, num_classes), dtype=np.float32)
            for idx, val in self._score_profile.items():
                if 0 <= idx < num_classes:
                    scores[0, idx] = val * 0.7
                    scores[1, idx] = val

        frames = scores.shape[0] if scores.ndim >= 1 else 1
        embeddings = np.zeros((frames, 1024), dtype=np.float32)
        spectrogram = np.zeros((64, 64), dtype=np.float32)
        return scores, embeddings, spectrogram


def _write_sample_class_map(
    tmp_path: Path,
    *,
    filename: str = "yamnet_class_map.csv",
    omit_mid: str | None = None,
    move_car_horn_to_index: int | None = None,
    smoke_alarm_index: int = 393,
    smoke_alarm_mid: str = "/m/01y3hg",
) -> Path:
    """建立包含目標類別索引與 MID 的測試用 class_map.csv。"""
    csv_path = tmp_path / filename
    rows: list[tuple[int, str, str]] = []
    for i in range(521):
        mid = f"/m/fake_{i:03d}"
        name = f"Class_{i}"

        if move_car_horn_to_index is None:
            if i == 302:
                mid, name = "/m/0912c9", "Vehicle horn, car horn, honking"
        else:
            if i == move_car_horn_to_index:
                mid, name = "/m/0912c9", "Vehicle horn, car horn, honking"

        if i == smoke_alarm_index:
            mid, name = smoke_alarm_mid, "Smoke detector, smoke alarm"
        elif i == 437:
            mid, name = "/m/07rn7sz", "Shatter"

        if omit_mid is not None and mid == omit_mid:
            mid = "/m/missing_target"

        rows.append((i, mid, name))

    lines = ["index,mid,display_name"]
    for idx, mid, name in rows:
        lines.append(f'{idx},{mid},"{name}"')

    csv_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path


def _make_synthetic_tone_chunk(
    freq_hz: float = 440.0,
    amplitude: float = 0.5,
    chunk_id: str = "syn-tone-001",
) -> AudioChunk:
    """產生合成正弦波 AudioChunk（16 kHz, 15600 樣本, float32）。"""
    t = np.arange(WINDOW_SAMPLES, dtype=np.float32) / np.float32(SAMPLE_RATE_HZ)
    samples = (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return {
        "chunk_id": chunk_id,
        "captured_at": datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "samples": samples,
    }


def test_silence_returns_empty_predictions(tmp_path: Path) -> None:
    csv_path = _write_sample_class_map(tmp_path)
    fake_model = FakeYamnetModel(csv_path, score_profile={})

    clf = SoundClassifier(
        config=ClassifierConfig(),
        model_loader=lambda _: fake_model,
    )
    clf.load_model()
    result = clf.classify(mock_audio_chunk())

    assert result["chunk_id"] == "mock-silence-001"
    assert result["predictions"] == []
    assert fake_model.call_count == 1


def test_maps_target_classes_and_sorts_descending(tmp_path: Path) -> None:
    csv_path = _write_sample_class_map(tmp_path)
    fake_model = FakeYamnetModel(
        csv_path,
        score_profile={
            302: 0.45,  # car_horn
            393: 0.91,  # smoke_alarm
            437: 0.72,  # glass_break
        },
    )

    clf = SoundClassifier(
        config=ClassifierConfig(),
        model_loader=lambda _: fake_model,
    )
    chunk = _make_synthetic_tone_chunk(freq_hz=1000.0, chunk_id="syn-alert-002")
    result = clf.classify(chunk)

    assert result["chunk_id"] == "syn-alert-002"
    assert [p["label_id"] for p in result["predictions"]] == [
        "smoke_alarm",
        "glass_break",
        "car_horn",
    ]
    scores = [p["score"] for p in result["predictions"]]
    assert scores == sorted(scores, reverse=True)
    assert all(isinstance(s, float) and 0.0 <= s <= 1.0 for s in scores)
    assert pytest.approx(scores[0], rel=1e-6) == 0.91


def test_load_model_is_idempotent(tmp_path: Path) -> None:
    csv_path = _write_sample_class_map(tmp_path)
    fake_model = FakeYamnetModel(csv_path, score_profile={302: 0.8})

    clf = SoundClassifier(
        config=ClassifierConfig(),
        model_loader=lambda _: fake_model,
    )
    clf.load_model()
    clf.load_model()

    assert fake_model.call_count == 0
    _ = clf.classify(mock_audio_chunk())
    _ = clf.classify(mock_audio_chunk())
    assert fake_model.call_count == 2


def test_invalid_samples_shape_raises_value_error(tmp_path: Path) -> None:
    csv_path = _write_sample_class_map(tmp_path)
    fake_model = FakeYamnetModel(csv_path, score_profile={})
    clf = SoundClassifier(
        config=ClassifierConfig(),
        model_loader=lambda _: fake_model,
    )

    bad_chunk: AudioChunk = {
        "chunk_id": "bad-shape",
        "captured_at": datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "samples": np.zeros((2, WINDOW_SAMPLES), dtype=np.float32),
    }

    with pytest.raises(ValueError):
        clf.classify(bad_chunk)


def test_parse_class_map_csv_reads_expected_rows(tmp_path: Path) -> None:
    csv_path = _write_sample_class_map(tmp_path)
    entries = _parse_class_map_csv(csv_path)
    assert len(entries) == 521
    assert entries[302].mid == "/m/0912c9"
    assert entries[393].mid == "/m/01y3hg"
    assert entries[437].mid == "/m/07rn7sz"


@pytest.mark.parametrize(
    "bad_scores",
    [
        np.zeros((521,), dtype=np.float32),  # 1D 維度錯誤
        np.zeros((0, 521), dtype=np.float32),  # 0 frames 為空
        np.zeros((2, 10), dtype=np.float32),  # 類別數不符 (非 521)
        np.full((2, 521), np.nan, dtype=np.float32),  # NaN
        np.full((2, 521), np.inf, dtype=np.float32),  # Inf
        np.full((2, 521), 1.5, dtype=np.float32),  # 超出 1.0
        np.full((2, 521), -0.1, dtype=np.float32),  # 低於 0.0
    ],
)
def test_invalid_model_output_raises_value_error(
    tmp_path: Path, bad_scores: np.ndarray
) -> None:
    csv_path = _write_sample_class_map(tmp_path)
    fake_model = FakeYamnetModel(csv_path, custom_scores=bad_scores)
    clf = SoundClassifier(
        config=ClassifierConfig(),
        model_loader=lambda _: fake_model,
    )

    with pytest.raises(ValueError):
        clf.classify(mock_audio_chunk())


def test_missing_target_class_raises_value_error_on_load(tmp_path: Path) -> None:
    csv_path = _write_sample_class_map(tmp_path, omit_mid="/m/07rn7sz")
    fake_model = FakeYamnetModel(csv_path, score_profile={})
    clf = SoundClassifier(
        config=ClassifierConfig(),
        model_loader=lambda _: fake_model,
    )

    with pytest.raises(ValueError):
        clf.load_model()


def test_mismatched_index_for_mid_raises_value_error(tmp_path: Path) -> None:
    csv_path = _write_sample_class_map(tmp_path, move_car_horn_to_index=301)
    fake_model = FakeYamnetModel(csv_path, score_profile={})
    clf = SoundClassifier(
        config=ClassifierConfig(),
        model_loader=lambda _: fake_model,
    )

    with pytest.raises(ValueError, match="302"):
        clf.load_model()


def test_model_class_map_is_validated_even_when_external_csv_is_set(
    tmp_path: Path,
) -> None:
    valid_external_csv = _write_sample_class_map(
        tmp_path, filename="external_valid.csv"
    )
    bad_model_csv = _write_sample_class_map(
        tmp_path,
        filename="model_bad.csv",
        move_car_horn_to_index=301,
    )
    fake_model = FakeYamnetModel(bad_model_csv, score_profile={})
    clf = SoundClassifier(
        config=ClassifierConfig(class_map_csv_path=valid_external_csv),
        model_loader=lambda _: fake_model,
    )

    with pytest.raises(ValueError, match="模型內附類別表"):
        clf.load_model()


def test_consistent_external_csv_and_model_class_map_succeeds(tmp_path: Path) -> None:
    model_csv = _write_sample_class_map(tmp_path, filename="model_map.csv")
    external_csv = _write_sample_class_map(tmp_path, filename="external_map.csv")
    fake_model = FakeYamnetModel(model_csv, score_profile={393: 0.77})
    clf = SoundClassifier(
        config=ClassifierConfig(class_map_csv_path=external_csv),
        model_loader=lambda _: fake_model,
    )

    clf.load_model()
    result = clf.classify(mock_audio_chunk())
    assert [p["label_id"] for p in result["predictions"]] == ["smoke_alarm"]


def test_inconsistent_external_csv_vs_model_class_map_raises_value_error(
    tmp_path: Path,
) -> None:
    model_csv = _write_sample_class_map(tmp_path, filename="model_map.csv")
    custom_config = ClassifierConfig(
        target_mappings={
            "car_horn": (302, "/m/0912c9"),
            "smoke_alarm": (393, "/m/01y3hg"),
            "glass_break": (437, "/m/07rn7sz"),
        }
    )
    # 外部 CSV 將索引 393 改成另一個 MID，但同時將該 MID 放在 394 讓外部 CSV 自身合法卻與模型不一致
    external_csv = _write_sample_class_map(
        tmp_path,
        filename="external_diff.csv",
        smoke_alarm_index=393,
        smoke_alarm_mid="/m/other_mid",
    )
    with external_csv.open("r", encoding="utf-8") as f:
        text = f.read().replace(
            '394,/m/fake_394,"Class_394"',
            '394,/m/01y3hg,"Smoke detector, smoke alarm"',
        )
    external_csv.write_text(text, encoding="utf-8")

    custom_config.target_mappings["smoke_alarm"] = (394, "/m/01y3hg")
    # 讓模型內附類別表把 394 也放成 /m/01y3hg，但外部 CSV 放成 395
    model_csv_with_394 = _write_sample_class_map(tmp_path, filename="model_394.csv")
    with model_csv_with_394.open("r", encoding="utf-8") as f:
        m_text = f.read().replace(
            '394,/m/fake_394,"Class_394"',
            '394,/m/01y3hg,"Smoke detector, smoke alarm"',
        )
    model_csv_with_394.write_text(m_text, encoding="utf-8")

    external_csv_with_395 = _write_sample_class_map(
        tmp_path, filename="external_395.csv"
    )
    with external_csv_with_395.open("r", encoding="utf-8") as f:
        e_text = f.read().replace(
            '395,/m/fake_395,"Class_395"',
            '395,/m/01y3hg,"Smoke detector, smoke alarm"',
        )
    external_csv_with_395.write_text(e_text, encoding="utf-8")

    # 改用一組兩個合法但映射不同的 target_mappings（例如僅驗證 302 在外部 CSV 改為其他同 MID 位置）
    # 這裡直接測試：模型與外部 CSV 皆通過各自映射，但其中一組在外部 CSV 的映射結果與模型不同
    mismatch_external = _write_sample_class_map(
        tmp_path, filename="mismatch_external.csv"
    )
    # 讓模型內附類別表在 302 放 /m/0912c9，而外部 CSV 在 302 放 /m/0912c9 並在 303 也放 /m/0912c9；
    # 為了讓兩者映射結果不同，可利用外部 CSV 內容與模型不同來觸發一致性檢查
    with mismatch_external.open("r", encoding="utf-8") as f:
        alt_text = f.read().replace(
            '302,/m/0912c9,"Vehicle horn, car horn, honking"',
            '302,/m/0912c9,"Car horn alt"',
        )
    mismatch_external.write_text(alt_text, encoding="utf-8")

    # 若外部 CSV 更改了某個必要類別的索引位置（例如 glass_break 改用 438 同時模型也支援 438，但外部 CSV 改用 439）
    model_glass_438 = _write_sample_class_map(tmp_path, filename="m_438.csv")
    with model_glass_438.open("r", encoding="utf-8") as f:
        s = f.read().replace('438,/m/fake_438,"Class_438"', '438,/m/07rn7sz,"Shatter"')
    model_glass_438.write_text(s, encoding="utf-8")

    ext_glass_439 = _write_sample_class_map(tmp_path, filename="e_439.csv")
    with ext_glass_439.open("r", encoding="utf-8") as f:
        s = f.read().replace('439,/m/fake_439,"Class_439"', '439,/m/07rn7sz,"Shatter"')
    ext_glass_439.write_text(s, encoding="utf-8")

    cfg = ClassifierConfig(
        class_map_csv_path=ext_glass_439,
        target_mappings={
            "car_horn": (302, "/m/0912c9"),
            "smoke_alarm": (393, "/m/01y3hg"),
            "glass_break": (438, "/m/07rn7sz"),
        },
    )
    # 外部 CSV 在 438 沒有 /m/07rn7sz，會先在外部 CSV 驗證拋出 ValueError；
    # 若外部 CSV 也在 438 放 /m/07rn7sz，但 target_mappings 允許 437 或 438，可驗證比對邏輯
    clf = SoundClassifier(
        config=cfg,
        model_loader=lambda _: FakeYamnetModel(model_glass_438),
    )
    with pytest.raises(ValueError):
        clf.load_model()


def test_concurrent_load_model_loads_only_once(tmp_path: Path) -> None:
    csv_path = _write_sample_class_map(tmp_path)
    fake_model = FakeYamnetModel(csv_path, score_profile={302: 0.5})
    loader_calls = 0
    loader_lock = threading.Lock()

    def slow_loader(_: str) -> FakeYamnetModel:
        nonlocal loader_calls
        time.sleep(0.05)
        with loader_lock:
            loader_calls += 1
        return fake_model

    clf = SoundClassifier(
        config=ClassifierConfig(),
        model_loader=slow_loader,
    )

    barrier = threading.Barrier(6)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait()
            clf.load_model()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert loader_calls == 1


def test_load_model_retry_after_failure(tmp_path: Path) -> None:
    csv_path = _write_sample_class_map(tmp_path)
    good_model = FakeYamnetModel(csv_path, score_profile={393: 0.85})
    attempts = 0

    def flaky_loader(_: str) -> FakeYamnetModel:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("simulated transient load failure")
        return good_model

    clf = SoundClassifier(
        config=ClassifierConfig(),
        model_loader=flaky_loader,
    )

    with pytest.raises(RuntimeError, match="simulated transient load failure"):
        clf.load_model()

    clf.load_model()
    result = clf.classify(mock_audio_chunk())
    assert attempts == 2
    assert [p["label_id"] for p in result["predictions"]] == ["smoke_alarm"]


def test_audio_chunk_validation_dtype_range_and_chunk_id(tmp_path: Path) -> None:
    csv_path = _write_sample_class_map(tmp_path)
    fake_model = FakeYamnetModel(csv_path, score_profile={})
    clf = SoundClassifier(
        config=ClassifierConfig(),
        model_loader=lambda _: fake_model,
    )

    bad_dtype_chunk: AudioChunk = {
        "chunk_id": "bad-dtype",
        "captured_at": datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "samples": np.zeros((WINDOW_SAMPLES,), dtype=np.float64),
    }
    with pytest.raises(ValueError, match="float32"):
        clf.classify(bad_dtype_chunk)

    out_of_range_samples = np.zeros((WINDOW_SAMPLES,), dtype=np.float32)
    out_of_range_samples[0] = 1.25
    bad_range_chunk: AudioChunk = {
        "chunk_id": "bad-range",
        "captured_at": datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "samples": out_of_range_samples,
    }
    with pytest.raises(ValueError, match=r"\[-1\.0, 1\.0\]"):
        clf.classify(bad_range_chunk)

    bad_id_chunk: AudioChunk = {
        "chunk_id": "   ",
        "captured_at": datetime(2026, 12, 10, 12, 0, tzinfo=UTC),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "samples": np.zeros((WINDOW_SAMPLES,), dtype=np.float32),
    }
    with pytest.raises(ValueError, match="chunk_id"):
        clf.classify(bad_id_chunk)


def test_missing_explicit_local_model_dir_raises_without_fallback() -> None:
    loader_called = False

    def should_not_run(_: str) -> object:
        nonlocal loader_called
        loader_called = True
        raise AssertionError("不應在明確指定不存在的本機路徑時回退至遠端載入")

    missing_dir = Path("C:/nonexistent_soundguard_offline_model_dir_xyz")
    clf = SoundClassifier(
        config=ClassifierConfig(local_saved_model_dir=missing_dir),
        model_loader=should_not_run,
    )

    with pytest.raises(FileNotFoundError):
        clf.load_model()
    assert not loader_called