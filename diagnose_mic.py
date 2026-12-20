"""SoundGuard 實體收音診斷腳本（只輸出數值，不保存任何錄音）。

放在 repo 根目錄（與 app.py 同層）執行，使用 feature/ui 現有的 A/B/C 模組：
  A：soundguard.audio.AudioCapture（同一套裝置選擇、WASAPI、SoXR、視窗切割）
  B：soundguard.classifier（同一個本機 YAMNet，另外讀出 521 類完整分數）
  C：soundguard.alert_engine.AlertEngine（同一份 sound_rules.json）

用法（PowerShell，先啟用 .venv）：
  python diagnose_mic.py --list
  python diagnose_mic.py --offline path\to\alarm.mp3
  python diagnose_mic.py --seconds 25                    # 自己用手機/喇叭播放
  python diagnose_mic.py --seconds 25 --play path\to\alarm.mp3   # 由電腦喇叭播放
  python diagnose_mic.py --seconds 25 --device 12         # 指定輸入裝置 index
  python diagnose_mic.py --seconds 25 --exclusive         # WASAPI 獨佔模式（繞過 Windows 音效增強）

輸出：終端機逐窗表格與摘要，以及 diag_out/<時間>_<模式>.csv（只有數值）。
"""

from __future__ import annotations

import argparse
import csv
import sys
import threading
import time
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from soundguard import audio as A
from soundguard import classifier as B
from soundguard.alert_engine import AlertEngine
from soundguard.contracts import HOP_SAMPLES, SAMPLE_RATE_HZ, WINDOW_SAMPLES

TARGETS = {"car_horn": 302, "smoke_alarm": 393, "glass_break": 437}
# 經雲端實驗：16 kHz 視窗 RMS 低於約 5e-4（約 -66 dBFS）時 YAMNet 判為 Silence，
# 三個目標分數會變成「剛好 0.0」，D 的「空結果」計數就是這種視窗。
NEAR_SILENT_RMS = 5e-4


def dbfs(x: float) -> float:
    return 20 * np.log10(max(x, 1e-12))


# --------------------------------------------------------------- raw tap
class RawTap:
    """記錄 A 從 PortAudio 讀到的原始區塊 Peak/RMS（重取樣前、混成單聲道前）。"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.blocks: deque[tuple[datetime, float, float, int, int]] = deque(maxlen=20000)
        self.stream_info: dict[str, object] = {}

    def add(self, data: np.ndarray, frames_sr: int) -> None:
        arr = np.asarray(data, dtype=np.float32)
        if arr.size == 0:
            return
        frames = arr.shape[0]
        end = datetime.now(UTC)
        start = end - timedelta(seconds=frames / frames_sr)
        peak = float(np.max(np.abs(arr)))
        rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
        ch = arr.shape[1] if arr.ndim == 2 else 1
        with self.lock:
            self.blocks.append((start, peak, rms, frames, ch))

    def stats_between(self, t0: datetime, t1: datetime) -> tuple[float, float]:
        with self.lock:
            sel = [(p, r, n) for (s, p, r, n, _c) in self.blocks if t0 <= s < t1]
        if not sel:
            return float("nan"), float("nan")
        peak = max(p for p, _, _ in sel)
        tot = sum(n for _, _, n in sel)
        rms = float(np.sqrt(sum(r * r * n for _, r, n in sel) / tot))
        return peak, rms


def install_tap(tap: RawTap, exclusive: bool) -> None:
    """用子類別替換 A 模組內的 sd.InputStream，只多記錄數值，不改資料。"""
    base = A.sd.InputStream

    class TappedInputStream(base):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            if exclusive:
                kwargs["extra_settings"] = A.sd.WasapiSettings(exclusive=True)
            cb = kwargs.get("callback")
            sr = int(kwargs.get("samplerate"))
            tap.stream_info.update(
                device=kwargs.get("device"), samplerate=sr,
                channels=kwargs.get("channels"), dtype=kwargs.get("dtype"),
                mode="callback" if cb else "read", exclusive=exclusive,
            )
            if cb is not None:
                def wrapped(indata, frames, time_info, status):
                    tap.add(indata, sr)
                    cb(indata, frames, time_info, status)
                kwargs["callback"] = wrapped
            self._tap_sr = sr
            super().__init__(*args, **kwargs)

        def read(self, frames):
            data, overflowed = super().read(frames)
            tap.add(data, self._tap_sr)
            return data, overflowed

    A.sd.InputStream = TappedInputStream


# --------------------------------------------------------------- analysis
class Analyzer:
    def __init__(self, mode: str) -> None:
        B.load_model()
        self.clf = B._get_default_classifier()
        self.names = {e.index: e.display_name for e in self.clf._entries}
        self.engine = AlertEngine()
        self.mode = mode
        self.rows: list[dict[str, object]] = []
        self.events: list[dict[str, object]] = []
        self.gaps = 0
        self.prev_at: datetime | None = None

    def full_scores(self, samples: np.ndarray) -> np.ndarray:
        import tensorflow as tf
        out = self.clf._model(tf.convert_to_tensor(samples, dtype=tf.float32))
        return np.max(np.asarray(out[0]), axis=0)

    def on_gap(self) -> None:
        self.gaps += 1
        self.engine.break_continuity()

    def process(self, chunk, raw_peak=float("nan"), raw_rms=float("nan")) -> None:
        s = np.asarray(chunk["samples"])
        t0 = time.monotonic()
        result = self.clf.classify(chunk)               # B 的正式輸出（D/C 實際看到的）
        infer_ms = (time.monotonic() - t0) * 1000
        full = self.full_scores(s)                       # 同一模型的 521 類
        at = chunk["captured_at"]
        if self.prev_at is not None and abs((at - self.prev_at).total_seconds()
                                            - HOP_SAMPLES / SAMPLE_RATE_HZ) > 0.24:
            self.engine.break_continuity()
        self.prev_at = at
        evs = self.engine.evaluate(result, self.mode, at)
        top = np.argsort(full)[::-1][:5]
        rms = float(np.sqrt(np.mean(s.astype(np.float64) ** 2)))
        row: dict[str, object] = {
            "idx": len(self.rows),
            "captured_at": at.isoformat(),
            "dtype": str(s.dtype), "len": int(s.shape[0]),
            "min": float(s.min()), "max": float(s.max()),
            "raw_peak": raw_peak, "raw_rms": raw_rms,
            "res_peak": float(np.max(np.abs(s))), "res_rms": rms,
            "res_rms_dbfs": round(dbfs(rms), 1),
            "near_silent": rms < NEAR_SILENT_RMS,
            "empty_result": not result["predictions"],
            "infer_ms": round(infer_ms, 1),
            **{k: float(full[i]) for k, i in TARGETS.items()},
            "top5": "; ".join(f"{self.names.get(int(i), i)}={full[i]:.3f}" for i in top),
            "alerts": "; ".join(f"{e['label_id']}:{e['level']}:{e['score']:.3f}" for e in evs),
        }
        self.rows.append(row)
        self.events.extend(evs)
        print(f"[{row['idx']:3d}] raw pk={raw_peak:.4f} rms={raw_rms:.4f} | 16k pk={row['res_peak']:.4f} "
              f"rms={rms:.4f} ({row['res_rms_dbfs']} dBFS){' 近靜音' if row['near_silent'] else ''} | "
              f"horn={row['car_horn']:.3g} smoke={row['smoke_alarm']:.3g} glass={row['glass_break']:.3g} | "
              f"{row['top5'].split('; ')[0]}{'  >>> ' + row['alerts'] if row['alerts'] else ''}", flush=True)

    def summary(self, tag: str, outdir: Path) -> None:
        if not self.rows:
            print("沒有任何完整視窗。")
            return
        outdir.mkdir(exist_ok=True)
        path = outdir / f"{datetime.now():%Y%m%d_%H%M%S}_{tag}.csv"
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0].keys()))
            w.writeheader(); w.writerows(self.rows)
        n = len(self.rows)
        print("\n========== 摘要 ==========")
        print(f"視窗數 {n}，近靜音 {sum(r['near_silent'] for r in self.rows)}，"
              f"空結果 {sum(r['empty_result'] for r in self.rows)}，音訊斷點 {self.gaps}")
        res_rms = np.array([r["res_rms"] for r in self.rows], dtype=float)
        print(f"16k RMS：中位數 {np.median(res_rms):.5f}（{dbfs(np.median(res_rms)):.1f} dBFS），"
              f"最大 {res_rms.max():.5f}（{dbfs(res_rms.max()):.1f} dBFS）")
        raw_rms = np.array([r["raw_rms"] for r in self.rows], dtype=float)
        if np.isfinite(raw_rms).any():
            ok = np.isfinite(raw_rms) & (res_rms > 0)
            ratio = np.median(raw_rms[ok] / res_rms[ok]) if ok.any() else float("nan")
            print(f"原始 RMS 中位數 {np.nanmedian(raw_rms):.5f}；原始/重取樣 RMS 比值中位數 {ratio:.2f}"
                  "（約 1 屬正常；高頻雜訊被 8 kHz 低通濾掉時會略大於 1）")
        for k in TARGETS:
            best = max(self.rows, key=lambda r: r[k])
            print(f"{k:12s} 最高 {best[k]:.4f}（第 {best['idx']} 窗，該窗 Top1：{best['top5'].split('; ')[0]}）")
        th = self.engine.rules.thresholds[self.mode]
        for k in TARGETS:
            low = th[k][0][1]
            hits = [r["idx"] for r in self.rows if r[k] >= low]
            print(f"{k:12s} 達 {self.mode}/{th[k][0][0]} 門檻 {low} 的窗：{hits[:30]}"
                  f"{' ...' if len(hits) > 30 else ''}")
        print(f"觸發警示 {len(self.events)} 筆：" +
              ", ".join(f"{e['label_id']}:{e['level']}" for e in self.events))
        print(f"逐窗數值已寫入 {path}（不含音訊）")


# --------------------------------------------------------------- modes
def run_offline(path: str, mode: str, outdir: Path) -> None:
    import librosa
    y, _ = librosa.load(path, sr=SAMPLE_RATE_HZ, mono=True)
    y = np.clip(y.astype(np.float32), -1.0, 1.0)
    print(f"離線：{path} 長度 {len(y)/SAMPLE_RATE_HZ:.3f}s peak={np.abs(y).max():.4f}")
    an = Analyzer(mode)
    buf = A.AudioWindowBuffer()
    for c in buf.push(y, datetime.now(UTC)):
        an.process(c)
    an.summary("offline", outdir)


def run_live(args) -> None:
    import sounddevice as sd
    idx, info, auto = A.resolve_input_device(args.device, hostapi=args.hostapi)
    print("Windows/PortAudio 預設裝置 (in, out)：", sd.default.device)
    print(f"A 將使用的輸入裝置：[{idx}] {info and info['name']} | {info and info['hostapi_name']} | "
          f"WASAPI 自動替換={auto}")
    try:
        out_dev = sd.query_devices(kind="output")
        print(f"預設輸出裝置：{out_dev['name']}（PortAudio 無法偵測 Windows 靜音，請自行確認音量）")
    except Exception as exc:
        print("查詢輸出裝置失敗：", exc)

    tap = RawTap()
    install_tap(tap, args.exclusive)
    an = Analyzer(args.mode)
    pending: deque = deque()
    cond = threading.Condition()

    def on_chunk(c):
        with cond:
            pending.append(c); cond.notify()

    cap = A.AudioCapture(device=idx, hostapi=args.hostapi, on_gap=an.on_gap,
                         on_error=lambda e: print("擷取錯誤：", e))
    cap.start(on_chunk)
    print("串流設定：", tap.stream_info, f"| A 回報 sr={cap.input_sample_rate} ch={cap.channels} "
          f"mode={cap.active_capture_mode} api={cap.active_hostapi_name} dev={cap.active_device_name}")

    player = None
    if args.play:
        import librosa
        y, sr = librosa.load(args.play, sr=None, mono=True)
        print(f"{args.delay:.1f} 秒後從預設輸出播放 {args.play}（{len(y)/sr:.1f}s）")

        def play():
            time.sleep(args.delay)
            sd.play(y.astype(np.float32), sr, device=args.output_device)
        player = threading.Thread(target=play, daemon=True); player.start()
    else:
        print(f"開始收音 {args.seconds:.0f} 秒，前 3 秒請保持安靜量背景，之後開始播放目標聲音。")

    deadline = time.monotonic() + args.seconds
    try:
        while time.monotonic() < deadline:
            with cond:
                cond.wait_for(lambda: bool(pending), timeout=0.2)
                batch = list(pending); pending.clear()
            for c in batch:
                t0 = c["captured_at"]
                pk, rms = tap.stats_between(t0, t0 + timedelta(seconds=WINDOW_SAMPLES / SAMPLE_RATE_HZ))
                an.process(c, pk, rms)
    finally:
        rel = cap.stop()
        try:
            sd.stop()
        except Exception:
            pass
        print(f"釋放：state={rel.state} overflows={cap.input_overflows} dropped={cap.dropped_blocks}")
    an.summary("live_play" if args.play else "live", Path(args.out))


def main() -> int:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true", help="列出輸入裝置")
    p.add_argument("--offline", help="離線推論音檔")
    p.add_argument("--seconds", type=float, default=25.0)
    p.add_argument("--play", help="收音同時由電腦喇叭播放此音檔")
    p.add_argument("--delay", type=float, default=3.0, help="播放前等待秒數（量背景）")
    p.add_argument("--device", type=lambda v: int(v) if v.isdigit() else v, default=None)
    p.add_argument("--output-device", type=lambda v: int(v) if v.isdigit() else v, default=None)
    p.add_argument("--hostapi", default=None)
    p.add_argument("--exclusive", action="store_true", help="WASAPI 獨佔模式")
    p.add_argument("--mode", default="general", choices=["general", "indoor", "outdoor"])
    p.add_argument("--out", default="diag_out")
    args = p.parse_args()
    if args.list:
        for d in A.list_input_devices():
            print(f"[{d['index']:>2}] {d['name']} | {d['hostapi_name']} | ch={d['max_input_channels']} "
                  f"| {int(d['default_samplerate'])} Hz{' [default]' if d['is_default'] else ''}")
        return 0
    if args.offline:
        run_offline(args.offline, args.mode, Path(args.out))
        return 0
    run_live(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
