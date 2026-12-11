"""
DoomLoop — Privacy-First Behavioral Scroll Tracker (`tracker.py`)
----------------------------------------------------------------
Uses `pynput` to silently monitor mouse/trackpad scroll intervals (dwell time),
scroll burst rate, and continuous session duration inside a 10-scroll sliding
window, running live ML inference with `model.joblib`.

Strict Privacy Guarantee:
- NO keystrokes, NO text, NO URLs, NO window titles, and NO screen coordinates
  are ever read, stored, or logged.
- Only anonymous timing intervals (seconds) and scroll direction (+1/-1) are
  processed in memory and summarized to `doomloop_state.json`.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from pynput import mouse

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
STATE_PATH = BASE_DIR / "doomloop_state.json"

WINDOW_SIZE = 10
DEFAULT_DEBOUNCE_SEC = 0.30
DEFAULT_IDLE_RESET_SEC = 120.0
MAX_HISTORY_POINTS = 1000


def score_behavior_window(
    bundle: Optional[Dict[str, Any]],
    dwell_intervals: List[float],
    directions: List[int],
    session_duration_min: float,
) -> Dict[str, Any]:
    """
    Compute 10-scroll sliding window features and evaluate the ML model bundle.
    Works for both live `ScrollTracker` events and simulated/replay sessions.
    """
    if not dwell_intervals:
        return {
            "avg_dwell_time": 0.0,
            "std_dwell_time": 0.0,
            "scroll_burst_rate": 0.0,
            "session_duration": round(session_duration_min, 3),
            "median_dwell_sec": 0.0,
            "short_dwell_ratio": 0.0,
            "scrolls_per_min": 0.0,
            "downward_ratio": 1.0,
            "rf_prob": 0.0,
            "iso_risk": 0.0,
            "autopilot_risk_score": 0.0,
            "is_doomscrolling": False,
            "window_fill": 0,
            "warming_up": True,
        }

    intervals = np.asarray(dwell_intervals, dtype=float)
    dirs = np.asarray(directions, dtype=float) if directions else np.full(len(intervals), -1.0)

    window_span_sec = float(np.sum(intervals))
    window_span_min = max(window_span_sec / 60.0, 1e-3)
    burst_count = int(np.sum(intervals < 1.5))
    short_count = int(np.sum(intervals < 3.5))

    model_features: Dict[str, float] = {
        "avg_dwell_time": float(np.mean(intervals)),
        "std_dwell_time": float(np.std(intervals)),
        "scroll_burst_rate": float(burst_count / window_span_min),
        "session_duration": float(max(0.05, session_duration_min)),
    }

    diagnostics: Dict[str, float] = {
        "median_dwell_sec": float(np.median(intervals)),
        "short_dwell_ratio": float(short_count / len(intervals)),
        "scrolls_per_min": float(len(intervals) / window_span_min),
        "downward_ratio": float(np.mean(dirs < 0)),
    }

    window_fill = len(intervals)
    warming_up = window_fill < WINDOW_SIZE

    if bundle is None or window_fill < 3:
        return {
            **{k: round(v, 4) for k, v in model_features.items()},
            **{k: round(v, 4) for k, v in diagnostics.items()},
            "rf_prob": 0.0,
            "iso_risk": 0.0,
            "autopilot_risk_score": 0.0,
            "is_doomscrolling": False,
            "window_fill": window_fill,
            "warming_up": True,
        }

    feature_cols: List[str] = bundle["feature_columns"]
    X_df = pd.DataFrame([[model_features[col] for col in feature_cols]], columns=feature_cols)

    rf_model = bundle["rf_model"]
    iso_model = bundle["iso_model"]
    iso_scaler = bundle["iso_scaler"]
    iso_lower = float(bundle["iso_lower"])
    iso_upper = float(bundle["iso_upper"])
    risk_threshold = float(bundle.get("risk_threshold", 65.0))
    rf_prob_threshold = float(bundle.get("rf_prob_threshold", 0.60))

    rf_prob = float(rf_model.predict_proba(X_df)[0][1])

    X_scaled = iso_scaler.transform(X_df)
    iso_decision = float(iso_model.decision_function(X_scaled)[0])
    iso_risk = float(np.clip((iso_upper - iso_decision) / max(iso_upper - iso_lower, 1e-6), 0.0, 1.0))

    autopilot_risk_score = float(np.clip((0.75 * rf_prob + 0.25 * iso_risk) * 100.0, 0.0, 100.0))

    # Only declare an active doomscrolling loop once the full 10-scroll sliding window is populated
    is_doomscrolling = (not warming_up) and (
        rf_prob >= rf_prob_threshold or autopilot_risk_score >= risk_threshold
    )

    return {
        **{k: round(v, 4) for k, v in model_features.items()},
        **{k: round(v, 4) for k, v in diagnostics.items()},
        "rf_prob": round(rf_prob, 4),
        "iso_risk": round(iso_risk, 4),
        "autopilot_risk_score": round(autopilot_risk_score, 1),
        "is_doomscrolling": bool(is_doomscrolling),
        "window_fill": window_fill,
        "warming_up": warming_up,
    }


def write_state_atomic(state: Dict[str, Any], state_path: Path = STATE_PATH) -> None:
    """Atomically persist anonymized telemetry state for the Streamlit dashboard."""
    tmp_path = state_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp_path, state_path)


class ScrollTracker:
    """Silent mouse-scroll behavior tracker using a 10-scroll sliding window."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        state_path: Path = STATE_PATH,
        debounce_sec: float = DEFAULT_DEBOUNCE_SEC,
        idle_reset_sec: float = DEFAULT_IDLE_RESET_SEC,
    ) -> None:
        self.model_path = Path(model_path)
        self.state_path = Path(state_path)
        self.debounce_sec = debounce_sec
        self.idle_reset_sec = idle_reset_sec

        self.bundle: Optional[Dict[str, Any]] = self._load_model()
        self._lock = threading.Lock()
        self._listener: Optional[mouse.Listener] = None
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Behavioral state (timestamps & intervals only — zero PII/text)
        self.session_start_ts: Optional[float] = None
        self.last_raw_scroll_ts: Optional[float] = None
        self.last_gesture_ts: Optional[float] = None
        self.total_scrolls: int = 0
        self.dwell_window: Deque[float] = deque(maxlen=WINDOW_SIZE)
        self.dir_window: Deque[int] = deque(maxlen=WINDOW_SIZE)
        self.history: Deque[Dict[str, Any]] = deque(maxlen=MAX_HISTORY_POINTS)

        self.latest_prediction: Dict[str, Any] = score_behavior_window(
            self.bundle, [], [], 0.0
        )

    def _load_model(self) -> Optional[Dict[str, Any]]:
        if not self.model_path.exists():
            print(
                f"[DoomLoop] Warning: Model file not found at {self.model_path}. "
                "Run `python train_model.py` first."
            )
            return None
        return joblib.load(self.model_path)

    def reload_model(self) -> bool:
        """Hot-reload `model.joblib` after retraining."""
        loaded = self._load_model()
        with self._lock:
            self.bundle = loaded
            if len(self.dwell_window) > 0 and self.session_start_ts is not None:
                session_min = (time.time() - self.session_start_ts) / 60.0
                self.latest_prediction = score_behavior_window(
                    self.bundle,
                    list(self.dwell_window),
                    list(self.dir_window),
                    session_min,
                )
        return loaded is not None

    def _reset_session(self, now_ts: float) -> None:
        self.session_start_ts = now_ts
        self.last_gesture_ts = now_ts
        self.dwell_window.clear()
        self.dir_window.clear()

    def _on_scroll(self, _x: int, _y: int, _dx: int, dy: int) -> None:
        """
        pynput scroll callback. Intentionally ignores cursor coordinates (_x, _y)
        and logs only timing and vertical scroll sign (dy > 0 vs dy < 0).
        """
        if dy == 0:
            return

        now_ts = time.time()
        direction = -1 if dy < 0 else 1

        with self._lock:
            # Coalesce multi-tick trackpad/wheel bursts belonging to one physical swipe
            if (
                self.last_raw_scroll_ts is not None
                and (now_ts - self.last_raw_scroll_ts) < self.debounce_sec
            ):
                self.last_raw_scroll_ts = now_ts
                return

            self.last_raw_scroll_ts = now_ts

            # Start new session or reset after idle pause
            if (
                self.session_start_ts is None
                or self.last_gesture_ts is None
                or (now_ts - self.last_gesture_ts) > self.idle_reset_sec
            ):
                self._reset_session(now_ts)
                self.total_scrolls += 1
                self._persist_locked(now_ts)
                return

            dwell_sec = max(0.1, now_ts - self.last_gesture_ts)
            self.last_gesture_ts = now_ts
            self.total_scrolls += 1

            self.dwell_window.append(dwell_sec)
            self.dir_window.append(direction)

            session_duration_min = (now_ts - self.session_start_ts) / 60.0
            prediction = score_behavior_window(
                self.bundle,
                list(self.dwell_window),
                list(self.dir_window),
                session_duration_min,
            )
            self.latest_prediction = prediction

            self.history.append(
                {
                    "timestamp": now_ts,
                    "scroll_index": self.total_scrolls,
                    "dwell_sec": round(dwell_sec, 3),
                    "direction": direction,
                    "avg_dwell_time": prediction["avg_dwell_time"],
                    "std_dwell_time": prediction["std_dwell_time"],
                    "scroll_burst_rate": prediction["scroll_burst_rate"],
                    "session_duration": prediction["session_duration"],
                    "window_fill": prediction["window_fill"],
                    "warming_up": prediction["warming_up"],
                    "autopilot_risk_score": prediction["autopilot_risk_score"],
                    "is_doomscrolling": prediction["is_doomscrolling"],
                }
            )
            self._persist_locked(now_ts)

    def _build_state_locked(self, now_ts: float, running: bool) -> Dict[str, Any]:
        session_min = (
            (now_ts - self.session_start_ts) / 60.0
            if self.session_start_ts is not None
            else 0.0
        )
        return {
            "tracker_running": running,
            "pid": os.getpid(),
            "heartbeat_ts": now_ts,
            "mode": "live",
            "model_loaded": self.bundle is not None,
            "window_size": WINDOW_SIZE,
            "total_scrolls": self.total_scrolls,
            "session_duration": round(session_min, 3),
            "current": self.latest_prediction,
            "history": list(self.history),
        }

    def _persist_locked(self, now_ts: float, running: bool = True) -> None:
        state = self._build_state_locked(now_ts, running=running)
        write_state_atomic(state, self.state_path)

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(2.0):
            now_ts = time.time()
            with self._lock:
                # Reset stale session visually if user has been idle past threshold
                if (
                    self.last_gesture_ts is not None
                    and (now_ts - self.last_gesture_ts) > self.idle_reset_sec
                    and len(self.dwell_window) > 0
                ):
                    self.dwell_window.clear()
                    self.dir_window.clear()
                    self.session_start_ts = None
                    self.last_gesture_ts = None
                    self.latest_prediction = score_behavior_window(self.bundle, [], [], 0.0)
                self._persist_locked(now_ts, running=True)

    def start(self) -> None:
        """Start background mouse scroll listener and heartbeat writer."""
        if self._listener is not None:
            return
        self._stop_event.clear()
        with self._lock:
            self._persist_locked(time.time(), running=True)

        self._listener = mouse.Listener(on_scroll=self._on_scroll)
        self._listener.start()

        self._heartbeat_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._heartbeat_thread.start()

    def stop(self) -> None:
        """Stop the scroll listener cleanly and mark tracker offline."""
        self._stop_event.set()
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=1.5)
            self._heartbeat_thread = None
        with self._lock:
            self._persist_locked(time.time(), running=False)

    def is_running(self) -> bool:
        return self._listener is not None and self._listener.running


def main() -> None:
    tracker = ScrollTracker()
    tracker.start()

    print("[DoomLoop] Privacy-safe scroll tracker started (10-scroll sliding window).")
    print(f"[DoomLoop] Writing anonymous behavioral telemetry to: {STATE_PATH}")
    print("[DoomLoop] Press Ctrl+C to stop.\n")

    def _handle_sig(_signum: int, _frame: Any) -> None:
        tracker.stop()
        print("\n[DoomLoop] Tracker stopped.")
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    last_printed_scroll = -1
    try:
        while tracker.is_running():
            time.sleep(1.0)
            with tracker._lock:
                if tracker.total_scrolls != last_printed_scroll and tracker.total_scrolls > 0:
                    last_printed_scroll = tracker.total_scrolls
                    cur = tracker.latest_prediction
                    status = "DOOMSCROLL LOOP" if cur["is_doomscrolling"] else (
                        f"Warming up ({cur['window_fill']}/{WINDOW_SIZE})"
                        if cur["warming_up"]
                        else "Normal Browsing"
                    )
                    print(
                        f"[Scroll #{tracker.total_scrolls:>4}] "
                        f"Avg Dwell: {cur['avg_dwell_time']:>5.2f}s | "
                        f"Burst Rate: {cur['scroll_burst_rate']:>5.1f}/min | "
                        f"Risk: {cur['autopilot_risk_score']:>5.1f}/100 | {status}"
                    )
    except KeyboardInterrupt:
        pass
    finally:
        tracker.stop()
        print("[DoomLoop] Tracker stopped.")


if __name__ == "__main__":
    main()
