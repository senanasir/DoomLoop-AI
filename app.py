"""
DoomLoop — Real-Time Mindful Scroll Dashboard (`app.py`)
--------------------------------------------------------
Streamlit dashboard displaying real-time dwell-time charts, Autopilot Risk Score,
10-scroll sliding window telemetry, real-session CSV data collection/calibration,
hybrid model retraining, and gentle desktop popup notifications.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from tracker import (
    MODEL_PATH,
    STATE_PATH,
    WINDOW_SIZE,
    ScrollTracker,
    score_behavior_window,
)
from train_model import (
    CSV_COLUMNS,
    REAL_DATA_PATH,
    load_real_scroll_data,
    train_and_save_model,
)

st.set_page_config(
    page_title="DoomLoop — Mindful Scroll Monitor",
    page_icon="🌀",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model_bundle() -> Optional[Dict[str, Any]]:
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_resource
def get_embedded_tracker_holder() -> Dict[str, Optional[ScrollTracker]]:
    """Holds a single in-process ScrollTracker instance across Streamlit reruns."""
    return {"tracker": None}


def send_gentle_desktop_notification(title: str, message: str) -> str:
    """
    Trigger a gentle, non-intrusive desktop notification on Windows/macOS/Linux.
    Returns the backend used (or error info) for display in the UI.
    """
    if sys.platform.startswith("win"):
        try:
            from winotify import Notification

            toast = Notification(
                app_id="DoomLoop Mindful Monitor",
                title=title,
                msg=message,
                duration="short",
            )
            toast.show()
            return "winotify"
        except Exception:
            pass

    try:
        from plyer import notification

        notification.notify(
            title=title,
            message=message,
            app_name="DoomLoop",
            timeout=6,
        )
        return "plyer"
    except Exception as exc:
        return f"in-app-only ({exc})"


def read_live_state() -> Optional[Dict[str, Any]]:
    if not STATE_PATH.exists():
        return None
    try:
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def is_external_tracker_active(state: Optional[Dict[str, Any]], embedded_active: bool) -> bool:
    if embedded_active or state is None:
        return False
    heartbeat = float(state.get("heartbeat_ts", 0.0))
    return bool(state.get("tracker_running", False)) and (time.time() - heartbeat) < 8.0


def collect_recorded_windows(
    live_state: Optional[Dict[str, Any]],
    start_ts: Optional[float],
    start_scroll_idx: int,
    end_ts: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Extract full 10-scroll sliding-window feature rows recorded during the active session."""
    if live_state is None or start_ts is None:
        return []

    cutoff_ts = end_ts if end_ts is not None else time.time()
    captured: List[Dict[str, Any]] = []
    for item in live_state.get("history", []):
        ts = float(item.get("timestamp", 0.0))
        scroll_idx = int(item.get("scroll_index", 0))
        window_fill = int(item.get("window_fill", WINDOW_SIZE))
        if ts >= start_ts and ts <= cutoff_ts and scroll_idx > start_scroll_idx and window_fill >= WINDOW_SIZE:
            captured.append(
                {
                    "scroll_index": scroll_idx,
                    "timestamp": ts,
                    "avg_dwell_time": float(item.get("avg_dwell_time", 0.0)),
                    "std_dwell_time": float(item.get("std_dwell_time", 0.0)),
                    "scroll_burst_rate": float(item.get("scroll_burst_rate", 0.0)),
                    "session_duration": float(item.get("session_duration", 0.05)),
                }
            )
    return captured


def sync_recording_buffer(live_state: Optional[Dict[str, Any]]) -> None:
    """Keep `st.session_state.recorded_rows` up to date while recording is enabled."""
    if not st.session_state.get("recording_active", False):
        return
    start_ts = st.session_state.get("rec_start_ts")
    start_idx = int(st.session_state.get("rec_start_scroll_idx", 0))
    new_rows = collect_recorded_windows(live_state, start_ts, start_idx)
    existing_keys = {
        (r["scroll_index"], r["timestamp"]) for r in st.session_state.get("recorded_rows", [])
    }
    for row in new_rows:
        key = (row["scroll_index"], row["timestamp"])
        if key not in existing_keys:
            st.session_state.recorded_rows.append(row)
            existing_keys.add(key)


def append_session_to_csv(rows: List[Dict[str, Any]], label_int: int) -> int:
    """Append recorded sliding-window feature rows to `real_scroll_data.csv`."""
    if not rows:
        return 0

    export_df = pd.DataFrame(
        [
            {
                "avg_dwell_time": round(float(r["avg_dwell_time"]), 4),
                "std_dwell_time": round(float(r["std_dwell_time"]), 4),
                "scroll_burst_rate": round(float(r["scroll_burst_rate"]), 4),
                "session_duration": round(float(r["session_duration"]), 4),
                "label": int(label_int),
            }
            for r in rows
        ],
        columns=CSV_COLUMNS,
    )

    write_header = not REAL_DATA_PATH.exists() or REAL_DATA_PATH.stat().st_size == 0
    export_df.to_csv(REAL_DATA_PATH, mode="a", header=write_header, index=False)
    return len(export_df)


def generate_simulated_session(
    bundle: Optional[Dict[str, Any]],
    profile: str,
    n_scrolls: int = 24,
) -> Dict[str, Any]:
    """Generate a realistic sequence of scroll events for interactive testing."""
    rng = np.random.default_rng(int(time.time() * 1000) % 2**31)
    now = time.time()
    history: List[Dict[str, Any]] = []
    dwell_window: List[float] = []
    dir_window: List[int] = []

    elapsed_sec = 0.0 if profile == "normal" else 420.0
    latest_pred = score_behavior_window(bundle, [], [], 0.0)

    for idx in range(1, n_scrolls + 1):
        if profile == "normal":
            dwell = float(np.clip(rng.lognormal(mean=np.log(9.5), sigma=0.55), 1.8, 32.0))
            direction = int(rng.choice([-1, 1], p=[0.75, 0.25]))
        else:
            dwell = float(np.clip(rng.lognormal(mean=np.log(1.55), sigma=0.38), 0.55, 3.3))
            direction = int(rng.choice([-1, 1], p=[0.96, 0.04]))

        elapsed_sec += dwell
        dwell_window.append(dwell)
        dir_window.append(direction)
        if len(dwell_window) > WINDOW_SIZE:
            dwell_window.pop(0)
            dir_window.pop(0)

        latest_pred = score_behavior_window(
            bundle,
            dwell_window,
            dir_window,
            elapsed_sec / 60.0,
        )
        history.append(
            {
                "timestamp": now - (n_scrolls - idx) * 2.0,
                "scroll_index": idx,
                "dwell_sec": round(dwell, 3),
                "direction": direction,
                "avg_dwell_time": latest_pred["avg_dwell_time"],
                "std_dwell_time": latest_pred["std_dwell_time"],
                "scroll_burst_rate": latest_pred["scroll_burst_rate"],
                "session_duration": latest_pred["session_duration"],
                "window_fill": latest_pred["window_fill"],
                "warming_up": latest_pred["warming_up"],
                "autopilot_risk_score": latest_pred["autopilot_risk_score"],
                "is_doomscrolling": latest_pred["is_doomscrolling"],
            }
        )

    return {
        "tracker_running": False,
        "mode": f"simulated_{profile}",
        "model_loaded": bundle is not None,
        "window_size": WINDOW_SIZE,
        "total_scrolls": n_scrolls,
        "session_duration": round(elapsed_sec / 60.0, 2),
        "current": latest_pred,
        "history": history,
    }


def risk_tier(score: float, is_doomscrolling: bool, warming_up: bool) -> tuple[str, str]:
    if warming_up:
        return "Warming Up Window", "#64748b"
    if is_doomscrolling or score >= 65.0:
        return "Doomscrolling Loop Detected", "#ef4444"
    if score >= 35.0:
        return "Drifting Toward Autopilot", "#f59e0b"
    return "Mindful Browsing", "#10b981"


def build_risk_gauge(score: float, label: str, color: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 30}},
            title={"text": f"<b>Autopilot Risk Score</b><br><span style='font-size:14px;color:{color}'>{label}</span>"},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color},
                "bgcolor": "rgba(148, 163, 184, 0.12)",
                "steps": [
                    {"range": [0, 35], "color": "rgba(16, 185, 129, 0.18)"},
                    {"range": [35, 65], "color": "rgba(245, 158, 11, 0.18)"},
                    {"range": [65, 100], "color": "rgba(239, 68, 68, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": "#ef4444", "width": 3},
                    "thickness": 0.8,
                    "value": 65,
                },
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=55, b=10))
    return fig


def build_dwell_chart(history: List[Dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(history)
    fig = go.Figure()

    if not df.empty:
        df["rolling_mean"] = df["dwell_sec"].rolling(window=WINDOW_SIZE, min_periods=1).mean()
        fig.add_trace(
            go.Scatter(
                x=df["scroll_index"],
                y=df["dwell_sec"],
                mode="lines+markers",
                name="Dwell Time (s)",
                line=dict(color="#3b82f6", width=2),
                marker=dict(
                    size=7,
                    color=[
                        "#ef4444" if d < 1.5 else ("#f59e0b" if d < 3.5 else "#10b981")
                        for d in df["dwell_sec"]
                    ],
                ),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df["scroll_index"],
                y=df["rolling_mean"],
                mode="lines",
                name="10-Scroll Rolling Mean",
                line=dict(color="#a855f7", width=2.5, dash="dot"),
            )
        )

    fig.add_hline(
        y=3.5,
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text="Rapid Scroll Zone (< 3.5s)",
        annotation_position="top right",
    )
    fig.add_hline(
        y=1.5,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text="Burst Threshold (< 1.5s)",
        annotation_position="bottom right",
    )
    fig.update_layout(
        title="Real-Time Scroll Dwell Time",
        xaxis_title="Scroll Action #",
        yaxis_title="Dwell Time (seconds)",
        height=320,
        margin=dict(l=20, r=20, t=45, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_risk_trend_chart(history: List[Dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(history)
    fig = go.Figure()
    if not df.empty:
        fig.add_trace(
            go.Scatter(
                x=df["scroll_index"],
                y=df["autopilot_risk_score"],
                mode="lines+markers",
                fill="tozeroy",
                name="Autopilot Risk Score",
                line=dict(color="#ef4444", width=2.5),
                fillcolor="rgba(239, 68, 68, 0.14)",
            )
        )
    fig.add_hline(
        y=65,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text="Doomscroll Alert Threshold (65)",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Autopilot Risk Score Trajectory",
        xaxis_title="Scroll Action #",
        yaxis_title="Risk Score (0 - 100)",
        yaxis=dict(range=[0, 105]),
        height=320,
        margin=dict(l=20, r=20, t=45, b=30),
    )
    return fig


# --- Session State Initialization ---
if "last_popup_ts" not in st.session_state:
    st.session_state.last_popup_ts = 0.0
if "nudge_log" not in st.session_state:
    st.session_state.nudge_log = []
if "simulated_state" not in st.session_state:
    st.session_state.simulated_state = None
if "data_source" not in st.session_state:
    st.session_state.data_source = "Live Tracker"
if "recording_active" not in st.session_state:
    st.session_state.recording_active = False
if "rec_start_ts" not in st.session_state:
    st.session_state.rec_start_ts = None
if "rec_start_scroll_idx" not in st.session_state:
    st.session_state.rec_start_scroll_idx = 0
if "recorded_rows" not in st.session_state:
    st.session_state.recorded_rows = []
if "last_retrain_metrics" not in st.session_state:
    st.session_state.last_retrain_metrics = None

bundle = load_model_bundle()
tracker_holder = get_embedded_tracker_holder()
embedded_tracker = tracker_holder["tracker"]
embedded_running = embedded_tracker is not None and embedded_tracker.is_running()

# --- Sidebar Controls ---
with st.sidebar:
    st.title("🌀 DoomLoop Controls")
    st.caption("Privacy-first ML scroll monitor. Zero text, keystrokes, or URLs logged.")

    if bundle is None:
        st.error("Model `model.joblib` not found. Run `python train_model.py` first.")

    st.divider()
    st.subheader("Telemetry Source")
    data_source = st.radio(
        "Choose input source",
        options=["Live Tracker", "Simulation Mode"],
        index=0 if st.session_state.data_source == "Live Tracker" else 1,
    )
    st.session_state.data_source = data_source

    live_state_preview = read_live_state()
    ext_active = is_external_tracker_active(live_state_preview, embedded_running)

    if data_source == "Live Tracker":
        if ext_active:
            st.success(f"External `tracker.py` active (PID {live_state_preview.get('pid')})")
        elif embedded_running:
            st.success("Built-in live `pynput` tracker is running.")
            if st.button("Stop Live Tracker", use_container_width=True):
                embedded_tracker.stop()
                tracker_holder["tracker"] = None
                st.rerun()
        else:
            st.info("Tracker is idle. Start it here or run `python tracker.py` in a terminal.")
            if st.button("Start Live Tracker", type="primary", use_container_width=True):
                new_tracker = ScrollTracker()
                new_tracker.start()
                tracker_holder["tracker"] = new_tracker
                st.rerun()

        auto_refresh = st.checkbox("Auto-refresh live charts (1.5s)", value=True)
    else:
        auto_refresh = False
        col_sim1, col_sim2 = st.columns(2)
        with col_sim1:
            if st.button("Normal Browsing", use_container_width=True):
                st.session_state.simulated_state = generate_simulated_session(bundle, "normal")
        with col_sim2:
            if st.button("Doomscroll Loop", type="primary", use_container_width=True):
                st.session_state.simulated_state = generate_simulated_session(bundle, "doomscroll")

        if st.session_state.simulated_state is None:
            st.session_state.simulated_state = generate_simulated_session(bundle, "normal")

    # --- Data Collection & Calibration Section ---
    st.divider()
    st.subheader("Data Collection & Calibration")

    rec_toggle = st.toggle(
        "Start Recording Session",
        value=st.session_state.recording_active,
        help="Capture real 10-scroll sliding windows from your live mouse/trackpad scrolling.",
    )

    if rec_toggle and not st.session_state.recording_active:
        st.session_state.recording_active = True
        st.session_state.rec_start_ts = time.time()
        st.session_state.rec_start_scroll_idx = (
            int(live_state_preview.get("total_scrolls", 0)) if live_state_preview else 0
        )
        st.session_state.recorded_rows = []
        # Auto-start embedded pynput listener if neither external nor embedded tracker is active
        if not ext_active and not embedded_running:
            new_tracker = ScrollTracker()
            new_tracker.start()
            tracker_holder["tracker"] = new_tracker
        st.rerun()
    elif not rec_toggle and st.session_state.recording_active:
        sync_recording_buffer(live_state_preview)
        st.session_state.recording_active = False
        st.rerun()

    sync_recording_buffer(live_state_preview)

    session_label_choice = st.radio(
        "Label current session as",
        options=["Normal Browsing (0)", "Doomscrolling Loop (1)"],
    )
    selected_label = 0 if session_label_choice.endswith("(0)") else 1

    buffered_count = len(st.session_state.recorded_rows)
    if st.session_state.recording_active:
        st.info(f"🔴 Recording live windows... **{buffered_count}** full 10-scroll windows captured.")
    elif buffered_count > 0:
        st.caption(f"Ready to save **{buffered_count}** recorded 10-scroll windows.")

    if st.button("Save Session to CSV", use_container_width=True):
        sync_recording_buffer(read_live_state())
        rows_to_save = st.session_state.recorded_rows
        if not rows_to_save:
            st.warning(
                "No full 10-scroll windows recorded yet. Toggle **Start Recording Session** ON "
                "and scroll at least 10 times first."
            )
        else:
            saved_n = append_session_to_csv(rows_to_save, selected_label)
            st.session_state.recorded_rows = []
            if st.session_state.recording_active:
                latest = read_live_state()
                st.session_state.rec_start_ts = time.time()
                st.session_state.rec_start_scroll_idx = (
                    int(latest.get("total_scrolls", 0)) if latest else 0
                )
            st.success(
                f"Appended **{saved_n}** rows (label `{selected_label}`) to `real_scroll_data.csv`."
            )

    existing_real_df = load_real_scroll_data(REAL_DATA_PATH)
    st.caption(f"`real_scroll_data.csv`: **{len(existing_real_df)}** saved real rows.")

    if st.button("Retrain Model with Real Data", type="primary", use_container_width=True):
        with st.spinner("Retraining RandomForest + IsolationForest on hybrid data..."):
            _, new_metrics = train_and_save_model(
                model_path=MODEL_PATH,
                real_data_path=REAL_DATA_PATH,
                use_real_data=True,
            )
            load_model_bundle.clear()
            bundle = load_model_bundle()
            if tracker_holder["tracker"] is not None:
                tracker_holder["tracker"].reload_model()
            st.session_state.last_retrain_metrics = new_metrics

    if st.session_state.last_retrain_metrics is not None:
        m = st.session_state.last_retrain_metrics
        st.success(
            f"Updated `model.joblib` ({m['training_mode']})\n\n"
            f"- **Accuracy:** {m['rf_accuracy']:.2%}\n"
            f"- **Total Rows:** {m['total_rows']} "
            f"({m['real_rows']} real @ {m['real_sample_weight']}x + {m['synthetic_rows']} synthetic)"
        )

    st.divider()
    st.subheader("Gentle Intervention")
    notify_enabled = st.checkbox("Enable desktop popup nudges", value=True)
    cooldown_sec = st.slider("Notification cooldown (sec)", min_value=15, max_value=300, value=60, step=15)

    if st.button("Test Gentle Popup", use_container_width=True):
        backend = send_gentle_desktop_notification(
            "DoomLoop — Gentle Check-In 🌿",
            "Taking a quick breath helps break autopilot scrolling. Stretch or blink slowly!",
        )
        st.toast("Gentle check-in popup sent!", icon="🌿")
        st.caption(f"Popup dispatched via `{backend}`.")


def render_dashboard() -> None:
    st.title("🌀 DoomLoop — Mindful Scroll Monitor")
    st.caption(
        "Detects rapid dopamine-seeking short-video scrolling using a 10-scroll sliding window "
        "(RandomForest + IsolationForest) without reading any screen content."
    )

    if st.session_state.data_source == "Simulation Mode":
        state = st.session_state.simulated_state
    else:
        state = read_live_state()
        sync_recording_buffer(state)

    if state is None:
        st.info(
            "Waiting for scroll telemetry. Click **Start Live Tracker** in the sidebar "
            "(or run `python tracker.py`), or switch to **Simulation Mode** to test immediately."
        )
        return

    current = state.get("current", {})
    history = state.get("history", [])
    risk_score = float(current.get("autopilot_risk_score", 0.0))
    is_doom = bool(current.get("is_doomscrolling", False))
    warming_up = bool(current.get("warming_up", True))
    avg_dwell = float(current.get("avg_dwell_time", 0.0))
    burst_rate = float(current.get("scroll_burst_rate", 0.0))
    session_min = float(current.get("session_duration", state.get("session_duration", 0.0)))
    window_fill = int(current.get("window_fill", 0))

    tier_label, tier_color = risk_tier(risk_score, is_doom, warming_up)

    # Trigger gentle desktop popup notification when doomscrolling loop is predicted
    now_ts = time.time()
    if is_doom and notify_enabled and (now_ts - st.session_state.last_popup_ts) >= cooldown_sec:
        st.session_state.last_popup_ts = now_ts
        msg = (
            f"Autopilot Risk Score reached {risk_score:.0f}/100 "
            f"(avg dwell {avg_dwell:.1f}s over {session_min:.1f} min). "
            "Want to pause, look away for 20s, or switch tasks?"
        )
        backend = send_gentle_desktop_notification("DoomLoop — Gentle Pause Reminder 🌿", msg)
        st.session_state.nudge_log.insert(
            0,
            {
                "time": datetime.now().strftime("%H:%M:%S"),
                "risk": risk_score,
                "avg_dwell_time": avg_dwell,
                "backend": backend,
            },
        )
        st.toast("Gentle desktop reminder triggered — take a breath 🌿", icon="🌿")

    if is_doom:
        st.warning(
            f"**Gentle Check-In 🌿:** DoomLoop detected a rapid dopamine-seeking scroll pattern "
            f"(Autopilot Risk Score **{risk_score:.1f}/100**, avg dwell **{avg_dwell:.2f}s**). "
            "Consider pausing for a deep breath or standing up for a moment."
        )

    # Top row: Gauge + KPI Metrics
    gauge_col, kpi_col = st.columns([1.2, 1.8])
    with gauge_col:
        st.plotly_chart(build_risk_gauge(risk_score, tier_label, tier_color), use_container_width=True)

    with kpi_col:
        k1, k2 = st.columns(2)
        k1.metric(
            "Avg Dwell Time (10-Scroll Window)",
            f"{avg_dwell:.2f} s",
            delta="Rapid" if (not warming_up and avg_dwell < 3.5) else "Steady",
            delta_color="inverse" if (not warming_up and avg_dwell < 3.5) else "normal",
        )
        k2.metric(
            "Scroll Burst Rate (<1.5s)",
            f"{burst_rate:.1f} / min",
            delta=f"{current.get('scrolls_per_min', 0.0):.1f} scrolls/min",
        )

        k3, k4 = st.columns(2)
        k3.metric("Continuous Session Duration", f"{session_min:.1f} min")
        k4.metric(
            "Sliding Window Fill",
            f"{window_fill} / {WINDOW_SIZE}",
            delta=f"Total scrolls: {state.get('total_scrolls', 0)}",
        )

        st.progress(min(max(risk_score / 100.0, 0.0), 1.0), text=f"Autopilot Risk Level: {tier_label}")

    # Charts row
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_dwell_chart(history), use_container_width=True)
    with c2:
        st.plotly_chart(build_risk_trend_chart(history), use_container_width=True)

    # Details & Model Diagnostics
    with st.expander("ML Window Features & Nudge Log", expanded=False):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Current 10-Scroll Window Vector**")
            st.json(
                {
                    "rf_doomscroll_probability": current.get("rf_prob", 0.0),
                    "isolation_forest_anomaly_risk": current.get("iso_risk", 0.0),
                    "avg_dwell_time": current.get("avg_dwell_time", 0.0),
                    "std_dwell_time": current.get("std_dwell_time", 0.0),
                    "scroll_burst_rate": current.get("scroll_burst_rate", 0.0),
                    "session_duration": current.get("session_duration", 0.0),
                }
            )
        with col_b:
            st.markdown("**Recent Gentle Desktop Nudges**")
            if st.session_state.nudge_log:
                st.dataframe(pd.DataFrame(st.session_state.nudge_log[:10]), use_container_width=True)
            else:
                st.caption("No gentle reminders triggered yet this session.")


if st.session_state.data_source == "Live Tracker" and auto_refresh:
    @st.fragment(run_every=1.5)
    def live_fragment() -> None:
        render_dashboard()

    live_fragment()
else:
    render_dashboard()
