# DoomLoop: Real-Time Dopamine-Seeking & Autopilot Scroll Detector

**Samsung Innovation Campus (SIC) AI 18th Term Capstone Project**  
*Theme: Digital Addiction & Behavioral Wellbeing (in collaboration with UNDP Türkiye & Yeşilay)*

DoomLoop is a privacy-first desktop machine learning application designed to detect mindless, rapid short-video scrolling ("doomscrolling") and autopilot content consumption in real time. Instead of enforcing restrictive app blocks, DoomLoop acts as a **Human-in-the-Loop behavioral nudge**, alerting users when their scrolling rhythm shifts from intentional reading to mechanical dopamine-seeking.

---

## Key Features

- **Privacy-First Architecture:** Captures strictly scroll event timestamps (`pynput`). Zero text, keystrokes, screenshots, or URLs are ever logged or transmitted.
- **Hybrid Machine Learning Pipeline:** Combines **Random Forest** classification and **Isolation Forest** anomaly detection over a 10-scroll sliding window.
- **Personal Baseline Calibration:** Includes an interactive **Data Collection & Calibration** module allowing users to record labeled real-world sessions (`Normal Browsing` vs. `Doomscrolling Loop`) into `real_scroll_data.csv` and retrain the model on their personal behavior.
- **Non-Coercive Nudge Alerts:** Triggers gentle desktop notifications when the **Autopilot Risk Score** crosses the threshold (`65 / 100`), leaving full decision control to the user.

---

## Dashboard Metrics & Telemetry

The Streamlit interface monitors four core behavioral metrics calculated continuously across a **10-scroll sliding window**:

| Metric | Description | Behavioral Thresholds |
| :--- | :--- | :--- |
| **Autopilot Risk Score (0–100)** | Ensemble ML probability indicating mechanical, low-attention scrolling. | `< 40`: Intentional / Calm<br>`40–64`: Drifting Toward Autopilot<br>`≥ 65`: Doomscroll Alert Threshold |
| **Avg Dwell Time (s)** | Mean pause duration between consecutive scroll actions over the last 10 events. | `> 3.5s`: Normal Reading / Viewing<br>`1.5s–3.5s`: Rapid Scroll Zone<br>`< 1.5s`: Burst / Skipping Loop |
| **Scroll Burst Rate (/ min)** | Frequency of rapid scroll actions occurring under the 1.5-second dwell threshold per minute. | Measures compulsive skipping velocity. |
| **Continuous Session Duration** | Active uninterrupted screen session length in minutes. | Tracks sustained fatigue and ego depletion. |

---

## System Architecture

```text
DoomLoop/
├── app.py                  # Streamlit live telemetry dashboard, charts & calibration UI
├── tracker.py              # Privacy-safe background scroll listener (10-scroll sliding window)
├── train_model.py          # Synthetic + real-world hybrid ML training pipeline
├── model.joblib            # Trained RandomForest + IsolationForest ensemble artifact
├── real_scroll_data.csv    # User-recorded labeled behavioral session logs
└── requirements.txt        # Python dependencies