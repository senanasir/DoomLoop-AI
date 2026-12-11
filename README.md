# DoomLoop: Real-Time Dopamine-Seeking & Autopilot Scroll Detector

**Samsung Innovation Campus (SIC) AI 18th Term Capstone Project**  
*Theme: Digital Addiction & Behavioral Wellbeing (in collaboration with UNDP Türkiye & Yeşilay)*

---

## Overview

**DoomLoop** is a privacy-first, locally executed machine learning application designed to detect mindless, rapid short-video scrolling ("doomscrolling") and autopilot content consumption in real time. 

Unlike traditional screen-time blockers that rely on rigid, punitive restrictions, DoomLoop adopts a **Human-in-the-Loop behavioral nudge** approach. It continuously analyzes micro-behavioral scrolling rhythms to distinguish intentional reading/viewing from mechanical dopamine-seeking loops, delivering non-coercive alerts at the exact moment a user drifts into autopilot mode.

---

## Core Features

- **Strict Privacy-by-Design:** Listens exclusively to operating-system scroll event timestamps via `pynput`. Zero keystrokes, text, screen captures, browser history, or URLs are ever read, stored, or transmitted.
- **Ensemble Machine Learning Detection:** Evaluates behavioral features over a **10-scroll sliding window** using a hybrid **Random Forest** classifier and **Isolation Forest** anomaly detector.
- **Interactive Personal Baseline Calibration:** Built-in **Data Collection & Calibration** module allows users to record labeled real-world sessions (`Normal Browsing [0]` vs. `Doomscrolling Loop [1]`) into `real_scroll_data.csv` and retrain the model on their personal scrolling dynamics.
- **Live Telemetry & Nudge Alerts:** Real-time Streamlit dashboard visualizes dwell-time decay and risk score trajectories, triggering gentle desktop notifications when the **Autopilot Risk Score** crosses the `65 / 100` threshold.

---

## Behavioral Features & Dashboard Metrics

The model extracts four engineered features across every **10-scroll sliding window** and maps them onto the live dashboard:

- **Autopilot Risk Score (`0 – 100`):** Ensemble model confidence indicating mechanical, low-attention scrolling.
  - `0 – 39`: Intentional / Calm Engagement
  - `40 – 64`: Drifting Toward Autopilot
  - `65 – 100`: Doomscroll Alert Threshold (Triggers Nudge)
- **Avg Dwell Time (`seconds`):** Mean pause duration between consecutive scroll events over the last 10 actions.
  - `> 3.5s`: Normal Reading / Viewing Zone
  - `1.5s – 3.5s`: Rapid Scroll Zone
  - `< 1.5s`: Compulsive Burst / Skipping Loop
- **Scroll Burst Rate (`bursts / min`):** Frequency of rapid scroll transitions occurring below the `1.5s` dwell threshold per minute.
- **Continuous Session Duration (`minutes`):** Uninterrupted active screen time, capturing cumulative cognitive fatigue and ego depletion.

---

## Project Structure

- `app.py` — Streamlit real-time telemetry dashboard, interactive charts, and session calibration UI
- `tracker.py` — Lightweight, privacy-safe background scroll listener (`pynput`) computing sliding-window features
- `train_model.py` — Hybrid ML training pipeline combining baseline behavioral distributions with user-recorded CSV logs
- `model.joblib` — Serialized ensemble model artifact (`RandomForest` + `IsolationForest`)
- `real_scroll_data.csv` — User-recorded labeled behavioral dataset for personal calibration
- `requirements.txt` — Python package dependencies

---

## Getting Started

### 1. Prerequisites & Installation
Clone the repository and install the required Python libraries:

    git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
    cd YOUR_REPO_NAME
    pip install -r requirements.txt

### 2. Train the Baseline Model
Generate the initial trained model artifact (`model.joblib`):

    python train_model.py

### 3. Run the Application
Launch the Streamlit dashboard:

    streamlit run app.py

Open `http://localhost:8501` in your browser, click **Start Live Tracker** in the left sidebar, and monitor your scrolling rhythm in real time.

---

## Ethical Considerations & Alignment

Developed in alignment with **UN Sustainable Development Goal 3 (Good Health and Well-Being)** and **Yeşilay's Digital Addiction Prevention** principles, DoomLoop ensures full user autonomy: nothing is blocked, all inference runs locally on the user's machine, and personal calibration data never leaves the local filesystem.