# Cheating Tracking and Alert System

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/Ultralytics-YOLO11m-purple?logo=ultralytics)
![Tkinter](https://img.shields.io/badge/GUI-CustomTkinter-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?logo=Kaggle&logoColor=white)

## Overview
This project builds a desktop AI system that tracks students during exams, detects suspicious cheating behavior in real time, visually flags suspected students, captures evidence, and logs incidents to a database — delivered as a Tkinter desktop application.

## 🔗 Quick Links
- **Kaggle Notebook (Code & Training):** [ai-cheating-app](https://www.kaggle.com/code/abdelhameednasr/ai-cheating-app)
- **Trained Model Weights (YOLO11m):** [cheating-detector-trained-model-yolo11m](https://www.kaggle.com/models/abdelhameednasr/cheating-detector-trained-model-yolo11m)

## Objective
Build a desktop AI system that tracks students during exams, detects cheating behavior, changes the suspected student's bounding box color, captures a screenshot, saves the incident data in a database, and sends an alert through a desktop application.

## Dataset
- **Source:** merged from six Roboflow datasets (multiple public "exam cheating" projects), unified into a single binary classification scheme.
- **Original classes across sources (examples):** `Looking around`, `No cheating`, `Phone use`, `students_cheating`, `students_not_cheating`, etc.
- **Design decision:** rather than reconciling many inconsistent behavior-level taxonomies across sources (which would require extensive manual class mapping and risked label noise), all sources were remapped to a **binary scheme**: `cheating` (0) vs. `no_cheating` (1). Every "no cheating"-type label (any casing/spacing variant) was mapped to `no_cheating`; every other class was mapped to `cheating`.
- **Merged dataset size:**

| Split | Images | Labels |
|---|---|---|
| Train | 13,401 | 13,401 |
| Valid | 3,284 | 3,284 |
| Test | 1,644 | 1,644 |
| **Total** | **18,329** | **18,329** |

- **Class balance (train, instance-level):** cheating = 20,670, no_cheating = 14,204 (~59/41 split — mild imbalance, no special handling required).

## Methodology
1. **Detection model:** YOLO11m, trained on the merged binary dataset.
2. **Optimizer:** Adam / AdamW (via Ultralytics `optimizer='auto'`, which selects AdamW with an automatically tuned learning rate).
3. **Training setup:** initially attempted dual-GPU training with RAM caching; this caused out-of-memory crashes because each GPU process under Distributed Data Parallel independently caches the full dataset, doubling memory demand on a dataset of this size. Resolved by switching to single-GPU training with RAM caching and auto-batch sizing, which proved both stable and, in practice, faster than the dual-GPU + disk-cache alternative (disk I/O contention across concurrent workers was the actual bottleneck).
4. **Result:** mAP50 ≈ 0.838 after ~98 epochs (training continued to show marginal gains without a hard plateau, so training was manually stopped once gains became negligible epoch-over-epoch).

### Tracking
- **Method:** ByteTrack (built into Ultralytics `model.track()`), assigning a persistent `track_id` to each detected student across video frames.
- **Purpose:** distinguishes momentary/noisy single-frame detections from sustained suspicious behavior.

### Cheating decision logic
- A rolling history of recent detections (e.g. last ~20 frames) is kept per `track_id`.
- A student is flagged **red** (cheating alert) only if a suspicious class appears in a majority of recent frames (e.g. ≥60%) — avoiding false alerts from a single momentary glance.
- Otherwise, the student remains **green** (normal).
- The specific alert type (e.g. "Phone use", "Looking around") is drawn directly from the detected class, giving descriptive alert messages rather than a generic "cheating detected."

### Alerting & persistence
- On a red transition, the system:
  1. Captures a screenshot of the frame.
  2. Saves the screenshot locally (e.g. `alerts/screenshots/`).
  3. Logs an alert record (timestamp, behavior type, confidence score, screenshot path) to the database.
- **Alert history:** all past incidents are retrievable for later review.
- **Notifications:** immediate on-screen alert when cheating is detected (e.g. "Cheating Alert Detected — Behavior: Phone detected — Time: 10:35 AM").

## Visualizations


### Sample labeled training images
![alt text](screenshots/6bfe0fff-536b-44a8-98e8-9fed26d8b640.png)

### Training curves (mAP/precision/recall over epochs)
<img src="screenshots/BoxPR_curve.png" width="400"> <img src="screenshots/BoxR_curve.png" width="400"> <img src="screenshots/BoxF1_curve.png" width="400"> <img src="screenshots/BoxP_curve.png" width="400">

### Confusion matrix
![alt text](screenshots/38b7a83e-6085-4389-9edc-ef9f761f896e.png)

### Live detection with tracking — green vs. red bounding boxes
![alt text](screenshots/alert_2026-07-15_09-08-23_ID3.jpg)

### Desktop app screenshots (main window, alert history, screenshot viewer)
![alt text](screenshots/image.png)

## Desktop Application
- **Framework:** Tkinter
- **Core features:**
  - Upload Video button — select and process an exam video through the detection + tracking pipeline.
  - Live-updating video display with color-coded bounding boxes (green = normal, red = suspected cheating).
  - Automatic local screenshot saving on each cheating event.
  - Alert history panel — date/time, behavior detected, confidence score, and screenshot reference for every past incident.
  - Immediate on-screen notification when cheating is detected.
- **Optional features:** screenshot viewer (browse past alert screenshots), custom app icon.

## Database
- **Purpose:** persistent storage of alert records so the "Alert History" feature survives across sessions.
- **Design:** each alert record stores date/time, detected behavior, confidence score, and a reference (path or URL) to the corresponding screenshot.
- *(Document your final choice here — e.g. Firebase Firestore + Storage, or a local SQLite database, whichever was implemented.)*

## Tech Stack
- Ultralytics YOLO11 (detection)
- ByteTrack (tracking)
- Tkinter (desktop UI)
- OpenCV (video processing, screenshot capture)
- *(Database technology used)*
- PyTorch, dual/single-GPU training on Kaggle Notebooks

## Limitations & Future Work
- **Binary classification tradeoff:** collapsing all specific behaviors into `cheating`/`no_cheating` for training data unification means the underlying detection model itself does not distinguish behavior types from a single frame — descriptive alert types rely on which original source class triggered the detection where available, and this simplification was a deliberate choice to keep the merged multi-source dataset consistent and reduce label-mapping risk.
- **No dedicated "object exchange" (e.g. passing notes/papers) class** — the training data did not include enough labeled examples of this behavior to train a reliable detector for it; this is documented as a known gap rather than addressed with insufficient data (60 unlabeled images were judged too few to train a new class reliably).
- **Training stability:** dual-GPU + disk-cache training was found to hang intermittently, likely due to disk I/O contention or session connectivity; single-GPU + RAM caching was more reliable for this dataset size.
- **Future work:** expand training data for a dedicated multi-class behavior model (rather than binary) once a consistent cross-dataset taxonomy is established; add a "paper/note passing" class with properly annotated data; evaluate DeepSORT/BoT-SORT as alternative trackers for comparison against ByteTrack.
