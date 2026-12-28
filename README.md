# Automation Defect Detection Spoon (SpoonQC AI)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0.3-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.10.0-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/YOLO26-Ultralytics-00FFFF?logo=yolo&logoColor=black)](https://docs.ultralytics.com/)

Automated real-time quality control (QC) system for spoon defect inspection (**OK** vs **NG**) powered by a **Smart Hybrid Two-Stage YOLO26** pipeline, **CLAHE** anti-glare preprocessing for stainless steel surfaces, **OpenCV** video streaming, and a **Flask** web dashboard. Built for **PBLIF3-MD02**.

---

## Key Features

- **Smart Hybrid Two-Stage AI (`core/detector.py`)**
  - **Stage 1 (COCO Gatekeeper — `yolo26n.pt`)**: Filters out non-cutlery objects by validating detections against COCO cutlery classes (fork, knife, spoon) with IoU cross-validation.
  - **Stage 2 (Binary Defect Classifier — `best.pt`)**: Classifies inspected spoons into **OK (Pass)** or **NG (Reject)** with adaptive thresholds, geometry validation, and multi-frame streak confirmation.
  - **Live Mode Toggle**: Switch between *Smart Hybrid AI* and *Direct (`best.pt`)* mode directly from the dashboard.
- **Stainless Steel Optimization (Anti-Glare & CLAHE)**
  - Optional LAB-space **CLAHE** preprocessing (`preprocess_stainless_steel`) to reduce specular glare from overhead lighting on reflective stainless steel spoons, toggleable in real time.
- **Multi-Source Camera Manager (`core/camera.py`)**
  - Thread-safe, non-blocking OpenCV capture with low-latency FFmpeg options.
  - Supports **Laptop/USB Webcam** (index `0`) and **Android IP Webcam** (`http://<ip>:<port>/video`) with socket pre-check, automatic URL normalization, periodic auto-reconnect, and persistent configuration in `camera_config.json`.
  - Graceful graphical fallback frame when a camera source is unavailable.
- **Real-Time Web QC Dashboard (`templates/index.html`)**
  - Kiosk-ready dark UI built with **Tailwind CSS** and **Font Awesome**.
  - Live **MJPEG** video stream (`/video_feed`) with annotated bounding boxes, **FPS** display, **Online/Offline** camera status badge, and **real-time WIB digital clock**.
  - Product qualification status indicator (**STANDBY**, **PASS (OK)**, **DEFECT (NG)**) and batch inspection counters (**Total**, **OK**, **NG**).
- **Batch Counter Reset & CSV Export**
  - Confirmation modal to safely reset batch counters and inspection history (`/api/reset`).
  - Live auto-updating detection log table with one-click **CSV Export** (`/api/export_csv`).

---

## System Architecture

```mermaid
flowchart LR
    Cam["CameraManager\n(Laptop Webcam / IP Webcam)"] -->|"Raw Frame"| Pre["Stainless Steel\nCLAHE Preprocessing"]
    Pre -->|"Infer Frame"| S1["Stage 1: COCO Gatekeeper\n(yolo26n.pt)"]
    Pre -->|"Infer Frame"| S2["Stage 2: Defect Classifier\n(best.pt - OK / NG)"]
    S1 -->|"IoU Cross-Validation"| Decision["Streak & Status Decision\n(OK / NG / STANDBY)"]
    S2 --> Decision
    Decision -->|"Annotated MJPEG"| Feed["/video_feed"]
    Decision -->|"Metrics & History"| API["Flask REST API\n(/api/stats, /api/export_csv)"]
    Feed --> UI["Web QC Dashboard\n(templates/index.html)"]
    API --> UI
```

---

## Project Structure

```text
Automation_Detect_Defect_Spoon/
├── app.py                  # Flask server entry point, MJPEG streaming, and REST API routes
├── camera_config.json      # Persistent IP Webcam stream URL configuration
├── requirements.txt        # Python dependencies
├── core/
│   ├── camera.py           # Thread-safe CameraManager (USB/Laptop & IP Webcam)
│   └── detector.py         # SpoonDefectDetector (Two-Stage YOLO26, CLAHE, stats & CSV export)
├── models/
│   ├── best.pt             # Custom-trained binary spoon defect model
│   └── yolo26n.pt          # COCO Gatekeeper model
└── templates/
    └── index.html          # Real-time QC monitoring dashboard (HTML5 + Tailwind CSS + JS)
```

---

## Tech Stack

- **Backend**: Python, Flask `3.0.3`, Werkzeug `3.0.3`
- **Computer Vision & AI**: Ultralytics `>=8.3.0` (YOLO26), OpenCV `4.10.0.84`, NumPy `1.26.4`
- **Frontend**: HTML5, Tailwind CSS (CDN), Font Awesome `6.4.0`, Vanilla JavaScript

---

## Getting Started

### 1. Prerequisites

- Python **3.10+** and `pip`
- Pre-trained weights are included in `models/` (`best.pt` and `yolo26n.pt`)
- Note: `venv/` is excluded from the repository, so you need to create a local virtual environment and install the required libraries below.

### 2. Required Python Libraries

| Library | Version | Purpose |
| :--- | :--- | :--- |
| `ultralytics` | `>=8.3.0` | YOLO26 inference engine (COCO Gatekeeper & OK/NG classifier) |
| `flask` | `3.0.3` | Web server, dashboard routing, MJPEG streaming, and REST API |
| `opencv-python` | `4.10.0.84` | Webcam / IP Webcam capture, CLAHE preprocessing, and JPEG encoding |
| `numpy` | `1.26.4` | Image matrix and numerical operations |
| `werkzeug` | `3.0.3` | WSGI utilities required by Flask |

### 3. Installation

```bash
git clone https://github.com/HanTechs/Automation_Defect_Detection_Spoon.git
cd Automation_Defect_Detection_Spoon

# Create and activate a virtual environment
python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# Windows (CMD)
# venv\Scripts\activate.bat
# Linux / macOS
# source venv/bin/activate

# Install all required libraries from requirements.txt
pip install -r requirements.txt
```

Or install the libraries manually:

```bash
pip install ultralytics>=8.3.0 flask==3.0.3 opencv-python==4.10.0.84 numpy==1.26.4 werkzeug==3.0.3
```

### 4. Running the Application

```bash
python app.py
```

Open your browser and navigate to:

```text
http://localhost:5000
```

> **Tip (IP Webcam):** To use an Android phone as a camera, install **IP Webcam**, ensure your phone and PC are on the same Wi-Fi/Hotspot network, tap **Start server** in the app, then enter the displayed IP (e.g., `192.168.1.15:8080`) in the dashboard's IP Webcam panel.

---

## REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the main QC web dashboard |
| `GET` | `/video_feed` | Real-time MJPEG stream with bounding box annotations |
| `GET` | `/api/stats` | Returns inspection totals, current status, and recent log history |
| `GET` | `/api/cameras` | Lists available camera sources and connection status |
| `GET` | `/api/camera_status` | Returns current camera connection state for frontend polling |
| `POST` | `/api/set_camera` | Switches active camera source (`camera_id`, optional `ip_url`) |
| `POST` | `/api/set_ip_webcam` | Saves and connects to an IP Webcam stream URL (`ip_url`) |
| `POST` | `/api/set_detector_config` | Updates `conf_thresh`, `two_stage`, and `stainless_mode` |
| `POST` | `/api/reset` | Resets batch counters (`total`, `OK`, `NG`) and log history |
| `GET` | `/api/export_csv` | Downloads inspection log history as a timestamped `.csv` file |

---

## Authors

Developed for **PBLIF3-MD02**:
- **Muhammad Farhan** — Backend & AI Pipeline
- **M. Khairil Candra** — Frontend & Testing
