<div align="center">

<img src="FINAL%20PROJECT/frontend/assets/img/logo-mark.svg" alt="ROADNETRA AI" width="76" />

# ROADNETRA AI

**Autonomous Road Hazard Vision, Multi-Agency ICCC & Citizen Safe-Route Platform**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv11s & YOLOv8n](https://img.shields.io/badge/Vision-YOLO11s%20%2B%20YOLOv8n-0F172A?style=for-the-badge&logo=pytorch&logoColor=white)](FINAL%20PROJECT/pipelines.py)
[![Flask + SQLite WAL + SSE](https://img.shields.io/badge/Sync-Flask%20%C2%B7%20SQLite%20WAL%20%C2%B7%20SSE-10B981?style=for-the-badge)](FINAL%20PROJECT/dispatcher.py)
[![Mapbox Navigation Night](https://img.shields.io/badge/GIS-Mapbox%20Navigation%20Night-1D4ED8?style=for-the-badge&logo=mapbox&logoColor=white)](FINAL%20PROJECT/static/rn-map.js)
[![IEEE Hackathon 2026](https://img.shields.io/badge/IEEE%20Hackathon%202026-Team%20ESPADA-EA580C?style=for-the-badge)](#team--credits)

*Every road camera, verified safety action.*  
Dual-model **YOLO11s** road vision gated by a **Two-Stage Unified Judge Engine**, synchronized in real time via **SQLite WAL + Server-Sent Events (SSE)** across **4 Government Authority Portals** and a **Mapbox Navigation Night Citizen Mobile PWA**.

---

<img src="docs/screenshots/01-home-hero.png" alt="ROADNETRA AI Hero Showcase" width="100%" />

</div>

---

## Key Capabilities

| Layer | What It Delivers |
| :--- | :--- |
| **Dual-Model Road Vision** | Runs **Model A** (`YOLO11s + Structures Hybrid @ 960px` for potholes, damaged signs, damaged dividers/barriers, faded zebra crossings) alongside **Model B** (`YOLO11s @ 640px` for severe collisions) with a **3-of-6 frame temporal lock** to suppress single-frame jitter. |
| **Two-Stage Unified Judge Engine** | Every candidate bounding box passes through `RoadNetraJudge` (`judge.py`), combining COCO `yolov8n.pt` semantic context, vehicle-overlap geometry, and surface/lane rules to reject false alarms (traffic jams, shadows, painted stripes) before dispatch. |
| **Bi-Directional Real-Time Sync** | Persists every verified CCTV detection and Citizen Mobile upload in **SQLite WAL** (`FINAL PROJECT/dispatcher.py`) and broadcasts instant delta events over `/api/events` (SSE), keeping all desktop portals, Control Room telemetry, Live Maps, and mobile clients synchronized. |
| **4 Government Authority Portals** | Specialized dispatch views for **Municipal / State PWD**, **NHAI Highways**, **108 Trauma & Hospital**, and **Traffic Police** with automated SLA clocks, cold-mix asphalt & repair budget calculators, Green Wave corridor signaling, and digital dockets. |
| **Citizen Mobile PWA & Simulator** | Mobile-first `navigation-night-v1` map (`/mobile/` & `/citizen`) with nearby hazard proximity alerts, safe route search, geo-tagged photo/video submission protected by `X-Idempotency-Key` deduplication, and 112/SOS quick dial. |
| **Global Theme & Instant State Reset** | Consistent **Apple SF Pro** + **SENTRA** architectural UI (`static/rn-global.js`), persistent Light/Dark mode shared across every page and embedded animation, and a global top-right **Reset (`↻`)** action synced across portals and phones. |

---

## Live Platform Walkthrough

### 1 · Architectural Landing Showcase & Interactive Pipeline Animations

Clean SF Pro typography paired with persistent Light/Dark theme synchronization and five live HTML/CSS/SVG pipeline animations illustrating CCTV detection, Model A + Model B + Judge arbitration, multi-agency routing, and citizen mobile updates.

<table>
  <tr>
    <td width="50%">
      <img src="docs/screenshots/03-home-dark-pipeline.png" alt="Global Dark Mode Hero" width="100%" />
      <p align="center"><sub><b>Global Dark Mode</b> — synchronized across every portal, map, and embedded animation widget via <code>rn-global.js</code></sub></p>
    </td>
    <td width="50%">
      <img src="docs/screenshots/02-home-dual-vision.png" alt="Dual Vision Animated Cards" width="100%" />
      <p align="center"><sub><b>Dual Vision Pipeline</b> — live animated CCTV scanning and Model A / Model B / Judge flow cards</sub></p>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/screenshots/03b-home-3pillars.png" alt="Three-Pillar Real-Time Flow & KPIs" width="100%" />
  <br />
  <sub><b>End-to-End Flow</b> — Edge Camera View → 4-Agency Dispatch → Citizen Mobile Map Live Sync</sub>
</p>

---

### 2 · Live AI & Scenario Progress Control Room

A high-density operational command room (`/static/control-room.html`) tracking AI dispatch rates, active scenarios, agency response progression, category clearance breakdowns, and the live **Central Incident Ledger** with bounding-box evidence and GPS coordinates.

<p align="center">
  <img src="docs/screenshots/04-control-room.png" alt="ROADNETRA AI Control Room Dashboard" width="100%" />
</p>

---

### 3 · CCTV Detection Lab, Architecture Decision X-Ray & Model Benchmarks

Operators can analyze uploaded road MP4/JPG files, built-in highway/pothole samples, or live device webcams in **CCTV Lab**, inspect live **Unified Judge** accept/reject paths in the automated **Decision X-Ray**, and verify held-out metrics on **Benchmarks**.

<table>
  <tr>
    <td width="50%">
      <img src="docs/screenshots/05-cctv-lab.png" alt="CCTV Detection Lab" width="100%" />
      <p align="center"><sub><b>CCTV Detection Lab</b> — MP4/JPG upload, sample corridor presets, webcam stream & Unified Judge verdicts</sub></p>
    </td>
    <td width="50%">
      <img src="docs/screenshots/06-architecture-judge.png" alt="Automated Decision X-Ray Architecture" width="100%" />
      <p align="center"><sub><b>Automated Decision X-Ray</b> — real-time stage animation from primary YOLO11s detectors to Judge approval/rejection</sub></p>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/screenshots/07-benchmarks.png" alt="Verified AI Benchmarks" width="100%" />
  <br />
  <sub><b>Verified Evaluation Dashboard</b> — held-out confusion matrix (266 test images for Model B), precision/recall metrics, and hardware runtime latency</sub>
</p>

---

### 4 · Synchronized Government Authority Portals & Mapbox Night GIS

Verified incidents are automatically classified (`P1`–`P4`) and routed only to the relevant authorities (`authority_status` step machine: `Notified → Acknowledged → En route → Resolved`), while the corridor GIS view renders all live hazards on a uniform **Mapbox `navigation-night-v1`** vector canvas.

<table>
  <tr>
    <td width="50%">
      <img src="docs/screenshots/08-pwd-portal.png" alt="Municipal PWD & NHAI Maintenance Portal" width="100%" />
      <p align="center"><sub><b>PWD & NHAI Maintenance (`/pwd`, `/static/nhai.html`)</b> — cold-mix asphalt tonnage (`0.06 T`), repair budget estimation, and SLA compliance clock</sub></p>
    </td>
    <td width="50%">
      <img src="docs/screenshots/09-hospital-portal.png" alt="108 Trauma & Emergency Hospital Portal" width="100%" />
      <p align="center"><sub><b>108 Trauma & Hospital (`/hospital`)</b> — Golden Hour timer, ALS fleet dispatch, ambulance ETA, and Green Wave handoff</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/screenshots/10-police-portal.png" alt="Traffic Police Enforcement Portal" width="100%" />
      <p align="center"><sub><b>Traffic Police ICCC (`/police`)</b> — bottleneck clearance, PCR patrol unit dispatch, VMS highway gantries & Green Wave signal control</sub></p>
    </td>
    <td width="50%">
      <img src="docs/screenshots/11-live-map.png" alt="Live City GIS Corridor Map" width="100%" />
      <p align="center"><sub><b>Corridor Live Map (`/static/live-map.html`)</b> — Mapbox <code>navigation-night-v1</code> dark GIS view synchronized across portals & mobile</sub></p>
    </td>
  </tr>
</table>

---

### 5 · Citizen Navigation Mobile PWA & Desktop Drive Simulator

Commuters receive live hazard proximity alerts on `/mobile/` and `/citizen` over the same **Mapbox `navigation-night-v1`** map tiles, can filter `All / Potholes / Crashes`, report geo-tagged road defects or videos directly into the **Unified Judge Engine**, and trigger emergency **SOS**.

<table>
  <tr>
    <td width="32%">
      <img src="docs/screenshots/12-mobile-app.png" alt="Citizen Mobile PWA Navigation Night Map" width="100%" />
      <p align="center"><sub><b>Mobile PWA (`/mobile/`)</b> — native-style dark navigation, hazard pins, safe route bar & live camera upload</sub></p>
    </td>
    <td width="68%">
      <img src="docs/screenshots/13-citizen-simulator.png" alt="Citizen Drive Simulator View" width="100%" />
      <p align="center"><sub><b>Citizen Showcase & Drive Simulator (`/citizen`)</b> — framed iPhone viewport + fullscreen toggle and simulated GPS hazard traversal</sub></p>
    </td>
  </tr>
</table>

---

## System Architecture

```
                         ┌──────────────────────────────┐
                         │  Edge CCTV / Video / Webcam   │
                         │  & Citizen Mobile (/mobile/)  │
                         └──────────────┬───────────────┘
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
     ┌──────────────────────────────┐        ┌──────────────────────────────┐
     │  Model A · Infrastructure    │        │  Model B · Severe Accidents  │
     │  YOLO11s + Structures Hybrid │        │  YOLO11s @ 640px (ep. 53)    │
     │  960px · pothole conf >=0.28 │        │  conf >=0.68 · 3/6 frame lock│
     └──────────────┬───────────────┘        └──────────────┬───────────────┘
                    └───────────────────┬───────────────────┘
                                        ▼
                       ┌──────────────────────────────────┐
                       │   Two-Stage Unified Judge Engine │
                       │   YOLOv8n COCO Context +         │
                       │   Geometric / Surface Rules      │
                       └────────────────┬─────────────────┘
                                        │
                                        ▼ (Verified Incident)
                       ┌──────────────────────────────────┐
                       │  MultiAgencyDispatcher           │
                       │  SQLite WAL + Spatial Merge +    │
                       │  Idempotency + SSE (/api/events) │
                       └───┬──────────┬──────────┬────────┘
                           │          │          │
            ┌──────────────┘          │          └──────────────┐
            ▼                         ▼                         ▼
     ┌─────────────┐          ┌───────────────┐         ┌──────────────┐
     │ PWD / NHAI  │          │ Hospital 108  │         │ Traffic      │
     │ Maintenance │          │ Trauma & ALS  │         │ Police ICCC  │
     └─────────────┘          └───────────────┘         └──────────────┘
            │                         │                         │
            └─────────────────────────┼─────────────────────────┘
                                      ▼
                       ┌──────────────────────────────┐
                       │  Citizen Mobile PWA (/mobile/)│
                       │  Mapbox Navigation Night GIS  │
                       └──────────────────────────────┘
```

---

## Verified AI Model Metrics & Evaluation

All figures below match the live evaluation cards served by `FINAL PROJECT/server.py` (`MODEL_A_CARD`, `MODEL_B_CARD`) and rendered in `/static/benchmarks.html`.

### Model B — Severe Accident Detector (`models/accident_best.pt`)

* **Architecture:** `YOLO11s` · Input `640px` · Trained `55` epochs (best checkpoint epoch `53`)
* **Dataset Split:** `1,777` total images (`1,244` train / `267` val / `266` test · `1,347` accidents, `430` hard negatives · `2,278` augmented train samples)
* **Runtime Confirmation:** Candidate floor `0.58`, operational acceptance threshold `0.68`, temporal confirmation `3 / 6` frames
* **Held-Out 266-Image Test Set:**
  * **Precision:** `98.2%` (`TP = 165`, `FP = 3`)
  * **Recall:** `78.2%` (`FN = 46`)
  * **Specificity:** `94.6%` (`TN = 52`)
  * **F1 Score:** `87.1%` · **Accuracy:** `81.6%` · **False Alarm Rate:** `5.4%`
  * **mAP@50:** `0.735` · **mAP@50-95:** `0.421`
* **Latency:** `9.7 ms` (T4 GPU) · `161.2 ms` (Laptop CPU)

### Model A — Road Infrastructure & Defect Vision (`FINAL PROJECT/models/pothole_best.pt` + `infra_structures.pt`)

* **Architecture:** `YOLO11s + Structures Hybrid` · Input `960px`
* **Operational Thresholds:** `pothole >= 0.28`, `damaged_sign >= 0.30`, `damaged_divider >= 0.25`, `faded_zebra_crossing >= 0.25`
* **Dataset:** `1,365` unique pothole images + `485` pothole training negatives (`3` structure subclasses integrated via hybrid detector; structure subclasses are explicitly marked pending dedicated held-out benchmark)
* **Pothole Held-Out Metrics:** **Precision:** `79.2%` · **Recall:** `70.5%` · **mAP@50:** `0.765` · **mAP@50-95:** `0.432`
* **Latency:** `11.4 ms` (T4 GPU) · `145.0 ms` (Laptop CPU)

---

## Application Route Directory

| Route | Component | Purpose |
| :--- | :--- | :--- |
| `/` | [RoadNetra AI.html](FINAL%20PROJECT/RoadNetra%20AI.html) | Architectural showcase landing page & embedded pipeline animations |
| `/static/control-room.html` | [control-room.html](FINAL%20PROJECT/static/control-room.html) | Live AI & Scenario Progress Control Room + Central Incident Ledger |
| `/static/cctv.html` | [cctv.html](FINAL%20PROJECT/static/cctv.html) | Dual-YOLO inference lab for MP4/JPG uploads, sample presets, and webcam |
| `/static/architecture.html` | [architecture.html](FINAL%20PROJECT/static/architecture.html) | Interactive AI architecture & automated Decision X-Ray visualizer |
| `/static/benchmarks.html` | [benchmarks.html](FINAL%20PROJECT/static/benchmarks.html) | Live model precision/recall, confusion matrix, and latency telemetry |
| `/static/live-map.html` | [live-map.html](FINAL%20PROJECT/static/live-map.html) | Full-corridor GIS hazard map (`Mapbox navigation-night-v1`) |
| `/pwd` | [RoadNetra_PWD.html](FINAL%20PROJECT/RoadNetra_PWD.html) | Municipal / State PWD work orders, cold-mix asphalt & budget planning |
| `/static/nhai.html` | [nhai.html](FINAL%20PROJECT/static/nhai.html) | NHAI highway maintenance & lane-obstruction coordination |
| `/hospital` | [RoadNetra_Hospital.html](FINAL%20PROJECT/RoadNetra_Hospital.html) | 108 Trauma & Emergency dispatch, ALS ambulance fleet & Golden Hour tracking |
| `/police` | [RoadNetra_Police.html](FINAL%20PROJECT/RoadNetra_Police.html) | Traffic Police enforcement, PCR units, VMS boards & Green Wave corridor |
| `/mobile/` | [mobile/index.html](FINAL%20PROJECT/mobile/index.html) | Citizen Safe-Route PWA with geo-tagged upload & live proximity alerts |
| `/citizen` | [RoadNetra_Citizen.html](FINAL%20PROJECT/RoadNetra_Citizen.html) | Citizen Mobile frame + simulated drive showcase mode |

---

## Repository Structure

```text
ROADNETRA-AI/
├── README.md
├── .gitignore
├── docs/
│   └── screenshots/                  # Real-time UI, Control Room, Authority & Mobile screenshots
├── FINAL PROJECT/
│   ├── server.py                     # Flask unified server, static/portal routes & SSE /api/events
│   ├── config.py                     # Environment config (.env & frontend/.env) + resource constants
│   ├── pipelines.py                  # ModelHub (Model A, Model B, Judge) + DetectionService
│   ├── judge.py                      # Two-Stage Unified Judge Engine (YOLOv8n COCO + geometric rules)
│   ├── dispatcher.py                 # SQLite WAL ledger, spatial dedup, SLA engine & SSE hub
│   ├── operations.py                 # Cold-mix asphalt tonnage, budget & ETA resource calculators
│   ├── notifications.py              # Per-authority dispatch alert store & acknowledgement tracking
│   ├── tracker.py                    # Multi-frame temporal tracker & smoothing
│   ├── start_roadnetra.sh            # One-command macOS/Linux startup + LAN mobile URLs
│   ├── RoadNetra AI.html             # Architectural landing showcase
│   ├── RoadNetra_PWD.html            # PWD Command portal
│   ├── RoadNetra_Hospital.html       # 108 Emergency & Trauma portal
│   ├── RoadNetra_Police.html         # Traffic Police ICCC portal
│   ├── RoadNetra_Citizen.html        # Citizen mobile showcase & simulator
│   ├── mobile/                       # Installable Citizen Mobile PWA (index.html + manifest.json)
│   ├── static/                       # Control Room, CCTV Lab, Architecture, Benchmarks, Live Map, anim1-5, rn-global.js, rn-map.js
│   ├── frontend/                     # Additional ICCC screens & .env.example
│   ├── models/                       # pothole_best.pt, infra_structures.pt, yolov8n.pt, yolov8s.pt
│   └── data/                         # Camera registry (cameras.json; runtime SQLite DB gitignored)
├── models/
│   └── accident_best.pt              # Model B YOLO11s severe accident detector weights
├── training/                         # Dataset builders, hard-negative miner, judge & YOLO11s Colab/local scripts
├── tests/                            # Automated verification suites
│   ├── test_realtime_pipeline.py     # End-to-end API, SQLite WAL, SSE, Judge, & mobile sync suite
│   ├── test_infra_builder.py         # Infrastructure dataset builder unit tests
│   └── test_accident_dataset.py      # Accident dataset integrity & label audit tests
└── deploy/                           # Docker, Cloud Run & Hugging Face Space deployment staging scripts
```

---

## Quick Start

### 1 · Clone & Configure Environment

```bash
git clone https://github.com/joestar0001/ROADNETRA-AI.git
cd ROADNETRA-AI/"FINAL PROJECT"

# Configure backend and frontend map tokens (optional; falls back cleanly to ESRI dark tiles without a token)
cp .env.example .env
cp frontend/.env.example frontend/.env
```

To use **Mapbox `navigation-night-v1`** across every portal, live map, and the mobile PWA, set `MAP_PROVIDER=mapbox`, `MAP_API_KEY=pk.<your_mapbox_public_token>`, and `MAP_STYLE=dark` in `FINAL PROJECT/frontend/.env`.

### 2 · Install Dependencies & Launch

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Launch on http://localhost:8080 (automatically prints LAN URLs for mobile testing)
./start_roadnetra.sh
```

Or launch directly with demo incidents pre-seeded:

```bash
SEED_DEMO_INCIDENTS=true PORT=8080 python3 server.py
```

---

## Automated Verification Suites

Run the core runtime and builder verification suites from the repository root:

```bash
python3 tests/test_infra_builder.py
python3 tests/test_realtime_pipeline.py
```

For accident dataset label/integrity auditing (after generating `data/accident_dataset/` with `training/build_accident_dataset.py`):

```bash
pytest tests/test_accident_dataset.py
```

`test_realtime_pipeline.py` boots the Flask application against a temporary SQLite ledger and verifies incident creation, Judge filtering, idempotent citizen uploads, authority workflow synchronization, green-wave / VMS state updates, and `/api/reset` parity across portals and `/mobile/`.

---

## Team & Credits

**IEEE Hackathon 2026 — Problem Statement 03.1 · Team ESPADA**  
Repository: [`joestar0001/ROADNETRA-AI`](https://github.com/joestar0001/ROADNETRA-AI)
