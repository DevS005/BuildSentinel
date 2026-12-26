# BuildSentinel — Day 1 Baseline, Pipeline Trace & Prioritised Issue List

**Date:** 2026-12-21  
**Target Pilot Scope:** Docker-based Ubuntu pilot processing one video source for people, helmets, high-visibility vests, restricted zones, dashboard, incident history, and JSON/CSV exports (per [setinel_4_week_plan.md](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/setinel_4_week_plan.md)).

---

## 1. Environment & Runtime Versions (Ubuntu Reference Run)

| Component | Ubuntu 22.04 Measurement (WSL1) | Host Windows Comparison |
| :--- | :--- | :--- |
| **Operating System** | Ubuntu 22.04.5 LTS (`jammy`), `Linux-4.4.0-26100-Microsoft-x86_64-with-glibc2.35` | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| **CPU** | 12th Gen Intel(R) Core(TM) i5-12450HX (8 physical cores / 12 logical threads) | Same |
| **Total RAM** | 15.71 GB (`15Gi` total, `4.27 GB` available during benchmark) | 15.71 GB |
| **Python** | `3.10.12` | `3.13.5` |
| **PyTorch / Torchvision** | `2.14.1+cpu` / `0.29.2+cpu` (CUDA: `False`) | `2.11.0+cpu` (CUDA: `False`) |
| **Ultralytics** | `8.4.250` | `8.4.32` |
| **OpenCV** | `5.1.0` (`opencv-python-headless` — see Issue P0-1) | `4.13.0` (`opencv-python`) |
| **Flask** | `3.1.3` | `3.1.3` |
| **NumPy** | `2.2.6` | `2.3.2` |

### Ubuntu Verification Runs Executed
1. **Image Demo CLI ([demo.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/demo.py))**:
   - Command: `python demo.py --image demo_assets/construction_workers.jpg --save /tmp/day1_demo_out.jpg`
   - Result: Exited `0`; reported `696.1 ms (1.4 FPS)`, `Site Safety Index : 0 / 100 (CRITICAL_HAZARD)`, `2` workers detected, `0.0%` PPE compliance, `7` active alerts.
2. **Web Dashboard ([app.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/app.py))**:
   - `GET /`: `HTTP 200` (`11,597 bytes`)
   - `GET /api/status`: `HTTP 200`, `status: "ONLINE"`, all 5 model flags `true` (`ppe`, `ppe_vest`, `obstacle`, `fire_smoke`, `crack`)
   - `GET /api/samples`: `HTTP 200` (listed 6 `.jpg` entries in `demo_assets/`)
   - `POST /api/analyze` (`{"sample_id": "construction_workers.jpg"}`): `HTTP 200`, round-trip `725.5 ms`, pipeline latency `709.6 ms`, `score: 0`, `alerts: 7`.

### Model Inventory (`models/`)
| File | Size (bytes) | Task | Embedded `names` Mapping |
| :--- | ---: | :--- | :--- |
| [yolov8n.pt](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/models/yolov8n.pt) | 6,549,796 | `detect` | 80 COCO classes (`0: 'person'`, `2: 'car'`, `3: 'motorcycle'`, `5: 'bus'`, `6: 'train'`, `7: 'truck'`, ...) |
| [ppe_yolov8n.pt](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/models/ppe_yolov8n.pt) | 6,227,704 | `detect` | `{0: 'glove', 1: 'goggles', 2: 'helmet', 3: 'mask', 4: 'no_glove', 5: 'no_goggles', 6: 'no_helmet', 7: 'no_mask', 8: 'no_shoes', 9: 'shoes'}` |
| [ppe6_yolov8n.pt](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/models/ppe6_yolov8n.pt) | 5,625,014 | `detect` | `{0: 'Gloves', 1: 'Vest', 2: 'goggles', 3: 'helmet', 4: 'mask', 5: 'safety_shoe'}` |
| [fire_smoke_yolov8n.pt](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/models/fire_smoke_yolov8n.pt) | 6,775,651 | `segment` | `{0: 'fireorsmoke'}` |
| [crack_yolov8n.pt](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/models/crack_yolov8n.pt) | 6,253,795 | `detect` | `{0: 'crack'}` |

---

## 2. Single-Image Pipeline Trace (`demo_assets/construction_workers.jpg`, 800×530)

Visual inspection of the input image shows two workers on a concrete slab:
- **Worker #1** (center foreground, standing): wearing dark cap/welding hood, gloves, boots, and an **orange high-visibility vest**.
- **Worker #2** (upper center, kneeling): wearing an **orange hardhat** and an **orange high-visibility vest**.

Below is the exact trace through `SERBotPerceptionEngine.process_frame()` ([src/pipeline.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/pipeline.py#L64-L138)):

### Stage A — Detection (`ObstacleDetector` + `PPEDetector`)
1. **Obstacle / Person Detection (`ObstacleDetector.detect`, [src/detectors/obstacle_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/obstacle_detector.py#L74-L171))**:
   - Runs `yolov8n.pt` at `conf=0.40`.
   - Detects 2 `person` instances:
     - Person 1: `conf=0.745`, `bbox=[379.4, 212.0, 446.7, 459.8]`, `ground_point=[413.1, 459.8]`, pinhole distance `1.41 m` (`WARNING`, `CENTER`, `+1.1°`).
     - Person 2: `conf=0.540`, `bbox=[472.8, 105.8, 610.2, 241.3]`, `ground_point=[541.5, 241.3]`, pinhole distance `9.04 m` (`SAFE`, `RIGHT`, `+11.5°`).
   - Emits navigation directive `STEER_LEFT` (`SLOW & BYPASS: person at 1.41m`) and 1 `OBSTACLE_COLLISION_RISK` (`WARNING`) alert.
2. **PPE Detection (`PPEDetector.detect`, [src/detectors/ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L54-L193))**:
   - Runs `ppe_yolov8n.pt` (`conf=0.35`): emits only 1 raw detection (`no_glove`, `conf=0.419`, `bbox=[461.8, 202.5, 584.1, 279.3]`).
   - Runs `ppe6_yolov8n.pt` (`conf=0.35`): detects `0` vests (misses the orange high-visibility vests on both workers, and discards any non-vest classes such as `helmet` from `ppe6_yolov8n.pt` at lines 92–98).

### Stage B — Rules (`PPEDetector`, `UnsafeZoneMonitor`, `StructuralMonitor`, `EnvironmentalHazardDetector`, `SensorFusionEngine`)
3. **PPE Rule Association ([src/detectors/ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L100-L199))**:
   - Emits a standalone `MISSING_PPE` (`WARNING`) alert for `no_glove`.
   - Partitions each `person` box into head (`0%–30%`), torso (`20%–75%`), and feet (`65%–100%`).
   - Because `len(raw_items) > 0` (`no_glove` was detected) and no `helmet` was found, lines 140–141 mark **both** Worker #1 and Worker #2 missing `helmet` (false negative on Worker #2's visible orange helmet).
   - Because Worker #1 height (`247.8 px > 120 px`) and Worker #2 height (`135.5 px > 120 px`) exceed `120 px` and no `vest` was detected, lines 152–153 mark both missing `vest`.
   - Result: `compliance_rate = 0.0%`, 2 `CRITICAL` `WORKER_NON_COMPLIANT` alerts.
4. **Zone Monitoring (`UnsafeZoneMonitor.monitor`, [src/detectors/zone_monitor.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/zone_monitor.py#L220-L298))**:
   - No static zones configured; no machinery detected; `_detect_drop_hazards` returns `[]`. Result: `status: "SECURE"`, `0` breaches.
5. **Structural Monitoring (`StructuralMonitor.process`, [src/detectors/structural_monitor.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/structural_monitor.py#L170-L185))**:
   - `crack_yolov8n.pt` detects `0` cracks. First-frame optical flow initializes `prev_gray`/`prev_points` (`displacement_px: 0.0`, `movement_detected: false`).
6. **Hazard Detection (`EnvironmentalHazardDetector.detect`, [src/detectors/hazard_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/hazard_detector.py#L84-L149))**:
   - `fire_smoke_yolov8n.pt` detects `0` fire/smoke objects.
   - Colorimetric fallback (`_colorimetric_flame_check`, lines 20–53) **falsely flags both workers' orange vests** as `flame_thermal` (`bbox=[425, 301, 441, 335]` on Worker #1 and `bbox=[388, 133, 447, 172]` on Worker #2) -> 2 `CRITICAL` `THERMAL_FLAME_SURGE` alerts.
   - `detect_spills` (lines 55–82) flags a bright ground region `[593, 319, 620, 343]` (`area=500 px²`) as `WARNING` `LIQUID_SPILL`.
7. **Sensor Fusion (`SensorFusionEngine.fuse`, [src/sensors/sensor_fusion.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/sensors/sensor_fusion.py#L74-L159))**:
   - Because `telemetry=None`, `simulate_telemetry(all_alerts)` **fabricates** `gas_smoke_ppm: 410.0`, `temperature_c: 72.5`, and `ultrasonic_distance_cm: 51.9` directly from the visual alerts.
   - `fuse()` then treats those fabricated readings as physical confirmation (`CONFIRMED_FIRE_DISASTER` and `CONFIRMED_COLLISION_HAZARD`, 2 extra `CRITICAL` alerts).
   - Penalty sum across 7 visual + 2 fused alerts (`4 CRITICAL × 35 + 3 WARNING × 15 = 185` -> `100 - 185 = -85`), clamped to **`site_safety_score = 0 / 100` (`CRITICAL_HAZARD`)**.

### Stage C — Visualisation
8. **HUD Rendering (`HUDVisualizer.render`, [src/visualizer.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/visualizer.py#L19-L195))**:
   - Draws `THERMAL_FLAME_SURGE` and `LIQUID_SPILL` boxes, worker red corner brackets with `[VIOLATION: NO HELMET+VEST]`, raw `no_glove` label, translucent top header (`SERBot AI v1.0 | NAV: STEER_LEFT | CRITICAL_HAZARD | 0/100`), and bottom telemetry bar showing the fabricated gas/temp/proximity values.

---

## 3. Baseline Processing Time & Memory Measurements (Ubuntu 22.04 CPU)

Measured with `ubuntu_day1_trace.py` on `demo_assets/construction_workers.jpg` (`800×530`) and `app.py` via `ps`:

### Processing Latency & Throughput
| Metric | Measured Value |
| :--- | :--- |
| **Model Load Time (`SERBotPerceptionEngine()`)** | `409.2 ms` |
| **Cold First-Frame Latency (`process_frame`)** | `646.6 ms` (`1.55 FPS`) |
| **Warm Steady-State Latency (5 runs)** | `262.2, 258.8, 262.3, 264.6, 264.7 ms` |
| **Warm Mean / Median Latency** | **`262.5 ms` mean / `262.3 ms` median (`3.81 FPS`)** |
| **Dashboard `/api/analyze` Round-Trip** | `725.5 ms` (`709.6 ms` pipeline on cold first call) |

### Per-Stage Breakdown (Single Warm Frame)
| Pipeline Stage | Time (ms) | Share of Frame |
| :--- | ---: | ---: |
| `obstacle_yolo_and_distance` (`yolov8n.pt`) | `34.4 ms` | 12.6% |
| `ppe_dual_yolo_and_rules` (`ppe_yolov8n.pt` + `ppe6_yolov8n.pt`) | `58.2 ms` | 21.4% |
| `zone_monitor` (`_detect_drop_hazards` Canny + Hough) | `96.4 ms` | 35.4% |
| `structural_crack_and_flow` (`crack_yolov8n.pt` + optical flow) | `39.7 ms` | 14.6% |
| `hazard_fire_and_spill` (`fire_smoke_yolov8n.pt` + HSV + spill) | `42.2 ms` | 15.5% |
| `sensor_fusion` | `0.04 ms` | <0.1% |
| `hud_visualizer` | `1.2 ms` | 0.4% |

> **Key performance takeaway:** Even with all 5 YOLO models running sequentially on CPU, warm frame throughput on 800×530 is `3.81 FPS` (`262.5 ms`), and removing the deferred modules (`zone_monitor` Hough drop heuristic `96.4 ms` + `structural` `39.7 ms` + `hazard` `42.2 ms`) saves `~178 ms` per frame (~68% of current per-frame CPU cost), leaving plenty of headroom for the ≥3 FPS 720p pilot target.

### Memory Footprint (RSS)
| Measurement Point | RSS Memory |
| :--- | :--- |
| **CLI Python before importing/loading models** | `269.3 MB` |
| **CLI after loading all 5 YOLO models** | `343.6 MB` (`+74.3 MB`) |
| **CLI after cold frame inference** | `457.3 MB` (`+113.7 MB` runtime tensors/buffers) |
| **CLI after 5 warm runs** | `462.4 MB` |
| **Dashboard (`app.py`) idle after startup** | `276.1 MB` (`282,756 KB`) |
| **Dashboard (`app.py`) after `/api/analyze`** | `373.3 MB` (`382,264 KB`) |

---

## 4. Prioritised Issue List

### P0 — Critical / Blocking (Correctness, Packaging, Safety Logic, Security)
1. **Ubuntu/Linux headless packaging & OpenCV 5 compatibility defects**
   - **Where:** [requirements.txt](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/requirements.txt#L1-L10), [demo.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/demo.py#L105), [src/detectors/zone_monitor.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/zone_monitor.py#L161)
   - **Details:** Unpinned `opencv-python>=4.8.0` installed `5.1.0.95` on Ubuntu 22.04 and failed on `import cv2` with `ImportError: libQt5Core-6243ef7e.so.5.15.19: cannot open shared object file` until replaced with `opencv-python-headless`. Additionally, OpenCV 5.1 changed `cv2.HoughLinesP` return shape from `(N, 1, 4)` to `(N, 4)`, crashing `zone_monitor.py` with `TypeError` (fixed during Day 1 verification via `np.asarray(lines).reshape(-1, 4)`). `demo.py:105` also calls `cv2.imshow()` without headless guards.
2. **Path traversal / arbitrary image read via `sample_id`**
   - **Where:** [app.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/app.py#L127-L131) (`analyze_frame`), [app.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/app.py#L219-L222) (`mobile_frame`)
   - **Details:** `DEMO_DIR / sample_id` performs no canonicalization (`resolve()`), `is_relative_to(DEMO_DIR)`, or allowlist check, allowing `../` or absolute paths to read arbitrary local images; non-string `sample_id` causes an unhandled `TypeError` (500).
3. **Missing models silently pass and produce green compliance**
   - **Where:** [src/detectors/ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L19-L22), [src/detectors/obstacle_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/obstacle_detector.py#L18,L82-L83), [src/sensors/sensor_fusion.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/sensors/sensor_fusion.py#L144-L152)
   - **Details:** Missing `.pt` files silently set `self.model = None`. Missing `yolov8n.pt` yields `persons=[]` -> `compliance_rate=100.0` -> `site_safety_score=100` (`OPTIMAL_SAFE`). Missing `ppe_yolov8n.pt` with a single vest triggers false missing-helmet alerts (`len(raw_items) > 0`). Violates Day 3 ("Missing models cannot produce green compliance").
4. **PPE label-handling, substring-matching, and conflict bugs (plus weak vest/helmet recall)**
   - **Where:** [src/detectors/ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L88-L185), [src/visualizer.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/visualizer.py#L106-L108)
   - **Details:**
     - Substring `"vest" in cls_name` (lines 92, 145) would treat `no_vest`/`no-vest` as positive vest presence.
     - `ppe6_yolov8n.pt` detects `{Gloves, Vest, goggles, helmet, mask, safety_shoe}`, but lines 92–98 discard all classes except `"vest"`, leaving `safety_shoe` at line 157 dead code.
     - Line 138 checks `if has_helmet:` before `elif has_no_helmet:`, silently letting a positive match mask a conflicting `no_helmet`.
     - If `h <= 120` and vest is missing, line 163 sets `NON_COMPLIANT` with empty `missing_gear`, skipping violation emission (line 176) and rendering `"VIOLATION: NO "` in `visualizer.py`.
     - No `UNKNOWN` state; non-exclusive assignment lets one helmet/vest satisfy multiple overlapping workers; Step 3 + Step 4 emit duplicate alerts for negative detections.
     - Empirical recall check: on `construction_workers.jpg`, `ppe_yolov8n.pt` + `ppe6_yolov8n.pt` missed both visible orange vests and Worker #2's orange helmet.
5. **Simulated telemetry circularly confirms vision hazards**
   - **Where:** [src/sensors/sensor_fusion.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/sensors/sensor_fusion.py#L35-L130)
   - **Details:** When `telemetry is None`, `simulate_telemetry()` fabricates high gas/temp/vibration/proximity values from `vision_alerts` and `fuse()` uses them to emit `CONFIRMED_FIRE_DISASTER` / `CONFIRMED_COLLISION_HAZARD`, double-penalizing the safety score.
6. **Singleton pipeline with shared mutable state & per-viewer camera loops**
   - **Where:** [app.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/app.py#L19,L338-L386), [src/detectors/structural_monitor.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/structural_monitor.py#L23-L26)
   - **Details:** Concurrent Flask threads share one `engine` without locks; `/api/video_feed` spawns a new `VideoCapture(0)` and inference loop per client; `StructuralMonitor` shares `prev_gray`/`prev_points` across unrelated HTTP requests.

### P1 — High (Security, Input Validation, Persistence, Crash Vectors)
7. **Unauthenticated LAN exposure (`0.0.0.0`), Flask dev server, and committed TLS private key** ([app.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/app.py#L407-L422), `cert.pem`, `key.pem`).
8. **Unauthenticated zone-mutating & robot-control endpoints** (`/api/zones` `POST`/`DELETE`, `/api/zones/preset`, `/api/robot/control`).
9. **Unvalidated inputs causing 500s & memory DoS** ([app.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/app.py#L117-L132,L213-L252,L300-L311), [src/visualizer.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/visualizer.py#L42-L43,L160-L162)): no `MAX_CONTENT_LENGTH`, invalid zone polygons (`[]` or `<3` points) poison all future frames with `NaN` crashes, `closest_m=None` crashes `f"{closest_m:.1f}"`, and images with height `<40px` crash `cv2.addWeighted`.
10. **No persistent storage, incident lifecycle, or server-side JSON/CSV exports** ([src/detectors/zone_monitor.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/zone_monitor.py#L27), [web/static/js/app.js](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/web/static/js/app.js#L113-L126)): zones vanish on restart; no repeated-evidence confirmation, cooldown, acknowledgement/resolution separation, snapshot saving, or DB-backed exports.
11. **Missing model provenance, checksums, and licences** (`models/*.pt`).

### P2 — Medium (Accuracy Heuristics, Frontend Bugs, Tooling)
12. **High false-positive CV heuristics**: `_colorimetric_flame_check` flags orange safety vests as fire; `detect_spills` flags bright floor regions as liquid spills; `fire_smoke_yolov8n.pt` (`{0: 'fireorsmoke'}`) treats smoke as critical fire.
13. **Broken mobile sample mappings & silent UI error handling**: [web/static/js/mobile.js](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/web/static/js/mobile.js#L608-L613) references missing `concrete_crack.jpg` and `fire_hazard.jpg`; [web/static/js/app.js](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/web/static/js/app.js#L172-L195) passes error JSON to `updateUI()` without checking `res.ok`.
14. **DOM XSS sinks & external network dependency**: [web/static/js/app.js](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/web/static/js/app.js#L144,L266,L331,L360) injects unescaped strings into `innerHTML` and calls external `api.qrserver.com`.
15. **Insufficient test suite**: [test_system.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/test_system.py#L74-L80) only checks dict keys on a synthetic image; no label conflict, missing model, or validation tests.

### P3 — Low / Scope Cleanup (Defer per 4-Week Plan)
16. **Disable/remove non-pilot modules**: `EnvironmentalHazardDetector` (`fire_smoke`, `liquid_spill`), `StructuralMonitor` (`crack`, optical flow), monocular distance/navigation directives, `SensorFusionEngine` simulated telemetry & unvalidated safety score, 4WD robot control / ESP32 sketch / mobile cockpit, and heuristic `_detect_drop_hazards`/`_build_machinery_zones` (Day 3 & Day 9).

---

## 5. Pilot Supported Conditions & Evaluation Targets (For Supervisor Agreement)

### Supported Scope & Conditions (Pilot Boundary)
- **Runtime Target:** Docker Compose deployment on CPU-only Ubuntu 22.04 LTS (`localhost`-bound production WSGI server, non-root user, persistent SQLite/file volume).
- **Video Sources:** Single video source at a time — recorded MP4/AVI video file (720p reference) or one configured RTSP stream (subject to Day 8 checkpoint; fallback to recording-only if RTSP blocks).
- **Core Detection Classes:** `person`, `helmet` / `no_helmet`, `vest` / `no_vest` (with explicit `UNKNOWN` state when confidence/visibility is insufficient or models are unavailable).
- **Zone Rules:** Camera-specific persistent restricted-zone polygons evaluated via bottom-centre ground point of tracked workers.
- **Incidents & Exports:** Repeated-evidence confirmation, cooldown, acknowledgement separate from resolution, saved snapshot evidence, and UTC JSON/CSV exports.
- **Deferred (Out of Scope for Pilot):** Fire/smoke, structural cracks/optical flow, liquid spills, monocular distance estimation, 4WD robot/ESP32 control, physical sensor hardware, multi-camera streams, and Raspberry Pi/Jetson deployment.

### Proposed Quantitative Evaluation Targets (Week 3 Acceptance)
| Target Metric | Agreed Target | Baseline Status (Day 1) |
| :--- | :--- | :--- |
| **Event Precision (PPE & Zone separately)** | **≥ 90%** | Not yet evaluated on labelled clips; raw baseline shows false helmet/vest misses & false flame alerts |
| **Event Recall (PPE & Zone separately)** | **≥ 85%** | Not yet evaluated; `construction_workers.jpg` missed 2 vests & 1 visible helmet |
| **Processing Speed (one 720p source, CPU)** | **≥ 3.0 FPS** | **3.81 FPS** warm (`262.5 ms`) at 800×530 *with all 5 models*; removing deferred modules frees ~178 ms/frame |
| **Publish Delay (95% of decoded frames)** | **≤ 2.0 s** (with incident confirmation delay reported separately) | `0.26 s` warm / `0.65 s` cold single-frame; no async worker queue yet |

### Supervisor Sign-Off Record
- **Supervisor:** Dr. G. Usha
- **Supported Conditions Confirmed:** `[ ] Recorded video only` / `[ ] Recorded video + RTSP`
- **Targets Approved:** `[ ] Yes` / `[ ] Revised: ________________________`
- **Date & Signature:** `________________________`

---

## 6. Day 1 Daily Note
- **What works:** Image demo (`demo.py`) and Flask dashboard (`app.py`) both run end-to-end on Ubuntu 22.04 CPU (`3.81 FPS` warm, `373 MB` RSS after analysis) after switching to `opencv-python-headless` and fixing OpenCV 5.1 `HoughLinesP` unpacking.
- **What was tested:** Full CLI trace (`demo.py`), multi-run CPU/RSS profiling (`ubuntu_day1_trace.py`), and dashboard HTTP endpoint checks (`GET /`, `/api/status`, `/api/samples`, `POST /api/analyze`) inside WSL Ubuntu 22.04.
- **What remains blocked / next for Day 2:** `ppe_yolov8n.pt` has no `vest`/`no_vest` class and `ppe6_yolov8n.pt` missed both orange vests on `construction_workers.jpg` while `ppe_detector.py` uses unsafe `"vest"` substring matching; Day 2 will record model checksums/licences, inspect label reliability, replace substring matching with explicit label maps, preserve negative labels, and add regression tests.
