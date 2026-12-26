# BuildSentinel — Day 2 Flagged Issues & Action Plan

**Scope:** Day 2 — *Verify models and fix label handling* ([setinel_4_week_plan.md](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/setinel_4_week_plan.md#L30-L39))  
**Goal:** Record complete model provenance/checksums/labels, eliminate unsafe substring matching, preserve negative & conflicting PPE labels, and lock in regression tests so a `helmet` + `no-vest` case can never report `COMPLIANT`.

---

## Summary of Everything Wrong Flagged for Day 2

| ID | Severity | Area | Root Cause | Location |
| :--- | :--- | :--- | :--- | :--- |
| **D2-01** | **P0** | Substring Matching | `"vest" in cls_name` treats `no_vest` / `no-vest` as wearing a vest | [ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L92), [L145](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L145) |
| **D2-02** | **P0** | Conflict Precedence | `if has_helmet:` runs before `elif has_no_helmet:`, silently hiding `no_helmet` | [ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L129-L141) |
| **D2-03** | **P0** | Discarded Model Classes | `model_vest` drops `Gloves`, `goggles`, `helmet`, `mask`, `safety_shoe`; dead code on `safety_shoe` | [ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L88-L98), [L157](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L157) |
| **D2-04** | **P1** | Model Provenance & Manifest | No SHA-256 checksums, licences, or origins recorded; `ppe_yolov8n.pt` uses legacy `ultralytics.yolo` pickle paths | `models/*.pt` |
| **D2-05** | **P1** | Contradictory Violation State | `h <= 120` with no vest sets `NON_COMPLIANT` with `missing_gear = []` and renders `[VIOLATION: NO ]` | [ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L152-L176), [visualizer.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/visualizer.py#L106-L108) |
| **D2-06** | **P1** | Case/Format & Alert Duplication | Case-sensitive checks (`["no_helmet", "no-helmet"]`), ignored worker negative gear (`no_glove`, `no_shoes`), duplicate alerts across Steps 3 & 4 | [ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L100-L185) |
| **D2-07** | **P1** | Global `len(raw_items) > 0` Heuristic | Any unrelated detection in the frame forces missing-helmet flags on every worker | [ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L140) |
| **D2-08** | **P1** | Non-Exclusive Assignment | One helmet/vest detection can satisfy multiple overlapping workers | [ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L116-L162) |
| **D2-09** | **P1** | Model Label/Recall Gap | `ppe_yolov8n.pt` lacks `vest`/`no_vest`; `ppe6_yolov8n.pt` lacks negative classes & missed orange vests on `construction_workers.jpg` | `models/ppe_yolov8n.pt`, `models/ppe6_yolov8n.pt` |
| **D2-10** | **P0** | Zero Label Tests | `test_system.py` has no tests for positive, negative, conflicting, or unmapped labels | [test_system.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/test_system.py#L74-L80) |

---

## Detailed Breakdown of Each Issue

### D2-01 — Unsafe Substring Matching Turns `no_vest` into `vest` (P0)
- **Where:** [src/detectors/ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L92) (`if "vest" in cls_name:`) and [L145](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L145) (`"vest" in item["class"].lower()`).
- **What is wrong:** Any label containing the substring `"vest"`—including negative classes such as `"no_vest"`, `"no-vest"`, or `"without_vest"`—matches `"vest" in ...` as **positive vest presence**.
- **Impact:** Directly violates Day 2 acceptance: a worker detected with `helmet` + `no-vest` could evaluate as `has_vest = True` and `COMPLIANT`.
- **Day 2 Fix:** Replace all substring checks with an explicit canonical label map (`EXPLICIT_LABEL_MAP`) mapping exact raw class strings (case-folded safely against a fixed allowlist) to `(gear, polarity)` pairs such as `("vest", "positive")` vs `("vest", "negative")`. Unknown labels must never match by substring.

---

### D2-02 — Positive Detection Silently Hides Conflicting Negative Detection (P0)
- **Where:** [src/detectors/ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L129-L141).
- **What is wrong:**
  ```python
  if has_helmet:
      detected_gear.append("helmet")
  elif has_no_helmet or len(raw_items) > 0:
      missing_gear.append("helmet")
  ```
  If both `helmet` and `no_helmet` overlap the same worker's `head_zone`, `if has_helmet:` runs first and `has_no_helmet` is ignored in the worker report. Meanwhile, Step 3 (lines `101–112`) still emits a standalone `MISSING_PPE` alert, producing contradictory output (`worker_reports` says compliant on helmet, `violations` says missing helmet).
- **Impact:** Safety violations can be masked by a single false-positive bounding box.
- **Day 2 Fix:** Preserve both positive and negative evidence on every gear item. If a negative label (`no_helmet`, `no-vest`, etc.) OR a positive+negative conflict occurs for a worker, never mark that gear satisfied (`COMPLIANT` must be impossible; mark `NON_COMPLIANT` on negative detection, and record the conflict explicitly).

---

### D2-03 — Secondary PPE Model Discards 5 of 6 Classes & Leaves `safety_shoe` Unreachable (P0)
- **Where:** [src/detectors/ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L85-L98) and [L157](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L157).
- **What is wrong:** `ppe6_yolov8n.pt` contains 6 classes (`{0: 'Gloves', 1: 'Vest', 2: 'goggles', 3: 'helmet', 4: 'mask', 5: 'safety_shoe'}`), including mixed-case names (`Gloves`, `Vest`). Lines `92–98` only retain items where `"vest" in cls_name` and silently discard `Gloves`, `goggles`, `helmet`, `mask`, and `safety_shoe`. Consequently, line `157` (`item["class"] in ["shoes", "safety_shoe"]`) is dead code for `safety_shoe`.
- **Day 2 Fix:** Map all classes from both `ppe_yolov8n.pt` and `ppe6_yolov8n.pt` explicitly into canonical labels (`helmet`, `vest`, `gloves`, `goggles`, `mask`, `shoes`) with explicit polarity (`positive` / `negative`), preserving source provenance (`ppe_primary` / `ppe_vest`).

---

### D2-04 — Missing Model Manifest, Checksums, Licences & Legacy Serialization (P1)
- **Where:** `models/*.pt` (inspected directly on Day 1/Day 2).
- **Verified Inventory & Gaps:**

| Model | Bytes | SHA-256 | Embedded `data` Path (in ckpt) | Ultralytics Version & Date | Actual Classes (`names`) | Provenance / Licence Status |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `yolov8n.pt` | 6,549,796 | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` | `coco.yaml` | `8.0.0.dev0` (`2022-12-30`) | 80 COCO classes (`0: 'person'`, ...) | Official Ultralytics YOLOv8n COCO pretrained (`AGPL-3.0` / Ultralytics licence — confirm commercial pilot terms) |
| `ppe_yolov8n.pt` | 6,227,704 | `31eccdc8317f0b65d6265807f687b50c88c91d81d039aeba13ad4e880ec21359` | `D:\dev\yolov5\datasets\PPEs-7/data.yaml` | `8.0.21` (`2023-01-29`) | `{0: 'glove', 1: 'goggles', 2: 'helmet', 3: 'mask', 4: 'no_glove', 5: 'no_goggles', 6: 'no_helmet', 7: 'no_mask', 8: 'no_shoes', 9: 'shoes'}` | **UNKNOWN** external source/licence (`PPEs-7` local Windows path); uses legacy `ultralytics.yolo` pickle path (fails direct `torch.load`) |
| `ppe6_yolov8n.pt` | 5,625,014 | `07172ef3ae9e256c40a1fb0ce3eefe5547d90170645aa73dded0fffc382cdb31` | `/content/drive/MyDrive/PPE_Dataset_new/data.yaml` | `8.3.0` (`2025-11-25`) | `{0: 'Gloves', 1: 'Vest', 2: 'goggles', 3: 'helmet', 4: 'mask', 5: 'safety_shoe'}` | **UNKNOWN** external Colab/Google Drive training origin & dataset licence |
| `fire_smoke_yolov8n.pt` | 6,775,651 | `62f990f60e2383576b6a201da0f62464b2943ed07a6fad2817fb97e1dfca7cc8` | `data.yaml` | `8.0.231` (`2024-01-26`) | `{0: 'fireorsmoke'}` (`segment` task) | **UNKNOWN** source/licence (deferred for pilot) |
| `crack_yolov8n.pt` | 6,253,795 | `abdfa55f5f39f0d779fd34d4fefa142d8511065089d8b89b14c79ea5fd381514` | `/home/default/src/training/dataset_det/data.yaml` | `8.3.73` (`2025-02-07`) | `{0: 'crack'}` | **UNKNOWN** source/licence (deferred for pilot) |

- **What is wrong:** None of these checksums, sources, licences, or label differences were documented in the repo; `README.md` / `PRESENTATION_GUIDE.md` cite `> 92% mAP` without dataset or model lineage.
- **Day 2 Fix:** Create `docs/models.md` (and/or `models/manifest.json`) recording exact SHA-256 hashes, file sizes, embedded class maps, known/unknown provenance & licence status, and pilot usage status (`active` vs `deferred`).

---

### D2-05 — Contradictory `NON_COMPLIANT` Status with Empty `missing_gear` & Broken HUD Label (P1)
- **Where:** [src/detectors/ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L152-L176) and [src/visualizer.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/visualizer.py#L106-L108).
- **What is wrong:** When a worker bounding box has height `h <= 120` px and no vest is found, line `152` skips appending `"vest"` to `missing_gear`, yet line `163` still requires `"vest" in detected_gear` to be `is_compliant = True`.
  - Result: `status = "NON_COMPLIANT"`, `missing_gear = []`, line `176` (`if not is_compliant and missing_gear:`) emits **zero** violation alerts, and `visualizer.py` renders `"WORKER #1 [VIOLATION: NO ]"`.
- **Day 2 Fix:** Ensure `status`, `missing_gear`, `violations`, and HUD rendering stay strictly consistent (and prepare cleanly for Day 3's `UNKNOWN` state when worker size/visibility `h <= 120` is insufficient to confirm vest status).

---

### D2-06 — Case-Sensitive Negative Checks, Unassociated Gear, and Duplicate Alerts (P1)
- **Where:** [src/detectors/ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L100-L185).
- **What is wrong:**
  - Step 3 uses `cls.startswith("no_") or cls.startswith("no-")` on lowercased names, whereas Step 4 (`L134`) checks `item["class"] in ["no_helmet", "no-helmet"]` without normalization.
  - Negative detections other than `no_helmet` (`no_glove`, `no_goggles`, `no_shoes`, `no_mask`) are never associated with workers in `worker_reports`, while `no_helmet` creates **two alerts** (one raw `MISSING_PPE` in Step 3 + one `WORKER_NON_COMPLIANT` in Step 4).
- **Day 2 Fix:** Normalize all raw detections once through explicit label mappings; attach worker-overlapping negative detections to that worker cleanly without losing unassociated scene violations or silently double-counting identical `no_helmet`/`no_vest` events.

---

### D2-07 — `len(raw_items) > 0` Cross-Triggers False Missing-Helmet Violations (P1)
- **Where:** [src/detectors/ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L140).
- **What is wrong:** `elif has_no_helmet or len(raw_items) > 0:` marks a worker as missing a helmet whenever *any* PPE box (e.g., `no_glove` or another worker's `vest`) exists anywhere in the image. Conversely, if `raw_items` is completely empty, no worker gets flagged missing a helmet even if multiple bare-headed workers are visible.
- **Day 2 Fix:** Decouple per-worker helmet evaluation from unrelated `raw_items` elsewhere in the frame, explicitly distinguishing detected `no_helmet` evidence from "helmet not detected" (and paving the way for Day 3's `UNKNOWN` state when confidence/visibility is low or models are missing).

---

### D2-08 — Non-Exclusive PPE-to-Worker Assignment (P1)
- **Where:** [src/detectors/ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L116-L162).
- **What is wrong:** Each worker independently checks `_box_contains(...)` against all `raw_items`. Two workers standing side-by-side or overlapping can both claim the **same** single `helmet` or `vest` bounding box.
- **Day 2 Fix:** Track assigned PPE item indices (e.g., best IoU / containment match) so one physical PPE detection is assigned to at most one worker (aligned with Day 2/Day 9 rules).

---

### D2-09 — Model Class Coverage & Recall Limitations Observed on Baseline (P1)
- **Where:** `models/ppe_yolov8n.pt`, `models/ppe6_yolov8n.pt`, tested on `demo_assets/construction_workers.jpg`.
- **What is wrong:**
  - `ppe_yolov8n.pt` has **no `vest` or `no_vest` class** (only gloves, goggles, helmet, mask, shoes, and their `no_*` counterparts).
  - `ppe6_yolov8n.pt` has `Vest`, `helmet`, `Gloves`, `goggles`, `mask`, `safety_shoe`, **no negative classes**, and missed both visible orange vests on `construction_workers.jpg` during Day 1 testing (while `ppe_yolov8n.pt` missed Worker #2's visible orange hardhat).
- **Day 2 Fix:** Document this coverage asymmetry and observed baseline recall gap in the model manifest (`docs/models.md`) so the team knows negative `no-vest` detections cannot come from either current `.pt` file unless a vest-negative model is added, while ensuring the code handles `no-vest` / `no_vest` properly when present or tested.

---

### D2-10 — No Regression Tests for PPE Labels or Conflicts (P0)
- **Where:** [test_system.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/test_system.py#L74-L80).
- **What is wrong:** Current verification only checks that top-level keys (`"ppe"`, `"obstacles"`, etc.) exist on a synthetic drawing. There are no unit tests verifying:
  1. Positive labels (`helmet` + `Vest` → `COMPLIANT`)
  2. Negative labels (`no-vest`, `no_helmet`, and specifically **`helmet` + `no-vest` → never `COMPLIANT`**)
  3. Conflicting labels (`helmet` + `no_helmet` or `Vest` + `no-vest` on the same worker)
  4. Mixed-case / hyphenated / `ppe6_yolov8n.pt` labels (`Vest`, `Gloves`, `safety_shoe`)
  5. Unrecognized / unmapped labels not matching via substrings
- **Day 2 Fix:** Add a dedicated `tests/test_ppe_labels.py` suite (runnable offline with mocked detections, no GPU or real camera required) covering all 5 cases.

---

## Day 2 Execution Checklist (Done Criteria)
- [ ] **Deliverable 1:** `docs/models.md` (and/or `models/manifest.json`) with SHA-256 checksums, file sizes, embedded class maps, known/unknown provenance & licences, and known recall gaps.
- [ ] **Deliverable 2:** Updated [src/detectors/ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py) (and any label display fix in [src/visualizer.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/visualizer.py)) using explicit canonical label mappings, negative label preservation, conflict handling, exclusive assignment, and consistent violation payloads.
- [ ] **Deliverable 3:** Passing regression tests in `tests/test_ppe_labels.py` proving positive, negative, conflicting, and `helmet` + `no-vest` cases behave safely.
