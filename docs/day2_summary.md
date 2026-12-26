# BuildSentinel — Day 2 Summary: Issues, Actions Taken & Verified Results

**Checklist Item:** Day 2 — *Verify models and fix label handling* ([setinel_4_week_plan.md](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/setinel_4_week_plan.md#L30-L39))  
**Related Docs:** [docs/models.md](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/docs/models.md) | [models/manifest.json](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/models/manifest.json) | [docs/day2_issues_and_plan.md](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/docs/day2_issues_and_plan.md)

---

## 1. What Were the Issues?

1. **Missing Model Provenance, Checksums, Licences & Class Documentation**
   - None of the five `.pt` checkpoints in `models/` had recorded SHA-256 checksums, licences, origins, or embedded class inventories.
   - `ppe_yolov8n.pt` (10 classes) has **no `vest` or `no_vest` class** and uses legacy `ultralytics.yolo` pickle paths (`8.0.21`), while `ppe6_yolov8n.pt` (6 mixed-case classes) contains **positive classes only** (`Gloves`, `Vest`, `goggles`, `helmet`, `mask`, `safety_shoe`) and missed visible orange vests on `demo_assets/construction_workers.jpg`.
   - Four custom models (`ppe_yolov8n.pt`, `ppe6_yolov8n.pt`, `fire_smoke_yolov8n.pt`, `crack_yolov8n.pt`) have unverified third-party origins and licences.

2. **Dangerous Substring Matching (`"vest" in cls_name`)**
   - [src/detectors/ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py) previously checked `"vest" in cls_name` and `"vest" in item["class"].lower()`, which treated any negative or unrecognized label containing `"vest"` (such as `no_vest` or `no-vest`) as positive vest presence.

3. **Discarded Secondary Model Classes & Unreachable `safety_shoe`**
   - `PPEDetector` discarded 5 of the 6 classes output by `ppe6_yolov8n.pt` (`Gloves`, `goggles`, `helmet`, `mask`, `safety_shoe`), making the `safety_shoe` check dead code.

4. **Positive Labels Overriding Negative Violations on Conflict**
   - `if has_helmet:` ran before `elif has_no_helmet:`, allowing a positive `helmet` detection in `head_zone` to hide an active `no_helmet` violation on the same worker.

5. **Inconsistent Violation States, Duplicate Alerts & Shared Assignments**
   - Workers with height `<= 120 px` and no vest were marked `NON_COMPLIANT` with an empty `missing_gear = []`, skipping worker violation alerts and causing [src/visualizer.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/visualizer.py) to render `[VIOLATION: NO ]`.
   - `elif has_no_helmet or len(raw_items) > 0:` caused unrelated detections elsewhere in the frame to flag missing helmets on other workers.
   - Worker-overlapping negative labels (`no_glove`, etc.) were omitted from worker `missing_gear`, while `no_helmet` generated duplicate alerts (`MISSING_PPE` + `WORKER_NON_COMPLIANT`).
   - One `helmet` or `vest` box could satisfy multiple overlapping workers simultaneously.

6. **No Automated Label or Conflict Tests**
   - [test_system.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/test_system.py) only checked top-level dictionary keys on a synthetic image and had zero tests for positive, negative (`helmet` + `no-vest`), conflicting, or unmapped labels.

---

## 2. What We Did

### A. Created the Model Manifest
- Inspected all 5 checkpoints in `models/` and recorded exact byte sizes, SHA-256 checksums, task types, embedded `names` dicts, training metadata, pilot status (`active` vs `deferred`), and known/unknown provenance in **[models/manifest.json](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/models/manifest.json)** and **[docs/models.md](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/docs/models.md)**.
- Marked the four third-party checkpoints with unverified authors/datasets explicitly as **UNKNOWN**.

### B. Rewrote Label Mapping & Worker Compliance Rules
- Updated **[src/detectors/ppe_detector.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py)**:
  - Replaced substring matching with an explicit allowlist `PPE_LABEL_MAP` and `map_ppe_label()` ([L14-L61](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L14-L61)), mapping exact labels to `(canonical_gear, polarity)` and rejecting unknown/substring-trap strings (`None`).
  - Added `_extract_model_detections()` ([L117-L154](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L117-L154)) so both `ppe_yolov8n.pt` and `ppe6_yolov8n.pt` preserve all valid classes (`Gloves`, `Vest`, `goggles`, `helmet`, `mask`, `safety_shoe`) and record `unmapped_detections` separately.
  - Added exclusive positive-item matching (`best_worker_for_positive` via `_box_overlap_score()`) so a single PPE detection can satisfy at most one worker.
  - Enforced negative-precedence and conflict preservation ([L206-L270](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/detectors/ppe_detector.py#L206-L270)): any negative label (`no-vest`, `no_helmet`, `no_glove`, etc.) or positive+negative conflict adds the item to `missing_gear` / `conflicting_gear` and guarantees `NON_COMPLIANT` (`is_compliant = False`).
  - Removed the `len(raw_items) > 0` and `h > 120` contradictions and stopped duplicating worker-matched negative detections across `MISSING_PPE` and `WORKER_NON_COMPLIANT` while preserving unmatched scene-wide negative detections (`person_boxes=[]`).
- Updated **[src/visualizer.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/src/visualizer.py#L104-L120)**:
  - Guarded against empty `missing_gear` (`[VIOLATION: NO PPE]`) and colored raw PPE boxes using `item.get("polarity") == "negative"`.

### C. Added Regression Tests
- Created **[tests/test_ppe_labels.py](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/tests/test_ppe_labels.py)** containing 11 unit tests covering exact mappings, substring traps, positive `helmet` + `Vest`, `helmet` + `no-vest`, `helmet`/`no_helmet` and `Vest`/`no-vest` conflicts, negative recommended gear (`no_glove`), short workers (`h <= 120`), exclusive assignment across overlapping workers, unassociated negatives, and SHA-256 manifest verification.

---

## 3. What's the Result?

All checks ran on **Ubuntu 22.04.5 LTS** (inside `~/.venv_bs`) after the final edits:

| Verification Check | Result | Observed Outcome |
| :--- | :--- | :--- |
| **`python -m unittest discover -s tests -v`** | **PASS (`11/11`)** | All 11 tests in `tests/test_ppe_labels.py` passed in `0.171s` (`OK`). `helmet` + `no-vest` and all conflict cases reliably produced `NON_COMPLIANT` (`0.0%` compliance), and all 5 model SHA-256 hashes matched `models/manifest.json`. |
| **`python test_system.py`** | **PASS** | Exited `0` (`[SUCCESS] All 5 modules and sensor fusion tested successfully!`). |
| **`python demo.py --image demo_assets/construction_workers.jpg --save /tmp/day2_demo_out.jpg`** | **PASS** | Exited `0` (`Active Alerts: 6` down from `7` previously); Worker #2's `no_glove` detection now attaches directly to Worker #2 (`Worker #2 Missing: helmet, vest, gloves`) instead of emitting a duplicate standalone alert. |

### Day 2 Done Criteria Check
- **Model manifest created (`docs/models.md`, `models/manifest.json`):** Yes — sources, licences (`UNKNOWN` recorded honestly where unverified), SHA-256 checksums, and actual embedded class labels documented.
- **Substring matching replaced & negative labels preserved:** Yes — explicit `PPE_LABEL_MAP` in `src/detectors/ppe_detector.py`.
- **`helmet` + `no-vest` never produces a compliant result:** Verified by automated regression tests (`test_helmet_plus_no_vest_never_compliant`, `test_conflicting_vest_and_no_vest_never_compliant`).
- **Ready for Day 3:** Add `COMPLIANT` / `NON_COMPLIANT` / `UNKNOWN` uncertainty states (insufficient visibility or missing models), stop `simulate_telemetry()` from confirming hazards, validate uploads/sample IDs/zone polygons, and disable deferred detectors.
