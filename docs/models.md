# BuildSentinel Model Manifest

Machine-readable manifest: [models/manifest.json](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/models/manifest.json)

This manifest records the exact SHA-256 checksums, file sizes, task types, embedded class labels, and provenance/licence status of every `.pt` checkpoint in `models/`. Any model whose original dataset or training author could not be verified from repository records is explicitly marked **UNKNOWN**.

---

## 1. Model Inventory & Checksums

| ID | File | Bytes | SHA-256 | Task | Pilot Status | Source | Licence |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `general` | [yolov8n.pt](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/models/yolov8n.pt) | `6,549,796` | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` | `detect` | **Active** (`person` only for pilot) | Ultralytics official YOLOv8n COCO pretrained (`coco.yaml`, v`8.0.0.dev0`, `2022-12-30`) | `AGPL-3.0` (Ultralytics) — confirm commercial/pilot terms |
| `ppe` | [ppe_yolov8n.pt](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/models/ppe_yolov8n.pt) | `6,227,704` | `31eccdc8317f0b65d6265807f687b50c88c91d81d039aeba13ad4e880ec21359` | `detect` | **Active** (PPE primary) | **UNKNOWN** (embedded `D:\dev\yolov5\datasets\PPEs-7/data.yaml`, v`8.0.21`, `2023-01-29`) | **UNKNOWN** |
| `ppe_vest` | [ppe6_yolov8n.pt](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/models/ppe6_yolov8n.pt) | `5,625,014` | `07172ef3ae9e256c40a1fb0ce3eefe5547d90170645aa73dded0fffc382cdb31` | `detect` | **Active** (PPE secondary) | **UNKNOWN** (embedded `/content/drive/MyDrive/PPE_Dataset_new/data.yaml`, v`8.3.0`, `2025-11-25`) | **UNKNOWN** |
| `fire_smoke` | [fire_smoke_yolov8n.pt](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/models/fire_smoke_yolov8n.pt) | `6,775,651` | `62f990f60e2383576b6a201da0f62464b2943ed07a6fad2817fb97e1dfca7cc8` | `segment` | **Deferred** | **UNKNOWN** (embedded `data.yaml`, v`8.0.231`, `2024-01-26`) | **UNKNOWN** |
| `crack` | [crack_yolov8n.pt](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/models/crack_yolov8n.pt) | `6,253,795` | `abdfa55f5f39f0d779fd34d4fefa142d8511065089d8b89b14c79ea5fd381514` | `detect` | **Deferred** | **UNKNOWN** (embedded `/home/default/src/training/dataset_det/data.yaml`, v`8.3.73`, `2025-02-07`) | **UNKNOWN** |

---

## 2. Verified Embedded Class Labels

### `yolov8n.pt` (80 COCO classes)
- Used by the pilot for class `0: 'person'`.
- Full 80-class map is stored in [models/manifest.json](file:///c:/Users/LENOVO/OneDrive/Desktop/BuildSentinel/models/manifest.json).

### `ppe_yolov8n.pt` (10 classes)
```python
{
    0: "glove",
    1: "goggles",
    2: "helmet",
    3: "mask",
    4: "no_glove",
    5: "no_goggles",
    6: "no_helmet",
    7: "no_mask",
    8: "no_shoes",
    9: "shoes",
}
```
- **Important coverage gap:** Contains **no `vest` or `no_vest` class**.
- **Serialization note:** Trained under Ultralytics `8.0.21` (`ultralytics.yolo` legacy namespace). Direct `torch.load()` raises `ModuleNotFoundError: No module named 'ultralytics.yolo'`; load through `ultralytics.YOLO(...)`.

### `ppe6_yolov8n.pt` (6 classes)
```python
{
    0: "Gloves",
    1: "Vest",
    2: "goggles",
    3: "helmet",
    4: "mask",
    5: "safety_shoe",
}
```
- **Important coverage gap:** Contains **positive classes only** (no `no_vest` / `no_helmet` classes) and mixed capitalization (`Gloves`, `Vest`).
- **Observed recall limitation (Day 1 baseline):** Missed both visible orange vests on `demo_assets/construction_workers.jpg`.

### `fire_smoke_yolov8n.pt` (1 class, deferred)
```python
{0: "fireorsmoke"}
```
- Single merged segmentation class (`segment`), not separate `fire` and `smoke` classes.

### `crack_yolov8n.pt` (1 class, deferred)
```python
{0: "crack"}
```

---

## 3. Canonical Label Mapping Policy (`src/detectors/ppe_detector.py`)

Substring matching (such as `"vest" in cls_name`) is banned because negative labels (`no_vest`, `no-vest`) contain the positive gear substring. Every raw label must match an explicit entry in `PPE_LABEL_MAP` producing `(canonical_gear, polarity)` where `polarity` is `"positive"` or `"negative"`:

| Raw Model Label(s) | Canonical Gear | Polarity |
| :--- | :--- | :--- |
| `"helmet"`, `"hardhat"` | `helmet` | `positive` |
| `"no_helmet"`, `"no-helmet"`, `"no_hardhat"`, `"no-hardhat"` | `helmet` | `negative` |
| `"vest"`, `"safety_vest"`, `"safety-vest"` | `vest` | `positive` |
| `"no_vest"`, `"no-vest"`, `"no_safety_vest"`, `"no-safety-vest"` | `vest` | `negative` |
| `"glove"`, `"gloves"` | `gloves` | `positive` |
| `"no_glove"`, `"no-glove"`, `"no_gloves"`, `"no-gloves"` | `gloves` | `negative` |
| `"goggles"` | `goggles` | `positive` |
| `"no_goggles"`, `"no-goggles"` | `goggles` | `negative` |
| `"mask"` | `mask` | `positive` |
| `"no_mask"`, `"no-mask"` | `mask` | `negative` |
| `"shoes"`, `"safety_shoe"`, `"safety_shoes"` | `safety_shoes` | `positive` |
| `"no_shoes"`, `"no-shoes"`, `"no_safety_shoe"`, `"no-safety-shoe"`, `"no_safety_shoes"`, `"no-safety-shoes"` | `safety_shoes` | `negative` |

Any label outside `PPE_LABEL_MAP` is recorded as unmapped/unknown and **never** inferred by substring matching.
