"""
PPE & Safety Gear Compliance Detector
Detects safety gear presence and flags safety gaps using explicit canonical label mappings.
"""
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from ultralytics import YOLO


# Explicit raw-label -> (canonical_gear, polarity) mapping.
# Substring matching (e.g. "vest" in label) is intentionally disallowed so negative
# classes like "no-vest" or unknown labels can never be treated as positive gear.
PPE_LABEL_MAP: Dict[str, Tuple[str, str]] = {
    "helmet": ("helmet", "positive"),
    "hardhat": ("helmet", "positive"),
    "no_helmet": ("helmet", "negative"),
    "no-helmet": ("helmet", "negative"),
    "no_hardhat": ("helmet", "negative"),
    "no-hardhat": ("helmet", "negative"),
    "vest": ("vest", "positive"),
    "safety_vest": ("vest", "positive"),
    "safety-vest": ("vest", "positive"),
    "no_vest": ("vest", "negative"),
    "no-vest": ("vest", "negative"),
    "no_safety_vest": ("vest", "negative"),
    "no-safety-vest": ("vest", "negative"),
    "glove": ("gloves", "positive"),
    "gloves": ("gloves", "positive"),
    "no_glove": ("gloves", "negative"),
    "no-glove": ("gloves", "negative"),
    "no_gloves": ("gloves", "negative"),
    "no-gloves": ("gloves", "negative"),
    "goggles": ("goggles", "positive"),
    "no_goggles": ("goggles", "negative"),
    "no-goggles": ("goggles", "negative"),
    "mask": ("mask", "positive"),
    "no_mask": ("mask", "negative"),
    "no-mask": ("mask", "negative"),
    "shoes": ("safety_shoes", "positive"),
    "safety_shoe": ("safety_shoes", "positive"),
    "safety_shoes": ("safety_shoes", "positive"),
    "no_shoes": ("safety_shoes", "negative"),
    "no-shoes": ("safety_shoes", "negative"),
    "no_safety_shoe": ("safety_shoes", "negative"),
    "no-safety-shoe": ("safety_shoes", "negative"),
    "no_safety_shoes": ("safety_shoes", "negative"),
    "no-safety-shoes": ("safety_shoes", "negative"),
}

ALL_CANONICAL_GEARS = ("helmet", "vest", "gloves", "goggles", "mask", "safety_shoes")


def map_ppe_label(raw_label: str) -> Optional[Tuple[str, str]]:
    """
    Maps a raw model class name to (canonical_gear, polarity) using an explicit allowlist.
    Returns None for unmapped/unknown labels instead of falling back to substring checks.
    """
    if not isinstance(raw_label, str):
        return None
    normalized = raw_label.strip().lower()
    return PPE_LABEL_MAP.get(normalized)


def canonical_class_name(gear: str, polarity: str) -> str:
    """Returns canonical normalized class label (e.g., 'vest' or 'no_vest')."""
    return gear if polarity == "positive" else f"no_{gear}"


class PPEDetector:
    """
    Evaluates worker safety compliance using deep vision models and explicit label mapping.
    Supports dual-model ensemble for hardhat/no-hardhat, safety vests, gloves, goggles, mask, and shoes.
    """

    def __init__(self, ppe_model_path: str, vest_model_path: str = None, conf_threshold: float = 0.35):
        self.conf_threshold = conf_threshold

        # Primary PPE model (ppe_yolov8n.pt)
        self.model_ppe = YOLO(ppe_model_path) if ppe_model_path and os.path.exists(ppe_model_path) else None

        # Secondary PPE model (ppe6_yolov8n.pt)
        self.model_vest = YOLO(vest_model_path) if vest_model_path and os.path.exists(vest_model_path) else None

        # Required PPE checklist for standard construction/industrial pilot
        self.mandatory_ppe = ["helmet", "vest"]
        self.recommended_ppe = ["goggles", "gloves", "mask", "safety_shoes"]

    def _box_overlap_score(self, parent_box: List[float], child_box: List[float], threshold_overlap: float = 0.35) -> float:
        """
        Returns a positive overlap score in (0, 1+] if child_box belongs inside parent_box,
        or 0.0 if it does not match.
        """
        px1, py1, px2, py2 = parent_box
        cx1, cy1, cx2, cy2 = child_box

        ix1 = max(px1, cx1)
        iy1 = max(py1, cy1)
        ix2 = min(px2, cx2)
        iy2 = min(py2, cy2)

        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0

        intersection = (ix2 - ix1) * (iy2 - iy1)
        child_area = max(1.0, (cx2 - cx1) * (cy2 - cy1))
        overlap_ratio = intersection / child_area

        ccx = (cx1 + cx2) / 2.0
        ccy = (cy1 + cy2) / 2.0
        center_inside = (px1 <= ccx <= px2) and (py1 <= ccy <= py2)

        if center_inside:
            # Prefer tight overlaps when breaking ties across overlapping workers
            return 1.0 + overlap_ratio
        if overlap_ratio >= threshold_overlap:
            return overlap_ratio
        return 0.0

    def _box_contains(self, parent_box: List[float], child_box: List[float], threshold_overlap: float = 0.35) -> bool:
        """Checks if child_box is contained within or overlaps with parent_box."""
        return self._box_overlap_score(parent_box, child_box, threshold_overlap) > 0.0

    def _extract_model_detections(
        self,
        model: Any,
        frame: np.ndarray,
        source_name: str,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Runs inference on a single YOLO model and maps labels explicitly."""
        mapped_items: List[Dict[str, Any]] = []
        unmapped_items: List[Dict[str, Any]] = []

        if model is None:
            return mapped_items, unmapped_items

        results = model(frame, conf=self.conf_threshold, verbose=False)[0]
        for box in results.boxes:
            cls_id = int(box.cls[0])
            raw_name = str(model.names[cls_id])
            conf = float(box.conf[0])
            coords = [float(v) for v in box.xyxy[0]]

            mapped = map_ppe_label(raw_name)
            if mapped is None:
                unmapped_items.append({
                    "raw_class": raw_name,
                    "confidence": round(conf, 3),
                    "bbox": coords,
                    "source": source_name,
                })
                continue

            gear, polarity = mapped
            mapped_items.append({
                "class": canonical_class_name(gear, polarity),
                "raw_class": raw_name,
                "gear": gear,
                "polarity": polarity,
                "confidence": round(conf, 3),
                "bbox": coords,
                "source": source_name,
            })

        return mapped_items, unmapped_items

    def _zone_for_gear(self, p_box: List[float], gear: str) -> Tuple[List[float], float]:
        """Returns the anatomical sub-box and overlap threshold for a given canonical gear."""
        h = max(1.0, p_box[3] - p_box[1])
        if gear in ("helmet", "goggles", "mask"):
            return [p_box[0], p_box[1], p_box[2], p_box[1] + 0.35 * h], 0.20
        if gear == "vest":
            return [p_box[0], p_box[1] + 0.18 * h, p_box[2], p_box[1] + 0.78 * h], 0.25
        if gear == "safety_shoes":
            return [p_box[0], p_box[1] + 0.65 * h, p_box[2], p_box[3]], 0.20
        # Gloves can appear anywhere around the worker's arms/body
        return p_box, 0.20

    def detect(self, frame: np.ndarray, person_boxes: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Run PPE detection on input frame.

        Args:
            frame: BGR numpy image
            person_boxes: Optional list of pre-detected person bounding boxes

        Returns:
            Dict containing raw detections, unmapped detections, worker compliance reports,
            and safety violations.
        """
        raw_items: List[Dict[str, Any]] = []
        unmapped_items: List[Dict[str, Any]] = []
        violations: List[Dict[str, Any]] = []
        worker_reports: List[Dict[str, Any]] = []

        # 1. Run Primary PPE Model
        m_ppe, u_ppe = self._extract_model_detections(self.model_ppe, frame, "ppe_primary")
        raw_items.extend(m_ppe)
        unmapped_items.extend(u_ppe)

        # 2. Run Secondary PPE Model (preserves all mapped classes, not just vest)
        m_vest, u_vest = self._extract_model_detections(self.model_vest, frame, "ppe_vest")
        raw_items.extend(m_vest)
        unmapped_items.extend(u_vest)

        # 3. Exclusive assignment for positive PPE items so one item never satisfies 2 workers
        best_worker_for_positive: Dict[int, int] = {}
        if person_boxes:
            for item_idx, item in enumerate(raw_items):
                if item["polarity"] != "positive":
                    continue
                best_score = 0.0
                best_worker_idx = -1
                for w_idx, person in enumerate(person_boxes):
                    zone_box, thresh = self._zone_for_gear(person["bbox"], item["gear"])
                    score = self._box_overlap_score(zone_box, item["bbox"], thresh)
                    if score > best_score:
                        best_score = score
                        best_worker_idx = w_idx
                if best_worker_idx >= 0:
                    best_worker_for_positive[item_idx] = best_worker_idx

        matched_negative_indices = set()

        # 4. Evaluate each worker with negative-precedence and conflict preservation
        if person_boxes:
            for w_idx, person in enumerate(person_boxes):
                p_box = person["bbox"]
                detected_gear: List[str] = []
                missing_gear: List[str] = []
                conflicting_gear: List[str] = []
                negative_labels: List[str] = []

                for gear in ALL_CANONICAL_GEARS:
                    zone_box, thresh = self._zone_for_gear(p_box, gear)

                    has_pos = any(
                        best_worker_for_positive.get(item_idx) == w_idx
                        and raw_items[item_idx]["gear"] == gear
                        for item_idx in range(len(raw_items))
                    )

                    matching_negs = [
                        item_idx
                        for item_idx, item in enumerate(raw_items)
                        if item["polarity"] == "negative"
                        and item["gear"] == gear
                        and self._box_contains(zone_box, item["bbox"], thresh)
                    ]
                    has_neg = len(matching_negs) > 0
                    matched_negative_indices.update(matching_negs)

                    if has_neg:
                        negative_labels.append(f"no_{gear}")

                    if has_pos and has_neg:
                        # Conflict: never allow a positive box to override a negative violation
                        conflicting_gear.append(gear)
                        missing_gear.append(gear)
                    elif has_neg:
                        missing_gear.append(gear)
                    elif has_pos:
                        detected_gear.append(gear)
                    elif gear in self.mandatory_ppe:
                        missing_gear.append(gear)

                is_compliant = (
                    all(g in detected_gear for g in self.mandatory_ppe)
                    and len(missing_gear) == 0
                    and len(conflicting_gear) == 0
                )

                worker_report = {
                    "worker_id": w_idx + 1,
                    "bbox": p_box,
                    "confidence": person["confidence"],
                    "is_compliant": is_compliant,
                    "detected_gear": detected_gear,
                    "missing_gear": missing_gear,
                    "conflicting_gear": conflicting_gear,
                    "negative_labels": negative_labels,
                    "status": "COMPLIANT" if is_compliant else "NON_COMPLIANT",
                }
                worker_reports.append(worker_report)

                if not is_compliant:
                    conflict_note = (
                        f" (Conflict: {', '.join(conflicting_gear)})"
                        if conflicting_gear
                        else ""
                    )
                    violations.append({
                        "type": "WORKER_NON_COMPLIANT",
                        "worker_id": w_idx + 1,
                        "gear": ", ".join(missing_gear),
                        "conflicting_gear": conflicting_gear,
                        "severity": "CRITICAL" if any(g in self.mandatory_ppe for g in missing_gear) else "WARNING",
                        "message": f"Worker #{w_idx + 1} Missing: {', '.join(missing_gear)}{conflict_note}",
                        "bbox": p_box,
                        "confidence": person["confidence"],
                    })

        # 5. Preserve unassociated negative detections (when no person box matched them)
        for item_idx, item in enumerate(raw_items):
            if item["polarity"] == "negative" and item_idx not in matched_negative_indices:
                gear = item["gear"]
                violations.append({
                    "type": "MISSING_PPE",
                    "gear": gear,
                    "raw_class": item["raw_class"],
                    "severity": "CRITICAL" if gear in self.mandatory_ppe else "WARNING",
                    "message": f"Active Violation: Missing {gear.replace('_', ' ').title()} detected!",
                    "bbox": item["bbox"],
                    "confidence": item["confidence"],
                })

        return {
            "raw_detections": raw_items,
            "unmapped_detections": unmapped_items,
            "worker_reports": worker_reports,
            "violations": violations,
            "total_violations": len(violations),
            "compliance_rate": self._compute_compliance_rate(worker_reports),
        }

    def _compute_compliance_rate(self, worker_reports: List[Dict[str, Any]]) -> float:
        if not worker_reports:
            return 100.0
        compliant_count = sum(1 for w in worker_reports if w["is_compliant"])
        return round((compliant_count / len(worker_reports)) * 100.0, 1)
