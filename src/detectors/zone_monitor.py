"""
Unsafe Zones & Dynamic Geofencing Monitor
Monitors restricted zones, dynamic machinery exclusion perimeters, and visual drop-off hazards.
"""
import copy
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple
from ..config import DEFAULT_UNSAFE_ZONES, PRESET_UNSAFE_ZONES


class UnsafeZoneMonitor:
    """
    Geofence safety manager for hazardous construction and industrial areas.
    Combines user-defined geofences with dynamic scene-aware hazard zones
    (moving vehicle/machinery exclusion buffers and sharp floor drop-offs).
    """

    MACHINERY_CLASSES = {"truck", "bus", "car", "motorcycle", "train"}

    def __init__(
        self,
        initial_zones: List[Dict[str, Any]] = None,
        enable_dynamic_zones: bool = True,
        enable_drop_detection: bool = True,
    ):
        self.zones = copy.deepcopy(initial_zones) if initial_zones is not None else copy.deepcopy(DEFAULT_UNSAFE_ZONES)
        self.enable_dynamic_zones = enable_dynamic_zones
        self.enable_drop_detection = enable_drop_detection

    def add_zone(
        self,
        zone_id: str,
        name: str,
        hazard_type: str,
        polygon_norm: List[List[float]],
        color: Tuple[int, int, int] = (0, 0, 255),
    ):
        """Adds or replaces an unsafe zone using normalized [0.0 - 1.0] polygon vertices."""
        self.zones = [z for z in self.zones if z.get("id") != zone_id]
        self.zones.append({
            "id": zone_id,
            "name": name,
            "type": hazard_type,
            "color": color,
            "polygon": polygon_norm,
        })

    def remove_zone(self, zone_id: str) -> bool:
        """Removes a zone by ID. Returns True if removed."""
        before = len(self.zones)
        self.zones = [z for z in self.zones if z.get("id") != zone_id]
        return len(self.zones) < before

    def clear_zones(self):
        """Clears all manual/preset geofence zones."""
        self.zones = []

    def load_preset_zones(self):
        """Loads optional static CCTV preset geofences."""
        self.zones = copy.deepcopy(PRESET_UNSAFE_ZONES)

    def get_absolute_polygon(self, norm_poly: List[List[float]], img_shape: Tuple[int, int]) -> np.ndarray:
        """Converts normalized [0-1] polygon coordinates to pixel coordinates."""
        h, w = img_shape[:2]
        pts = [[int(max(0, min(w - 1, pt[0] * w))), int(max(0, min(h - 1, pt[1] * h)))] for pt in norm_poly]
        return np.array(pts, dtype=np.int32)

    def is_point_inside(self, point: Tuple[float, float], polygon_pts: np.ndarray) -> Tuple[bool, float]:
        """
        Tests if a point is inside a polygon using OpenCV pointPolygonTest.

        Returns:
            (is_inside, signed_distance)
            signed_distance > 0: inside, = 0: on edge, < 0: outside
        """
        dist = cv2.pointPolygonTest(polygon_pts, (float(point[0]), float(point[1])), measureDist=True)
        return (dist >= 0), float(dist)

    def _build_machinery_zones(self, tracked_entities: List[Dict[str, Any]], img_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        """Generates dynamic exclusion polygons around detected vehicles/heavy machinery."""
        h_img, w_img = img_shape[:2]
        dynamic_zones = []

        for idx, ent in enumerate(tracked_entities):
            cls_name = ent.get("class", "").lower()
            if cls_name not in self.MACHINERY_CLASSES or "bbox" not in ent:
                continue

            x1, y1, x2, y2 = ent["bbox"]
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)

            # Expand ground-contact perimeter horizontally and slightly forward/downward
            pad_x = bw * 0.20
            zone_y1 = y1 + bh * 0.55
            zone_y2 = min(float(h_img - 2), y2 + bh * 0.12)
            zone_x1 = max(2.0, x1 - pad_x)
            zone_x2 = min(float(w_img - 2), x2 + pad_x)

            poly_norm = [
                [zone_x1 / w_img, zone_y1 / h_img],
                [zone_x2 / w_img, zone_y1 / h_img],
                [zone_x2 / w_img, zone_y2 / h_img],
                [zone_x1 / w_img, zone_y2 / h_img],
            ]

            dynamic_zones.append({
                "id": f"dyn_machine_{idx}",
                "name": f"{cls_name.upper()} Swing / Crush Zone",
                "type": "crush_hazard",
                "color": (0, 140, 255),
                "polygon": poly_norm,
                "dynamic": True,
                "owner_bbox": ent["bbox"],
            })

        return dynamic_zones

    def _detect_drop_hazards(self, frame: np.ndarray, tracked_entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Detects sharp structural floor drop-offs or deep excavation edges in the lower ground plane,
        ignoring detected persons/obstacles, silhouettes, and dappled shadows.
        """
        h, w = frame.shape[:2]
        if h < 120 or w < 160:
            return []

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2].astype(np.float32)
        s = hsv[:, :, 1].astype(np.float32)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Mask out detected foreground entities so dark pants/vehicles never trigger drop detection
        fg_mask = np.zeros((h, w), dtype=np.uint8)
        for ent in tracked_entities:
            if "bbox" not in ent:
                continue
            ex1, ey1, ex2, ey2 = [int(c) for c in ent["bbox"]]
            cv2.rectangle(fg_mask, (max(0, ex1 - 8), max(0, ey1 - 8)), (min(w, ex2 + 8), min(h, ey2 + 8)), 255, -1)

        y_start = int(h * 0.45)
        roi_gray = cv2.GaussianBlur(gray[y_start:, :], (5, 5), 0)
        edges = cv2.Canny(roi_gray, 60, 160)
        edges[fg_mask[y_start:, :] > 0] = 0

        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=50,
            minLineLength=int(w * 0.16),
            maxLineGap=110,
        )
        if lines is None:
            return []

        drop_zones = []
        accepted_bands = []

        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle > 30:
                continue

            lx1, lx2 = min(x1, x2), max(x1, x2)
            if (lx2 - lx1) < w * 0.16:
                continue

            my = (y1 + y2) // 2 + y_start
            # Deduplicate nearby lines
            if any(abs(my - prev_y) < 35 and abs(lx1 - prev_x) < 60 for prev_x, prev_y in accepted_bands):
                continue

            above_y1, above_y2 = max(y_start, my - 30), max(y_start, my - 5)
            below_y1, below_y2 = min(h, my + 8), min(h, my + 50)
            if above_y2 <= above_y1 or below_y2 <= below_y1:
                continue

            above_fg = fg_mask[above_y1:above_y2, lx1:lx2] == 0
            below_fg = fg_mask[below_y1:below_y2, lx1:lx2] == 0
            if np.mean(above_fg) < 0.35 or np.mean(below_fg) < 0.35:
                continue

            above_v = v[above_y1:above_y2, lx1:lx2][above_fg]
            below_v = v[below_y1:below_y2, lx1:lx2][below_fg]
            below_s = s[below_y1:below_y2, lx1:lx2][below_fg]

            med_above = float(np.median(above_v))
            std_above = float(np.std(above_v))
            med_below = float(np.median(below_v))
            med_below_s = float(np.median(below_s))

            if med_above >= 110 and (med_above - med_below) >= 55 and std_above < 32 and med_below < 85 and med_below_s < 100:
                accepted_bands.append((lx1, my))
                drop_y2 = min(h - 4, my + int(h * 0.18))
                poly_norm = [
                    [round(float(lx1) / w, 4), round(float(my) / h, 4)],
                    [round(float(lx2) / w, 4), round(float(my) / h, 4)],
                    [round(float(lx2) / w, 4), round(float(drop_y2) / h, 4)],
                    [round(float(lx1) / w, 4), round(float(drop_y2) / h, 4)],
                ]
                drop_zones.append({
                    "id": f"dyn_drop_{len(drop_zones)}",
                    "name": "Detected Drop-Off / Pit Edge",
                    "type": "fall_hazard",
                    "color": (0, 0, 255),
                    "polygon": poly_norm,
                    "dynamic": True,
                })
                if len(drop_zones) >= 2:
                    break

        return drop_zones

    def monitor(self, frame: np.ndarray, tracked_entities: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Checks all tracked entities (persons, obstacles, vehicles) against active unsafe zones.

        Args:
            frame: Input video frame
            tracked_entities: List of entities with 'ground_point' or 'bbox' and 'class'

        Returns:
            Dict containing active zone states, breaches, and intrusion warnings.
        """
        h_img, w_img = frame.shape[:2]
        breaches = []
        active_zone_status = []

        # Combine static/user-configured geofences with dynamic scene zones
        eval_zones = list(self.zones)
        if self.enable_dynamic_zones:
            eval_zones.extend(self._build_machinery_zones(tracked_entities, (h_img, w_img)))
        if self.enable_drop_detection:
            eval_zones.extend(self._detect_drop_hazards(frame, tracked_entities))

        for zone in eval_zones:
            abs_poly = self.get_absolute_polygon(zone["polygon"], (h_img, w_img))
            zone_intruders = []
            owner_bbox = zone.get("owner_bbox")

            for entity in tracked_entities:
                # Never treat a vehicle as an intruder inside its own exclusion buffer
                if owner_bbox is not None and entity.get("bbox") == owner_bbox:
                    continue

                # For machinery swing zones, monitor persons entering the zone
                if zone.get("dynamic") and zone.get("type") == "crush_hazard" and entity.get("class", "").lower() != "person":
                    continue

                if "ground_point" in entity:
                    pt = entity["ground_point"]
                elif "bbox" in entity:
                    box = entity["bbox"]
                    pt = [(box[0] + box[2]) / 2.0, box[3]]
                else:
                    continue

                is_inside, dist_px = self.is_point_inside(pt, abs_poly)

                if is_inside:
                    zone_intruders.append({
                        "entity_class": entity.get("class", "person"),
                        "ground_point": pt,
                        "penetration_depth_px": round(dist_px, 1),
                        "entity_info": entity,
                    })

                    breaches.append({
                        "type": "ZONE_INTRUSION",
                        "severity": "CRITICAL",
                        "zone_id": zone["id"],
                        "zone_name": zone["name"],
                        "hazard_type": zone["type"],
                        "intruder": entity.get("class", "person"),
                        "position": pt,
                        "message": f"DANGER: {entity.get('class', 'Person').capitalize()} entered {zone['name']}!",
                    })

            active_zone_status.append({
                "id": zone["id"],
                "name": zone["name"],
                "type": zone["type"],
                "polygon_abs": abs_poly.tolist(),
                "polygon_norm": zone["polygon"],
                "color": zone.get("color", (0, 0, 255)),
                "dynamic": bool(zone.get("dynamic", False)),
                "is_breached": len(zone_intruders) > 0,
                "intruder_count": len(zone_intruders),
            })

        return {
            "zones": active_zone_status,
            "breaches": breaches,
            "total_breaches": len(breaches),
            "status": "SECURE" if len(breaches) == 0 else "ZONE_VIOLATION",
        }
