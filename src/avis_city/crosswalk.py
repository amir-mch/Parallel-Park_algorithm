"""Crosswalk (zebra crossing) detection and 5-10 cm precision stop controller for Webots City."""

from dataclasses import dataclass
from enum import Enum
import math
import os
from typing import Any, List, Optional, Tuple
import cv2
import numpy as np

from .config import CityConfig


@dataclass
class CrosswalkDetection:
    """Result of scanning a frame + isotropic BEV mask for an ego-lane crosswalk."""

    detected: bool
    distance_bumper_m: float = 0.0
    x_front_m: float = 0.0
    confidence: float = 0.0
    source: str = "NONE"  # "YOLO_BEV", "BEV_GEOM", or "NONE"
    bbox_cam: Optional[Tuple[int, int, int, int]] = None


class CrosswalkState(str, Enum):
    """Crosswalk stop state machine."""

    SEARCHING = "SEARCHING"
    APPROACHING = "APPROACHING"
    BLIND_LOCK = "BLIND_LOCK"
    STOPPED = "STOPPED"
    COOLDOWN = "COOLDOWN"


@dataclass
class CrosswalkStatus:
    """Output state and override command from CrosswalkStopController."""

    state: CrosswalkState
    must_stop: bool
    speed_cap_kmh: Optional[float]
    distance_bumper_m: float
    stop_remaining_s: float
    cooldown_remaining_m: float
    detection: CrosswalkDetection
    hud_text: str


class CrosswalkDetector:
    """Detects ego-lane zebra crossings using optional YOLO+BEV or BEV periodic-stripe geometry."""

    def __init__(self, config: Optional[CityConfig] = None):
        self.cfg = config or CityConfig.for_webots_city()
        self._yolo_model: Any = None
        self._yolo_cls_ids: List[int] = []
        self._yolo_init_attempted: bool = False

    def _lazy_load_yolo(self) -> None:
        if self._yolo_init_attempted:
            return
        self._yolo_init_attempted = True
        model_path = self.cfg.crosswalk_yolo_model_path
        if not model_path or not os.path.isfile(model_path):
            return
        try:
            import torch  # type: ignore
            from ultralytics import YOLO  # type: ignore

            model = YOLO(model_path)
            if torch.cuda.is_available():
                model.to("cuda:0")
            names = getattr(model, "names", {}) or {}
            cls_ids: List[int] = []
            items = names.items() if isinstance(names, dict) else enumerate(names)
            for cid, cname in items:
                label = str(cname).strip().lower()
                if "crosswalk" in label or "zebra" in label:
                    cls_ids.append(int(cid))
            if cls_ids:
                self._yolo_cls_ids = cls_ids
                self._yolo_model = model
        except Exception:
            self._yolo_model = None
            self._yolo_cls_ids = []

    @staticmethod
    def _project_bev_box_to_cam(
        M_iso: Optional[np.ndarray],
        x_m: np.ndarray,
        y_m: np.ndarray,
        r_top: int,
        r_bot: int,
        c_left: int,
        c_right: int,
        img_shape: Tuple[int, ...],
    ) -> Optional[Tuple[int, int, int, int]]:
        if M_iso is None:
            return None
        try:
            M_inv = np.linalg.inv(M_iso)
        except np.linalg.LinAlgError:
            return None
        pts_iso = np.array(
            [[[c_left, r_top], [c_right, r_top], [c_right, r_bot], [c_left, r_bot]]],
            dtype=np.float32,
        )
        pts_cam = cv2.perspectiveTransform(pts_iso, M_inv)[0]
        h, w = img_shape[:2]
        x1 = int(np.clip(np.min(pts_cam[:, 0]), 0, w - 1))
        y1 = int(np.clip(np.min(pts_cam[:, 1]), 0, h - 1))
        x2 = int(np.clip(np.max(pts_cam[:, 0]), 0, w - 1))
        y2 = int(np.clip(np.max(pts_cam[:, 1]), 0, h - 1))
        if x2 <= x1 + 4 or y2 <= y1 + 2:
            return None
        return (x1, y1, x2, y2)

    @staticmethod
    def _row_has_zebra_bars(row_u8: np.ndarray) -> Tuple[bool, int, int]:
        """Return (is_zebra_row, left_col, right_col) for a 1D binary slice (0.10 m/px)."""
        n = len(row_u8)
        bars: List[Tuple[int, int]] = []
        i = 0
        while i < n:
            if row_u8[i] > 0:
                j = i
                while j < n and row_u8[j] > 0:
                    j += 1
                width = j - i
                if 1 <= width <= 4:
                    bars.append((i, j - 1))
                i = j
            else:
                i += 1
        if len(bars) < 4:
            return False, 0, 0

        # Group bars separated by valid dark gaps (1..4 px = 0.10..0.40 m)
        best_group: List[Tuple[int, int]] = [bars[0]]
        cur_group: List[Tuple[int, int]] = [bars[0]]
        for prev_b, cur_b in zip(bars, bars[1:]):
            gap = cur_b[0] - prev_b[1] - 1
            if 1 <= gap <= 4:
                cur_group.append(cur_b)
                if len(cur_group) > len(best_group):
                    best_group = cur_group
            else:
                cur_group = [cur_b]

        if len(best_group) < 4:
            return False, 0, 0
        span = best_group[-1][1] - best_group[0][0] + 1
        if span < 12:
            return False, 0, 0
        return True, best_group[0][0], best_group[-1][1]

    def _detect_bev_geom(
        self,
        bgr_frame: np.ndarray,
        iso_mask_raw: np.ndarray,
        x_m: np.ndarray,
        y_m: np.ndarray,
        M_iso: Optional[np.ndarray],
        roi_poly_mask: Optional[np.ndarray] = None,
        source_label: str = "BEV_GEOM",
    ) -> CrosswalkDetection:
        iso_h, iso_w = iso_mask_raw.shape[:2]
        corridor_mask = (
            (np.abs(y_m) <= 1.55)
            & (x_m >= self.cfg.bev_x_offset_m)
            & (x_m <= self.cfg.bev_x_offset_m + 12.0)
        )
        if roi_poly_mask is not None:
            corridor_mask = corridor_mask & roi_poly_mask

        masked = np.where(corridor_mask & (iso_mask_raw > 0), 255, 0).astype(np.uint8)
        cand_rows = np.zeros(iso_h, dtype=bool)
        row_bounds: List[Tuple[int, int]] = [(0, 0)] * iso_h

        valid_rows = np.where(np.any(corridor_mask, axis=1))[0]
        if len(valid_rows) == 0:
            return CrosswalkDetection(detected=False)

        for r in valid_rows:
            cols = np.where(corridor_mask[r])[0]
            c0, c1 = int(cols[0]), int(cols[-1]) + 1
            ok, bl, br = self._row_has_zebra_bars(masked[r, c0:c1])
            if ok:
                cand_rows[r] = True
                row_bounds[r] = (c0 + bl, c0 + br)

        # Bridge single-row gaps caused by sampling noise
        bridged = cand_rows.copy()
        for r in range(1, iso_h - 1):
            if not bridged[r] and cand_rows[r - 1] and cand_rows[r + 1]:
                bridged[r] = True
                row_bounds[r] = row_bounds[r - 1]

        # Extract contiguous vertical bands of depth >= 0.5 m (>= 5 rows)
        bands: List[Tuple[int, int]] = []
        r = 0
        while r < iso_h:
            if bridged[r]:
                r_end = r
                while r_end + 1 < iso_h and bridged[r_end + 1]:
                    r_end += 1
                if (r_end - r + 1) >= 5:
                    bands.append((r, r_end))
                r = r_end + 1
            else:
                r += 1

        if not bands:
            return CrosswalkDetection(detected=False)

        # Nearest band has the largest row index (closest to bottom of BEV / ego bumper)
        r_top, r_bot = max(bands, key=lambda b: b[1])
        cx_i = iso_w // 2
        x_front_m = float(x_m[r_bot, cx_i])
        distance_bumper_m = max(0.0, x_front_m - float(self.cfg.front_bumper_x_m))

        c_left = min(row_bounds[idx][0] for idx in range(r_top, r_bot + 1))
        c_right = max(row_bounds[idx][1] for idx in range(r_top, r_bot + 1))
        bbox_cam = self._project_bev_box_to_cam(
            M_iso, x_m, y_m, r_top, r_bot, c_left, c_right, bgr_frame.shape
        )
        depth_rows = r_bot - r_top + 1
        conf = float(min(0.99, 0.65 + 0.03 * depth_rows))
        return CrosswalkDetection(
            detected=True,
            distance_bumper_m=distance_bumper_m,
            x_front_m=x_front_m,
            confidence=conf,
            source=source_label,
            bbox_cam=bbox_cam,
        )

    def detect(
        self,
        bgr_frame: np.ndarray,
        iso_mask_raw: Optional[np.ndarray],
        x_m: Optional[np.ndarray],
        y_m: Optional[np.ndarray],
        M_iso: Optional[np.ndarray],
    ) -> CrosswalkDetection:
        """Detect an ego-lane crosswalk and return its distance ahead of the front bumper."""
        if iso_mask_raw is None or x_m is None or y_m is None:
            return CrosswalkDetection(detected=False)

        self._lazy_load_yolo()
        if self._yolo_model is not None and M_iso is not None:
            try:
                results = self._yolo_model.predict(
                    bgr_frame,
                    conf=0.35,
                    classes=self._yolo_cls_ids,
                    verbose=False,
                )
                iso_h, iso_w = iso_mask_raw.shape[:2]
                best_det: Optional[CrosswalkDetection] = None
                for res in results:
                    if res.boxes is None:
                        continue
                    for box in res.boxes:
                        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                        conf = float(box.conf[0].item())
                        corners_cam = np.array(
                            [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]],
                            dtype=np.float32,
                        )
                        corners_iso = cv2.perspectiveTransform(corners_cam, M_iso)[0]
                        poly = np.round(corners_iso).astype(np.int32)
                        poly_mask = np.zeros((iso_h, iso_w), dtype=np.uint8)
                        cv2.fillPoly(poly_mask, [poly], 255)
                        det = self._detect_bev_geom(
                            bgr_frame,
                            iso_mask_raw,
                            x_m,
                            y_m,
                            M_iso,
                            roi_poly_mask=poly_mask > 0,
                            source_label="YOLO_BEV",
                        )
                        if det.detected:
                            det.confidence = conf
                            det.bbox_cam = (int(x1), int(y1), int(x2), int(y2))
                            if best_det is None or det.distance_bumper_m < best_det.distance_bumper_m:
                                best_det = det
                if best_det is not None:
                    return best_det
            except Exception:
                pass

        return self._detect_bev_geom(
            bgr_frame, iso_mask_raw, x_m, y_m, M_iso, source_label="BEV_GEOM"
        )


class CrosswalkStopController:
    """State machine for 5-10 cm precision crosswalk stopping and 3.0 s competition hold."""

    def __init__(self, config: Optional[CityConfig] = None):
        self.cfg = config or CityConfig.for_webots_city()
        self.state: CrosswalkState = CrosswalkState.SEARCHING
        self._confirm_count: int = 0
        self._d_ema: float = 0.0
        self._d_rem: float = 0.0
        self._lost_time_s: float = 0.0
        self._stop_elapsed_s: float = 0.0
        self._settle_elapsed_s: float = 0.0
        self._cooldown_traveled_m: float = 0.0

    def reset(self) -> None:
        self.state = CrosswalkState.SEARCHING
        self._confirm_count = 0
        self._d_ema = 0.0
        self._d_rem = 0.0
        self._lost_time_s = 0.0
        self._stop_elapsed_s = 0.0
        self._settle_elapsed_s = 0.0
        self._cooldown_traveled_m = 0.0

    def update(
        self,
        det: CrosswalkDetection,
        current_speed_kmh: float,
        dt: float,
    ) -> CrosswalkStatus:
        dt = max(0.005, min(0.2, float(dt)))
        v_mps = max(0.0, float(current_speed_kmh) / 3.6)

        if not self.cfg.enable_crosswalk_stop:
            return CrosswalkStatus(
                state=CrosswalkState.SEARCHING,
                must_stop=False,
                speed_cap_kmh=None,
                distance_bumper_m=0.0,
                stop_remaining_s=0.0,
                cooldown_remaining_m=0.0,
                detection=det,
                hud_text="CW: OFF",
            )

        if self.state == CrosswalkState.SEARCHING:
            if det.detected and det.distance_bumper_m <= self.cfg.crosswalk_approach_dist_m:
                self._confirm_count += 1
                if self._confirm_count >= 2:
                    self.state = CrosswalkState.APPROACHING
                    self._d_ema = det.distance_bumper_m
                    self._lost_time_s = 0.0
            else:
                self._confirm_count = 0

        elif self.state == CrosswalkState.APPROACHING:
            if det.detected and det.distance_bumper_m <= self.cfg.crosswalk_approach_dist_m + 1.0:
                self._d_ema = 0.55 * det.distance_bumper_m + 0.45 * self._d_ema
                self._lost_time_s = 0.0
            else:
                self._d_ema = max(0.0, self._d_ema - v_mps * dt)
                self._lost_time_s += dt

            if self._lost_time_s > 0.6 and self._d_ema > self.cfg.crosswalk_blind_lock_m + 1.0:
                self.state = CrosswalkState.SEARCHING
                self._confirm_count = 0
            elif self._d_ema <= self.cfg.crosswalk_blind_lock_m:
                self.state = CrosswalkState.BLIND_LOCK
                self._d_rem = self._d_ema

        elif self.state == CrosswalkState.BLIND_LOCK:
            self._d_rem = max(0.0, self._d_rem - v_mps * dt)
            if det.detected and det.distance_bumper_m > 1.4:
                self._d_rem = 0.35 * det.distance_bumper_m + 0.65 * self._d_rem

            stop_trigger_m = self.cfg.crosswalk_target_gap_m + self.cfg.crosswalk_brake_lead_m
            if self._d_rem <= stop_trigger_m:
                self.state = CrosswalkState.STOPPED
                self._stop_elapsed_s = 0.0
                self._settle_elapsed_s = 0.0

        elif self.state == CrosswalkState.STOPPED:
            self._settle_elapsed_s += dt
            if current_speed_kmh <= 1.0 or self._settle_elapsed_s >= 1.0:
                self._stop_elapsed_s += dt
            if self._stop_elapsed_s >= self.cfg.crosswalk_stop_duration_s:
                self.state = CrosswalkState.COOLDOWN
                self._cooldown_traveled_m = 0.0
                self._confirm_count = 0

        elif self.state == CrosswalkState.COOLDOWN:
            self._cooldown_traveled_m += v_mps * dt
            if self._cooldown_traveled_m >= self.cfg.crosswalk_cooldown_m:
                self.state = CrosswalkState.SEARCHING
                self._confirm_count = 0

        # Compute outputs for active state
        must_stop = False
        speed_cap_kmh: Optional[float] = None
        dist_out = 0.0
        stop_rem = 0.0
        cd_rem = 0.0

        if self.state == CrosswalkState.SEARCHING:
            hud_text = "CW: SCAN"
        elif self.state == CrosswalkState.APPROACHING:
            dist_out = self._d_ema
            rem_to_gap = max(0.0, self._d_ema - self.cfg.crosswalk_target_gap_m)
            v_decel_kmh = 3.6 * math.sqrt(2.0 * 1.4 * rem_to_gap)
            speed_cap_kmh = float(
                max(
                    self.cfg.crosswalk_creep_speed_kmh,
                    min(self.cfg.cruise_speed_kmh, v_decel_kmh),
                )
            )
            hud_text = f"CW: APPR {dist_out:.2f}m"
        elif self.state == CrosswalkState.BLIND_LOCK:
            dist_out = self._d_rem
            speed_cap_kmh = float(self.cfg.crosswalk_creep_speed_kmh)
            hud_text = f"CW: LOCK {dist_out:.2f}m"
        elif self.state == CrosswalkState.STOPPED:
            must_stop = True
            speed_cap_kmh = 0.0
            dist_out = max(0.0, self._d_rem - self.cfg.crosswalk_brake_lead_m)
            stop_rem = max(0.0, self.cfg.crosswalk_stop_duration_s - self._stop_elapsed_s)
            hud_text = f"CW: STOP {stop_rem:.1f}s"
        else:  # COOLDOWN
            cd_rem = max(0.0, self.cfg.crosswalk_cooldown_m - self._cooldown_traveled_m)
            hud_text = f"CW: CLEAR {cd_rem:.1f}m"

        return CrosswalkStatus(
            state=self.state,
            must_stop=must_stop,
            speed_cap_kmh=speed_cap_kmh,
            distance_bumper_m=dist_out,
            stop_remaining_s=stop_rem,
            cooldown_remaining_m=cd_rem,
            detection=det,
            hud_text=hud_text,
        )

    @staticmethod
    def draw_hud_overlay(vis: np.ndarray, status: CrosswalkStatus) -> None:
        """Render crosswalk bounding box and status pill onto the HUD frame."""
        if vis is None:
            return
        color_map = {
            CrosswalkState.SEARCHING: (180, 180, 180),
            CrosswalkState.APPROACHING: (255, 220, 0),
            CrosswalkState.BLIND_LOCK: (0, 180, 255),
            CrosswalkState.STOPPED: (0, 0, 255),
            CrosswalkState.COOLDOWN: (0, 220, 100),
        }
        color = color_map.get(status.state, (200, 200, 200))

        if status.detection.detected and status.detection.bbox_cam is not None:
            x1, y1, x2, y2 = status.detection.bbox_cam
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label = f"CROSSWALK {status.detection.distance_bumper_m:.2f}m"
            cv2.putText(
                vis,
                label,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

        h, w = vis.shape[:2]
        pill_w, pill_h = 185, 28
        px1 = max(8, w - pill_w - 12)
        py1 = 10
        cv2.rectangle(vis, (px1, py1), (px1 + pill_w, py1 + pill_h), (20, 20, 24), -1)
        cv2.rectangle(vis, (px1, py1), (px1 + pill_w, py1 + pill_h), color, 2)
        cv2.putText(
            vis,
            status.hud_text,
            (px1 + 10, py1 + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
