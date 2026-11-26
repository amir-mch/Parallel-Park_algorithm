"""Start Stop-Sign detection and competition countdown gate for Webots / real RC racing."""

from dataclasses import dataclass
from enum import Enum
import os
from typing import Any, Optional, Tuple
import cv2
import numpy as np

from .config import RacingConfig


@dataclass
class StopSignDetection:
    """Result of scanning a BGR frame for a Stop Sign."""

    detected: bool
    confidence: float
    bbox: Optional[Tuple[int, int, int, int]]
    source: str  # "YOLO", "HSV_OCTAGON", or "NONE"


class StartGateState(str, Enum):
    """Competition start-gate states."""

    ARMED = "ARMED"
    HOLD_SIGN_PRESENT = "HOLD_SIGN_PRESENT"
    COUNTDOWN = "COUNTDOWN"
    RACING = "RACING"


@dataclass
class StartGateStatus:
    """Output state and override command from RaceStartGate."""

    state: StartGateState
    must_stop: bool
    countdown_remaining_s: float
    detection: StopSignDetection
    hud_text: str


class StopSignDetector:
    """Detects a Stop Sign via YOLOv8n ('stop sign') with HSV red-octagon fallback."""

    MIN_BBOX_PX: int = 24
    MIN_RED_RATIO: float = 0.12

    def __init__(
        self,
        config: Optional[RacingConfig] = None,
        use_yolo: bool = True,
        conf_threshold: float = 0.35,
    ):
        self.cfg = config or RacingConfig()
        self.use_yolo = bool(use_yolo)
        self.conf_threshold = float(conf_threshold)
        self._yolo_model: Any = None
        self._yolo_stop_cls_id: Optional[int] = None
        self._yolo_init_attempted: bool = False

    def _resolve_yolo_path(self) -> Optional[str]:
        candidates = (self.cfg.yolo_model_path, *self.cfg.yolo_candidate_paths)
        for candidate in candidates:
            if candidate and os.path.isfile(candidate):
                return candidate
        return None

    def _lazy_load_yolo(self) -> None:
        if self._yolo_init_attempted or not self.use_yolo:
            return
        self._yolo_init_attempted = True
        model_path = self._resolve_yolo_path()
        if model_path is None:
            return
        try:
            import torch  # type: ignore
            from ultralytics import YOLO  # type: ignore

            model = YOLO(model_path)
            if torch.cuda.is_available():
                model.to("cuda:0")
            names = getattr(model, "names", {}) or {}
            stop_id: Optional[int] = None
            if isinstance(names, dict):
                for cid, cname in names.items():
                    if str(cname).strip().lower() == "stop sign":
                        stop_id = int(cid)
                        break
            elif isinstance(names, (list, tuple)):
                for cid, cname in enumerate(names):
                    if str(cname).strip().lower() == "stop sign":
                        stop_id = int(cid)
                        break
            self._yolo_stop_cls_id = stop_id
            self._yolo_model = model
        except Exception:
            self._yolo_model = None
            self._yolo_stop_cls_id = None

    @staticmethod
    def _red_pixel_mask(bgr: np.ndarray, sat_min: int = 70, val_min: int = 50) -> np.ndarray:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        return ((h <= 12) | (h >= 165)) & (s >= sat_min) & (v >= val_min)

    @classmethod
    def _bbox_red_ratio(
        cls, bgr_frame: np.ndarray, bbox: Tuple[int, int, int, int]
    ) -> float:
        fh, fw = bgr_frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(fw - 1, int(x1)))
        x2 = max(x1 + 1, min(fw, int(x2)))
        y1 = max(0, min(fh - 1, int(y1)))
        y2 = max(y1 + 1, min(fh, int(y2)))
        crop = bgr_frame[y1:y2, x1:x2]
        if crop.size == 0:
            return 0.0
        red_mask = cls._red_pixel_mask(crop, sat_min=70, val_min=50)
        return float(np.count_nonzero(red_mask)) / float(red_mask.size)

    def _detect_with_yolo(self, bgr_frame: np.ndarray) -> StopSignDetection:
        kwargs: dict = {"verbose": False, "conf": self.conf_threshold}
        if self._yolo_stop_cls_id is not None:
            kwargs["classes"] = [self._yolo_stop_cls_id]
        results = self._yolo_model.predict(bgr_frame, **kwargs)
        if not results:
            return StopSignDetection(False, 0.0, None, "NONE")

        names = getattr(self._yolo_model, "names", {})
        best_conf = 0.0
        best_bbox: Optional[Tuple[int, int, int, int]] = None
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            cls_name = (
                names.get(cls_id, "")
                if isinstance(names, dict)
                else (names[cls_id] if 0 <= cls_id < len(names) else "")
            )
            if str(cls_name).strip().lower() != "stop sign":
                continue
            conf = float(box.conf[0])
            x1, y1, x2, y2 = (int(round(float(v))) for v in box.xyxy[0])
            if (x2 - x1) < self.MIN_BBOX_PX or (y2 - y1) < self.MIN_BBOX_PX:
                continue
            bbox = (x1, y1, x2, y2)
            if self._bbox_red_ratio(bgr_frame, bbox) < self.MIN_RED_RATIO:
                continue
            if conf > best_conf:
                best_conf = conf
                best_bbox = bbox

        if best_bbox is not None:
            return StopSignDetection(True, best_conf, best_bbox, "YOLO")
        return StopSignDetection(False, 0.0, None, "NONE")

    def _detect_red_octagon(self, bgr_frame: np.ndarray) -> StopSignDetection:
        """Classical HSV red mask + octagon/circularity fallback when YOLO is disabled/unavailable."""
        red_u8 = self._red_pixel_mask(bgr_frame, sat_min=95, val_min=60).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        red_clean = cv2.morphologyEx(red_u8, cv2.MORPH_CLOSE, kernel)
        red_clean = cv2.morphologyEx(red_clean, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(red_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_score = 0.0
        best_bbox: Optional[Tuple[int, int, int, int]] = None
        min_area = float(self.MIN_BBOX_PX * self.MIN_BBOX_PX)

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < self.MIN_BBOX_PX or bh < self.MIN_BBOX_PX:
                continue
            aspect = float(bw) / float(max(1, bh))
            if not (0.72 <= aspect <= 1.38):
                continue
            peri = float(cv2.arcLength(cnt, True))
            if peri <= 1.0:
                continue
            approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
            circularity = (4.0 * float(np.pi) * area) / (peri * peri)
            hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
            solidity = area / max(1.0, hull_area)
            if not (6 <= len(approx) <= 12 and circularity >= 0.70 and solidity >= 0.85):
                continue
            fill = area / float(bw * bh)
            if not (0.60 <= fill <= 0.96):
                continue
            score = area * circularity
            if score > best_score:
                best_score = score
                best_bbox = (int(x), int(y), int(x + bw), int(y + bh))

        if best_bbox is not None:
            return StopSignDetection(True, 0.85, best_bbox, "HSV_OCTAGON")
        return StopSignDetection(False, 0.0, None, "NONE")

    def warmup(self) -> None:
        """Eagerly load YOLO weights ahead of frame 0 to avoid loop-startup stall."""
        if self.use_yolo:
            self._lazy_load_yolo()

    def detect(self, bgr_frame: np.ndarray) -> StopSignDetection:
        """Scan a single BGR frame for a Stop Sign."""
        if bgr_frame is None or bgr_frame.size == 0:
            return StopSignDetection(False, 0.0, None, "NONE")

        if self.use_yolo:
            self._lazy_load_yolo()
            if self._yolo_model is not None:
                return self._detect_with_yolo(bgr_frame)

        return self._detect_red_octagon(bgr_frame)


class RaceStartGate:
    """State machine managing start-line Stop Sign hold, 3s countdown, and mid-race re-stop."""

    def __init__(
        self,
        config: Optional[RacingConfig] = None,
        wait_after_clear_s: float = 3.0,
        clear_confirm_frames: int = 5,
        use_yolo: bool = True,
        detector: Optional[StopSignDetector] = None,
        rearm_cooldown_s: float = 2.0,
        race_detect_stride: int = 2,
        min_race_bbox_px: int = 32,
    ):
        self.cfg = config or RacingConfig()
        self.wait_after_clear_s = max(0.0, float(wait_after_clear_s))
        self.clear_confirm_frames = max(1, int(clear_confirm_frames))
        self.rearm_cooldown_s = max(0.0, float(rearm_cooldown_s))
        self.race_detect_stride = max(1, int(race_detect_stride))
        self.min_race_bbox_px = max(1, int(min_race_bbox_px))
        self.detector = (
            detector
            if detector is not None
            else StopSignDetector(self.cfg, use_yolo=use_yolo)
        )
        self.state: StartGateState = StartGateState.ARMED
        self._absent_frames: int = 0
        self._countdown_remaining_s: float = self.wait_after_clear_s
        self._race_elapsed_s: float = 0.0
        self._race_frame_idx: int = 0

    def warmup(self) -> None:
        """Eagerly load Stop-Sign detector weights before starting main loop."""
        if hasattr(self.detector, "warmup"):
            self.detector.warmup()

    def reset(self) -> None:
        self.state = StartGateState.ARMED
        self._absent_frames = 0
        self._countdown_remaining_s = self.wait_after_clear_s
        self._race_elapsed_s = 0.0
        self._race_frame_idx = 0

    def _hold_status(self, det: StopSignDetection) -> StartGateStatus:
        return StartGateStatus(
            state=StartGateState.HOLD_SIGN_PRESENT,
            must_stop=True,
            countdown_remaining_s=self.wait_after_clear_s,
            detection=det,
            hud_text="STOP SIGN DETECTED - HOLDING",
        )

    def _enter_racing(self, det: StopSignDetection) -> StartGateStatus:
        self.state = StartGateState.RACING
        self._race_elapsed_s = 0.0
        self._race_frame_idx = 0
        return StartGateStatus(
            state=StartGateState.RACING,
            must_stop=False,
            countdown_remaining_s=0.0,
            detection=det,
            hud_text="RACING",
        )

    def _race_sign_triggered(self, det: StopSignDetection) -> bool:
        if not det.detected:
            return False
        if det.bbox is None:
            return True
        bx1, by1, bx2, by2 = det.bbox
        return (bx2 - bx1) >= self.min_race_bbox_px and (by2 - by1) >= self.min_race_bbox_px

    def update(self, bgr_frame: np.ndarray, dt: float) -> StartGateStatus:
        """Advance gate state with the latest frame and elapsed step dt (seconds)."""
        dt_clamped = max(0.0, float(dt))

        if self.state == StartGateState.RACING:
            self._race_elapsed_s += dt_clamped
            det = StopSignDetection(False, 0.0, None, "NONE")
            if self._race_elapsed_s >= self.rearm_cooldown_s:
                self._race_frame_idx += 1
                if self._race_frame_idx % self.race_detect_stride == 0:
                    det = self.detector.detect(bgr_frame)
                    if self._race_sign_triggered(det):
                        self.state = StartGateState.HOLD_SIGN_PRESENT
                        self._absent_frames = 0
                        self._countdown_remaining_s = self.wait_after_clear_s
                        return self._hold_status(det)
            return StartGateStatus(
                state=StartGateState.RACING,
                must_stop=False,
                countdown_remaining_s=0.0,
                detection=det,
                hud_text="RACING",
            )

        det = self.detector.detect(bgr_frame)

        if self.state == StartGateState.ARMED:
            if det.detected:
                self.state = StartGateState.HOLD_SIGN_PRESENT
                self._absent_frames = 0
                self._countdown_remaining_s = self.wait_after_clear_s
                return self._hold_status(det)
            return StartGateStatus(
                state=StartGateState.ARMED,
                must_stop=False,
                countdown_remaining_s=0.0,
                detection=det,
                hud_text="ARMED - SCANNING FOR STOP SIGN",
            )

        if self.state == StartGateState.HOLD_SIGN_PRESENT:
            if det.detected:
                self._absent_frames = 0
                return self._hold_status(det)
            self._absent_frames += 1
            if self._absent_frames >= self.clear_confirm_frames:
                self._countdown_remaining_s = self.wait_after_clear_s
                if self._countdown_remaining_s <= 0.0:
                    return self._enter_racing(det)
                self.state = StartGateState.COUNTDOWN
                return StartGateStatus(
                    state=self.state,
                    must_stop=True,
                    countdown_remaining_s=self._countdown_remaining_s,
                    detection=det,
                    hud_text=f"SIGN CLEARED - START IN {self._countdown_remaining_s:.1f}s",
                )
            return self._hold_status(det)

        # COUNTDOWN state
        if det.detected:
            self.state = StartGateState.HOLD_SIGN_PRESENT
            self._absent_frames = 0
            self._countdown_remaining_s = self.wait_after_clear_s
            return self._hold_status(det)

        self._countdown_remaining_s = max(0.0, self._countdown_remaining_s - dt_clamped)
        if self._countdown_remaining_s <= 0.0:
            return self._enter_racing(det)

        return StartGateStatus(
            state=StartGateState.COUNTDOWN,
            must_stop=True,
            countdown_remaining_s=self._countdown_remaining_s,
            detection=det,
            hud_text=f"SIGN CLEARED - START IN {self._countdown_remaining_s:.1f}s",
        )
