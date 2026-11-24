#!/usr/bin/env python3
"""
bezier_lane_detector.py
Real-time Bézier Curve Lane Detection Engine for Autonomous Driving.

Supports dual perception backends:
1. Deep Learning / ONNX BézierLaneNet (predicting cubic Bézier polynomial control points directly)
2. PyTorch BézierLaneNet (when .pth checkpoint is provided)
3. Analytical Computer Vision Bézier Fitting with Symmetrical Perspective Coupling (robust fallback)

Extracts parametric cubic Bézier curves (left, right, center ego-lane trajectory)
and calculates lateral deviation, heading error, and road curvature for steering control.
"""

import os
import sys
import time
import math
from typing import Tuple, Optional, List, Dict, Any
from collections import deque

import cv2
import numpy as np

# Add src and submodule paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if os.path.join(CURRENT_DIR, "bezier_lane_network") not in sys.path:
    sys.path.insert(0, os.path.join(CURRENT_DIR, "bezier_lane_network"))

from bezier_math import (
    CubicBezier,
    compute_center_bezier,
    extract_control_metrics,
    get_perspective_lane_width
)

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ort = None
    ONNX_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False


def points_to_cubic_bezier(points: List[List[float]]) -> Optional[CubicBezier]:
    """
    Constructs a valid CubicBezier curve from 2, 3, or >=4 detected points
    using mathematical degree elevation to prevent discontinuities.
    """
    n = len(points)
    if n >= 4:
        indices = np.linspace(0, n - 1, 4)
        c_pts = np.array([points[int(round(i))] for i in indices], dtype=np.float64)
        return CubicBezier(c_pts)
    elif n == 3:
        # Degree elevation: quadratic (Q0, Q1, Q2) -> cubic (P0, P1, P2, P3)
        q = np.array(points, dtype=np.float64)
        p0 = q[0]
        p1 = (1.0 / 3.0) * q[0] + (2.0 / 3.0) * q[1]
        p2 = (2.0 / 3.0) * q[1] + (1.0 / 3.0) * q[2]
        p3 = q[2]
        return CubicBezier(np.array([p0, p1, p2, p3]))
    elif n == 2:
        # Degree elevation: linear -> cubic
        q = np.array(points, dtype=np.float64)
        p0 = q[0]
        p1 = (2.0 / 3.0) * q[0] + (1.0 / 3.0) * q[1]
        p2 = (1.0 / 3.0) * q[0] + (2.0 / 3.0) * q[1]
        p3 = q[1]
        return CubicBezier(np.array([p0, p1, p2, p3]))
    return None


class BezierLaneDetector:
    """
    Unified Bézier Curve Lane Detection and Trajectory Extraction Engine.
    Processes camera frames (BGR / BGRA) and yields parametric Cubic Bézier curves.
    """

    def __init__(self,
                 onnx_model_path: Optional[str] = None,
                 pytorch_model_path: Optional[str] = None,
                 input_width: int = 820,
                 input_height: int = 295,
                 max_lane: int = 4,
                 degree: int = 3,
                 expected_lane_width: float = 85.0):
        self.input_width = input_width
        self.input_height = input_height
        self.max_lane = max_lane
        self.degree = degree
        self.expected_lane_width = expected_lane_width

        # Perception Backend State
        self.onnx_session = None
        self.onnx_input_name = None
        self.pytorch_model = None
        self.device = None
        self.backend_mode = "CV_ANALYTICAL"

        # Initialize ONNX runtime if file exists
        if onnx_model_path and os.path.isfile(onnx_model_path) and ONNX_AVAILABLE:
            try:
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if 'CUDAExecutionProvider' in ort.get_available_providers() else ['CPUExecutionProvider']
                self.onnx_session = ort.InferenceSession(onnx_model_path, providers=providers)
                self.onnx_input_name = self.onnx_session.get_inputs()[0].name
                self.backend_mode = "ONNX_NEURAL"
            except Exception as e:
                print(f"[WARN] Failed to load ONNX model ({e}), checking PyTorch...")

        # Initialize PyTorch backend if ONNX failed or not provided
        if self.backend_mode == "CV_ANALYTICAL" and pytorch_model_path and os.path.isfile(pytorch_model_path) and TORCH_AVAILABLE:
            try:
                from models.custom_resnet import CustomResnet
                self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                num_fc_nodes = (self.degree + 1) * 2 * self.max_lane
                model = CustomResnet(feat_dim=384, ckpt='', max_lane=self.max_lane, num_fc_nodes=num_fc_nodes)
                try:
                    ckpt = torch.load(pytorch_model_path, map_location=self.device, weights_only=True)
                except Exception:
                    ckpt = torch.load(pytorch_model_path, map_location=self.device, weights_only=False)
                state_dict = ckpt.get('state_dict', ckpt)
                model.load_state_dict(state_dict, strict=False)
                model.to(self.device).eval()
                self.pytorch_model = model
                self.backend_mode = "PYTORCH_NEURAL"
            except Exception as e:
                print(f"[WARN] Failed to load PyTorch model ({e}), falling back to CV.")

        # Temporal Tracking States
        self.last_left_curve: Optional[CubicBezier] = None
        self.last_right_curve: Optional[CubicBezier] = None
        self.last_center_curve: Optional[CubicBezier] = None
        self.dead_reckon_frames = 0
        self.max_dead_reckon = 30

        # Normalization constants (ImageNet standard)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def process_frame(self,
                      bgr_frame: np.ndarray,
                      car_offset_x: float = 0.0) -> Tuple[Optional[CubicBezier],
                                                          Optional[CubicBezier],
                                                          Optional[CubicBezier],
                                                          Dict[str, Any],
                                                          np.ndarray]:
        """
        Process a single video frame and fit parametric cubic Bézier curves.

        Args:
            bgr_frame: Input frame in BGR format (e.g. 128x64, 512x512, 800x600).
            car_offset_x: Optional horizontal camera mount offset in pixels.

        Returns:
            (left_curve, right_curve, center_curve, metrics_dict, debug_mask)
        """
        orig_h, orig_w = bgr_frame.shape[:2]
        car_center_x = (orig_w * 0.5) + car_offset_x

        left_c: Optional[CubicBezier] = None
        right_c: Optional[CubicBezier] = None
        center_c: Optional[CubicBezier] = None
        active_mode = self.backend_mode
        debug_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)

        # ── 1. Neural Path: ONNX Inference ──────────────────────────────────
        if self.backend_mode == "ONNX_NEURAL" and self.onnx_session is not None:
            try:
                resized = cv2.resize(bgr_frame, (self.input_width, self.input_height))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                norm_img = (rgb - self.mean) / self.std
                input_tensor = np.transpose(norm_img, (2, 0, 1))[np.newaxis, :, :, :]

                out_cls, out_ctrl = self.onnx_session.run(None, {self.onnx_input_name: input_tensor})
                pred_lanes_count = int(np.argmax(out_cls, axis=1)[0])

                if pred_lanes_count > 0:
                    ctrl_data = out_ctrl.reshape((self.max_lane, self.degree + 1, 2))
                    scale_x = orig_w / float(self.input_width)
                    scale_y = orig_h / float(self.input_height)

                    curves = []
                    for idx in range(min(pred_lanes_count, self.max_lane)):
                        pts = ctrl_data[idx].copy()
                        pts[:, 0] *= scale_x
                        pts[:, 1] *= scale_y
                        if np.all(np.isfinite(pts)):
                            c = CubicBezier(pts)
                            if self._is_valid_lane_curve(c, orig_h, orig_w):
                                curves.append(c)

                    left_c, right_c = self._partition_lanes(curves, car_center_x, orig_h)
                    if left_c is not None or right_c is not None:
                        center_c = compute_center_bezier(left_c, right_c, self.expected_lane_width, image_height=orig_h)
                        active_mode = "ONNX_TRACKING"
            except Exception as e:
                active_mode = "CV_FALLBACK"

        # ── 2. Neural Path: PyTorch Inference ───────────────────────────────
        elif self.backend_mode == "PYTORCH_NEURAL" and self.pytorch_model is not None:
            try:
                resized = cv2.resize(bgr_frame, (self.input_width, self.input_height))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                norm_img = (rgb - self.mean) / self.std
                tensor = torch.from_numpy(np.transpose(norm_img, (2, 0, 1))).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    out_cls, out_ctrl = self.pytorch_model(tensor)

                pred_lanes_count = int(torch.argmax(out_cls, dim=1).item())
                if pred_lanes_count > 0:
                    ctrl_data = out_ctrl.squeeze(0).cpu().numpy().reshape((self.max_lane, self.degree + 1, 2))
                    scale_x = orig_w / float(self.input_width)
                    scale_y = orig_h / float(self.input_height)

                    curves = []
                    for idx in range(min(pred_lanes_count, self.max_lane)):
                        pts = ctrl_data[idx].copy()
                        pts[:, 0] *= scale_x
                        pts[:, 1] *= scale_y
                        if np.all(np.isfinite(pts)):
                            c = CubicBezier(pts)
                            if self._is_valid_lane_curve(c, orig_h, orig_w):
                                curves.append(c)

                    left_c, right_c = self._partition_lanes(curves, car_center_x, orig_h)
                    if left_c is not None or right_c is not None:
                        center_c = compute_center_bezier(left_c, right_c, self.expected_lane_width, image_height=orig_h)
                        active_mode = "PYTORCH_TRACKING"
            except Exception as e:
                active_mode = "CV_FALLBACK"

        # ── 3. Analytical Computer Vision Bézier Fitting Fallback ───────────
        if center_c is None:
            left_c, right_c, center_c, debug_mask = self._cv_analytical_fit(bgr_frame, car_center_x)
            if center_c is not None:
                active_mode = "CV_ANALYTICAL_TRACKING"

        # ── 4. Temporal Inertial Dead-Reckoning & Anti-Jitter Smoothing ────
        if center_c is not None:
            if self.last_center_curve is not None:
                # Temporal smoothing (70% current, 30% previous) eliminates dashed-line flicker
                smooth_pts = 0.70 * center_c.pts + 0.30 * self.last_center_curve.pts
                center_c = CubicBezier(smooth_pts)
            self.last_left_curve = left_c
            self.last_right_curve = right_c
            self.last_center_curve = center_c
            self.dead_reckon_frames = 0
        else:
            self.dead_reckon_frames += 1
            if self.dead_reckon_frames <= self.max_dead_reckon and self.last_center_curve is not None:
                left_c = self.last_left_curve
                right_c = self.last_right_curve
                center_c = self.last_center_curve
                active_mode = f"DEAD_RECKONING_{self.dead_reckon_frames}"
            else:
                active_mode = "LANE_LOST"

        # ── 5. Control Metrics Extraction ────────────────────────────────────
        metrics = {
            'mode': active_mode,
            'confidence': 1.0 if center_c is not None else 0.0,
            'lat_err': 0.0,
            'heading_err_rad': 0.0,
            'heading_err_deg': 0.0,
            'curvature': 0.0,
            'radius': 9999.0,
            'target_pt': (int(car_center_x), int(orig_h * 0.70)),
            'target_angle': 0.0
        }

        if center_c is not None:
            metrics.update(self._compute_metrics(center_c, orig_h, car_center_x))

        return left_c, right_c, center_c, metrics, debug_mask

    def _cv_analytical_fit(self,
                            frame: np.ndarray,
                            car_center_x: float) -> Tuple[Optional[CubicBezier],
                                                          Optional[CubicBezier],
                                                          Optional[CubicBezier],
                                                          np.ndarray]:
        """
        Analytical CV lane segmentation tuned for asphalt roads with solid yellow
        boundaries and dashed/solid white lane dividers (as in city.wbt).
        """
        h, w = frame.shape[:2]
        y_roi_min = int(h * 0.45)
        roi = frame[y_roi_min:, :]

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Robust color thresholds:
        # Yellow lines in Webots city.wbt (left boundary): H in [16, 36], S in [55, 255], V in [80, 255]
        yellow_mask = cv2.inRange(hsv, np.array([16, 55, 80], dtype=np.uint8), np.array([36, 255, 255], dtype=np.uint8))

        # White lines (dashed center divider / right boundary): S low, V high
        white_mask = cv2.inRange(hsv, np.array([0, 0, 160], dtype=np.uint8), np.array([180, 45, 255], dtype=np.uint8))

        # Morphological Top-Hat with vertical kernel (favors longitudinal lane lines, suppresses transverse crosswalks)
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        tophat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 11))
        tophat = cv2.morphologyEx(gray_roi, cv2.MORPH_TOPHAT, tophat_kernel)
        _, tophat_mask = cv2.threshold(tophat, 16, 255, cv2.THRESH_BINARY)

        # Full lane marking mask
        raw_markings = cv2.bitwise_or(cv2.bitwise_or(yellow_mask, white_mask), tophat_mask)

        # Remove wide horizontal pedestrian crosswalk stripes using vertical opening
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 7))
        road_markings = cv2.morphologyEx(raw_markings, cv2.MORPH_OPEN, vert_kernel)

        # Mask vehicle hood/chassis if in lower 15% center
        hood_y = int((h - y_roi_min) * 0.82)
        hood_x0 = int(w * 0.35)
        hood_x1 = int(w * 0.65)
        road_markings[hood_y:, hood_x0:hood_x1] = 0

        # Construct full-frame mask for visualization
        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[y_roi_min:, :] = road_markings

        # Multi-slice lookahead bands
        num_bands = 4
        band_h = (h - y_roi_min) // num_bands
        left_pts = []
        right_pts = []

        # Expected lane width at near bottom vs horizon
        w_near = float(w * 0.52)
        w_far = float(w * 0.22)

        prev_l = None
        prev_r = None

        for b in range(num_bands):
            y_low = h - (b + 1) * band_h
            y_high = h - b * band_h
            y_mid = (y_low + y_high) / 2.0

            ratio = float(np.clip((y_mid - y_roi_min) / (h - y_roi_min), 0.0, 1.0))
            expected_w = w_far + ratio * (w_near - w_far)

            # Left window search
            if prev_l is None:
                xl0, xl1 = max(0, int(car_center_x - expected_w * 0.95)), int(car_center_x)
            else:
                margin = int(w * 0.18)
                xl0, xl1 = max(0, int(prev_l - margin)), min(w, int(prev_l + margin))

            slice_l = full_mask[y_low:y_high, xl0:xl1]
            ml = cv2.moments(slice_l)
            if ml['m00'] > 15:
                cx_l = float(ml['m10'] / ml['m00']) + xl0
                left_pts.append([cx_l, y_mid])
                prev_l = cx_l
            elif prev_r is not None:
                # Symmetrical reconstruction
                cx_l = prev_r - expected_w
                left_pts.append([cx_l, y_mid])
                prev_l = cx_l

            # Right window search
            if prev_r is None:
                xr0, xr1 = int(car_center_x), min(w, int(car_center_x + expected_w * 0.95))
            else:
                margin = int(w * 0.18)
                xr0, xr1 = max(0, int(prev_r - margin)), min(w, int(prev_r + margin))

            slice_r = full_mask[y_low:y_high, xr0:xr1]
            mr = cv2.moments(slice_r)
            if mr['m00'] > 15:
                cx_r = float(mr['m10'] / mr['m00']) + xr0
                right_pts.append([cx_r, y_mid])
                prev_r = cx_r
            elif prev_l is not None:
                # Symmetrical reconstruction
                cx_r = prev_l + expected_w
                right_pts.append([cx_r, y_mid])
                prev_r = cx_r

        left_c = points_to_cubic_bezier(left_pts) if len(left_pts) >= 2 else None
        right_c = points_to_cubic_bezier(right_pts) if len(right_pts) >= 2 else None

        center_c = compute_center_bezier(left_c, right_c, expected_lane_width=w_near, image_height=float(h))

        return left_c, right_c, center_c, full_mask

    def _partition_lanes(self,
                         curves: List[CubicBezier],
                         car_center_x: float,
                         orig_h: float) -> Tuple[Optional[CubicBezier], Optional[CubicBezier]]:
        """Partitions detected curves into ego-lane left and right boundaries."""
        left_cands = []
        right_cands = []

        for c in curves:
            # Evaluate at the bottom-most endpoint (near vehicle hood)
            y0 = c.P0[1]
            y3 = c.P3[1]
            t_bottom = 0.0 if y0 >= y3 else 1.0
            # If curve covers the lower region, interpolate at ~88% of height
            min_y = min(y0, y3)
            max_y = max(y0, y3)
            target_y = orig_h * 0.88
            if min_y <= target_y <= max_y:
                t_eval = c.find_t_for_y(target_y)
            else:
                t_eval = t_bottom
            x_bot = c.eval(t_eval)[0]
            dist = x_bot - car_center_x
            if dist < 0:
                left_cands.append((abs(dist), c))
            else:
                right_cands.append((dist, c))

        left_c = min(left_cands, key=lambda item: item[0])[1] if left_cands else None
        right_c = min(right_cands, key=lambda item: item[0])[1] if right_cands else None
        return left_c, right_c

    def _is_valid_lane_curve(self, curve: CubicBezier, orig_h: float, orig_w: float) -> bool:
        pts = curve.pts
        if not np.all(np.isfinite(pts)):
            return False
        y_min = float(np.min(pts[:, 1]))
        y_max = float(np.max(pts[:, 1]))
        if (y_max - y_min) < (orig_h * 0.20):
            return False
        if np.any(pts[:, 0] < -orig_w * 0.5) or np.any(pts[:, 0] > orig_w * 1.5):
            return False
        return True

    def _compute_metrics(self,
                         center_c: CubicBezier,
                         orig_h: float,
                         car_center_x: float) -> Dict[str, Any]:
        y0 = center_c.P0[1]
        y3 = center_c.P3[1]
        min_y = min(y0, y3)
        max_y = max(y0, y3)

        # Multi-horizon lookaheads clamped to curve span
        y_near = float(np.clip(orig_h * 0.85, min_y, max_y))
        y_mid = float(np.clip(orig_h * 0.65, min_y, max_y))
        y_far = float(np.clip(orig_h * 0.48, min_y, max_y))

        # Fallback if curve span is compressed
        if abs(max_y - min_y) > 5.0:
            t_near = center_c.find_t_for_y(y_near)
            t_mid = center_c.find_t_for_y(y_mid)
            t_far = center_c.find_t_for_y(y_far)
        else:
            t_near = 0.2
            t_mid = 0.5
            t_far = 0.8

        pt_near = center_c.eval(t_near)
        pt_mid = center_c.eval(t_mid)
        pt_far = center_c.eval(t_far)

        e_near = float(pt_near[0] - car_center_x)
        e_mid = float(pt_mid[0] - car_center_x)
        e_far = float(pt_far[0] - car_center_x)

        # Weighted multi-lookahead lateral deviation
        blended_err = 0.40 * e_near + 0.40 * e_mid + 0.20 * e_far

        # Tangent heading error at mid horizon
        heading_rad = center_c.heading(t_mid)
        heading_deg = math.degrees(heading_rad)

        # Curvature and radius
        curv = center_c.curvature(t_mid)
        radius = center_c.radius_of_curvature(t_mid)

        # Pure pursuit target angle to mid horizon
        dy = max(1.0, float(orig_h - pt_mid[1]))
        target_angle = math.atan2(e_mid, dy)

        return {
            'lat_err': blended_err,
            'e_near': e_near,
            'e_mid': e_mid,
            'e_far': e_far,
            'heading_err_rad': heading_rad,
            'heading_err_deg': heading_deg,
            'curvature': curv,
            'radius': radius,
            'target_pt': (int(pt_mid[0]), int(pt_mid[1])),
            'target_angle': target_angle
        }
