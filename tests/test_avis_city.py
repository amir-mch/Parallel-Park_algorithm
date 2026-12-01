"""Unit tests for the standalone Webots City autonomous driving package (avis_city)."""

import os
import sys
import unittest
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from avis_city import (
    CityConfig,
    CityLaneDetector,
    CrosswalkDetection,
    CrosswalkDetector,
    CrosswalkState,
    CrosswalkStopController,
)
from avis_racing import RacingConfig


class TestAvisCity(unittest.TestCase):
    def test_city_config_is_separate_from_race_config(self):
        race_cfg = RacingConfig.for_webots_race()
        city_cfg = CityConfig.for_webots_city()

        self.assertAlmostEqual(race_cfg.lane_width_m, 3.72, places=2)
        self.assertTrue(city_cfg.city_mode)
        self.assertTrue(city_cfg.enable_corridor_fallback)
        self.assertAlmostEqual(city_cfg.lane_width_m, 3.08, places=2)
        self.assertAlmostEqual(city_cfg.bev_meters_y, 14.0, places=2)

    def test_city_zebra_crossing_and_intersection_straight_tracking(self):
        cfg = CityConfig.for_webots_city()
        detector = CityLaneDetector(cfg)
        h, w = cfg.img_height, cfg.img_width
        bh, bw = cfg.bev_height, cfg.bev_width
        w_lane = cfg.lane_width_m

        def _ypx(y_m: float) -> int:
            return int(round(0.5 * bw - (y_m / cfg.meters_per_pixel_x)))

        src_norm = np.array(cfg.ipm_src_norm, dtype=np.float32)
        cam_pts = np.column_stack([src_norm[:, 0] * w, src_norm[:, 1] * h]).astype(np.float32)
        half_lane_frac = 0.5 * (w_lane / cfg.bev_meters_x)
        bev_pts = np.array(
            [
                [(0.5 - half_lane_frac) * bw, 0.0],
                [(0.5 + half_lane_frac) * bw, 0.0],
                [(0.5 + half_lane_frac) * bw, bh - 1.0],
                [(0.5 - half_lane_frac) * bw, bh - 1.0],
            ],
            dtype=np.float32,
        )
        m_inv = cv2.getPerspectiveTransform(bev_pts, cam_pts)

        # Render 2-lane city road entering a 4-way intersection with a zebra crossing in front of ego
        bev = np.full((bh, bw, 3), (35, 35, 38), dtype=np.uint8)
        x_r = _ypx(-0.5 * w_lane)
        x_c = _ypx(+0.5 * w_lane)
        x_l = _ypx(+1.5 * w_lane)
        cv2.line(bev, (x_r, 0), (x_r, 190), (245, 245, 245), 6)
        cv2.line(bev, (x_l, 0), (x_l, 190), (245, 245, 245), 6)
        cv2.line(bev, (x_r, 190), (bw - 1, 190), (245, 245, 245), 6)
        cv2.line(bev, (0, 190), (x_l, 190), (245, 245, 245), 6)
        for bx in range(x_c + 4, x_r - 2, 10):
            cv2.line(bev, (bx, 310), (bx, 365), (245, 245, 245), 5)
        cv2.line(bev, (x_c, 310), (x_r, 310), (245, 245, 245), 5)
        cv2.line(bev, (x_c, 365), (x_r, 365), (245, 245, 245), 5)

        cam = cv2.warpPerspective(bev, m_inv, (w, h), borderValue=(35, 35, 38))
        cam[: int((cfg.ipm_src_norm[0][1] - 0.01) * h), :] = (180, 150, 120)

        res = detector.process_frame(cam)
        self.assertEqual(res.mode, "RIGHT_LANE")
        self.assertLess(abs(res.lat_err_m), 0.35)
        self.assertLess(abs(res.curvature), 0.04)

    def test_crosswalk_detector_detects_ego_zebra_and_rejects_perpendicular(self):
        cfg = CityConfig.for_webots_city()
        lane_det = CityLaneDetector(cfg)
        cw_det = CrosswalkDetector(cfg)
        h, w = cfg.img_height, cfg.img_width
        bh, bw = cfg.bev_height, cfg.bev_width
        w_lane = cfg.lane_width_m

        def _ypx(y_m: float) -> int:
            return int(round(0.5 * bw - (y_m / cfg.meters_per_pixel_x)))

        src_norm = np.array(cfg.ipm_src_norm, dtype=np.float32)
        cam_pts = np.column_stack([src_norm[:, 0] * w, src_norm[:, 1] * h]).astype(np.float32)
        half_lane_frac = 0.5 * (w_lane / cfg.bev_meters_x)
        bev_pts = np.array(
            [
                [(0.5 - half_lane_frac) * bw, 0.0],
                [(0.5 + half_lane_frac) * bw, 0.0],
                [(0.5 + half_lane_frac) * bw, bh - 1.0],
                [(0.5 - half_lane_frac) * bw, bh - 1.0],
            ],
            dtype=np.float32,
        )
        m_inv = cv2.getPerspectiveTransform(bev_pts, cam_pts)

        # 1) Ego-lane zebra crossing + perpendicular cross-street zebra
        bev = np.full((bh, bw, 3), (35, 35, 38), dtype=np.uint8)
        x_r = _ypx(-0.5 * w_lane)
        x_c = _ypx(+0.5 * w_lane)
        x_l = _ypx(+1.5 * w_lane)
        cv2.line(bev, (x_r, 0), (x_r, bh - 1), (245, 245, 245), 6)
        cv2.line(bev, (x_l, 0), (x_l, bh - 1), (245, 245, 245), 6)
        # Ego zebra bars at rows 240..290
        for bx in range(x_c + 4, x_r - 2, 10):
            cv2.line(bev, (bx, 240), (bx, 290), (245, 245, 245), 5)
        # Perpendicular zebra far left (outside ego corridor)
        for by in range(100, 180, 12):
            cv2.line(bev, (10, by), (60, by), (245, 245, 245), 5)

        cam = cv2.warpPerspective(bev, m_inv, (w, h), borderValue=(35, 35, 38))
        cam[: int((cfg.ipm_src_norm[0][1] - 0.01) * h), :] = (180, 150, 120)

        lane_det.process_frame(cam)
        det = cw_det.detect(
            cam,
            lane_det.last_iso_mask_raw,
            lane_det.last_iso_x_m,
            lane_det.last_iso_y_m,
            lane_det.last_M_iso,
        )
        self.assertTrue(det.detected)
        # Expected front edge: row 290/399 of [4.294, 18.294] -> x_front ~= 8.12 m, dist_bumper ~= 5.11 m
        expected_x_front = cfg.bev_x_offset_m + (1.0 - 290.0 / (bh - 1.0)) * cfg.bev_meters_y
        self.assertLess(abs(det.x_front_m - expected_x_front), 0.35)
        self.assertLess(abs(det.distance_bumper_m - (expected_x_front - cfg.front_bumper_x_m)), 0.35)

        # 2) Frame with ONLY a perpendicular cross-street zebra (horizontal bars inside ego lane)
        bev_perp = np.full((bh, bw, 3), (35, 35, 38), dtype=np.uint8)
        cv2.line(bev_perp, (x_r, 0), (x_r, bh - 1), (245, 245, 245), 6)
        cv2.line(bev_perp, (x_l, 0), (x_l, bh - 1), (245, 245, 245), 6)
        for by in range(220, 290, 14):
            cv2.line(bev_perp, (x_c + 6, by), (x_r - 6, by), (245, 245, 245), 6)
        cam_perp = cv2.warpPerspective(bev_perp, m_inv, (w, h), borderValue=(35, 35, 38))
        cam_perp[: int((cfg.ipm_src_norm[0][1] - 0.01) * h), :] = (180, 150, 120)
        lane_det.process_frame(cam_perp)
        det_perp = cw_det.detect(
            cam_perp,
            lane_det.last_iso_mask_raw,
            lane_det.last_iso_x_m,
            lane_det.last_iso_y_m,
            lane_det.last_M_iso,
        )
        self.assertFalse(det_perp.detected)

    def test_crosswalk_stop_controller_lifecycle(self):
        cfg = CityConfig.for_webots_city()
        ctrl = CrosswalkStopController(cfg)
        dt = 0.05

        # Approach from 8.0 m down to blind-lock (<= 2.20 m)
        d = 8.0
        for _ in range(80):
            det = CrosswalkDetection(detected=True, distance_bumper_m=d, x_front_m=d + cfg.front_bumper_x_m, confidence=0.9, source="BEV_GEOM")
            st = ctrl.update(det, current_speed_kmh=15.0, dt=dt)
            d -= 0.15
            if st.state == CrosswalkState.BLIND_LOCK:
                break
        self.assertEqual(st.state, CrosswalkState.BLIND_LOCK)

        # Blind-lock dead-reckoning at 6 km/h (no camera detections)
        for _ in range(100):
            st = ctrl.update(CrosswalkDetection(detected=False), current_speed_kmh=6.0, dt=dt)
            if st.state == CrosswalkState.STOPPED:
                break
        self.assertEqual(st.state, CrosswalkState.STOPPED)
        self.assertTrue(st.must_stop)
        self.assertAlmostEqual(st.speed_cap_kmh or 0.0, 0.0, places=2)

        # Hold for 3.0 s -> transitions to COOLDOWN
        for _ in range(65):
            st = ctrl.update(CrosswalkDetection(detected=False), current_speed_kmh=0.0, dt=dt)
            if st.state == CrosswalkState.COOLDOWN:
                break
        self.assertEqual(st.state, CrosswalkState.COOLDOWN)
        self.assertFalse(st.must_stop)

        # Cooldown ignores detections for 9.0 m, then returns to SEARCHING
        for _ in range(100):
            det = CrosswalkDetection(detected=True, distance_bumper_m=4.0, x_front_m=7.0, confidence=0.9, source="BEV_GEOM")
            st = ctrl.update(det, current_speed_kmh=18.0, dt=dt)
            if st.state == CrosswalkState.SEARCHING:
                break
        self.assertEqual(st.state, CrosswalkState.SEARCHING)


if __name__ == "__main__":
    unittest.main()
