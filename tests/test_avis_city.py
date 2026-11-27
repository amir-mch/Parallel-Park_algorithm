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

from avis_city import CityConfig, CityLaneDetector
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


if __name__ == "__main__":
    unittest.main()
