import os
import sys
import unittest
import numpy as np
import cv2

# Ensure src is on path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
WEIGHTS_DIR = os.path.join(PROJECT_ROOT, "weights")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from bezier_math import CubicBezier, compute_center_bezier, extract_control_metrics
from bezier_lane_detector import BezierLaneDetector, points_to_cubic_bezier
from bezier_controller import BezierLateralLongitudinalController


class TestBezierPipeline(unittest.TestCase):

    def test_cubic_bezier_geometry(self):
        # Straight vertical line: x=100 from y=500 down to y=100
        pts = np.array([
            [100.0, 500.0],
            [100.0, 400.0],
            [100.0, 250.0],
            [100.0, 100.0]
        ])
        curve = CubicBezier(pts)
        p0 = curve.eval(0.0)
        p1 = curve.eval(1.0)
        np.testing.assert_allclose(p0, [100.0, 500.0])
        np.testing.assert_allclose(p1, [100.0, 100.0])

        # Straight line should have near zero curvature
        curv = curve.curvature(0.5)
        self.assertAlmostEqual(curv, 0.0, places=5)

        # Heading should be ~0 (parallel to vehicle forward axis)
        heading = curve.heading(0.5)
        self.assertAlmostEqual(heading, 0.0, places=5)

    def test_points_to_cubic_bezier_elevation(self):
        # 2 points (linear) -> elevated to cubic
        pts2 = [[10.0, 20.0], [50.0, 60.0]]
        c2 = points_to_cubic_bezier(pts2)
        self.assertIsNotNone(c2)
        np.testing.assert_allclose(c2.eval(0.0), [10.0, 20.0])
        np.testing.assert_allclose(c2.eval(1.0), [50.0, 60.0])
        np.testing.assert_allclose(c2.eval(0.5), [30.0, 40.0])

        # 3 points (quadratic) -> elevated to cubic
        pts3 = [[0.0, 0.0], [50.0, 100.0], [100.0, 0.0]]
        c3 = points_to_cubic_bezier(pts3)
        self.assertIsNotNone(c3)
        np.testing.assert_allclose(c3.eval(0.0), [0.0, 0.0])
        np.testing.assert_allclose(c3.eval(1.0), [100.0, 0.0])

    def test_onnx_neural_inference_parity(self):
        onnx_file = os.path.join(WEIGHTS_DIR, "bezier_lanenet.onnx")
        self.assertTrue(os.path.isfile(onnx_file), f"ONNX weights missing at {onnx_file}")

        detector = BezierLaneDetector(
            onnx_model_path=onnx_file,
            input_width=820,
            input_height=295
        )
        self.assertEqual(detector.backend_mode, "ONNX_NEURAL")

        # Create synthetic test frame
        dummy_frame = np.zeros((295, 820, 3), dtype=np.uint8)
        left_c, right_c, center_c, metrics, mask = detector.process_frame(dummy_frame)
        self.assertIn('mode', metrics)
        self.assertIn('lat_err', metrics)
        self.assertIn('curvature', metrics)

    def test_cv_analytical_lane_detection(self):
        # Test synthetic road with yellow line on left and white dashed line on right
        h, w = 480, 640
        frame = np.full((h, w, 3), 40, dtype=np.uint8)  # dark gray asphalt

        # Draw left yellow line: BGR = (0, 210, 230)
        cv2.line(frame, (180, 479), (260, 240), (0, 210, 230), thickness=6)

        # Draw right white line: BGR = (255, 255, 255)
        cv2.line(frame, (460, 479), (380, 240), (255, 255, 255), thickness=6)

        detector = BezierLaneDetector(onnx_model_path=None, pytorch_model_path=None)
        self.assertEqual(detector.backend_mode, "CV_ANALYTICAL")

        left_c, right_c, center_c, metrics, mask = detector.process_frame(frame)
        self.assertIsNotNone(center_c)
        self.assertIn("TRACKING", metrics['mode'])
        # Ego center should be roughly centered around x=320
        self.assertAlmostEqual(metrics['lat_err'], 0.0, delta=30.0)

    def test_controller_curvature_and_speed_regulation(self):
        controller = BezierLateralLongitudinalController(
            target_speed_kmh=40.0,
            min_speed_kmh=15.0
        )

        # Straight track: lat_err=0, curv=0
        metrics_straight = {
            'confidence': 1.0,
            'lat_err': 0.0,
            'target_angle': 0.0,
            'heading_err_rad': 0.0,
            'curvature': 0.0
        }
        steer, spd, throttle, brake = controller.compute_control(metrics_straight, current_speed_kmh=35.0, dt=0.05)
        self.assertAlmostEqual(steer, 0.0, places=2)
        self.assertGreater(spd, 38.0)
        self.assertEqual(brake, 0.0)

        # Sharp right turn: positive curvature and positive lat_err
        metrics_curve = {
            'confidence': 1.0,
            'lat_err': 35.0,
            'target_angle': 0.25,
            'heading_err_rad': 0.20,
            'curvature': 0.015
        }
        controller.reset()
        steer_c, spd_c, throttle_c, brake_c = controller.compute_control(metrics_curve, current_speed_kmh=35.0, dt=0.05)
        self.assertGreater(steer_c, 0.0)  # Steers right
        self.assertLess(spd_c, 30.0)      # Slows down for curvature safety

    def test_pytorch_model_inference(self):
        pth_file = os.path.join(WEIGHTS_DIR, "bezier_lanenet_weights.pth")
        if os.path.isfile(pth_file):
            detector = BezierLaneDetector(
                onnx_model_path=None,  # Force PyTorch backend
                pytorch_model_path=pth_file,
                input_width=820,
                input_height=295
            )
            self.assertEqual(detector.backend_mode, "PYTORCH_NEURAL")
            dummy = np.zeros((295, 820, 3), dtype=np.uint8)
            left_c, right_c, center_c, metrics, mask = detector.process_frame(dummy)
            self.assertIn('mode', metrics)
            self.assertIn('lat_err', metrics)

    def test_dead_reckoning_transitions(self):
        detector = BezierLaneDetector(onnx_model_path=None, pytorch_model_path=None)
        # 1. Seed with valid road frame
        h, w = 480, 640
        frame = np.full((h, w, 3), 40, dtype=np.uint8)
        cv2.line(frame, (180, 479), (260, 240), (0, 210, 230), thickness=6)
        cv2.line(frame, (460, 479), (380, 240), (255, 255, 255), thickness=6)
        _, _, center1, m1, _ = detector.process_frame(frame)
        self.assertIsNotNone(center1)
        self.assertIn("TRACKING", m1['mode'])

        # 2. Black frame -> dead reckoning active
        black = np.zeros((h, w, 3), dtype=np.uint8)
        _, _, center_dr, m_dr, _ = detector.process_frame(black)
        self.assertIsNotNone(center_dr)
        self.assertTrue("DEAD_RECKONING" in m_dr['mode'])

        # 3. Exceed dead-reckoning window
        for _ in range(detector.max_dead_reckon + 2):
            _, _, center_lost, m_lost, _ = detector.process_frame(black)
        self.assertIsNone(center_lost)
        self.assertEqual(m_lost['mode'], "LANE_LOST")


if __name__ == '__main__':
    unittest.main()
