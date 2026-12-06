import base64
from collections import deque
import math
import os
import socket
import sys
import threading
import time
import unittest
import cv2
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from avis_racing import (
    ALL_IMX219_MODES,
    AvisEngineAdapter,
    BehaviorCommand,
    BehaviorPlanner,
    BehaviorState,
    ControlOutput,
    DinoV3LaneDetector,
    FastLaneDetector,
    IMX219NoiseSimulator,
    parse_imx219_modes,
    MockAvisCar,
    ObstacleFusionEngine,
    RaceStartGate,
    RacingConfig,
    RacingController,
    RacingHUD,
    StartGateState,
    StopSignDetection,
    StopSignDetector,
    TwinLiteNetLaneDetector,
    WebotsRos2Adapter,
    is_port_listening,
)
from avis_racing.avis_adapter import MockObstacle
from avis_racing.lane_detector import LaneDetectionResult
from avis_racing.obstacle_fusion import FusionResult


def _make_straight_lane(center_y_m: float = 0.0) -> LaneDetectionResult:
    return LaneDetectionResult(
        confidence=1.0,
        lat_err_m=center_y_m,
        lookahead_lat_err_m=center_y_m,
        heading_err_rad=0.0,
        curvature=0.0,
        left_poly_px=None,
        right_poly_px=None,
        center_poly_px=None,
        bev_mask=None,
        processing_ms=2.0,
        mode="DUAL_TRACK",
        center_poly_m=np.array([0.0, 0.0, center_y_m]),
        lane_width_m=3.5,
    )


class TestAvisRacingPipeline(unittest.TestCase):
    def test_fast_lane_detector_speed_and_accuracy(self):
        cfg = RacingConfig(use_yolo=False)
        car = MockAvisCar(cfg, inject_road_shadows=True)
        detector = FastLaneDetector(cfg)

        frame = car.read_sensors()
        # Warm up once
        res = detector.process_frame(frame.image_bgr)
        res = detector.process_frame(frame.image_bgr)

        self.assertGreater(res.confidence, 0.5)
        self.assertNotEqual(res.mode, "LOST")
        self.assertLess(abs(res.lat_err_m), 0.35)
        self.assertLess(res.processing_ms, 40.0)

    def test_obstacle_fusion_rejects_noise_ground_and_offroad(self):
        cfg = RacingConfig(use_yolo=False, confirm_frames=3)
        fusion = ObstacleFusionEngine(cfg)
        lane = _make_straight_lane()

        # 1. Single-point & 2-point noise + ground-plane points (z=0.05) + guardrails (y=±7.5)
        noisy_pts = np.array(
            [
                [12.0, 0.1, 0.6],  # 1-point spike in ego lane
                [18.0, -0.2, 0.6],
                [18.2, -0.25, 0.6],  # 2-point spike (< min_lidar_cluster_points=4)
                [10.0, 0.0, 0.05],
                [10.1, 0.1, 0.05],
                [10.2, -0.1, 0.05],
                [10.3, 0.2, 0.05],  # ground plane z < 0.12
                [15.0, 7.5, 0.8],
                [15.3, 7.5, 0.8],
                [15.6, 7.5, 0.8],
                [15.9, 7.5, 0.8],  # off-road guardrail
            ],
            dtype=np.float32,
        )
        for _ in range(5):
            res = fusion.update(noisy_pts, lane, current_speed_kmh=65.0)
            self.assertEqual(len(res.confirmed_obstacles), 0)
            self.assertIsNone(res.ego_obstacle)
            self.assertTrue(res.left_lane_clear)
            self.assertTrue(res.right_lane_clear)

        self.assertGreater(res.rejected_noise_clusters, 0)
        self.assertGreater(res.rejected_offroad_clusters, 0)

    def test_obstacle_fusion_temporal_persistence_and_adjacent_lanes(self):
        cfg = RacingConfig(use_yolo=False, confirm_frames=3)
        fusion = ObstacleFusionEngine(cfg)
        lane = _make_straight_lane()

        # Real obstacle in ego lane at x=16m + another car in left lane at x=14m, y=3.5m
        pts = np.array(
            [
                [16.0, -0.4, 0.7],
                [16.0, -0.1, 0.7],
                [16.0, 0.2, 0.7],
                [16.0, 0.5, 0.7],
                [14.0, 3.1, 0.8],
                [14.0, 3.4, 0.8],
                [14.0, 3.7, 0.8],
                [14.0, 4.0, 0.8],
            ],
            dtype=np.float32,
        )
        # Frames 1 & 2: must NOT be confirmed yet (temporal anti-FP gate)
        r1 = fusion.update(pts, lane, 60.0)
        r2 = fusion.update(pts, lane, 60.0)
        self.assertEqual(len(r1.confirmed_obstacles), 0)
        self.assertEqual(len(r2.confirmed_obstacles), 0)

        # Frame 3: confirmed!
        r3 = fusion.update(pts, lane, 60.0)
        self.assertIsNotNone(r3.ego_obstacle)
        self.assertAlmostEqual(r3.ego_obstacle.x_fwd_m, 16.0, delta=0.2)
        self.assertFalse(r3.left_lane_clear)
        self.assertTrue(r3.right_lane_clear)

    def test_behavior_planner_overtake_and_emergency_stop(self):
        cfg = RacingConfig(use_yolo=False, confirm_frames=2, clear_frames=3)
        planner = BehaviorPlanner(cfg)
        fusion = ObstacleFusionEngine(cfg)
        lane = _make_straight_lane()

        # Obstacle at 19m in ego lane, left lane clear
        pts = np.array(
            [[19.0, y, 0.7] for y in np.linspace(-0.5, 0.5, 6)], dtype=np.float32
        )
        fusion.update(pts, lane, 60.0)
        f2 = fusion.update(pts, lane, 60.0)
        cmd = planner.update(f2, 60.0, dt=0.05)
        self.assertEqual(cmd.state, BehaviorState.LANE_CHANGE_LEFT)
        self.assertFalse(cmd.emergency_brake)

        # Reset and test blocked road -> EMERGENCY_STOP at <= 7m
        planner.reset()
        fusion.reset()
        blocked_pts = np.vstack(
            [
                np.array([[6.0, y, 0.7] for y in np.linspace(-0.5, 0.5, 6)], dtype=np.float32),
                np.array([[6.0, y, 0.7] for y in np.linspace(3.0, 4.0, 6)], dtype=np.float32),
                np.array([[6.0, y, 0.7] for y in np.linspace(-4.0, -3.0, 6)], dtype=np.float32),
            ]
        )
        fusion.update(blocked_pts, lane, 50.0)
        f_stop = fusion.update(blocked_pts, lane, 50.0)
        cmd_stop = planner.update(f_stop, 50.0, dt=0.05)
        self.assertEqual(cmd_stop.state, BehaviorState.EMERGENCY_STOP)
        self.assertTrue(cmd_stop.emergency_brake)
        self.assertEqual(cmd_stop.speed_limit_kmh, 0.0)

        # Must stay stopped until 3 consecutive clear frames
        empty = np.empty((0, 3), dtype=np.float32)
        for _ in range(2):
            f_clr = fusion.update(empty, lane, 0.0)
            c_hold = planner.update(f_clr, 0.0, dt=0.05)
            self.assertEqual(c_hold.state, BehaviorState.EMERGENCY_STOP)
        f_clr3 = fusion.update(empty, lane, 0.0)
        c_go = planner.update(f_clr3, 0.0, dt=0.05)
        self.assertEqual(c_go.state, BehaviorState.LANE_KEEP)
        self.assertFalse(c_go.emergency_brake)

    def test_closed_loop_no_false_positives_on_noisy_empty_track(self):
        cfg = RacingConfig(use_yolo=False)
        car = MockAvisCar(cfg, obstacles=[], inject_lidar_noise=True, inject_road_shadows=True)
        detector = FastLaneDetector(cfg)
        fusion = ObstacleFusionEngine(cfg)
        planner = BehaviorPlanner(cfg)
        controller = RacingController(cfg)

        for _ in range(80):
            frame = car.read_sensors()
            lane = detector.process_frame(frame.image_bgr)
            f_res = fusion.update(frame.lidar, lane, frame.speed_kmh)
            beh = planner.update(f_res, frame.speed_kmh, dt=1.0 / cfg.control_hz)
            ctrl = controller.compute(lane, beh, frame.speed_kmh, dt=1.0 / cfg.control_hz)
            car.apply_control(ctrl)

            self.assertNotEqual(beh.state, BehaviorState.EMERGENCY_STOP)
            self.assertEqual(len(f_res.confirmed_obstacles), 0)

        self.assertGreater(car.speed_kmh, 55.0)

    def test_closed_loop_blocked_road_stops_safely_before_obstacle(self):
        cfg = RacingConfig(use_yolo=False)
        obstacles = [
            MockObstacle(x_world=40.0, y_world=0.0, width_m=1.8),
            MockObstacle(x_world=40.0, y_world=3.5, width_m=1.8),
            MockObstacle(x_world=40.0, y_world=-3.5, width_m=1.8),
        ]
        car = MockAvisCar(cfg, obstacles=obstacles, inject_lidar_noise=True)
        detector = FastLaneDetector(cfg)
        fusion = ObstacleFusionEngine(cfg)
        planner = BehaviorPlanner(cfg)
        controller = RacingController(cfg)

        for _ in range(150):
            frame = car.read_sensors()
            lane = detector.process_frame(frame.image_bgr)
            f_res = fusion.update(frame.lidar, lane, frame.speed_kmh)
            beh = planner.update(f_res, frame.speed_kmh, dt=1.0 / cfg.control_hz)
            ctrl = controller.compute(lane, beh, frame.speed_kmh, dt=1.0 / cfg.control_hz)
            car.apply_control(ctrl)

        # Car must come to a complete stop before hitting x=40.0m
        self.assertLess(car.speed_kmh, 1.0)
        self.assertLess(car.x_world, 37.0)
        self.assertEqual(planner.state, BehaviorState.EMERGENCY_STOP)

    def test_closed_loop_dynamic_lane_change_around_obstacle(self):
        cfg = RacingConfig(use_yolo=False)
        obstacles = [MockObstacle(x_world=38.0, y_world=0.0, width_m=1.8)]
        car = MockAvisCar(cfg, obstacles=obstacles, inject_lidar_noise=True)
        detector = FastLaneDetector(cfg)
        fusion = ObstacleFusionEngine(cfg)
        planner = BehaviorPlanner(cfg)
        controller = RacingController(cfg)

        saw_lane_change = False
        for _ in range(140):
            frame = car.read_sensors()
            lane = detector.process_frame(frame.image_bgr)
            f_res = fusion.update(frame.lidar, lane, frame.speed_kmh)
            beh = planner.update(
                f_res,
                frame.speed_kmh,
                dt=1.0 / cfg.control_hz,
                lane_lat_err_m=lane.lat_err_m if lane.confidence > 0.0 else None,
            )
            if beh.lane_change_completed:
                detector.reset()
            if beh.state in (BehaviorState.LANE_CHANGE_LEFT, BehaviorState.LANE_CHANGE_RIGHT):
                saw_lane_change = True
            ctrl = controller.compute(lane, beh, frame.speed_kmh, dt=1.0 / cfg.control_hz)
            car.apply_control(ctrl)

        self.assertTrue(saw_lane_change)
        # Car should have passed x=38m safely in an adjacent lane (1.8m < |y| < 5.0m)
        self.assertGreater(car.x_world, 42.0)
        self.assertGreater(abs(car.y_world), 1.8)
        self.assertLess(abs(car.y_world), 5.0)

    def test_real_avis_frame_lane_detection_and_hood_exclusion(self):
        real_frame_path = "/media/amir/New Volume/Project/Self Driving Car/SelfDrivingCar_Sim/real_sim_frame.jpg"
        if not os.path.isfile(real_frame_path):
            self.skipTest("real_sim_frame.jpg not available on disk")

        frame = cv2.imread(real_frame_path)
        self.assertIsNotNone(frame)

        cfg = RacingConfig(use_yolo=False, mask_ego_hood=True)
        detector = FastLaneDetector(cfg)
        res = detector.process_frame(frame)
        self.assertEqual(res.mode, "DUAL_TRACK")
        self.assertGreaterEqual(res.confidence, 0.9)
        self.assertLess(res.processing_ms, 40.0)
        self.assertLess(res.curvature, -0.004)

        mask = detector._extract_lane_mask(frame)
        self.assertEqual(int(mask[415:510, 175:335].sum()), 0)

    def test_native_avis_tcp_protocol_roundtrip_and_steering_sign(self):
        dummy_img = np.zeros((120, 160, 3), dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", dummy_img)
        self.assertTrue(ok)
        img_b64 = base64.b64encode(enc.tobytes()).decode("ascii")

        received_packets = []
        speed_replies = [42, 42, 0]

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(1)

        def _server_worker():
            conn, _ = srv.accept()
            with conn:
                conn.settimeout(2.0)
                idx = 0
                while True:
                    try:
                        data = conn.recv(4096)
                    except socket.timeout:
                        break
                    if not data:
                        break
                    text = data.decode("utf-8", errors="ignore")
                    for line in text.splitlines():
                        if line.startswith("Speed:"):
                            received_packets.append(line)
                            if "ImageStatus:1" in line:
                                spd = speed_replies[min(idx, len(speed_replies) - 1)]
                                idx += 1
                                payload = (
                                    f"<image>{img_b64}</image>"
                                    f"<sensors>1500,650,1500</sensors>"
                                    f"<speed>{spd}</speed><EOF>"
                                )
                                conn.sendall(payload.encode("utf-8"))
                    if "stop" in text:
                        break

        t = threading.Thread(target=_server_worker, daemon=True)
        t.start()

        try:
            self.assertTrue(is_port_listening(port))
            cfg = RacingConfig(host="127.0.0.1", port=port, use_yolo=False)
            adapter = AvisEngineAdapter(cfg)
            adapter.connect(timeout_s=5.0)

            # Frame 1: read sensors (speed=42, center sensor=650cm -> 6.5m)
            f1 = adapter.read_sensors()
            self.assertIsNotNone(f1)
            self.assertEqual(f1.speed_kmh, 42.0)
            self.assertEqual(f1.image_bgr.shape, (120, 160, 3))
            self.assertGreaterEqual(len(f1.lidar), 4)
            self.assertAlmostEqual(float(np.mean(f1.lidar[:, 0])), 6.5, delta=0.1)
            self.assertAlmostEqual(float(np.mean(f1.lidar[:, 1])), 0.0, delta=0.1)

            # Apply LEFT steering (+0.2 rad) & emergency brake while moving (speed=42 -> Speed:-100)
            adapter.apply_control(
                ControlOutput(
                    steering_rad=0.2,
                    steering_cmd=11.46,
                    target_speed_kmh=0.0,
                    throttle=0.0,
                    brake=1.0,
                )
            )
            f2 = adapter.read_sensors()
            self.assertIsNotNone(f2)

            # Packet 2 should contain negative Steering (LEFT) and Speed:-100
            self.assertGreaterEqual(len(received_packets), 2)
            pkt2 = received_packets[1]
            self.assertIn("Speed:-100,", pkt2)
            steer_val = int(pkt2.split("Steering:")[1].split(",")[0])
            self.assertLess(steer_val, 0)

            # Frame 3 replies speed=0; apply emergency brake while stopped -> must send Speed:0 (no reverse)
            f3 = adapter.read_sensors()
            self.assertIsNotNone(f3)
            self.assertEqual(f3.speed_kmh, 0.0)
            adapter.apply_control(
                ControlOutput(
                    steering_rad=0.0,
                    steering_cmd=0.0,
                    target_speed_kmh=0.0,
                    throttle=0.0,
                    brake=1.0,
                )
            )
            f4 = adapter.read_sensors()
            self.assertIsNotNone(f4)
            adapter.stop()
            t.join(timeout=2.0)
            self.assertIn("Speed:0,", received_packets[3])
            self.assertIn("Speed:0,", received_packets[-1])
        finally:
            srv.close()
            t.join(timeout=2.0)

    def test_hud_renders_waiting_and_live_frames(self):
        cfg = RacingConfig(use_yolo=False)
        hud = RacingHUD(cfg)

        wait_img = hud.render_waiting_screen("127.0.0.1", 25001, 3.2)
        self.assertEqual(wait_img.shape, (480, 640, 3))
        self.assertGreater(int(wait_img.sum()), 0)

        live_in = np.zeros((480, 640, 3), dtype=np.uint8)
        lane = _make_straight_lane()
        fusion = FusionResult()
        beh = BehaviorCommand(
            state=BehaviorState.LANE_KEEP,
            target_lane_offset_m=0.0,
            speed_limit_kmh=75.0,
            emergency_brake=False,
            reason="Clear track",
        )
        ctrl = ControlOutput(
            steering_rad=0.0,
            steering_cmd=0.0,
            target_speed_kmh=75.0,
            throttle=0.7,
            brake=0.0,
        )
        live_out = hud.render(live_in, lane, fusion, beh, ctrl, 60.0)
        self.assertEqual(live_out.shape, (480, 640, 3))
        self.assertGreater(int(live_out.sum()), 0)

    def test_steering_stability_under_straight_road_poly_noise(self):
        cfg = RacingConfig(use_yolo=False)
        ctrl = RacingController(cfg)
        beh = BehaviorCommand(
            state=BehaviorState.LANE_KEEP,
            target_lane_offset_m=0.0,
            speed_limit_kmh=75.0,
            emergency_brake=False,
            reason="ok",
        )
        rng = np.random.default_rng(0)
        max_rad = math.radians(cfg.max_steer_deg)
        steers = []
        for _ in range(40):
            a = float(rng.normal(0.0, 0.015))
            b = float(rng.normal(0.0, 0.03))
            c = float(rng.normal(0.0, 0.08))
            lat_near = a * (1.5 ** 2) + b * 1.5 + c
            lat_look = a * (cfg.lookahead_dist_m ** 2) + b * cfg.lookahead_dist_m + c
            hdg = math.atan(2.0 * a * 1.5 + b)
            curv = (2.0 * a) / ((1.0 + (2.0 * a * 1.5 + b) ** 2) ** 1.5)
            lane = LaneDetectionResult(
                confidence=1.0,
                lat_err_m=lat_near,
                lookahead_lat_err_m=lat_look,
                heading_err_rad=hdg,
                curvature=curv,
                left_poly_px=None,
                right_poly_px=None,
                center_poly_px=None,
                bev_mask=None,
                processing_ms=5.0,
                mode="DUAL_TRACK",
                center_poly_m=np.array([a, b, c]),
                lane_width_m=3.5,
            )
            out = ctrl.compute(lane, beh, 50.0, dt=0.05)
            avis_s = int(np.clip((-out.steering_rad / max_rad) * 100.0, -100.0, 100.0))
            steers.append(avis_s)

        max_step_jump = max(abs(steers[i] - steers[i - 1]) for i in range(1, len(steers)))
        self.assertLess(float(np.std(steers)), 2.5)
        self.assertLessEqual(max(abs(s) for s in steers), 8)
        self.assertLessEqual(max_step_jump, 3)

    def test_lane_detector_coasts_on_single_dropout_and_rejects_jump(self):
        cfg = RacingConfig(use_yolo=False, max_coast_frames=4)
        car = MockAvisCar(cfg, inject_road_shadows=True)
        detector = FastLaneDetector(cfg)

        frame = car.read_sensors()
        for _ in range(3):
            res = detector.process_frame(frame.image_bgr)
            self.assertEqual(res.mode, "DUAL_TRACK")

        # 1 black dropout frame must coast, not instantly drop to LOST
        black = np.zeros_like(frame.image_bgr)
        coast_res = detector.process_frame(black)
        self.assertEqual(coast_res.mode, "COASTING")
        self.assertGreater(coast_res.confidence, 0.0)

        # Exceeding max_coast_frames transitions cleanly to LOST
        lost_res = None
        for _ in range(5):
            lost_res = detector.process_frame(black)
        self.assertIsNotNone(lost_res)
        self.assertEqual(lost_res.mode, "LOST")
        self.assertEqual(lost_res.confidence, 0.0)

    def test_offroad_gravel_returns_lost_no_phantom_lane(self):
        cfg = RacingConfig(use_yolo=False, mask_ego_hood=True)
        detector = FastLaneDetector(cfg)

        rng = np.random.default_rng(7)
        h, w = 512, 512
        gravel_vals = np.clip(rng.normal(146.0, 15.0, size=(h, w)), 60, 235).astype(np.uint8)
        frame = np.stack([gravel_vals, gravel_vals, gravel_vals], axis=-1)
        # Sky band above horizon
        frame[:160, :] = (180, 150, 120)
        # Simulated ego hood at bottom-center (must NOT trigger Sobel/TopHat phantom lines)
        hood_pts = np.array(
            [
                [int(0.14 * w), h],
                [int(0.27 * w), int(0.74 * h)],
                [int(0.73 * w), int(0.74 * h)],
                [int(0.86 * w), h],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(frame, [hood_pts], (35, 35, 35))

        res = detector.process_frame(frame)
        self.assertEqual(res.mode, "LOST")
        self.assertEqual(res.confidence, 0.0)

    def test_closed_loop_sharp_s_curve_tracking(self):
        cfg = RacingConfig(use_yolo=False)
        ctrl = RacingController(cfg)
        beh = BehaviorCommand(
            state=BehaviorState.LANE_KEEP,
            target_lane_offset_m=0.0,
            speed_limit_kmh=cfg.cruise_speed_kmh,
            emergency_brake=False,
            reason="ok",
        )

        # Build dense S-curve centerline: 20m straight -> R=16m right 90deg -> 5m -> R=14m left 90deg -> 20m straight
        pts_x, pts_y, pts_psi = [0.0], [0.0], [0.0]
        ds = 0.2
        segments = [
            (20.0, 0.0),
            (16.0 * math.pi * 0.5, -1.0 / 16.0),
            (5.0, 0.0),
            (14.0 * math.pi * 0.5, 1.0 / 14.0),
            (20.0, 0.0),
        ]
        for length, kap in segments:
            for _ in range(int(length / ds)):
                psi_new = pts_psi[-1] + kap * ds
                pts_x.append(pts_x[-1] + math.cos(psi_new) * ds)
                pts_y.append(pts_y[-1] + math.sin(psi_new) * ds)
                pts_psi.append(psi_new)
        pts_x_arr = np.array(pts_x)
        pts_y_arr = np.array(pts_y)

        vx, vy, yaw = 0.0, 0.0, 0.0
        speed_kmh = 36.0
        v_mps = speed_kmh / 3.6
        dt = 0.05
        max_cte = 0.0

        for _ in range(250):
            d2 = (pts_x_arr - vx) ** 2 + (pts_y_arr - vy) ** 2
            ci = int(np.argmin(d2))
            if ci >= len(pts_x_arr) - 15:
                break
            dx_c = pts_x_arr[ci] - vx
            dy_c = pts_y_arr[ci] - vy
            cte = -math.sin(pts_psi[ci]) * dx_c + math.cos(pts_psi[ci]) * dy_c
            max_cte = max(max_cte, abs(cte))

            sl = slice(ci, min(len(pts_x_arr), ci + 95))
            dx = pts_x_arr[sl] - vx
            dy = pts_y_arr[sl] - vy
            xf = dx * math.cos(-yaw) - dy * math.sin(-yaw)
            yl = dx * math.sin(-yaw) + dy * math.cos(-yaw)
            valid = (xf >= 0.5) & (xf <= 18.0)
            if int(np.sum(valid)) < 10:
                break

            a, b, c = np.polyfit(xf[valid], yl[valid], 2)
            lat_near = float(a * (1.5 ** 2) + b * 1.5 + c)
            lat_look = float(a * (cfg.lookahead_dist_m ** 2) + b * cfg.lookahead_dist_m + c)
            dy_dx = float(2.0 * a * 1.5 + b)
            hdg = math.atan(dy_dx)
            curv = float((2.0 * a) / ((1.0 + dy_dx ** 2) ** 1.5))

            lane = LaneDetectionResult(
                confidence=1.0,
                lat_err_m=lat_near,
                lookahead_lat_err_m=lat_look,
                heading_err_rad=hdg,
                curvature=curv,
                left_poly_px=None,
                right_poly_px=None,
                center_poly_px=None,
                bev_mask=None,
                processing_ms=5.0,
                mode="DUAL_TRACK",
                center_poly_m=np.array([a, b, c]),
                lane_width_m=cfg.lane_width_m,
            )
            out = ctrl.compute(lane, beh, speed_kmh, dt=dt)
            vx += v_mps * math.cos(yaw) * dt
            vy += v_mps * math.sin(yaw) * dt
            yaw += (v_mps / cfg.wheelbase_m) * math.tan(out.steering_rad) * dt

        self.assertLess(max_cte, 1.1)

    def test_closed_loop_delayed_high_speed_piecewise_scurve(self):
        # Piecewise-linear 8m chord polygonal track mimicking AVIS Engine Unity road mesh
        raw_x, raw_y = [0.0], [0.0]
        psi = 0.0
        ds_mesh = 8.0
        segments = [
            (24.0, 0.0),
            (16.0 * math.radians(110.0), -1.0 / 16.0),
            (16.0, 0.0),
            (14.0 * math.radians(130.0), 1.0 / 14.0),
            (64.0, 0.0),
        ]
        for length, kap in segments:
            n = max(1, int(round(length / ds_mesh)))
            step_l = length / n
            for _ in range(n):
                psi += kap * step_l
                raw_x.append(raw_x[-1] + math.cos(psi) * step_l)
                raw_y.append(raw_y[-1] + math.sin(psi) * step_l)

        pts_x, pts_y, pts_psi = [], [], []
        for i in range(len(raw_x) - 1):
            dx = raw_x[i + 1] - raw_x[i]
            dy = raw_y[i + 1] - raw_y[i]
            seg_l = math.hypot(dx, dy)
            seg_psi = math.atan2(dy, dx)
            n_sub = max(1, int(seg_l / 0.25))
            for k in range(n_sub):
                t = k / float(n_sub)
                pts_x.append(raw_x[i] + t * dx)
                pts_y.append(raw_y[i] + t * dy)
                pts_psi.append(seg_psi)
        pts_x_arr = np.array(pts_x)
        pts_y_arr = np.array(pts_y)

        cfg = RacingConfig(use_yolo=False)
        beh = BehaviorCommand(
            state=BehaviorState.LANE_KEEP,
            target_lane_offset_m=0.0,
            speed_limit_kmh=cfg.cruise_speed_kmh,
            emergency_brake=False,
            reason="ok",
        )

        dt = 1.0 / 16.7
        delay_frames = 3  # ~180 ms TCP + render + perception latency
        for top_speed_kmh in (30.0, 50.0, 70.0, 82.0):
            run_cfg = RacingConfig(
                use_yolo=False, cruise_speed_kmh=max(75.0, top_speed_kmh)
            )
            run_beh = BehaviorCommand(
                state=BehaviorState.LANE_KEEP,
                target_lane_offset_m=0.0,
                speed_limit_kmh=run_cfg.cruise_speed_kmh,
                emergency_brake=False,
                reason="ok",
            )
            ctrl = RacingController(run_cfg)
            vx, vy, yaw = 0.0, 0.0, 0.0
            spd = min(30.0, top_speed_kmh)
            steer_q = deque([0.0] * delay_frames, maxlen=delay_frames)
            spd_q = deque([top_speed_kmh] * delay_frames, maxlen=delay_frames)

            max_cte = 0.0
            steer_reversals = 0
            prev_sign = 0
            min_spd = 999.0

            for _ in range(480):
                d2 = (pts_x_arr - vx) ** 2 + (pts_y_arr - vy) ** 2
                ci = int(np.argmin(d2))
                if ci >= len(pts_x_arr) - 25:
                    break
                cte = -math.sin(pts_psi[ci]) * (pts_x_arr[ci] - vx) + math.cos(pts_psi[ci]) * (
                    pts_y_arr[ci] - vy
                )
                max_cte = max(max_cte, abs(cte))

                sl = slice(ci, min(len(pts_x_arr), ci + 80))
                dx = pts_x_arr[sl] - vx
                dy = pts_y_arr[sl] - vy
                xf = dx * math.cos(-yaw) - dy * math.sin(-yaw)
                yl = dx * math.sin(-yaw) + dy * math.cos(-yaw)
                valid = (xf >= 0.5) & (xf <= 18.0)
                self.assertGreaterEqual(int(np.sum(valid)), 8)

                a, b, c = np.polyfit(xf[valid], yl[valid], 2)
                lat_near = float(a * (1.5 ** 2) + b * 1.5 + c)
                lat_look = float(a * (run_cfg.lookahead_dist_m ** 2) + b * run_cfg.lookahead_dist_m + c)
                dy_dx = float(2.0 * a * 1.5 + b)
                hdg = math.atan(dy_dx)
                curv = float((2.0 * a) / ((1.0 + dy_dx ** 2) ** 1.5))

                lane = LaneDetectionResult(
                    confidence=1.0,
                    lat_err_m=lat_near,
                    lookahead_lat_err_m=lat_look,
                    heading_err_rad=hdg,
                    curvature=curv,
                    left_poly_px=None,
                    right_poly_px=None,
                    center_poly_px=None,
                    bev_mask=None,
                    processing_ms=5.0,
                    mode="DUAL_TRACK",
                    center_poly_m=np.array([a, b, c]),
                    lane_width_m=run_cfg.lane_width_m,
                )
                out = ctrl.compute(lane, run_beh, spd, dt=dt)

                act_steer = steer_q[0]
                act_tspd = spd_q[0]
                steer_q.append(out.steering_rad)
                spd_q.append(out.target_speed_kmh)

                t_cap = min(top_speed_kmh, act_tspd)
                if spd < t_cap:
                    spd = min(t_cap, spd + 18.0 * dt)
                else:
                    spd = max(t_cap, spd - 26.0 * dt)
                min_spd = min(min_spd, spd)

                v_mps = spd / 3.6
                yaw_rate = (v_mps / run_cfg.wheelbase_m) * math.tan(act_steer)
                a_lat = abs(v_mps * yaw_rate)
                if a_lat > 6.8:
                    yaw_rate *= (6.8 / a_lat) ** 0.7

                vx += v_mps * math.cos(yaw) * dt
                vy += v_mps * math.sin(yaw) * dt
                yaw += yaw_rate * dt

                sgn = 1 if out.steering_rad > 0.04 else (-1 if out.steering_rad < -0.04 else 0)
                if sgn != 0 and prev_sign != 0 and sgn != prev_sign:
                    steer_reversals += 1
                if sgn != 0:
                    prev_sign = sgn

            self.assertLess(max_cte, 1.05)
            self.assertLessEqual(steer_reversals, 3)
            self.assertLess(min_spd, 42.0)

    def test_lane_detector_hard_rejects_oncoming_left_of_yellow_lane(self):
        cfg = RacingConfig(use_yolo=False, mask_ego_hood=False, prefer_right_of_yellow=True)
        detector = FastLaneDetector(cfg)

        bh, bw = cfg.bev_height, cfg.bev_width
        h, w = cfg.img_height, cfg.img_width
        bev = np.full((bh, bw, 3), (50, 50, 50), dtype=np.uint8)
        x_left_white = int(round(0.5 * bw - 1.75 / cfg.meters_per_pixel_x))
        x_right_yellow = int(round(0.5 * bw + 1.75 / cfg.meters_per_pixel_x))
        cv2.line(bev, (x_left_white, 0), (x_left_white, bh - 1), (245, 245, 245), thickness=6)
        cv2.line(bev, (x_right_yellow, 0), (x_right_yellow, bh - 1), (0, 210, 230), thickness=6)

        src_norm = np.array(cfg.ipm_src_norm, dtype=np.float32)
        cam_pts = np.column_stack([src_norm[:, 0] * w, src_norm[:, 1] * h]).astype(np.float32)
        half_lane_frac = 0.5 * (cfg.lane_width_m / cfg.bev_meters_x)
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
        cam = cv2.warpPerspective(bev, m_inv, (w, h), borderValue=(80, 130, 80))
        cam[: int((cfg.ipm_src_norm[0][1] - 0.01) * h), :] = (180, 150, 120)

        # Normal lane keep must NOT lock onto oncoming left lane; must recover RIGHT using yellow as left boundary
        res_keep = detector.process_frame(cam, allow_left_of_yellow=False)
        self.assertEqual(res_keep.mode, "SINGLE_LEFT")
        self.assertLess(res_keep.lat_err_m, -2.0)

        # Overtake override allows left-of-yellow DUAL_TRACK
        detector.reset()
        res_ot = detector.process_frame(cam, allow_left_of_yellow=True)
        self.assertEqual(res_ot.mode, "DUAL_TRACK")
        self.assertLess(abs(res_ot.lat_err_m), 0.5)

        # Dropping allow_left_of_yellow while prior EMA holds oncoming lane must immediately trigger recovery
        res_recover = detector.process_frame(cam, allow_left_of_yellow=False)
        self.assertEqual(res_recover.mode, "SINGLE_LEFT")
        self.assertLess(res_recover.lat_err_m, -1.5)

    def test_webots_race_config_preset_and_servo_rpm_mapping(self):
        cfg = RacingConfig.for_webots_race(cruise_speed_kmh=22.0, use_yolo=False)
        self.assertAlmostEqual(cfg.wheelbase_m, 2.55)
        self.assertAlmostEqual(cfg.lane_width_m, 3.72)
        self.assertFalse(cfg.prefer_right_of_yellow)
        self.assertFalse(cfg.mask_ego_hood)
        self.assertAlmostEqual(cfg.max_poly_quad_coeff, 0.0050)

        # Steering sign convention (+left / -right rad -> -6..+6 Webots /servo)
        max_rad = WebotsRos2Adapter.MAX_STEERING_ANGLE_RAD
        self.assertEqual(WebotsRos2Adapter.steering_rad_to_servo(max_rad, prev_servo=0), -6)
        self.assertEqual(WebotsRos2Adapter.steering_rad_to_servo(-max_rad, prev_servo=0), 6)
        self.assertEqual(WebotsRos2Adapter.steering_rad_to_servo(0.0, prev_servo=0), 0)
        # Hysteresis around +/-0.5 step boundary prevents chattering
        rad_055_step = -(0.55 / 6.0) * max_rad
        self.assertEqual(
            WebotsRos2Adapter.steering_rad_to_servo(rad_055_step, prev_servo=0, hysteresis=0.15),
            0,
        )
        rad_070_step = -(0.70 / 6.0) * max_rad
        self.assertEqual(
            WebotsRos2Adapter.steering_rad_to_servo(rad_070_step, prev_servo=0, hysteresis=0.15),
            1,
        )

        # RPM mapping and image decoding
        max_kmh = WebotsRos2Adapter.MAX_KMH
        self.assertEqual(WebotsRos2Adapter.speed_kmh_to_rpm(max_kmh), 500)
        self.assertEqual(WebotsRos2Adapter.speed_kmh_to_rpm(0.5 * max_kmh), 250)
        self.assertEqual(WebotsRos2Adapter.speed_kmh_to_rpm(0.0), 0)

        sample_bgr = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
        dec_bgr = WebotsRos2Adapter.decode_ros_image(2, 1, "bgr8", sample_bgr.tobytes())
        self.assertIsNotNone(dec_bgr)
        np.testing.assert_array_equal(dec_bgr, sample_bgr)
        sample_rgb = sample_bgr[:, :, ::-1].copy()
        dec_rgb = WebotsRos2Adapter.decode_ros_image(2, 1, "rgb8", sample_rgb.tobytes())
        self.assertIsNotNone(dec_rgb)
        np.testing.assert_array_equal(dec_rgb, sample_bgr)

        # Synthetic sharp R = 5.5m right turn with radial white lane boundaries
        detector = FastLaneDetector(cfg)
        bh, bw = cfg.bev_height, cfg.bev_width
        h, w = cfg.img_height, cfg.img_width
        bev = np.full((bh, bw, 3), (32, 32, 35), dtype=np.uint8)
        radius = 5.5
        for y_off in (0.5 * cfg.lane_width_m, -0.5 * cfg.lane_width_m):
            r_line = radius + y_off
            pts = [(int(round(0.5 * bw - y_off / cfg.meters_per_pixel_x)), bh - 1)]
            for theta in np.linspace(0.0, 2.5, 80):
                xf = 1.0 + r_line * math.sin(theta)
                yl = -radius + r_line * math.cos(theta)
                px = int(round(0.5 * bw - yl / cfg.meters_per_pixel_x))
                py = int(round(bh - 1.0 - xf / cfg.meters_per_pixel_y))
                if -40 <= px < bw + 40 and -40 <= py < bh + 40:
                    pts.append((px, py))
            for i in range(len(pts) - 1):
                cv2.line(bev, pts[i], pts[i + 1], (245, 245, 245), thickness=8)

        src_norm = np.array(cfg.ipm_src_norm, dtype=np.float32)
        cam_pts = np.column_stack([src_norm[:, 0] * w, src_norm[:, 1] * h]).astype(np.float32)
        half_lane_frac = 0.5 * (cfg.lane_width_m / cfg.bev_meters_x)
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
        cam = cv2.warpPerspective(bev, m_inv, (w, h), borderValue=(40, 40, 40))
        cam[: int((cfg.ipm_src_norm[0][1] - 0.01) * h), :] = (180, 150, 120)

        res = detector.process_frame(cam)
        self.assertNotEqual(res.mode, "LOST")
        self.assertGreater(res.confidence, 0.5)
        self.assertLess(res.curvature, -0.02)

    def test_poly_clip_residual_refit_and_corridor_hairpin_fallback(self):
        cfg = RacingConfig.for_webots_race(cruise_speed_kmh=22.0, use_yolo=False)
        detector = FastLaneDetector(cfg)

        # 1. _fit_poly_safe keeps RMSE low when raw curvature exceeds max_poly_quad_coeff
        bh, bw = cfg.bev_height, cfg.bev_width
        ys = np.linspace(40.0, float(bh - 1), 160)
        xs = 0.0062 * ((ys - 220.0) ** 2) + 120.0
        poly = detector._fit_poly_safe(ys, xs, bh)
        self.assertIsNotNone(poly)
        self.assertAlmostEqual(abs(float(poly[0])), cfg.max_poly_quad_coeff, places=6)
        rmse_px = float(np.sqrt(np.mean((xs - np.polyval(poly, ys)) ** 2)))
        self.assertLess(rmse_px, 15.0)

        # 2. Synthetic tight 180-deg right hairpin activates CORRIDOR mode with right curvature
        h, w = cfg.img_height, cfg.img_width
        bev = np.full((bh, bw, 3), (32, 31, 35), dtype=np.uint8)
        xc_m, yc_m = 4.8, -4.5
        r_out = 7.4
        outer_pts = [(int(round(0.5 * bw - (yc_m + r_out) / cfg.meters_per_pixel_x)), bh + 20)]
        for th in np.linspace(0.0, math.pi, 100):
            xf = xc_m + r_out * math.sin(th)
            yl = yc_m + r_out * math.cos(th)
            px = int(round(0.5 * bw - yl / cfg.meters_per_pixel_x))
            py = int(round(bh - 1.0 - (xf - cfg.bev_x_offset_m) / cfg.meters_per_pixel_y))
            outer_pts.append((px, py))
        for i in range(len(outer_pts) - 1):
            cv2.line(bev, outer_pts[i], outer_pts[i + 1], (242, 242, 242), thickness=6)

        # Inner border loop tight on the right (leaving the right turn open past x_fwd ~5.8m)
        r_in = 1.6
        inner_pts = [(int(round(0.5 * bw - (yc_m + r_in) / cfg.meters_per_pixel_x)), bh + 20)]
        for th in np.linspace(0.0, math.pi, 50):
            xf = xc_m + r_in * math.sin(th)
            yl = yc_m + r_in * math.cos(th)
            px = int(round(0.5 * bw - yl / cfg.meters_per_pixel_x))
            py = int(round(bh - 1.0 - (xf - cfg.bev_x_offset_m) / cfg.meters_per_pixel_y))
            inner_pts.append((px, py))
        for i in range(len(inner_pts) - 1):
            cv2.line(bev, inner_pts[i], inner_pts[i + 1], (242, 242, 242), thickness=5)

        src_norm = np.array(cfg.ipm_src_norm, dtype=np.float32)
        cam_pts = np.column_stack([src_norm[:, 0] * w, src_norm[:, 1] * h]).astype(np.float32)
        half_lane_frac = 0.5 * (cfg.lane_width_m / cfg.bev_meters_x)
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
        cam_hp = cv2.warpPerspective(bev, m_inv, (w, h), borderValue=(32, 31, 35))
        cam_hp[: int((cfg.ipm_src_norm[0][1] - 0.01) * h), :] = (180, 150, 120)

        res_hp1 = detector.process_frame(cam_hp)
        res_hp2 = detector.process_frame(cam_hp)
        self.assertEqual(res_hp1.mode, "RIGHT_LANE")
        self.assertGreater(res_hp1.confidence, 0.7)
        self.assertLess(res_hp1.curvature, -0.05)
        self.assertLess(res_hp2.curvature, -0.08)

        # 3. Bright off-road gravel must still return LOST (conf=0.0) even with corridor fallback enabled
        detector.reset()
        gravel = np.full((h, w, 3), 165, dtype=np.uint8)
        res_grav = detector.process_frame(gravel)
        self.assertEqual(res_grav.mode, "LOST")
        self.assertEqual(res_grav.confidence, 0.0)

        # 4. Inside-lane approach to right hairpin must never flip hard left
        detector.reset()
        bev_ent = np.full((bh, bw, 3), (32, 31, 35), dtype=np.uint8)
        xc3, yc3, r_out3, r_in3 = 6.2, -4.5, 7.4, 0.8
        op3 = [(int(round(0.5 * bw - (yc3 + r_out3) / cfg.meters_per_pixel_x)), bh + 20)]
        for th in np.linspace(0.0, math.pi, 100):
            xf = xc3 + r_out3 * math.sin(th)
            yl = yc3 + r_out3 * math.cos(th)
            op3.append(
                (
                    int(round(0.5 * bw - yl / cfg.meters_per_pixel_x)),
                    int(round(bh - 1.0 - (xf - cfg.bev_x_offset_m) / cfg.meters_per_pixel_y)),
                )
            )
        for i in range(len(op3) - 1):
            cv2.line(bev_ent, op3[i], op3[i + 1], (242, 242, 242), thickness=6)
        ip3 = [(int(round(0.5 * bw - (-0.45) / cfg.meters_per_pixel_x)), bh + 20)]
        for th in np.linspace(0.0, math.pi, 50):
            xf = xc3 + r_in3 * math.sin(th)
            yl = -1.25 + r_in3 * math.cos(th)
            ip3.append(
                (
                    int(round(0.5 * bw - yl / cfg.meters_per_pixel_x)),
                    int(round(bh - 1.0 - (xf - cfg.bev_x_offset_m) / cfg.meters_per_pixel_y)),
                )
            )
        for i in range(len(ip3) - 1):
            cv2.line(bev_ent, ip3[i], ip3[i + 1], (242, 242, 242), thickness=5)
        cam_ent = cv2.warpPerspective(bev_ent, m_inv, (w, h), borderValue=(32, 31, 35))
        cam_ent[: int((cfg.ipm_src_norm[0][1] - 0.01) * h), :] = (180, 150, 120)
        res_ent = detector.process_frame(cam_ent)
        self.assertEqual(res_ent.mode, "RIGHT_LANE")
        self.assertLess(res_ent.curvature, 0.06)

    def test_right_lane_2d_keeps_right_lane_and_renders_curved_hud(self):
        cfg = RacingConfig.for_webots_race(cruise_speed_kmh=22.0, use_yolo=False)
        detector = FastLaneDetector(cfg)
        bh, bw = cfg.bev_height, cfg.bev_width
        h, w = cfg.img_height, cfg.img_width
        w_lane = cfg.lane_width_m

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

        def _render_2lane_straight(ego_lat_offset_from_right_center_m: float) -> np.ndarray:
            bev = np.full((bh, bw, 3), (32, 32, 35), dtype=np.uint8)
            y_r = -0.5 * w_lane - ego_lat_offset_from_right_center_m
            y_c = +0.5 * w_lane - ego_lat_offset_from_right_center_m
            y_l = +1.5 * w_lane - ego_lat_offset_from_right_center_m

            def _y_to_px(yl: float) -> int:
                return int(round(0.5 * bw - yl / cfg.meters_per_pixel_x))

            cv2.line(bev, (_y_to_px(y_r), 0), (_y_to_px(y_r), bh - 1), (245, 245, 245), 6)
            cv2.line(bev, (_y_to_px(y_l), 0), (_y_to_px(y_l), bh - 1), (245, 245, 245), 6)
            # Dashed centerline: short 1.8m dashes with 1.8m gaps
            dash_px = max(6, int(round(1.8 / cfg.meters_per_pixel_y)))
            px_c = _y_to_px(y_c)
            for y0 in range(0, bh, 2 * dash_px):
                cv2.line(bev, (px_c, y0), (px_c, min(bh - 1, y0 + dash_px)), (240, 240, 240), 5)

            cam = cv2.warpPerspective(bev, m_inv, (w, h), borderValue=(32, 32, 35))
            cam[: int((cfg.ipm_src_norm[0][1] - 0.01) * h), :] = (180, 150, 120)
            return cam

        # 1. Centered in RIGHT lane: mask stays inside right lane (x_px >= centerline_px) and straight curvature stays near 0
        cam_rl = _render_2lane_straight(0.0)
        res = detector.process_frame(cam_rl)
        self.assertEqual(res.mode, "RIGHT_LANE")
        self.assertGreaterEqual(res.confidence, 0.85)
        self.assertLess(abs(res.lat_err_m), 0.35)
        self.assertLess(abs(res.curvature), 0.025)
        self.assertLess(res.preview_curvature, 0.04)
        self.assertIsNotNone(res.lane_mask_bev)
        self.assertIsNotNone(res.lane_center_bev)
        mask_xs = np.where(res.lane_mask_bev > 100)[1]
        centerline_px = 0.5 * bw - (0.5 * w_lane) / cfg.meters_per_pixel_x
        frac_in_right_lane = float(np.mean(mask_xs >= centerline_px - 3.0))
        self.assertGreater(frac_in_right_lane, 0.90)

        # Verify smooth kink-free centerline (< 15 deg per segment angle change)
        segs = np.diff(res.lane_center_bev, axis=0)
        angs = np.arctan2(segs[:, 1], segs[:, 0])
        max_kink_deg = float(np.degrees(np.max(np.abs(np.arctan2(np.sin(np.diff(angs)), np.cos(np.diff(angs)))))))
        self.assertLess(max_kink_deg, 15.0)

        # Verify sky/mountain false detections above horizon are completely masked out
        noisy_sky = cam_rl.copy()
        noisy_sky[: int(0.38 * h), :] = 245
        raw_m, yellow_m = detector._extract_lane_and_yellow_masks(noisy_sky)
        horizon_y = max(0, int((cfg.ipm_src_norm[0][1] - 0.015) * h))
        self.assertEqual(int(np.count_nonzero(raw_m[:horizon_y, :])), 0)
        self.assertEqual(int(np.count_nonzero(yellow_m[:horizon_y, :])), 0)

        # Verify dense compact off-track logos are rejected while thin lane stripes are preserved
        logo_bev = np.zeros((bh, bw), dtype=np.uint8)
        cv2.rectangle(logo_bev, (60, 40), (105, 85), 255, -1)  # dense 45x45 blob -> rejected
        cv2.line(logo_bev, (220, 40), (220, 180), 255, 6)  # thin 6x140 lane stripe -> kept
        cleaned_bev = detector._clean_bev_mask(logo_bev)
        self.assertEqual(int(np.count_nonzero(cleaned_bev[40:86, 60:106])), 0)
        self.assertGreater(int(np.count_nonzero(cleaned_bev[40:180, 215:226])), 400)

        # 2. HUD renders green curved mask + cyan centerline without left_poly_px/right_poly_px
        hud = RacingHUD(cfg)
        fusion_empty = FusionResult()
        beh = BehaviorCommand(BehaviorState.LANE_KEEP, 0.0, 22.0, False, "Right lane keep")
        ctrl = RacingController(cfg)
        out = ctrl.compute(res, beh, 18.0, dt=0.05)
        vis = hud.render(cam_rl, res, fusion_empty, beh, out, 18.0, ipm_inv=detector.ipm_inverse_matrix)
        road_diff = np.abs(vis[int(0.6 * h) :, :, 1].astype(np.int16) - cam_rl[int(0.6 * h) :, :, 1].astype(np.int16))
        self.assertGreater(int(np.count_nonzero(road_diff > 10)), 2000)

        # 3. Shifted left onto dashed centerline (+1.86m): detector reports true metric lat_err_m and pulls back RIGHT
        detector.reset()
        ctrl.reset()
        cam_shifted = _render_2lane_straight(+0.5 * w_lane)
        for _ in range(5):
            res_shift = detector.process_frame(cam_shifted)
            out_shift = ctrl.compute(res_shift, beh, 18.0, dt=0.05)
        self.assertEqual(res_shift.mode, "RIGHT_LANE")
        self.assertLess(res_shift.lat_err_m, -1.0)
        self.assertLess(res_shift.lookahead_lat_err_m, -1.0)
        self.assertLess(res_shift.curvature, -0.025)
        self.assertLess(out_shift.steering_rad, -0.04)

        # 4. RacingController brakes cleanly using preview_curvature even when steering curvature is 0
        ctrl.reset()
        straight_poly = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        hp_preview_lane = LaneDetectionResult(
            0.90, 0.0, 0.0, 0.0, 0.0, None, None, None, None, 1.0, "RIGHT_LANE", straight_poly, w_lane,
            preview_curvature=0.22,
        )
        for _ in range(15):
            out_hp = ctrl.compute(hp_preview_lane, beh, 22.0, dt=0.05)
        self.assertLess(out_hp.target_speed_kmh, cfg.min_curve_speed_kmh + 1.5)

        # 5. Center dashes near FOV side/bottom edges must not collapse right-lane mask into 1-lane wall scaling
        detector.reset()
        bev_fov_dash = np.full((bh, bw, 3), (32, 32, 35), dtype=np.uint8)
        def _ypx(yl: float) -> int:
            return int(round(0.5 * bw - yl / cfg.meters_per_pixel_x))
        cv2.line(bev_fov_dash, (_ypx(-0.5 * w_lane), 0), (_ypx(-0.5 * w_lane), bh - 1), (245, 245, 245), 6)
        cv2.line(bev_fov_dash, (_ypx(+1.5 * w_lane), 0), (_ypx(+1.5 * w_lane), bh - 1), (245, 245, 245), 6)
        # Single bottom-left diagonal center dash touching side FOV edge (like subtle right-exit dash)
        cv2.line(bev_fov_dash, (_ypx(+0.5 * w_lane) - 18, bh - 35), (_ypx(+0.5 * w_lane), bh - 140), (240, 240, 240), 5)
        cam_fov_dash = cv2.warpPerspective(bev_fov_dash, m_inv, (w, h), borderValue=(32, 32, 35))
        cam_fov_dash[: int((cfg.ipm_src_norm[0][1] - 0.01) * h), :] = (180, 150, 120)
        res_fd = detector.process_frame(cam_fov_dash)
        self.assertEqual(res_fd.mode, "RIGHT_LANE")
        self.assertGreater(int(np.count_nonzero(res_fd.lane_mask_bev > 100)), 8000)

        # 6. WebotsRos2Adapter.decode_ros_image supports bytearray and memoryview zero-copy buffers
        sample_bgr = np.array([[[11, 22, 33], [44, 55, 66]]], dtype=np.uint8)
        raw_ba = bytearray(sample_bgr.tobytes())
        dec_ba = WebotsRos2Adapter.decode_ros_image(2, 1, "bgr8", raw_ba)
        dec_mv = WebotsRos2Adapter.decode_ros_image(2, 1, "bgr8", memoryview(raw_ba))
        np.testing.assert_array_equal(dec_ba, sample_bgr)
        np.testing.assert_array_equal(dec_mv, sample_bgr)

        # 7. Partial/early-exiting right wall on a right curve must not hook centerline left at top
        detector.reset()
        bev_rcurve = np.full((bh, bw, 3), (32, 32, 35), dtype=np.uint8)
        ys_curve = np.linspace(0, bh - 1, 80)
        # Right wall curves sharply right and exits FOV halfway up
        rx_curve = _ypx(-0.5 * w_lane) + 0.0045 * np.maximum(0.0, bh - 120 - ys_curve) ** 2
        lx_curve = _ypx(+1.5 * w_lane) + 0.0025 * np.maximum(0.0, bh - 140 - ys_curve) ** 2
        pts_rc = np.column_stack([rx_curve, ys_curve]).astype(np.int32)
        pts_lc = np.column_stack([lx_curve, ys_curve]).astype(np.int32)
        cv2.polylines(bev_rcurve, [pts_rc], False, (245, 245, 245), 6)
        cv2.polylines(bev_rcurve, [pts_lc], False, (245, 245, 245), 6)
        # Center dashed line following right curve
        cx_curve = 0.5 * (rx_curve + lx_curve)
        for seg_s in range(0, len(ys_curve) - 6, 10):
            pts_seg = np.column_stack([cx_curve[seg_s : seg_s + 5], ys_curve[seg_s : seg_s + 5]]).astype(np.int32)
            cv2.polylines(bev_rcurve, [pts_seg], False, (240, 240, 240), 5)
        cam_rcurve = cv2.warpPerspective(bev_rcurve, m_inv, (w, h), borderValue=(32, 32, 35))
        cam_rcurve[: int((cfg.ipm_src_norm[0][1] - 0.01) * h), :] = (180, 150, 120)
        res_rc = detector.process_frame(cam_rcurve)
        self.assertEqual(res_rc.mode, "RIGHT_LANE")
        if res_rc.lane_center_bev is not None and len(res_rc.lane_center_bev) >= 4:
            # Far end (last two points, lowest y_px) must continue rightward or straight, never hook sharply left
            p_prev, p_tip = res_rc.lane_center_bev[-2], res_rc.lane_center_bev[-1]
            self.assertGreaterEqual(float(p_tip[0] - p_prev[0]), -8.0)

    def test_twinlitenet_detector_webots_frames(self):
        weights_path = os.path.join(PROJECT_ROOT, "weights", "twinlitenetplus_medium_webots.pth")
        f0 = os.path.join(PROJECT_ROOT, "captures", "validation_run", "raw_0000.jpg")
        f400 = os.path.join(PROJECT_ROOT, "captures", "validation_run", "raw_0400.jpg")
        if TwinLiteNetLaneDetector is None or not os.path.isfile(weights_path) or not os.path.isfile(f0):
            self.skipTest("TwinLiteNet+ weights or sample Webots captures not present")

        cfg = RacingConfig.for_webots_race(cruise_speed_kmh=22.0, use_yolo=False)
        det = TwinLiteNetLaneDetector(cfg, weights_path=weights_path)
        for path in (f0, f400):
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            self.assertIsNotNone(img)
            res = det.process_frame(img)
            self.assertEqual(res.mode, "RIGHT_LANE")
            self.assertGreater(res.confidence, 0.5)
            self.assertTrue(math.isfinite(res.lat_err_m))
            self.assertTrue(math.isfinite(res.curvature))
            self.assertIsNotNone(res.lane_mask_bev)
            self.assertGreater(int(np.count_nonzero(res.lane_mask_bev > 100)), 2000)
            self.assertIsNotNone(res.lane_center_bev)
            self.assertGreaterEqual(len(res.lane_center_bev), 2)

        blank = np.zeros((cfg.img_height, cfg.img_width, 3), dtype=np.uint8)
        det.reset()
        res_blank = det.process_frame(blank)
        self.assertEqual(res_blank.mode, "LOST")
        self.assertEqual(res_blank.confidence, 0.0)

    def test_race_start_gate_state_machine(self):
        class _StubDetector:
            def __init__(self):
                self.flag = False
                self.bbox = (240, 120, 360, 240)
                self.calls = 0

            def detect(self, _frame):
                self.calls += 1
                if self.flag:
                    return StopSignDetection(True, 0.91, self.bbox, "YOLO")
                return StopSignDetection(False, 0.0, None, "NONE")

        cfg = RacingConfig.for_webots_race()
        stub = _StubDetector()
        gate = RaceStartGate(
            cfg,
            wait_after_clear_s=3.0,
            clear_confirm_frames=5,
            detector=stub,
            rearm_cooldown_s=2.0,
            race_detect_stride=2,
            min_race_bbox_px=32,
        )
        dummy_img = np.zeros((10, 10, 3), dtype=np.uint8)

        # 1. Scanning before sign appears
        st = gate.update(dummy_img, dt=0.05)
        self.assertEqual(st.state, StartGateState.ARMED)
        self.assertFalse(st.must_stop)

        # 2. First detection transitions immediately to HOLD_SIGN_PRESENT
        stub.flag = True
        st = gate.update(dummy_img, dt=0.05)
        self.assertEqual(st.state, StartGateState.HOLD_SIGN_PRESENT)
        self.assertTrue(st.must_stop)

        # 3. Brief 3-frame dropout is debounced when sign reappears
        stub.flag = False
        for _ in range(3):
            st = gate.update(dummy_img, dt=0.05)
            self.assertEqual(st.state, StartGateState.HOLD_SIGN_PRESENT)
        stub.flag = True
        st = gate.update(dummy_img, dt=0.05)
        self.assertEqual(st.state, StartGateState.HOLD_SIGN_PRESENT)

        # 4. Five consecutive absent frames move to COUNTDOWN
        stub.flag = False
        for _ in range(4):
            st = gate.update(dummy_img, dt=0.05)
            self.assertEqual(st.state, StartGateState.HOLD_SIGN_PRESENT)
        st = gate.update(dummy_img, dt=0.05)
        self.assertEqual(st.state, StartGateState.COUNTDOWN)
        self.assertTrue(st.must_stop)
        self.assertAlmostEqual(st.countdown_remaining_s, 3.0)

        # 5. Reappearance during COUNTDOWN resets immediately to HOLD_SIGN_PRESENT
        st = gate.update(dummy_img, dt=1.0)
        self.assertEqual(st.state, StartGateState.COUNTDOWN)
        self.assertAlmostEqual(st.countdown_remaining_s, 2.0)
        stub.flag = True
        st = gate.update(dummy_img, dt=0.05)
        self.assertEqual(st.state, StartGateState.HOLD_SIGN_PRESENT)
        self.assertTrue(st.must_stop)

        # 6. Full clear + 3.0s countdown transitions to RACING; cooldown skips detector calls
        stub.flag = False
        for _ in range(5):
            st = gate.update(dummy_img, dt=0.05)
        self.assertEqual(st.state, StartGateState.COUNTDOWN)
        for _ in range(5):
            st = gate.update(dummy_img, dt=0.5)
            self.assertEqual(st.state, StartGateState.COUNTDOWN)
            self.assertTrue(st.must_stop)
        st = gate.update(dummy_img, dt=0.5)
        self.assertEqual(st.state, StartGateState.RACING)
        self.assertFalse(st.must_stop)

        calls_at_go = stub.calls
        for _ in range(5):
            st_race = gate.update(dummy_img, dt=0.30)  # 1.5s < 2.0s rearm_cooldown_s
            self.assertEqual(st_race.state, StartGateState.RACING)
            self.assertFalse(st_race.must_stop)
        self.assertEqual(stub.calls, calls_at_go)

        # 7. After cooldown, tiny distant bbox (20x20 < min_race_bbox_px) does not stop the car
        stub.flag = True
        stub.bbox = (10, 10, 30, 30)
        for _ in range(3):
            st_race = gate.update(dummy_img, dt=0.30)
            self.assertEqual(st_race.state, StartGateState.RACING)
            self.assertFalse(st_race.must_stop)

        # 8. Placing a full Stop Sign (120x120) back into path immediately stops and holds
        stub.bbox = (240, 120, 360, 240)
        stopped = False
        for _ in range(2):
            st_re = gate.update(dummy_img, dt=0.05)
            if st_re.state == StartGateState.HOLD_SIGN_PRESENT:
                stopped = True
                self.assertTrue(st_re.must_stop)
                break
        self.assertTrue(stopped)

        # Holding stays stopped; removing sign again runs COUNTDOWN -> RACING cleanly
        st_hold = gate.update(dummy_img, dt=0.05)
        self.assertEqual(st_hold.state, StartGateState.HOLD_SIGN_PRESENT)
        self.assertTrue(st_hold.must_stop)
        stub.flag = False
        for _ in range(5):
            st = gate.update(dummy_img, dt=0.05)
        self.assertEqual(st.state, StartGateState.COUNTDOWN)
        self.assertTrue(st.must_stop)
        for _ in range(6):
            st = gate.update(dummy_img, dt=0.5)
        self.assertEqual(st.state, StartGateState.RACING)
        self.assertFalse(st.must_stop)

    def test_stop_sign_detector_red_octagon_fallback(self):
        cfg = RacingConfig.for_webots_race()
        detector = StopSignDetector(cfg, use_yolo=False)

        road = np.full((540, 640, 3), (85, 85, 90), dtype=np.uint8)
        self.assertFalse(detector.detect(road).detected)

        # Skinny horizontal red bar must not trigger octagon detector
        stripe_scene = road.copy()
        cv2.rectangle(stripe_scene, (120, 220), (420, 240), (10, 10, 210), -1)
        self.assertFalse(detector.detect(stripe_scene).detected)

        # Regular red octagon must trigger HSV_OCTAGON fallback
        oct_scene = road.copy()
        cx, cy, r = 320, 180, 60
        pts = np.array(
            [
                [
                    int(round(cx + r * math.cos(math.radians(22.5 + 45.0 * k)))),
                    int(round(cy + r * math.sin(math.radians(22.5 + 45.0 * k)))),
                ]
                for k in range(8)
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(oct_scene, [pts], (10, 10, 215))
        det = detector.detect(oct_scene)
        self.assertTrue(det.detected)
        self.assertEqual(det.source, "HSV_OCTAGON")
        self.assertIsNotNone(det.bbox)
        x1, y1, x2, y2 = det.bbox
        self.assertGreater(x2 - x1, 90)
        self.assertGreater(y2 - y1, 90)

    def test_webots_adapter_skips_image_publish_without_subscribers(self):
        class _DummyStamp:
            pass

        class _DummyClock:
            def now(self):
                return self

            def to_msg(self):
                return _DummyStamp()

        class _DummyNode:
            def get_clock(self):
                return _DummyClock()

        class _DummyImgMsg:
            def __init__(self):
                class _Hdr:
                    stamp = None
                    frame_id = ""

                self.header = _Hdr()
                self.height = 0
                self.width = 0
                self.is_bigendian = 0
                self.encoding = ""
                self.step = 0
                self.data = b""

        class _DummyPub:
            def __init__(self, sub_count: int):
                self.sub_count = sub_count
                self.published = []

            def get_subscription_count(self) -> int:
                return self.sub_count

            def publish(self, msg):
                self.published.append(msg)

        adapter = WebotsRos2Adapter(RacingConfig.for_webots_race())
        adapter._node = _DummyNode()
        adapter._msg_types["Image"] = _DummyImgMsg
        sample = np.zeros((16, 20, 3), dtype=np.uint8)

        pub_idle = _DummyPub(sub_count=0)
        adapter.publish_image(pub_idle, sample)
        self.assertEqual(len(pub_idle.published), 0)

        pub_active = _DummyPub(sub_count=1)
        adapter.publish_image(pub_active, sample)
        self.assertEqual(len(pub_active.published), 1)

    def test_top_clipped_left_wall_without_right_wall_does_not_leak_or_hook(self):
        cfg = RacingConfig.for_webots_race(cruise_speed_kmh=22.0, use_yolo=False)
        detector = FastLaneDetector(cfg)
        bh, bw = cfg.bev_height, cfg.bev_width
        h, w = cfg.img_height, cfg.img_width
        w_lane = cfg.lane_width_m

        def _ypx(yl: float) -> int:
            return int(round(0.5 * bw - yl / cfg.meters_per_pixel_x))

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

        # Diagonal right-curving left solid boundary reaching top of BEV, no right boundary
        bev = np.full((bh, bw, 3), (32, 32, 35), dtype=np.uint8)
        ys = np.linspace(0, bh - 1, 90)
        lx = _ypx(+1.4 * w_lane) + 0.0028 * np.maximum(0.0, bh - 40 - ys) ** 2
        pts_l = np.column_stack([lx, ys]).astype(np.int32)
        cv2.polylines(bev, [pts_l], False, (245, 245, 245), 6)

        # Visible center dashes spaced 1 lane width (w_lane) right of left wall
        cx = lx + w_lane / cfg.meters_per_pixel_x
        for seg_s in range(0, len(ys) - 5, 10):
            pts_c = np.column_stack([cx[seg_s : seg_s + 5], ys[seg_s : seg_s + 5]]).astype(np.int32)
            cv2.polylines(bev, [pts_c], False, (240, 240, 240), 5)

        cam = cv2.warpPerspective(bev, m_inv, (w, h), borderValue=(32, 32, 35))
        cam[: int((cfg.ipm_src_norm[0][1] - 0.01) * h), :] = (180, 150, 120)

        res = detector.process_frame(cam)
        self.assertEqual(res.mode, "RIGHT_LANE")
        self.assertIsNotNone(res.lane_mask_bev)
        self.assertIsNotNone(res.lane_center_bev)

        # Near top of BEV (rows 12..int(0.35*bh)), green mask must stay right of center dashes
        top_ys, top_xs = np.where(res.lane_mask_bev[: int(0.35 * bh), :] > 120)
        if len(top_ys) > 0:
            dash_x_at_y = np.interp(top_ys, ys, cx)
            frac_right = float(np.mean(top_xs >= dash_x_at_y - 4.0))
            self.assertGreater(frac_right, 0.92)

        # Cyan centerline tip must continue rightward/upward, never hook back left
        self.assertGreaterEqual(len(res.lane_center_bev), 4)
        p_prev, p_tip = res.lane_center_bev[-2], res.lane_center_bev[-1]
        self.assertGreaterEqual(float(p_tip[0] - p_prev[0]), -4.0)

    def test_webots_adapter_wheel_speed_feedback_and_fallback(self):
        class _DummyWheelMsg:
            def __init__(self, data: float):
                self.data = data

        adapter = WebotsRos2Adapter(RacingConfig.for_webots_race())
        self.assertFalse(adapter.has_real_wheel_speed())
        self.assertAlmostEqual(adapter.estimated_speed_kmh, 0.0)

        # Fresh finite /wheel_speed telemetry overrides open-loop speed
        adapter._on_wheel_speed(_DummyWheelMsg(27.4))
        self.assertTrue(adapter.has_real_wheel_speed())
        self.assertAlmostEqual(adapter.estimated_speed_kmh, 27.4, places=3)

        # Non-finite values are ignored without corrupting state
        adapter._on_wheel_speed(_DummyWheelMsg(float("nan")))
        self.assertAlmostEqual(adapter.estimated_speed_kmh, 27.4, places=3)

        # When /wheel_speed goes stale, observer falls back smoothly from synced _est_speed_kmh
        adapter._wheel_speed_stamp_s -= 2.0
        self.assertFalse(adapter.has_real_wheel_speed())
        self.assertAlmostEqual(adapter.estimated_speed_kmh, 27.4, places=3)

        adapter._connected = True
        adapter._node = object()
        adapter._publish_int8 = lambda *_args: None
        adapter._publish_int16 = lambda *_args: None
        adapter._publish_bool = lambda *_args: None
        adapter._publish_str = lambda *_args: None
        adapter._last_ctrl_t = time.monotonic() - 0.1
        adapter.apply_control(
            ControlOutput(
                steering_rad=0.0,
                steering_cmd=0.0,
                target_speed_kmh=40.0,
                throttle=0.8,
                brake=0.0,
            )
        )
        self.assertGreater(adapter.estimated_speed_kmh, 27.4)

    def test_hud_temporal_stability_and_smooth_width_blending(self):
        cfg = RacingConfig.for_webots_race(cruise_speed_kmh=22.0, use_yolo=False)
        detector = FastLaneDetector(cfg)
        bh, bw = cfg.bev_height, cfg.bev_width
        h, w = cfg.img_height, cfg.img_width
        w_lane = cfg.lane_width_m

        def _ypx(yl: float) -> int:
            return int(round(0.5 * bw - yl / cfg.meters_per_pixel_x))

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

        def _render_scene(road_width_mult: float, drop_right_wall: bool = False) -> np.ndarray:
            bev = np.full((bh, bw, 3), (32, 32, 35), dtype=np.uint8)
            x_r = _ypx(-0.5 * w_lane)
            x_l = _ypx((road_width_mult - 0.5) * w_lane)
            if not drop_right_wall:
                cv2.line(bev, (x_r, 0), (x_r, bh - 1), (245, 245, 245), 6)
            cv2.line(bev, (x_l, 0), (x_l, bh - 1), (245, 245, 245), 6)
            if road_width_mult > 1.5:
                x_c = _ypx(+0.5 * w_lane)
                for y0 in range(10, bh - 20, 42):
                    cv2.line(bev, (x_c, y0), (x_c, y0 + 20), (240, 240, 240), 5)
            cam = cv2.warpPerspective(bev, m_inv, (w, h), borderValue=(32, 32, 35))
            cam[: int((cfg.ipm_src_norm[0][1] - 0.01) * h), :] = (180, 150, 120)
            return cam

        # 1. Warm up steady 2-lane scene and measure max centerline shift under 1-frame right-wall dropout
        cam_2l = _render_scene(2.0, drop_right_wall=False)
        res_prev = None
        for _ in range(5):
            res_prev = detector.process_frame(cam_2l)
        self.assertIsNotNone(res_prev.lane_center_bev)

        cam_drop = _render_scene(2.0, drop_right_wall=True)
        res_drop = detector.process_frame(cam_drop)
        self.assertIsNotNone(res_drop.lane_center_bev)
        m_ov = min(len(res_prev.lane_center_bev), len(res_drop.lane_center_bev))
        self.assertGreaterEqual(m_ov, 4)
        shift_px = np.linalg.norm(
            res_drop.lane_center_bev[:m_ov] - res_prev.lane_center_bev[:m_ov], axis=1
        )
        # Innovation-adaptive filter damps 1-frame wall flicker well below raw snap (< 10 BEV px)
        self.assertLess(float(np.mean(shift_px)), 10.0)

        # 2. Smooth road-width narrowing across old 1.38*W_lane threshold produces continuous median mask center
        detector.reset()
        centers = []
        for mult in (1.50, 1.40, 1.36, 1.30):
            res_w = detector.process_frame(_render_scene(mult, drop_right_wall=False))
            self.assertIsNotNone(res_w.lane_mask_bev)
            xs_m = np.where(res_w.lane_mask_bev[bh // 2 :, :] > 100)[1]
            self.assertGreater(len(xs_m), 50)
            centers.append(float(np.median(xs_m)))
        # Step across 1.40 -> 1.36 must be continuous (<< old ~1.85m = ~50 px jump)
        self.assertLess(abs(centers[2] - centers[1]), 14.0)

    def test_dinov3_detector_zeroshot_and_anomaly_map(self):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        if DinoV3LaneDetector is None:
            self.skipTest("DinoV3LaneDetector requires PyTorch")

        class _MockDinoV3Backbone(nn.Module):
            def __init__(self, embed_dim: int = 64, patch_size: int = 16):
                super().__init__()
                self.embed_dim = embed_dim
                self.patch_size = patch_size
                self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
                # Bias toward positive channel baseline so dark asphalt stays consistent
                nn.init.normal_(self.proj.weight, mean=0.0, std=0.25)
                nn.init.constant_(self.proj.bias, 0.5)

            def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
                feat = F.gelu(self.proj(pixel_values))
                b, c, hp, wp = feat.shape
                patches = feat.flatten(2).transpose(1, 2)  # (B, hp*wp, C)
                prefix = torch.zeros((b, 5, c), dtype=patches.dtype, device=patches.device)
                return torch.cat([prefix, patches], dim=1)

        cfg = RacingConfig(use_yolo=False)
        car = MockAvisCar(cfg, inject_road_shadows=False)
        frame = car.read_sensors()
        clean_bgr = frame.image_bgr.copy()

        detector = DinoV3LaneDetector(
            cfg,
            backbone=_MockDinoV3Backbone(embed_dim=64, patch_size=16),
            embed_dim=64,
            patch_size=16,
            use_fp16=False,
        )
        res = detector.process_frame(clean_bgr)
        self.assertGreater(res.confidence, 0.0)
        self.assertNotEqual(res.mode, "LOST")
        self.assertIsNotNone(detector.last_anomaly_mask)
        self.assertEqual(detector.last_anomaly_mask.shape, clean_bgr.shape[:2])

        # Inject a distinct foreign obstacle (bright orange box) on the ego road ahead
        obs_bgr = clean_bgr.copy()
        h, w = obs_bgr.shape[:2]
        y1, y2 = int(0.55 * h), int(0.70 * h)
        x1, x2 = int(0.42 * w), int(0.58 * w)
        obs_bgr[y1:y2, x1:x2] = (0, 120, 255)

        detector.process_frame(obs_bgr)
        anom = detector.last_anomaly_mask
        obs_score = float(np.mean(anom[y1:y2, x1:x2]))
        clear_score = float(np.mean(anom[int(0.82 * h) : int(0.95 * h), int(0.40 * w) : int(0.60 * w)]))
        self.assertGreater(obs_score, clear_score + 10.0)

    def test_dinov3_detector_with_trained_head_checkpoint(self):
        import tempfile
        import torch
        import torch.nn as nn
        from avis_racing.dinov3_detector import _DinoV3PerceptionHead

        if DinoV3LaneDetector is None:
            self.skipTest("DinoV3LaneDetector requires PyTorch")

        class _MockPatchBackbone(nn.Module):
            def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
                b, _, h, w = pixel_values.shape
                hp, wp = h // 16, w // 16
                return torch.ones((b, 5 + hp * wp, 64), dtype=pixel_values.dtype, device=pixel_values.device)

        cfg = RacingConfig(use_yolo=False)
        car = MockAvisCar(cfg)
        bgr = car.read_sensors().image_bgr

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "dinov3_head.pth")
            head = _DinoV3PerceptionHead(embed_dim=64)
            torch.save(
                {"embed_dim": 64, "patch_size": 16, "state_dict": head.state_dict()},
                ckpt_path,
            )

            detector = DinoV3LaneDetector(
                cfg,
                head_weights_path=ckpt_path,
                backbone=_MockPatchBackbone(),
                embed_dim=64,
                patch_size=16,
                use_fp16=False,
            )
            self.assertTrue(detector.has_trained_head)
            res = detector.process_frame(bgr)
            self.assertIn(detector.last_submode, {"DINOV3_HEAD_2D", "DINOV3_TANGENT", "LOST"})
            self.assertIsNotNone(detector.last_da_mask)
            self.assertIsNotNone(detector.last_ll_mask)
            self.assertIsNotNone(detector.last_anomaly_mask)
            self.assertEqual(detector.last_da_mask.shape, bgr.shape[:2])
            self.assertEqual(detector.last_ll_mask.shape, bgr.shape[:2])
            self.assertEqual(detector.last_anomaly_mask.shape, bgr.shape[:2])
            self.assertTrue(math.isfinite(res.lat_err_m))

    def test_imx219_noise_simulator_modes_and_speed(self):
        self.assertEqual(parse_imx219_modes(""), ())
        self.assertEqual(parse_imx219_modes("none"), ())
        self.assertEqual(parse_imx219_modes("all"), ALL_IMX219_MODES)
        with self.assertRaises(ValueError):
            parse_imx219_modes("pink_vig,invalid_mode")

        rng = np.random.default_rng(0)
        sample = rng.integers(30, 220, size=(540, 640, 3), dtype=np.uint8)
        for mode in ALL_IMX219_MODES:
            sim = IMX219NoiseSimulator((mode,), severity=0.7, seed=42)
            out = sim.apply(sample, frame_idx=5)
            self.assertEqual(out.shape, sample.shape)
            self.assertEqual(out.dtype, np.uint8)
            self.assertGreater(int(np.sum(out != sample)), 100)

        sim_all = IMX219NoiseSimulator(ALL_IMX219_MODES, severity=0.7, seed=42)
        _ = sim_all.apply(sample, frame_idx=0)  # warm up LUT cache
        t0 = time.perf_counter()
        out_all = sim_all.apply(sample, frame_idx=12)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(out_all.shape, sample.shape)
        self.assertLess(elapsed_ms, 25.0)


if __name__ == "__main__":
    unittest.main()
