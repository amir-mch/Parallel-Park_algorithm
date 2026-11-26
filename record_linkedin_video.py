#!/usr/bin/env python3
"""Record a presentation-grade Full HD (1920x1080) LinkedIn demo video of Webots Race."""

import os
import shlex
import sys

# Auto-bootstrap ROS 2 Jazzy environment if invoked without sourcing setup.bash
try:
    import rclpy  # noqa: F401
except ModuleNotFoundError:
    if "LINKEDIN_ROS_BOOTSTRAPPED" not in os.environ:
        os.environ["LINKEDIN_ROS_BOOTSTRAPPED"] = "1"
        script_path = os.path.abspath(__file__)
        args_str = " ".join(shlex.quote(a) for a in sys.argv[1:])
        cmd = (
            "source ~/.bashrc 2>/dev/null; "
            "source /opt/ros/jazzy/setup.bash 2>/dev/null; "
            f'exec "{sys.executable}" -u "{script_path}" {args_str}'
        )
        sys.exit(os.spawnlp(os.P_WAIT, "/bin/bash", "bash", "-c", cmd))

import argparse
import shutil
import subprocess
import time
from typing import Optional
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from avis_racing import (
    BehaviorCommand,
    BehaviorPlanner,
    BehaviorState,
    FastLaneDetector,
    ObstacleFusionEngine,
    RaceStartGate,
    RacingConfig,
    RacingController,
    RacingHUD,
    StartGateState,
    StartGateStatus,
    TwinLiteNetLaneDetector,
    WebotsRos2Adapter,
    is_port_listening,
)
from run_webots_race import (
    _draw_start_gate_overlay,
    _locate_webots_home,
    _terminate_pgroup,
)

CANVAS_W = 1920
CANVAS_H = 1080
HEADER_H = 64
FOOTER_H = 56
MAIN_W = 1140
MAIN_H = 960
RIGHT_W = 780
HUD_H = 658
TELEM_H = 302
CAM_NAME = "cam_linkedin"

_LINKEDIN_RIG_WBT = """
DEF SHOWCASE_RIG Robot {
  translation -2.5617 6.7193 0
  rotation 0 0 1 -3.0654
  name "showcase_rig"
  supervisor TRUE
  controller "showcase_cam_rig"
  boundingObject NULL
  children [
    Pose {
      translation -6.8 0.0 3.6
      children [
        Camera {
          rotation 0 1 0 0.39
          name "cam_linkedin"
          fieldOfView 1.05
          width 1140
          height 960
          near 0.1
          far 200
        }
      ]
    }
  ]
}
"""


def _create_linkedin_world(src_world: str, dst_world: str) -> None:
    """Create temporary extern world with single high-chase Webots camera rig."""
    with open(src_world, "r", encoding="utf-8") as fh:
        content = fh.read()
    updated = content.replace('controller "my_driver"', 'controller "<extern>"')
    updated = updated.rstrip() + "\n" + _LINKEDIN_RIG_WBT
    with open(dst_world, "w", encoding="utf-8") as fh:
        fh.write(updated)


def _make_placeholder(w: int, h: int, label: str) -> np.ndarray:
    """Return dark slate placeholder panel before first camera frame arrives."""
    panel = np.full((h, w, 3), (26, 20, 15), dtype=np.uint8)
    cv2.putText(
        panel,
        f"Waiting for {label}...",
        (max(24, w // 2 - 140), h // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (145, 160, 180),
        2,
        cv2.LINE_AA,
    )
    return panel


def _load_main_cam(cam_dir: str, cached: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Read latest atomic camera JPEG from fast native ext4 dir, or None before frame 1."""
    path = os.path.join(cam_dir, f"{CAM_NAME}.jpg")
    if os.path.isfile(path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            if img.shape[0] != MAIN_H or img.shape[1] != MAIN_W:
                img = cv2.resize(img, (MAIN_W, MAIN_H), interpolation=cv2.INTER_AREA)
            return img
    return cached


def _stamp_bottom_label(panel: np.ndarray, label: str) -> np.ndarray:
    """Draw a sleek translucent dark badge on the bottom-left corner of a viewport."""
    out = panel.copy()
    h, w = out.shape[:2]
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
    bx2 = min(w - 20, tw + 24)
    by2 = th + 20
    x0 = 12
    y0 = h - by2 - 12
    roi = out[y0 : y0 + by2, x0 : x0 + bx2].astype(np.float32)
    out[y0 : y0 + by2, x0 : x0 + bx2] = (
        roi * 0.28 + np.array([20.0, 15.0, 11.0]) * 0.72
    ).astype(np.uint8)
    cv2.rectangle(out, (x0, y0), (x0 + bx2, y0 + by2), (96, 78, 60), 1)
    cv2.putText(
        out,
        label,
        (x0 + 11, y0 + th + 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (236, 244, 255),
        2,
        cv2.LINE_AA,
    )
    return out


def _draw_telemetry_card(
    speed_kmh: float,
    steer_rad: float,
    lat_err_m: float,
    curvature: float,
    mode_label: str,
) -> np.ndarray:
    """Render clean 780x302 telemetry card with speed bar, steering bar, and key metrics."""
    card = np.full((TELEM_H, RIGHT_W, 3), (30, 21, 16), dtype=np.uint8)
    cv2.putText(
        card,
        "LIVE VEHICLE TELEMETRY",
        (26, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (185, 200, 220),
        2,
        cv2.LINE_AA,
    )

    # Speed row + bar (0..40 km/h)
    cv2.putText(card, "SPEED", (26, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (145, 165, 185), 1, cv2.LINE_AA)
    cv2.putText(
        card,
        f"{speed_kmh:4.1f} km/h",
        (125, 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (240, 248, 255),
        2,
        cv2.LINE_AA,
    )
    bar_x1, bar_x2 = 315, 752
    cv2.rectangle(card, (bar_x1, 56), (bar_x2, 82), (48, 38, 30), -1)
    spd_frac = max(0.0, min(1.0, speed_kmh / 40.0))
    fill_w = int(round((bar_x2 - bar_x1) * spd_frac))
    if fill_w > 0:
        spd_col = (230, 195, 20) if speed_kmh >= 24.0 else (120, 185, 20)
        cv2.rectangle(card, (bar_x1, 56), (bar_x1 + fill_w, 82), spd_col, -1)
    cv2.rectangle(card, (bar_x1, 56), (bar_x2, 82), (80, 65, 52), 1)

    # Steering row + bidirectional bar (-0.50 .. +0.50 rad)
    cv2.putText(card, "STEER", (26, 126), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (145, 165, 185), 1, cv2.LINE_AA)
    cv2.putText(
        card,
        f"{steer_rad:+.2f} rad",
        (125, 128),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (240, 248, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(card, (bar_x1, 108), (bar_x2, 134), (48, 38, 30), -1)
    mid_x = (bar_x1 + bar_x2) // 2
    half_span = (bar_x2 - bar_x1) // 2
    st_frac = max(-1.0, min(1.0, steer_rad / 0.50))
    st_px = int(round(mid_x - st_frac * half_span))  # +left rad goes left visually
    if st_px != mid_x:
        x_lo, x_hi = min(mid_x, st_px), max(mid_x, st_px)
        st_col = (235, 195, 30) if st_frac >= 0.0 else (30, 155, 245)
        cv2.rectangle(card, (x_lo, 108), (x_hi, 134), st_col, -1)
    cv2.line(card, (mid_x, 104), (mid_x, 138), (235, 242, 250), 2)
    cv2.rectangle(card, (bar_x1, 108), (bar_x2, 134), (80, 65, 52), 1)

    # 3 metric tiles: LAT ERR, CURVATURE, MODE
    tiles = [
        ("LAT ERR", f"{lat_err_m:+.2f} m", (235, 245, 255)),
        ("CURVATURE", f"{curvature:+.4f}", (235, 245, 255)),
        ("MODE", mode_label, (115, 220, 120)),
    ]
    tile_w, tile_h = 228, 74
    gap = 22
    ty0 = 166
    for idx, (k_txt, v_txt, v_col) in enumerate(tiles):
        tx0 = 26 + idx * (tile_w + gap)
        cv2.rectangle(card, (tx0, ty0), (tx0 + tile_w, ty0 + tile_h), (40, 29, 22), -1)
        cv2.rectangle(card, (tx0, ty0), (tx0 + tile_w, ty0 + tile_h), (72, 56, 44), 1)
        cv2.putText(
            card,
            k_txt,
            (tx0 + 14, ty0 + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (150, 170, 190),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            card,
            v_txt,
            (tx0 + 14, ty0 + 57),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            v_col,
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        card,
        "github.com/amir-mch/Parallel-Park_algorithm",
        (26, 282),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (165, 195, 220),
        1,
        cv2.LINE_AA,
    )
    return card


def _compose_linkedin_frame(
    detector_label: str,
    main_cam: np.ndarray,
    hud_img: Optional[np.ndarray],
    gate_status: Optional[StartGateStatus],
    speed_kmh: float,
    steer_rad: float,
    lat_err_m: float,
    curvature: float,
    mode_label: str,
    elapsed_s: float,
) -> np.ndarray:
    """Assemble the 1920x1080 LinkedIn broadcast canvas."""
    canvas = np.full((CANVAS_H, CANVAS_W, 3), (24, 18, 14), dtype=np.uint8)

    # Top header (64 px)
    cv2.rectangle(canvas, (0, 0), (CANVAS_W, HEADER_H), (28, 20, 16), -1)
    cv2.putText(
        canvas,
        f"AVIS AUTONOMOUS RACING  |  {detector_label} & YOLOv8n  |  Webots ROS 2",
        (26, 41),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (242, 247, 255),
        2,
        cv2.LINE_AA,
    )

    if gate_status is not None and gate_status.state in (
        StartGateState.ARMED,
        StartGateState.HOLD_SIGN_PRESENT,
    ):
        pill_text = "STOP SIGN HOLD"
        pill_color = (38, 38, 217)
        eff_mode = "START HOLD"
    elif gate_status is not None and gate_status.state == StartGateState.COUNTDOWN:
        pill_text = f"START IN {gate_status.countdown_remaining_s:.1f}s"
        pill_color = (6, 119, 217)
        eff_mode = "COUNTDOWN"
    else:
        pill_text = "AUTONOMOUS RACING"
        pill_color = (110, 175, 16)
        eff_mode = mode_label

    pill_x1, pill_y1, pill_x2, pill_y2 = 1310, 13, 1660, 51
    cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), pill_color, -1)
    cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), (242, 247, 255), 1)
    (ptw, pth), _ = cv2.getTextSize(pill_text, cv2.FONT_HERSHEY_SIMPLEX, 0.64, 2)
    cv2.putText(
        canvas,
        pill_text,
        (pill_x1 + ((pill_x2 - pill_x1) - ptw) // 2, pill_y1 + ((pill_y2 - pill_y1) + pth) // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"T {elapsed_s:5.1f}s",
        (1715, 41),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (230, 225, 175),
        2,
        cv2.LINE_AA,
    )

    # Left main 3D simulation viewport (1140 x 960)
    left_view = _stamp_bottom_label(main_cam, "WEBOTS 3D SIMULATION")
    canvas[HEADER_H : HEADER_H + MAIN_H, 0:MAIN_W] = left_view

    # Right top /avis/hud (780 x 658)
    if hud_img is not None and hud_img.size > 0:
        hud_resized = cv2.resize(hud_img, (RIGHT_W, HUD_H), interpolation=cv2.INTER_AREA)
    else:
        hud_resized = _make_placeholder(RIGHT_W, HUD_H, "/avis/hud")
    right_top = _stamp_bottom_label(hud_resized, "PERCEPTION HUD (/avis/hud)")
    canvas[HEADER_H : HEADER_H + HUD_H, MAIN_W:CANVAS_W] = right_top

    # Right bottom telemetry card (780 x 302)
    telem_y0 = HEADER_H + HUD_H
    canvas[telem_y0 : telem_y0 + TELEM_H, MAIN_W:CANVAS_W] = _draw_telemetry_card(
        speed_kmh=speed_kmh,
        steer_rad=steer_rad,
        lat_err_m=lat_err_m,
        curvature=curvature,
        mode_label=eff_mode,
    )

    # Footer bar (56 px)
    foot_y0 = HEADER_H + MAIN_H
    cv2.rectangle(canvas, (0, foot_y0), (CANVAS_W, CANVAS_H), (24, 18, 13), -1)
    cv2.putText(
        canvas,
        "Closed-Loop Lane Keeping  |  Ackermann Hairpin Control  |  Automated Stop-Sign Start Gate",
        (26, foot_y0 + 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (185, 200, 218),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Full HD 1080p  |  Real-Time Webots + ROS 2 Jazzy",
        (1400, foot_y0 + 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (145, 175, 200),
        1,
        cv2.LINE_AA,
    )

    # Hairline dividers
    div_col = (70, 54, 42)
    cv2.line(canvas, (0, HEADER_H), (CANVAS_W, HEADER_H), div_col, 2)
    cv2.line(canvas, (0, foot_y0), (CANVAS_W, foot_y0), div_col, 2)
    cv2.line(canvas, (MAIN_W, HEADER_H), (MAIN_W, foot_y0), div_col, 2)
    cv2.line(canvas, (MAIN_W, telem_y0), (CANVAS_W, telem_y0), div_col, 2)
    return canvas


def main() -> int:
    """Run Webots Race autonomous stack and encode LinkedIn Full HD showcase video."""
    parser = argparse.ArgumentParser(
        description="Record LinkedIn Full HD Webots Race + /avis/hud demo video"
    )
    parser.add_argument("--duration", type=float, default=30.0, help="Output video duration in seconds")
    parser.add_argument("--max-speed", type=float, default=38.0, help="Cruise speed in km/h (max 50)")
    parser.add_argument("--fps", type=int, default=24, help="Output framerate (default: 24)")
    parser.add_argument(
        "--target-frames",
        type=int,
        default=0,
        help="Optional exact unique video frames to record (default: round(duration * fps))",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(PROJECT_ROOT, "captures", "linkedin_webots_race_demo.mp4"),
        help="Output MP4 path",
    )
    parser.add_argument(
        "--detector",
        type=str,
        default="twinlitenet",
        choices=["fast", "twinlitenet"],
        help="Lane perception backend",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=os.path.join(PROJECT_ROOT, "weights", "twinlitenetplus_medium_webots.pth"),
        help="Fine-tuned TwinLiteNet+ weights path",
    )
    parser.add_argument("--port", type=int, default=1234, help="Webots extern TCP port")
    parser.add_argument("--start-wait-sec", type=float, default=3.0, help="Countdown after Stop Sign")
    parser.add_argument("--no-start-gate", action="store_true", help="Disable Stop-Sign start gate")
    parser.add_argument("--use-yolo", action="store_true", help="Enable YOLO obstacle fusion")
    args = parser.parse_args()

    repo_dir = os.path.join(PROJECT_ROOT, "webots-rc-car-ros2")
    src_world = os.path.join(repo_dir, "worlds", "race.wbt")
    ext_world = os.path.join(repo_dir, "worlds", "race_linkedin_extern.wbt")
    driver_script = os.path.join(repo_dir, "controllers", "my_driver", "my_driver.py")
    cam_dir = "/home/amir/snap/webots/common/avis_cam_tmp"
    target_frames = (
        args.target_frames
        if args.target_frames > 0
        else max(1, int(round(args.duration * args.fps)))
    )

    if not os.path.isfile(src_world):
        raise FileNotFoundError(f"World file not found: {src_world}")
    if not os.path.isfile(driver_script):
        raise FileNotFoundError(f"my_driver not found: {driver_script}")
    webots_home = _locate_webots_home()
    if not webots_home:
        raise RuntimeError("Could not locate WEBOTS_HOME.")

    cfg = RacingConfig.for_webots_race(cruise_speed_kmh=args.max_speed, use_yolo=args.use_yolo)
    if args.detector == "twinlitenet":
        if TwinLiteNetLaneDetector is None:
            raise RuntimeError("TwinLiteNetLaneDetector requires PyTorch.")
        lane_detector = TwinLiteNetLaneDetector(cfg, weights_path=args.weights)
        detector_label = "TwinLiteNet+"
    else:
        lane_detector = FastLaneDetector(cfg)
        detector_label = "FastCV"

    fusion_engine = ObstacleFusionEngine(cfg)
    planner = BehaviorPlanner(cfg)
    controller = RacingController(cfg)
    adapter = WebotsRos2Adapter(cfg)
    hud = RacingHUD(cfg)

    start_gate: Optional[RaceStartGate] = (
        RaceStartGate(cfg, wait_after_clear_s=args.start_wait_sec)
        if not args.no_start_gate
        else None
    )
    if start_gate is not None:
        start_gate.warmup()
    prev_gate_state: Optional[StartGateState] = start_gate.state if start_gate is not None else None

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    shutil.rmtree(cam_dir, ignore_errors=True)
    os.makedirs(cam_dir, exist_ok=True)

    webots_proc: Optional[subprocess.Popen] = None
    driver_proc: Optional[subprocess.Popen] = None
    ffmpeg_proc: Optional[subprocess.Popen] = None
    driver_log_file = None
    cached_cam: Optional[np.ndarray] = None
    frames_written = 0
    lost_count = 0
    spd_max = 0.0
    start_loop_t: Optional[float] = None

    try:
        _create_linkedin_world(src_world, ext_world)
        wb_env = os.environ.copy()
        wb_env["AVIS_SHOWCASE_CAM_DIR"] = cam_dir
        wb_env["AVIS_SHOWCASE_CAM_NAMES"] = CAM_NAME
        wb_env["AVIS_SHOWCASE_REFRESH_MS"] = "30"
        wb_env["AVIS_SHOWCASE_QUALITY"] = "85"
        wb_cmd = ["webots", f"--port={args.port}", "--minimize", "--mode=realtime", ext_world]
        print(f"[INFO] Launching Webots LinkedIn Demo: {' '.join(wb_cmd)}")
        webots_proc = subprocess.Popen(
            wb_cmd,
            cwd=repo_dir,
            env=wb_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,
        )

        wait_start = time.monotonic()
        while not is_port_listening(args.port):
            if webots_proc.poll() is not None:
                raise RuntimeError("Webots exited unexpectedly during startup.")
            if time.monotonic() - wait_start > 25.0:
                raise TimeoutError(f"Timed out waiting for Webots TCP port {args.port}")
            time.sleep(0.1)
        time.sleep(1.0)

        driver_env = os.environ.copy()
        driver_env["WEBOTS_HOME"] = webots_home
        py_lib = os.path.join(webots_home, "lib", "controller", "python")
        c_lib = os.path.join(webots_home, "lib", "controller")
        prev_pp = driver_env.get("PYTHONPATH", "")
        driver_env["PYTHONPATH"] = f"{py_lib}:{prev_pp}" if prev_pp else py_lib
        prev_ld = driver_env.get("LD_LIBRARY_PATH", "")
        driver_env["LD_LIBRARY_PATH"] = f"{c_lib}:{prev_ld}" if prev_ld else c_lib
        driver_env["WEBOTS_CONTROLLER_URL"] = f"tcp://127.0.0.1:{args.port}/vehicle"
        driver_env["PYTHONNOUSERSITE"] = "1"

        os.makedirs(os.path.join(PROJECT_ROOT, "captures"), exist_ok=True)
        driver_log_file = open(os.path.join(PROJECT_ROOT, "captures", "my_driver.log"), "w")
        driver_proc = subprocess.Popen(
            [sys.executable, "-u", driver_script],
            cwd=os.path.dirname(driver_script),
            env=driver_env,
            stdout=driver_log_file,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )

        print("[INFO] Connecting ROS 2 bridge...")
        adapter.connect(timeout_s=30.0)
        print(f"[INFO] Encoding Full HD LinkedIn demo to: {args.output} ({args.fps} fps)")

        ff_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{CANVAS_W}x{CANVAS_H}",
            "-r",
            str(args.fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-g",
            str(args.fps),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            args.output,
        ]
        ffmpeg_proc = subprocess.Popen(
            ff_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        step = 0
        dt_gate = 1.0 / float(args.fps)
        last_step_t = time.monotonic()
        while True:
            if frames_written >= target_frames:
                print(
                    f"[INFO] Reached target unique video frames: {frames_written} "
                    f"({frames_written / float(args.fps):.1f}s @ {args.fps}fps)."
                )
                break
            if driver_proc.poll() is not None:
                print("[WARN] my_driver exited early.")
                break

            frame = adapter.read_sensors(timeout_s=0.1)
            if frame is None:
                continue

            now = time.monotonic()
            if start_loop_t is None:
                start_loop_t = now
                last_step_t = now

            main_cam = _load_main_cam(cam_dir, cached_cam)
            if main_cam is None:
                if (now - start_loop_t) < 2.0:
                    time.sleep(0.01)
                    continue
                main_cam = _make_placeholder(MAIN_W, MAIN_H, CAM_NAME)
            cached_cam = main_cam

            dt = max(0.01, min(0.1, now - last_step_t))
            last_step_t = now
            video_t = frames_written / float(args.fps)

            lane_res = lane_detector.process_frame(
                frame.image_bgr,
                allow_left_of_yellow=(planner.state == BehaviorState.LANE_CHANGE_LEFT),
            )
            fusion_res = fusion_engine.update(
                lidar_data=frame.lidar,
                lane_res=lane_res,
                current_speed_kmh=frame.speed_kmh,
                bgr_frame=frame.image_bgr,
                ipm_matrix=lane_detector._M,
            )
            beh_cmd = planner.update(
                fusion_res,
                frame.speed_kmh,
                dt=dt,
                lane_lat_err_m=lane_res.lat_err_m if lane_res.confidence > 0.0 else None,
            )
            if beh_cmd.lane_change_completed:
                lane_detector.reset()

            gate_status: Optional[StartGateStatus] = None
            if start_gate is not None:
                gate_status = start_gate.update(frame.image_bgr, dt=dt_gate)
                if gate_status.state != prev_gate_state:
                    if gate_status.state == StartGateState.HOLD_SIGN_PRESENT:
                        det = gate_status.detection
                        print(f"[START_GATE] STOP SIGN DETECTED ({det.source} conf={det.confidence:.2f})")
                    elif gate_status.state == StartGateState.COUNTDOWN:
                        print(f"[START_GATE] STOP SIGN REMOVED -> waiting {gate_status.countdown_remaining_s:.1f}s")
                    elif gate_status.state == StartGateState.RACING:
                        print("[START_GATE] GO! Countdown finished -> Racing started!")
                    prev_gate_state = gate_status.state
                if gate_status.must_stop:
                    beh_cmd = BehaviorCommand(
                        state=BehaviorState.EMERGENCY_STOP,
                        target_lane_offset_m=0.0,
                        speed_limit_kmh=0.0,
                        emergency_brake=True,
                        reason=gate_status.hud_text,
                    )

            ctrl_out = controller.compute(lane_res, beh_cmd, frame.speed_kmh, dt=dt)
            adapter.apply_control(ctrl_out, behavior_state=beh_cmd.state)

            vis = hud.render(
                frame.image_bgr,
                lane_res,
                fusion_res,
                beh_cmd,
                ctrl_out,
                frame.speed_kmh,
                ipm_inv=lane_detector.ipm_inverse_matrix,
            )
            if gate_status is not None:
                _draw_start_gate_overlay(vis, gate_status)

            adapter.publish_perception_images(
                hud=vis,
                bev_mask=lane_res.bev_mask,
                lane_corridor=lane_res.lane_mask_bev,
                drivable_area=getattr(lane_detector, "last_da_mask", None),
                lane_lines=getattr(lane_detector, "last_ll_mask", None),
                filtered_edges=getattr(lane_detector, "last_raw_mask", None),
                yellow_mask=getattr(lane_detector, "last_yellow_mask", None),
            )

            canvas = _compose_linkedin_frame(
                detector_label=detector_label,
                main_cam=main_cam,
                hud_img=vis,
                gate_status=gate_status,
                speed_kmh=frame.speed_kmh,
                steer_rad=ctrl_out.steering_rad,
                lat_err_m=lane_res.lat_err_m,
                curvature=lane_res.curvature,
                mode_label=lane_res.mode,
                elapsed_s=video_t,
            )

            raw_bytes = np.ascontiguousarray(canvas).tobytes()
            if ffmpeg_proc.stdin is not None:
                ffmpeg_proc.stdin.write(raw_bytes)
                frames_written += 1

            spd_max = max(spd_max, float(frame.speed_kmh))
            if lane_res.mode == "LOST":
                lost_count += 1
            if step % 30 == 0:
                print(
                    f"[LINKEDIN] vid_t={video_t:5.1f}s step={step:04d} spd={frame.speed_kmh:4.1f}km/h "
                    f"lat={lane_res.lat_err_m:+.2f}m steer={ctrl_out.steering_rad:+.3f}rad "
                    f"video_frames={frames_written}/{target_frames}"
                )
            step += 1

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        adapter.stop()
        _terminate_pgroup(driver_proc, "my_driver")
        _terminate_pgroup(webots_proc, "Webots")
        if driver_log_file is not None:
            try:
                driver_log_file.close()
            except Exception:
                pass
        if ffmpeg_proc is not None:
            try:
                if ffmpeg_proc.stdin is not None:
                    ffmpeg_proc.stdin.close()
                    ffmpeg_proc.stdin = None
                ffmpeg_proc.wait(timeout=30.0)
                if ffmpeg_proc.returncode != 0:
                    ff_err = ffmpeg_proc.stderr.read() if ffmpeg_proc.stderr is not None else b""
                    print(f"[WARN] ffmpeg exited with code {ffmpeg_proc.returncode}: {ff_err.decode(errors='ignore')[-400:]}")
            except Exception as e:
                print(f"[WARN] Error finalizing ffmpeg: {e}")
        for tmp_w in (ext_world, os.path.join(repo_dir, "worlds", ".race_linkedin_extern.wbproj")):
            if os.path.isfile(tmp_w):
                try:
                    os.remove(tmp_w)
                except OSError:
                    pass
        shutil.rmtree(cam_dir, ignore_errors=True)
        print(
            f"[SUMMARY] video={args.output} video_frames={frames_written} "
            f"unique_steps={step} spd_max={spd_max:.1f}km/h lost={lost_count}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
