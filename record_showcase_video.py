#!/usr/bin/env python3
"""Record a Full HD (1920x1080) 6-panel multi-angle Webots + perception showcase video."""

import os
import shlex
import sys

# Auto-bootstrap ROS 2 Jazzy environment if invoked without sourcing setup.bash
try:
    import rclpy  # noqa: F401
except ModuleNotFoundError:
    if "SHOWCASE_ROS_BOOTSTRAPPED" not in os.environ:
        os.environ["SHOWCASE_ROS_BOOTSTRAPPED"] = "1"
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
from typing import Dict, Optional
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

HEADER_H = 60
PANEL_W = 640
PANEL_H = 510
CANVAS_W = 1920
CANVAS_H = 1080
CAM_NAMES = ("cam_chase", "cam_top", "cam_front", "cam_side")

_SHOWCASE_RIG_WBT = """
DEF SHOWCASE_RIG Robot {
  translation -2.5617 6.7193 0
  rotation 0 0 1 -3.0654
  name "showcase_rig"
  supervisor TRUE
  controller "showcase_cam_rig"
  boundingObject NULL
  children [
    Pose {
      translation -6.2 0.0 2.9
      children [
        Camera {
          rotation 0 1 0 0.34
          name "cam_chase"
          fieldOfView 1.15
          width 640
          height 510
          near 0.1
          far 200
        }
      ]
    }
    Pose {
      translation 2.0 0.0 15.5
      children [
        Camera {
          rotation 0 1 0 1.5708
          name "cam_top"
          fieldOfView 1.10
          width 640
          height 510
          near 0.1
          far 200
        }
      ]
    }
    Pose {
      translation 5.8 -3.2 2.1
      rotation 0 0 1 2.598
      children [
        Camera {
          rotation 0 1 0 0.222
          name "cam_front"
          fieldOfView 1.05
          width 640
          height 510
          near 0.1
          far 200
        }
      ]
    }
    Pose {
      translation -3.6 -3.4 1.8
      rotation 0 0 1 0.584
      children [
        Camera {
          rotation 0 1 0 0.191
          name "cam_side"
          fieldOfView 1.05
          width 640
          height 510
          near 0.1
          far 200
        }
      ]
    }
  ]
}
"""


def _create_showcase_world(src_world: str, dst_world: str) -> None:
    """Create temporary extern world with injected 4-camera SHOWCASE_RIG Supervisor."""
    with open(src_world, "r", encoding="utf-8") as fh:
        content = fh.read()
    updated = content.replace('controller "my_driver"', 'controller "<extern>"')
    updated = updated.rstrip() + "\n" + _SHOWCASE_RIG_WBT
    with open(dst_world, "w", encoding="utf-8") as fh:
        fh.write(updated)


def _make_placeholder(label: str) -> np.ndarray:
    """Create dark slate placeholder panel before initial camera JPEG arrives."""
    panel = np.full((PANEL_H, PANEL_W, 3), (26, 20, 15), dtype=np.uint8)
    cv2.putText(
        panel,
        f"Waiting for {label}...",
        (165, PANEL_H // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (145, 160, 180),
        2,
        cv2.LINE_AA,
    )
    return panel


def _load_cam_panel(
    cam_dir: str,
    cam_name: str,
    cache: Dict[str, np.ndarray],
) -> np.ndarray:
    """Read latest atomic camera JPEG from shared memory, falling back cleanly."""
    path = os.path.join(cam_dir, f"{cam_name}.jpg")
    if os.path.isfile(path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            if img.shape[0] != PANEL_H or img.shape[1] != PANEL_W:
                img = cv2.resize(img, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
            cache[cam_name] = img
            return img
    cached = cache.get(cam_name)
    return cached if cached is not None else _make_placeholder(cam_name)


def _render_lane_lines_panel(ll_mask: Optional[np.ndarray]) -> np.ndarray:
    """Render high-contrast cyan-on-dark BEV view for /avis/lane_lines inside 640x510."""
    panel = np.full((PANEL_H, PANEL_W, 3), (29, 19, 13), dtype=np.uint8)
    bev_box = 460
    x0 = (PANEL_W - bev_box) // 2
    y0 = (PANEL_H - bev_box) // 2 + 12

    # Subtle BEV border and distance guide grid
    cv2.rectangle(panel, (x0, y0), (x0 + bev_box, y0 + bev_box), (52, 38, 28), 1)
    for frac in (0.25, 0.50, 0.75):
        gy = int(y0 + bev_box * frac)
        gx = int(x0 + bev_box * frac)
        cv2.line(panel, (x0, gy), (x0 + bev_box, gy), (40, 29, 21), 1)
        cv2.line(panel, (gx, y0), (gx, y0 + bev_box), (40, 29, 21), 1)

    if ll_mask is not None and ll_mask.size > 0:
        if ll_mask.ndim == 3:
            gray = cv2.cvtColor(ll_mask, cv2.COLOR_BGR2GRAY)
        else:
            gray = ll_mask
        resized = cv2.resize(gray, (bev_box, bev_box), interpolation=cv2.INTER_LINEAR)
        glow = cv2.GaussianBlur(resized, (9, 9), 0)
        core = resized.astype(np.float32) / 255.0
        halo = glow.astype(np.float32) / 255.0

        roi = panel[y0 : y0 + bev_box, x0 : x0 + bev_box].astype(np.float32)
        roi[:, :, 0] = np.clip(roi[:, :, 0] + 215.0 * halo + 255.0 * core, 0.0, 255.0)
        roi[:, :, 1] = np.clip(roi[:, :, 1] + 185.0 * halo + 240.0 * core, 0.0, 255.0)
        roi[:, :, 2] = np.clip(roi[:, :, 2] + 30.0 * halo + 170.0 * core, 0.0, 255.0)
        panel[y0 : y0 + bev_box, x0 : x0 + bev_box] = roi.astype(np.uint8)

    # Subtle ego indicator at bottom center of BEV box
    cx = PANEL_W // 2
    by = y0 + bev_box - 12
    cv2.rectangle(panel, (cx - 10, by - 14), (cx + 10, by + 6), (220, 235, 245), 1)
    cv2.putText(
        panel,
        "BEV LANE LINES",
        (PANEL_W - 140, PANEL_H - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (170, 200, 220),
        1,
        cv2.LINE_AA,
    )
    return panel


def _stamp_corner_label(
    panel: np.ndarray, label: str, bottom_left: bool = False
) -> np.ndarray:
    """Draw a sleek translucent dark tag pill on a corner of a grid panel."""
    out = panel.copy()
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
    bx2 = min(PANEL_W - 16, tw + 20)
    by2 = th + 20
    y0 = (PANEL_H - by2 - 8) if bottom_left else 8
    x0 = 8
    roi = out[y0 : y0 + by2, x0 : x0 + bx2].astype(np.float32)
    out[y0 : y0 + by2, x0 : x0 + bx2] = (roi * 0.30 + np.array([18.0, 14.0, 10.0]) * 0.70).astype(
        np.uint8
    )
    cv2.rectangle(out, (x0, y0), (x0 + bx2, y0 + by2), (90, 72, 55), 1)
    cv2.putText(
        out,
        label,
        (x0 + 8, y0 + th + 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (235, 245, 255),
        2,
        cv2.LINE_AA,
    )
    return out


def _compose_showcase_frame(
    detector_label: str,
    cam_dir: str,
    cam_cache: Dict[str, np.ndarray],
    hud_img: Optional[np.ndarray],
    ll_mask: Optional[np.ndarray],
    gate_status: Optional[StartGateStatus],
    speed_kmh: float,
    steer_rad: float,
    lat_err_m: float,
    elapsed_s: float,
) -> np.ndarray:
    """Assemble the 1920x1080 6-panel canvas plus header telemetry bar."""
    canvas = np.full((CANVAS_H, CANVAS_W, 3), (24, 18, 14), dtype=np.uint8)

    # Top header bar (60 px)
    cv2.rectangle(canvas, (0, 0), (CANVAS_W, HEADER_H), (28, 20, 16), -1)
    cv2.putText(
        canvas,
        f"AVIS AUTONOMOUS RACING  |  {detector_label}  |  Webots ROS 2",
        (22, 39),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (240, 246, 255),
        2,
        cv2.LINE_AA,
    )

    if gate_status is not None and gate_status.state in (
        StartGateState.ARMED,
        StartGateState.HOLD_SIGN_PRESENT,
    ):
        pill_text = "STOP SIGN HOLD"
        pill_color = (38, 38, 217)
    elif gate_status is not None and gate_status.state == StartGateState.COUNTDOWN:
        pill_text = f"START IN {gate_status.countdown_remaining_s:.1f}s"
        pill_color = (6, 119, 217)
    else:
        pill_text = "RACING"
        pill_color = (110, 175, 16)

    pill_x1, pill_y1, pill_x2, pill_y2 = 960, 12, 1210, 48
    cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), pill_color, -1)
    cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), (240, 246, 255), 1)
    (ptw, pth), _ = cv2.getTextSize(pill_text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    ptx = pill_x1 + ((pill_x2 - pill_x1) - ptw) // 2
    pty = pill_y1 + ((pill_y2 - pill_y1) + pth) // 2
    cv2.putText(
        canvas,
        pill_text,
        (ptx, pty),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    telem = (
        f"SPD {speed_kmh:4.1f} km/h  |  STR {steer_rad:+.2f} rad  |  "
        f"LAT {lat_err_m:+.2f} m  |  T {elapsed_s:4.1f}s"
    )
    cv2.putText(
        canvas,
        telem,
        (1245, 39),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (230, 225, 175),
        2,
        cv2.LINE_AA,
    )

    p_chase = _stamp_corner_label(_load_cam_panel(cam_dir, "cam_chase", cam_cache), "[01] CHASE CAM")
    p_top = _stamp_corner_label(_load_cam_panel(cam_dir, "cam_top", cam_cache), "[02] DRONE TOP-DOWN")
    p_front = _stamp_corner_label(_load_cam_panel(cam_dir, "cam_front", cam_cache), "[03] FRONT-QUARTER")
    p_side = _stamp_corner_label(_load_cam_panel(cam_dir, "cam_side", cam_cache), "[04] APEX / SIDE CAM")

    if hud_img is not None and hud_img.size > 0:
        hud_resized = cv2.resize(hud_img, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
    else:
        hud_resized = _make_placeholder("/avis/hud")
    p_hud = _stamp_corner_label(hud_resized, "[05] /avis/hud", bottom_left=True)
    p_ll = _stamp_corner_label(_render_lane_lines_panel(ll_mask), "[06] /avis/lane_lines")

    # Place 3x2 panels onto canvas
    y_top, y_bot = HEADER_H, HEADER_H + PANEL_H
    canvas[y_top:y_bot, 0:PANEL_W] = p_chase
    canvas[y_top:y_bot, PANEL_W : 2 * PANEL_W] = p_top
    canvas[y_top:y_bot, 2 * PANEL_W : CANVAS_W] = p_hud
    canvas[y_bot:CANVAS_H, 0:PANEL_W] = p_front
    canvas[y_bot:CANVAS_H, PANEL_W : 2 * PANEL_W] = p_side
    canvas[y_bot:CANVAS_H, 2 * PANEL_W : CANVAS_W] = p_ll

    # Crisp hairline dividers
    div_col = (68, 50, 40)
    cv2.line(canvas, (0, HEADER_H), (CANVAS_W, HEADER_H), div_col, 2)
    cv2.line(canvas, (0, y_bot), (CANVAS_W, y_bot), div_col, 2)
    cv2.line(canvas, (PANEL_W, HEADER_H), (PANEL_W, CANVAS_H), div_col, 2)
    cv2.line(canvas, (2 * PANEL_W, HEADER_H), (2 * PANEL_W, CANVAS_H), div_col, 2)
    return canvas


def main() -> int:
    """Launch Webots showcase rig, drive closed loop, and encode 6-panel Full HD MP4."""
    parser = argparse.ArgumentParser(
        description="Record 6-panel Full HD Webots + /avis/hud + /avis/lane_lines showcase video"
    )
    parser.add_argument("--duration", type=float, default=45.0, help="Recording duration in seconds")
    parser.add_argument("--max-speed", type=float, default=38.0, help="Cruise speed in km/h (max 50)")
    parser.add_argument("--fps", type=int, default=15, help="Output video framerate (default: 15)")
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(PROJECT_ROOT, "captures", "avis_race_showcase.mp4"),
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
    ext_world = os.path.join(repo_dir, "worlds", "race_showcase_extern.wbt")
    driver_script = os.path.join(repo_dir, "controllers", "my_driver", "my_driver.py")
    cam_dir = os.path.join(repo_dir, "controllers", "showcase_cam_rig", ".frames")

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
    cam_cache: Dict[str, np.ndarray] = {}
    frames_written = 0
    lost_count = 0
    spd_max = 0.0
    start_loop_t: Optional[float] = None

    try:
        _create_showcase_world(src_world, ext_world)
        wb_env = os.environ.copy()
        wb_env["AVIS_SHOWCASE_CAM_DIR"] = cam_dir
        wb_cmd = ["webots", f"--port={args.port}", "--minimize", "--mode=realtime", ext_world]
        print(f"[INFO] Launching Webots Showcase: {' '.join(wb_cmd)}")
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
                raise RuntimeError("Webots exited unexpectedly during showcase startup.")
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
        print(f"[INFO] Encoding Full HD showcase video to: {args.output} ({args.fps} fps)")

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
            "19",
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
        last_step_t = time.monotonic()
        while True:
            if start_loop_t is not None and (time.monotonic() - start_loop_t) >= args.duration:
                print(f"[INFO] Reached showcase duration {args.duration:.1f}s.")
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
            dt = max(0.01, min(0.1, now - last_step_t))
            last_step_t = now
            elapsed_s = now - start_loop_t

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
                gate_status = start_gate.update(frame.image_bgr, dt=dt)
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

            da_img = getattr(lane_detector, "last_da_mask", None)
            ll_img = getattr(lane_detector, "last_ll_mask", None)
            edge_img = getattr(lane_detector, "last_raw_mask", None)
            yellow_img = getattr(lane_detector, "last_yellow_mask", None)
            adapter.publish_perception_images(
                hud=vis,
                bev_mask=lane_res.bev_mask,
                lane_corridor=lane_res.lane_mask_bev,
                drivable_area=da_img,
                lane_lines=ll_img,
                filtered_edges=edge_img,
                yellow_mask=yellow_img,
            )

            canvas = _compose_showcase_frame(
                detector_label=detector_label,
                cam_dir=cam_dir,
                cam_cache=cam_cache,
                hud_img=vis,
                ll_mask=ll_img,
                gate_status=gate_status,
                speed_kmh=frame.speed_kmh,
                steer_rad=ctrl_out.steering_rad,
                lat_err_m=lane_res.lat_err_m,
                elapsed_s=elapsed_s,
            )

            target_frames = max(1, int(elapsed_s * args.fps) + 1)
            dup = min(6, max(1, target_frames - frames_written))
            raw_bytes = np.ascontiguousarray(canvas).tobytes()
            if ffmpeg_proc.stdin is not None:
                for _ in range(dup):
                    ffmpeg_proc.stdin.write(raw_bytes)
                    frames_written += 1

            spd_max = max(spd_max, float(frame.speed_kmh))
            if lane_res.mode == "LOST":
                lost_count += 1
            if step % 30 == 0:
                print(
                    f"[SHOWCASE] t={elapsed_s:5.1f}s step={step:04d} spd={frame.speed_kmh:4.1f}km/h "
                    f"lat={lane_res.lat_err_m:+.2f}m steer={ctrl_out.steering_rad:+.3f}rad "
                    f"video_frames={frames_written}"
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
        for tmp_w in (ext_world, os.path.join(repo_dir, "worlds", ".race_showcase_extern.wbproj")):
            if os.path.isfile(tmp_w):
                try:
                    os.remove(tmp_w)
                except OSError:
                    pass
        shutil.rmtree(cam_dir, ignore_errors=True)
        print(
            f"[SUMMARY] video={args.output} video_frames={frames_written} "
            f"spd_max={spd_max:.1f}km/h lost={lost_count}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
