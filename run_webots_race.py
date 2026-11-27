#!/usr/bin/env python3
"""Unified launcher running avis_racing inside webots-rc-car-ros2 (race / city_mat)."""

import os
import sys

# Auto-bootstrap ROS 2 Jazzy environment if invoked without sourcing setup.bash
try:
    import rclpy  # noqa: F401
except ModuleNotFoundError:
    if "WEBOTS_RACE_ROS_BOOTSTRAPPED" not in os.environ:
        os.environ["WEBOTS_RACE_ROS_BOOTSTRAPPED"] = "1"
        script_path = os.path.abspath(__file__)
        args_str = " ".join(f'"{a}"' for a in sys.argv[1:])
        cmd = (
            "source ~/.bashrc 2>/dev/null; "
            "source /opt/ros/jazzy/setup.bash 2>/dev/null; "
            f'exec "{sys.executable}" -u "{script_path}" {args_str}'
        )
        sys.exit(os.spawnlp(os.P_WAIT, "/bin/bash", "bash", "-c", cmd))

import argparse
import signal
import subprocess
import time
from typing import Optional, Tuple
import cv2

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


def _locate_webots_home() -> Optional[str]:
    env_home = os.environ.get("WEBOTS_HOME", "")
    if env_home and os.path.isdir(env_home):
        return env_home
    for candidate in (
        "/snap/webots/current/usr/share/webots",
        "/snap/webots/27/usr/share/webots",
        "/usr/local/webots",
        "/usr/share/webots",
    ):
        if os.path.isdir(candidate):
            return candidate
    return None


def _terminate_pgroup(proc: Optional[subprocess.Popen], label: str) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=3.0)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    print(f"[INFO] Stopped {label}.")


def _create_extern_world(src_world: str, dst_world: str) -> None:
    with open(src_world, "r", encoding="utf-8") as fh:
        content = fh.read()
    updated = content.replace('controller "my_driver"', 'controller "<extern>"')
    with open(dst_world, "w", encoding="utf-8") as fh:
        fh.write(updated)


def _start_bag_recording(
    bag_dir: str,
    bag_name: Optional[str] = None,
) -> Tuple[Optional[subprocess.Popen], str]:
    """Launch 'ros2 bag record' in a background process group to record all perception and control topics."""
    os.makedirs(bag_dir, exist_ok=True)
    if not bag_name:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        bag_name = f"race_bag_{timestamp}"
    bag_path = os.path.join(bag_dir, bag_name)

    cmd = [
        "ros2",
        "bag",
        "record",
        "-o",
        bag_path,
        "--all-topics",
        "--exclude-regex",
        r"/rosout.*|/parameter_events.*",
    ]
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,
        )
        print(f"[INFO] ⏺ ROS 2 Bag recording started:")
        print(f"       -> Path: {bag_path}")
        print(f"       -> To view live topics: ros2 run rqt_image_view rqt_image_view")
        return proc, bag_path
    except Exception as e:
        print(f"[WARN] Failed to start ros2 bag recording: {e}")
        return None, bag_path


def _stop_bag_recording(proc: Optional[subprocess.Popen], bag_path: str) -> None:
    """Gracefully send SIGINT to ros2 bag record so metadata.yaml and MCAP are cleanly finalized."""
    if proc is None or proc.poll() is not None:
        return
    print(f"\n[INFO] ⏹ Finalizing ROS 2 Bag recording...")
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        proc.wait(timeout=6.0)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=2.0)
        except Exception:
            pass
    print(f"[INFO] ✅ ROS 2 Bag successfully saved to: {bag_path}")
    print(f"[INFO] ℹ️  To inspect bag: ros2 bag info '{bag_path}'")
    print(f"[INFO] 🔁 To replay bag:  ros2 bag play '{bag_path}'")
    print(f"[INFO] 👁  To view replay images: ros2 run rqt_image_view rqt_image_view")


def _draw_start_gate_overlay(vis, gate_status: StartGateStatus) -> None:
    """Draw start Stop-Sign bounding box and countdown/hold banner onto HUD frame."""
    det = gate_status.detection
    if det.detected and det.bbox is not None:
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 60, 255), 3)
        label = f"STOP SIGN ({det.source} {det.confidence:.2f})"
        cv2.putText(
            vis,
            label,
            (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 80, 255),
            2,
            cv2.LINE_AA,
        )

    if gate_status.state != StartGateState.RACING:
        h, w = vis.shape[:2]
        is_countdown = gate_status.state == StartGateState.COUNTDOWN
        bg_color = (0, 140, 255) if is_countdown else (0, 0, 210)
        bar_w = min(w - 40, 440)
        x_left = (w - bar_w) // 2
        y_top = 122
        cv2.rectangle(vis, (x_left, y_top), (x_left + bar_w, y_top + 42), bg_color, -1)
        cv2.rectangle(vis, (x_left, y_top), (x_left + bar_w, y_top + 42), (255, 255, 255), 2)
        cv2.putText(
            vis,
            gate_status.hud_text,
            (x_left + 16, y_top + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run AVIS autonomous racing stack inside Webots webots-rc-car-ros2"
    )
    parser.add_argument(
        "--repo-dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "webots-rc-car-ros2"),
        help="Path to cloned webots-rc-car-ros2 repository",
    )
    parser.add_argument(
        "--world",
        type=str,
        default="race",
        choices=["race", "city_mat"],
        help="Webots world to launch",
    )
    parser.add_argument("--max-speed", type=float, default=32.0, help="Cruise speed in km/h (max 50)")
    parser.add_argument(
        "--mode",
        type=str,
        default="realtime",
        choices=["pause", "realtime", "fast"],
        help="Webots startup simulation mode",
    )
    parser.add_argument("--batch", action="store_true", help="Launch Webots with --batch")
    parser.add_argument("--minimize", action="store_true", help="Launch Webots minimized")
    parser.add_argument(
        "--no-sim-launch",
        action="store_true",
        help="Connect to an already-running Webots + my_driver instance",
    )
    parser.add_argument("--no-hud", action="store_true", help="Disable OpenCV HUD window")
    parser.add_argument("--use-yolo", action="store_true", help="Enable YOLO camera fusion")
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Optional run duration in seconds (0 = until Ctrl+C / 'q')",
    )
    parser.add_argument(
        "--save-frames-dir",
        type=str,
        default="",
        help="Optional directory to save periodic raw + HUD frames",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=15,
        help="Save every Nth frame when --save-frames-dir is set",
    )
    parser.add_argument("--port", type=int, default=1234, help="Webots extern controller TCP port")
    parser.add_argument(
        "--detector",
        type=str,
        default="fast",
        choices=["fast", "twinlitenet"],
        help="Lane perception backend ('fast' classical CV or 'twinlitenet' neural)",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=os.path.join(PROJECT_ROOT, "weights", "twinlitenetplus_medium_webots.pth"),
        help="Path to fine-tuned TwinLiteNet+ weights when --detector twinlitenet",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Enable ROS 2 bag recording during this run (disabled by default; or use record_bag.py separately)",
    )
    parser.add_argument(
        "--no-record",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--bag-dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "bags"),
        help="Directory to save ROS 2 bag recordings when --record is set (default: ./bags)",
    )
    parser.add_argument(
        "--bag-name",
        type=str,
        default="",
        help="Optional custom bag folder name (default: race_bag_<timestamp>)",
    )
    parser.add_argument(
        "--rqt",
        action="store_true",
        help="Automatically launch rqt_image_view alongside simulation",
    )
    parser.add_argument(
        "--no-start-gate",
        action="store_true",
        help="Disable start Stop-Sign detection gate and post-removal countdown",
    )
    parser.add_argument(
        "--start-wait-sec",
        type=float,
        default=3.0,
        help="Wait duration in seconds after start Stop Sign is removed (default: 3.0)",
    )
    args = parser.parse_args()

    cfg = RacingConfig.for_webots_race(
        cruise_speed_kmh=args.max_speed,
        use_yolo=args.use_yolo,
    )
    if args.detector == "twinlitenet":
        if TwinLiteNetLaneDetector is None:
            raise RuntimeError("TwinLiteNetLaneDetector requires PyTorch to be installed.")
        lane_detector = TwinLiteNetLaneDetector(cfg, weights_path=args.weights)
        print(f"[INFO] Using TwinLiteNet+ Medium neural detector ({args.weights})")
    else:
        lane_detector = FastLaneDetector(cfg)
    fusion_engine = ObstacleFusionEngine(cfg)
    planner = BehaviorPlanner(cfg)
    controller = RacingController(cfg)
    adapter = WebotsRos2Adapter(cfg)
    start_gate: Optional[RaceStartGate] = (
        RaceStartGate(cfg, wait_after_clear_s=args.start_wait_sec)
        if (not args.no_start_gate and args.world == "race")
        else None
    )
    if start_gate is not None:
        start_gate.warmup()
    prev_gate_state: Optional[StartGateState] = (
        start_gate.state if start_gate is not None else None
    )
    show_hud = not args.no_hud
    # Always render HUD so that /avis/hud is published over ROS 2 for rqt_image_view / ros2 bag
    hud: Optional[RacingHUD] = RacingHUD(cfg)
    hud_window_name = "Webots Race Autonomous HUD"

    if args.save_frames_dir:
        os.makedirs(args.save_frames_dir, exist_ok=True)

    webots_proc: Optional[subprocess.Popen] = None
    driver_proc: Optional[subprocess.Popen] = None
    driver_log_file = None
    bag_proc: Optional[subprocess.Popen] = None
    bag_path: str = ""
    rqt_proc: Optional[subprocess.Popen] = None

    try:
        if not args.no_sim_launch:
            src_world = os.path.join(args.repo_dir, "worlds", f"{args.world}.wbt")
            ext_world = os.path.join(args.repo_dir, "worlds", f"{args.world}_extern.wbt")
            driver_script = os.path.join(
                args.repo_dir, "controllers", "my_driver", "my_driver.py"
            )
            if not os.path.isfile(src_world):
                raise FileNotFoundError(f"World file not found: {src_world}")
            if not os.path.isfile(driver_script):
                raise FileNotFoundError(f"my_driver controller not found: {driver_script}")

            webots_home = _locate_webots_home()
            if not webots_home:
                raise RuntimeError("Could not locate WEBOTS_HOME installation directory.")

            _create_extern_world(src_world, ext_world)
            wb_cmd = ["webots", f"--port={args.port}"]
            if args.batch:
                wb_cmd.append("--batch")
            if args.minimize:
                wb_cmd.append("--minimize")
            wb_cmd.extend([f"--mode={args.mode}", ext_world])

            print(f"[INFO] Launching Webots ({args.world}): {' '.join(wb_cmd)}")
            webots_proc = subprocess.Popen(
                wb_cmd,
                cwd=args.repo_dir,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                preexec_fn=os.setsid,
            )

            wait_start = time.monotonic()
            while not is_port_listening(args.port):
                if webots_proc.poll() is not None:
                    raise RuntimeError("Webots exited unexpectedly during startup.")
                if time.monotonic() - wait_start > 20.0:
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
            # Ensure my_driver uses system OpenCV/NumPy matching ROS 2 Jazzy cv_bridge ABI
            driver_env["PYTHONNOUSERSITE"] = "1"

            print(f"[INFO] Launching external host controller: {driver_script}")
            driver_log_path = os.path.join(PROJECT_ROOT, "captures", "my_driver.log")
            os.makedirs(os.path.dirname(driver_log_path), exist_ok=True)
            driver_log_file = open(driver_log_path, "w")
            driver_proc = subprocess.Popen(
                [sys.executable, "-u", driver_script],
                cwd=os.path.dirname(driver_script),
                env=driver_env,
                stdout=driver_log_file,
                stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,
            )

        print("[INFO] Connecting ROS 2 bridge to /camera_raw and actuator topics...")
        adapter.connect(timeout_s=30.0)
        print("[INFO] Connected! Starting autonomous closed-loop driving...")

        if args.record and not args.no_record:
            bag_proc, bag_path = _start_bag_recording(args.bag_dir, args.bag_name)

        if args.rqt:
            try:
                rqt_env = os.environ.copy()
                rqt_env.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
                rqt_env.pop("QT_QPA_FONTDIR", None)
                rqt_proc = subprocess.Popen(
                    ["ros2", "run", "rqt_image_view", "rqt_image_view"],
                    env=rqt_env,
                    preexec_fn=os.setsid,
                )
                print("[INFO] Launched rqt_image_view GUI.")
            except Exception as e:
                print(f"[WARN] Could not launch rqt_image_view: {e}")

        step = 0
        start_loop_t = time.monotonic()
        last_step_t = start_loop_t
        proc_ms_list = []
        speed_list = []
        lost_count = 0

        while True:
            if args.duration > 0.0 and (time.monotonic() - start_loop_t) >= args.duration:
                print(f"[INFO] Reached duration {args.duration:.1f}s.")
                break
            if driver_proc is not None and driver_proc.poll() is not None:
                print("[WARN] my_driver process exited.")
                break

            frame = adapter.read_sensors(timeout_s=0.1)
            if frame is None:
                if show_hud:
                    try:
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    except cv2.error:
                        show_hud = False
                continue

            now = time.monotonic()
            dt = max(0.01, min(0.1, now - last_step_t))
            last_step_t = now

            if TwinLiteNetLaneDetector is not None and isinstance(lane_detector, TwinLiteNetLaneDetector):
                lane_res = lane_detector.process_frame(
                    frame.image_bgr,
                    allow_left_of_yellow=(planner.state == BehaviorState.LANE_CHANGE_LEFT),
                    compute_yellow_mask=adapter.has_yellow_mask_subscribers(),
                )
            else:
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
            if start_gate is not None and prev_gate_state != StartGateState.RACING:
                gate_status = start_gate.update(frame.image_bgr, dt=dt)
                if gate_status.state != prev_gate_state:
                    if gate_status.state == StartGateState.HOLD_SIGN_PRESENT:
                        det = gate_status.detection
                        print(
                            f"[START_GATE] STOP SIGN DETECTED ({det.source} conf={det.confidence:.2f}) -> HOLDING stationary"
                        )
                    elif gate_status.state == StartGateState.COUNTDOWN:
                        print(
                            f"[START_GATE] STOP SIGN REMOVED -> waiting {gate_status.countdown_remaining_s:.1f}s before launch"
                        )
                    elif gate_status.state == StartGateState.RACING:
                        print("[START_GATE] GO! Countdown finished -> Autonomous Racing Started!")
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
            servo, rpm = adapter.apply_control(ctrl_out, behavior_state=beh_cmd.state)

            vis = None
            need_hud = hud is not None and (
                show_hud or bool(args.save_frames_dir) or adapter.has_hud_subscribers()
            )
            if need_hud:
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

            # Publish all perception and mask images to ROS 2 for rqt_image_view / ros2 bag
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

            if args.save_frames_dir and vis is not None and step % max(1, args.save_every) == 0:
                cv2.imwrite(
                    os.path.join(args.save_frames_dir, f"raw_{step:04d}.jpg"),
                    frame.image_bgr,
                )
                cv2.imwrite(
                    os.path.join(args.save_frames_dir, f"hud_{step:04d}.jpg"),
                    vis,
                )

            if show_hud and vis is not None:
                try:
                    cv2.imshow(hud_window_name, vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error:
                    show_hud = False

            if step % 20 == 0:
                sub = f"[{lane_detector.last_submode}]" if hasattr(lane_detector, "last_submode") else ""
                print(
                    f"[RACE] step={step:04d} mode={lane_res.mode:10s}{sub:14s} "
                    f"lat={lane_res.lat_err_m:+.2f}m curv={lane_res.curvature:+.4f} "
                    f"steer={ctrl_out.steering_rad:+.3f}rad servo={servo:+2d} "
                    f"rpm={rpm:3d} spd={frame.speed_kmh:4.1f}km/h proc={lane_res.processing_ms:.1f}ms"
                )
            proc_ms_list.append(float(lane_res.processing_ms))
            if step > 0:
                speed_list.append(float(frame.speed_kmh))
            if lane_res.mode == "LOST":
                lost_count += 1
            step += 1

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user (Ctrl+C).")
    finally:
        _stop_bag_recording(bag_proc, bag_path)
        adapter.stop()
        if show_hud:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        _terminate_pgroup(driver_proc, "my_driver")
        _terminate_pgroup(webots_proc, "Webots")
        _terminate_pgroup(rqt_proc, "rqt_image_view")
        if driver_log_file is not None:
            try:
                driver_log_file.close()
            except Exception:
                pass
        if step > 0 and proc_ms_list:
            import numpy as np

            elapsed_s = max(1e-3, time.monotonic() - start_loop_t)
            mean_ms = float(np.mean(proc_ms_list))
            p90_ms = float(np.percentile(proc_ms_list, 90))
            mean_spd = float(np.mean(speed_list)) if speed_list else 0.0
            max_spd = float(np.max(speed_list)) if speed_list else 0.0
            print(
                f"[SUMMARY] steps={step} elapsed={elapsed_s:.1f}s hz={step / elapsed_s:.2f} "
                f"proc_mean={mean_ms:.1f}ms proc_p90={p90_ms:.1f}ms "
                f"spd_mean={mean_spd:.1f}km/h spd_max={max_spd:.1f}km/h lost={lost_count}"
            )
            if hasattr(lane_detector, "da_frames"):
                print(
                    f"[TWINLITENET] da_frames={lane_detector.da_frames} "
                    f"tangent_frames={lane_detector.tangent_frames} "
                    f"lost_frames={lane_detector.lost_frames_total}"
                )
        print("[INFO] Webots Race shutdown complete.")


if __name__ == "__main__":
    main()
