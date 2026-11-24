#!/usr/bin/env python3
"""Main entrypoint for the AVIS Engine Autonomous Racing Car."""

import argparse
import os
import signal
import subprocess
import sys
import time
from typing import Optional
import cv2

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from avis_racing import (
    AvisEngineAdapter,
    BehaviorPlanner,
    BehaviorState,
    FastLaneDetector,
    MockAvisCar,
    ObstacleFusionEngine,
    RacingConfig,
    RacingController,
    RacingHUD,
    is_port_listening,
    locate_avis_binary,
)
from avis_racing.avis_adapter import MockObstacle


def _terminate_sim_process(proc: Optional[subprocess.Popen]) -> None:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="AVIS Engine Autonomous Racing Controller")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="AVIS Engine host IP")
    parser.add_argument("--port", type=int, default=25001, help="AVIS Engine TCP port")
    parser.add_argument("--max-speed", type=float, default=75.0, help="Cruise speed in km/h")
    parser.add_argument("--no-yolo", action="store_true", help="Disable YOLO camera fusion (LiDAR+temporal only)")
    parser.add_argument("--hud", action="store_true", help="Enable live OpenCV debug HUD (enabled by default)")
    parser.add_argument("--no-hud", action="store_true", help="Disable live OpenCV debug HUD")
    parser.add_argument("--no-sim-launch", action="store_true", help="Do not auto-launch AVIS Engine binary")
    parser.add_argument("--sim-path", type=str, default="", help="Optional path to AVISEngine.x86_64")
    parser.add_argument("--mock", action="store_true", help="Run against deterministic MockAvisCar")
    parser.add_argument("--mock-steps", type=int, default=300, help="Max steps in --mock mode")
    args = parser.parse_args()

    show_hud = not args.no_hud

    cfg = RacingConfig(
        host=args.host,
        port=args.port,
        cruise_speed_kmh=args.max_speed,
        use_yolo=not args.no_yolo,
    )

    lane_detector = FastLaneDetector(cfg)
    fusion_engine = ObstacleFusionEngine(cfg)
    planner = BehaviorPlanner(cfg)
    controller = RacingController(cfg)
    hud: Optional[RacingHUD] = RacingHUD(cfg) if show_hud else None
    hud_window_name = "AVIS Autonomous Racing HUD"
    sim_proc: Optional[subprocess.Popen] = None

    if args.mock:
        car = MockAvisCar(
            cfg,
            obstacles=[
                MockObstacle(x_world=38.0, y_world=0.0, width_m=1.8),
                MockObstacle(x_world=85.0, y_world=0.0, width_m=1.8),
                MockObstacle(x_world=85.0, y_world=3.5, width_m=1.8),
                MockObstacle(x_world=85.0, y_world=-3.5, width_m=1.8),
            ],
        )
        print("[INFO] Running in --mock closed-loop simulation mode.")
    else:
        if not args.no_sim_launch and not is_port_listening(cfg.port):
            sim_bin = args.sim_path.strip() or locate_avis_binary()
            if sim_bin and os.path.isfile(sim_bin):
                print(f"[INFO] Launching AVIS Engine simulator: {sim_bin}")
                sim_proc = subprocess.Popen(
                    [sim_bin],
                    cwd=os.path.dirname(sim_bin),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    preexec_fn=os.setsid,
                )
                print("[INFO] In AVIS Engine: 1) Select a track  2) Click 'Start Server'")
            else:
                print("[WARN] AVIS Engine binary not found automatically; waiting for manual launch.")

        car = AvisEngineAdapter(cfg)
        print(f"[INFO] Connecting to AVIS Engine at {cfg.host}:{cfg.port}...")

    def _on_wait_tick(elapsed_s: float) -> bool:
        nonlocal hud
        if hud is None:
            return True
        try:
            wait_img = hud.render_waiting_screen(cfg.host, cfg.port, elapsed_s)
            cv2.imshow(hud_window_name, wait_img)
            if cv2.waitKey(50) & 0xFF == ord("q"):
                return False
        except cv2.error:
            hud = None
        return True

    dt_target = 1.0 / cfg.control_hz
    step = 0

    try:
        if isinstance(car, AvisEngineAdapter):
            car.connect(on_wait_tick=_on_wait_tick)
            print(f"[INFO] Connected to AVIS Engine at {cfg.host}:{cfg.port}!")
        else:
            car.connect()

        while True:
            t_start = time.perf_counter()
            frame = car.read_sensors()
            if frame is None:
                if hud is not None:
                    try:
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    except cv2.error:
                        hud = None
                time.sleep(0.01)
                continue

            # 1. Fast CV Lane Detection
            lane_res = lane_detector.process_frame(
                frame.image_bgr,
                allow_left_of_yellow=(planner.state == BehaviorState.LANE_CHANGE_LEFT),
            )

            # 2. Zero-False-Positive LiDAR + Camera Fusion
            fusion_res = fusion_engine.update(
                lidar_data=frame.lidar,
                lane_res=lane_res,
                current_speed_kmh=frame.speed_kmh,
                bgr_frame=frame.image_bgr,
                ipm_matrix=lane_detector._M,
            )

            # 3. Behavior Planning (Lane Keep / Overtake / E-Stop)
            step_dt = dt_target if args.mock else None
            beh_cmd = planner.update(
                fusion_res,
                frame.speed_kmh,
                dt=step_dt,
                lane_lat_err_m=lane_res.lat_err_m if lane_res.confidence > 0.0 else None,
            )
            if beh_cmd.lane_change_completed:
                lane_detector.reset()

            # 4. Smooth Lateral & Longitudinal Control
            ctrl_out = controller.compute(lane_res, beh_cmd, frame.speed_kmh, dt=step_dt)
            car.apply_control(ctrl_out)

            if hud is not None:
                try:
                    vis = hud.render(
                        frame.image_bgr,
                        lane_res,
                        fusion_res,
                        beh_cmd,
                        ctrl_out,
                        frame.speed_kmh,
                        ipm_inv=lane_detector.ipm_inverse_matrix,
                    )
                    cv2.imshow(hud_window_name, vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error:
                    hud = None

            step += 1
            if not args.mock and step % 30 == 0:
                print(
                    f"[LIVE] speed={frame.speed_kmh:.1f}km/h steer={ctrl_out.steering_cmd:+.1f} "
                    f"lane={lane_res.mode} state={beh_cmd.state.value}"
                )

            if args.mock and step >= args.mock_steps:
                print(
                    f"[MOCK COMPLETE] steps={step}, x={car.x_world:.1f}m, "
                    f"y={car.y_world:.2f}m, speed={car.speed_kmh:.1f}km/h, state={beh_cmd.state.value}"
                )
                break

            elapsed = time.perf_counter() - t_start
            if not args.mock and elapsed < dt_target:
                time.sleep(dt_target - elapsed)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        car.stop()
        if hud is not None:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        _terminate_sim_process(sim_proc)
        print("[INFO] Vehicle stopped cleanly.")


if __name__ == "__main__":
    main()
