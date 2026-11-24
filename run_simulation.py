#!/usr/bin/env python3
"""
run_simulation.py
Unified Autonomous Launch Script for BézierLaneNet Simulation.

Features:
- Validates weights, world files, and environment variables.
- Auto-configures WEBOTS_HOME and dynamic libraries.
- Launches Webots with city_bezier.wbt.
- Manages clean teardown and termination.
"""

import os
import sys
import time
import subprocess
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORLD_FILE = os.path.join(SCRIPT_DIR, "worlds", "city_bezier.wbt")
WEIGHTS_ONNX = os.path.join(SCRIPT_DIR, "weights", "bezier_lanenet.onnx")
WEIGHTS_PTH = os.path.join(SCRIPT_DIR, "weights", "bezier_lanenet_weights.pth")
CONTROLLER_SCRIPT = os.path.join(
    SCRIPT_DIR, "controllers", "bezier_autonomous_driver", "bezier_autonomous_driver.py"
)


def locate_webots_home():
    """Detects Webots installation directory."""
    if "WEBOTS_HOME" in os.environ and os.path.isdir(os.environ["WEBOTS_HOME"]):
        return os.environ["WEBOTS_HOME"]

    candidates = [
        "/snap/webots/current/usr/share/webots",
        "/snap/webots/27/usr/share/webots",
        "/usr/local/webots",
        "/usr/share/webots"
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return None


def main():
    parser = argparse.ArgumentParser(description="Launch BézierLaneNet Autonomous Driving Simulation")
    parser.add_argument("--batch", action="store_true", help="Run Webots in batch/headless mode")
    parser.add_argument("--mode", type=str, default="realtime", choices=["pause", "realtime", "run", "fast"], help="Simulation startup mode")
    args = parser.parse_known_args()[0]

    print("=" * 68)
    print("   BézierLaneNet Autonomous Vehicle Simulation Launcher   ")
    print("=" * 68)

    # 1. Check prerequisites
    if not os.path.isfile(WORLD_FILE):
        print(f"[ERROR] World file not found: {WORLD_FILE}")
        sys.exit(1)

    print(f"[INFO] World file: {WORLD_FILE}")
    print(f"[INFO] ONNX Weights: {'Available' if os.path.isfile(WEIGHTS_ONNX) else 'Not Found (Will use fallback)'}")
    print(f"[INFO] PyTorch Weights: {'Available' if os.path.isfile(WEIGHTS_PTH) else 'Not Found'}")

    webots_home = locate_webots_home()
    if webots_home:
        os.environ["WEBOTS_HOME"] = webots_home
        python_lib = os.path.join(webots_home, "lib", "controller", "python")
        controller_lib = os.path.join(webots_home, "lib", "controller")

        curr_py_path = os.environ.get("PYTHONPATH", "")
        os.environ["PYTHONPATH"] = f"{python_lib}:{curr_py_path}" if curr_py_path else python_lib

        curr_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = f"{controller_lib}:{curr_ld_path}" if curr_ld_path else controller_lib

        print(f"[INFO] WEBOTS_HOME: {webots_home}")
    else:
        print("[WARN] Could not automatically locate WEBOTS_HOME. Relying on system snap binary.")

    # 2. Build Webots execution command
    webots_bin = "webots"
    cmd = [webots_bin]
    if args.batch:
        cmd.append("--batch")
    cmd.extend([f"--mode={args.mode}", WORLD_FILE])

    print(f"[INFO] Executing: {' '.join(cmd)}")
    print("[INFO] Press Ctrl+C in terminal to stop simulation.\n")

    webots_proc = None
    controller_proc = None

    try:
        webots_proc = subprocess.Popen(cmd)
        print("[INFO] Waiting 2 seconds for Webots simulation engine to initialize...")
        time.sleep(2.0)

        # Launch external Python controller using the host's Python environment
        if os.path.isfile(CONTROLLER_SCRIPT):
            print(f"[INFO] Launching External Controller: {CONTROLLER_SCRIPT}")
            controller_proc = subprocess.Popen([sys.executable, CONTROLLER_SCRIPT], env=os.environ)

        webots_proc.wait()
    except KeyboardInterrupt:
        print("\n[INFO] Terminating simulation process...")
    finally:
        for p, name in [(controller_proc, "Controller"), (webots_proc, "Webots")]:
            if p and p.poll() is None:
                print(f"[INFO] Shutting down {name}...")
                p.terminate()
                try:
                    p.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    p.kill()
        print("[INFO] Shutdown complete.")


if __name__ == '__main__':
    main()
