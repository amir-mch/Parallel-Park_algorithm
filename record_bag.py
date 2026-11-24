#!/usr/bin/env python3
"""Standalone command to record ROS 2 topics into a bag folder."""

import os
import shlex
import sys

# Auto-bootstrap ROS 2 Jazzy environment if invoked without sourcing setup.bash
try:
    import rclpy  # noqa: F401
except ModuleNotFoundError:
    if "RECORD_BAG_ROS_BOOTSTRAPPED" not in os.environ:
        os.environ["RECORD_BAG_ROS_BOOTSTRAPPED"] = "1"
        script_path = os.path.abspath(__file__)
        args_str = " ".join(shlex.quote(a) for a in sys.argv[1:])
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
from typing import List, Optional

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def _build_record_cmd(bag_path: str, topics: Optional[List[str]]) -> List[str]:
    """Build the 'ros2 bag record' CLI argument list."""
    cmd = ["ros2", "bag", "record", "-o", bag_path]
    if topics:
        cmd.extend(topics)
    else:
        cmd.extend(["--all-topics", "--exclude-regex", r"/rosout.*|/parameter_events.*"])
    return cmd


def _stop_bag_recording(proc: Optional[subprocess.Popen], bag_path: str) -> None:
    """Gracefully send SIGINT to ros2 bag record so metadata.yaml and MCAP are finalized."""
    if proc is not None and proc.poll() is None:
        print("\n[INFO] ⏹ Finalizing ROS 2 Bag recording...")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            proc.wait(timeout=6.0)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=2.0)
            except Exception:
                pass
    print(f"[INFO] ✅ ROS 2 Bag saved to: {bag_path}")
    print(f"[INFO] ℹ️  Inspect: ros2 bag info '{bag_path}'")
    print(f"[INFO] 🔁 Replay:  ros2 bag play '{bag_path}'")


def main() -> int:
    """Parse CLI arguments and manage standalone ROS 2 bag recording."""
    parser = argparse.ArgumentParser(
        description="Standalone ROS 2 bag recorder for Webots AVIS race topics"
    )
    parser.add_argument(
        "--bag-dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "bags"),
        help="Directory to save ROS 2 bag recordings (default: ./bags)",
    )
    parser.add_argument(
        "--bag-name",
        type=str,
        default="",
        help="Optional custom bag folder name (default: race_bag_<timestamp>)",
    )
    parser.add_argument(
        "--topics",
        nargs="*",
        default=None,
        help="Specific ROS 2 topics to record (default: all topics except /rosout and /parameter_events)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Optional recording duration in seconds (0 = until Ctrl+C / SIGTERM)",
    )
    args = parser.parse_args()

    os.makedirs(args.bag_dir, exist_ok=True)
    bag_name = args.bag_name or f"race_bag_{time.strftime('%Y%m%d_%H%M%S')}"
    bag_path = os.path.join(args.bag_dir, bag_name)
    cmd = _build_record_cmd(bag_path, args.topics)

    def _handle_sigterm(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sigterm)

    print(f"[INFO] ⏺ Starting standalone ROS 2 Bag recording:")
    print(f"       -> Path:   {bag_path}")
    print(f"       -> Topics: {' '.join(args.topics) if args.topics else 'ALL (excluding /rosout, /parameter_events)'}")
    if args.duration > 0.0:
        print(f"       -> Limit:  {args.duration:.1f}s")
    print("[INFO] Press Ctrl+C to stop and finalize the bag.")

    proc: Optional[subprocess.Popen] = None
    try:
        proc = subprocess.Popen(cmd, preexec_fn=os.setsid)
        start_t = time.monotonic()
        while True:
            rc = proc.poll()
            if rc is not None:
                if rc != 0:
                    print(f"[WARN] ros2 bag record exited with code {rc}.")
                break
            if args.duration > 0.0 and (time.monotonic() - start_t) >= args.duration:
                print(f"\n[INFO] Reached duration {args.duration:.1f}s.")
                break
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        if proc is not None:
            _stop_bag_recording(proc, bag_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
