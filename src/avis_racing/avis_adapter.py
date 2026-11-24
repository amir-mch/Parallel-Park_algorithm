"""AVIS Engine Simulator Adapter and Deterministic Mock/Replay Car for Offline Testing."""

import base64
from dataclasses import dataclass
import math
import os
import re
import socket
import time
from typing import Any, Callable, List, Optional, Tuple
import cv2
import numpy as np

from .config import RacingConfig
from .racing_controller import ControlOutput


AVIS_BINARY_CANDIDATES = (
    "/media/amir/New Volume/Project/Self Driving Car/SelfDrivingCar_Sim/Linux/AVISEngine.x86_64",
    "/home/amir/Downloads/AVISEngine 2.0.1 - Linux/AVISEngine.x86_64",
)


def is_port_listening(port: int) -> bool:
    """Check if TCP port is listening via /proc/net/tcp* without opening a connection.

    AVIS Engine's Unity server uses a single AcceptTcpClient() call, so probing with
    socket.connect() would consume its client slot.
    """
    hex_port = f":{int(port):04X}"
    for proc_path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(proc_path, "r", encoding="utf-8") as fh:
                for line in fh.readlines()[1:]:
                    parts = line.strip().split()
                    if len(parts) > 3 and parts[1].upper().endswith(hex_port) and parts[3] == "0A":
                        return True
        except OSError:
            continue
    return False


def locate_avis_binary() -> Optional[str]:
    """Return the first existing AVISEngine executable path, if installed."""
    for candidate in AVIS_BINARY_CANDIDATES:
        if os.path.isfile(candidate):
            return candidate
    return None


@dataclass
class SensorFrame:
    image_bgr: np.ndarray
    lidar: Any
    speed_kmh: float
    timestamp_s: float = 0.0


class AvisEngineAdapter:
    """Native AVIS Engine 2.0.1 TCP client (no external avisengine.py needed)."""

    def __init__(self, config: Optional[RacingConfig] = None):
        self.cfg = config or RacingConfig()
        self._sock: Optional[socket.socket] = None
        self._connected: bool = False
        self._speed_cmd: int = 0
        self._steer_cmd: int = 0
        self._last_speed_kmh: float = 0.0
        self._sensor_angle_deg: int = 30

    def connect(
        self,
        timeout_s: float = 120.0,
        on_wait_tick: Optional[Callable[[float], bool]] = None,
    ) -> None:
        start_t = time.monotonic()
        deadline = start_t + timeout_s
        is_local = self.cfg.host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")

        if is_local:
            last_log_t = -10.0
            while not is_port_listening(self.cfg.port):
                elapsed = time.monotonic() - start_t
                if on_wait_tick is not None and not on_wait_tick(elapsed):
                    raise KeyboardInterrupt("Aborted while waiting for AVIS Engine")
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out after {timeout_s:.0f}s waiting for AVIS Engine at {self.cfg.host}:{self.cfg.port}"
                    )
                if elapsed - last_log_t >= 3.0:
                    print(
                        f"[INFO] Waiting for AVIS Engine at {self.cfg.host}:{self.cfg.port} "
                        "(select a track & click 'Start Server' in AVIS Engine)..."
                    )
                    last_log_t = elapsed
                time.sleep(0.1)

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(5.0)
        sock.connect((self.cfg.host, int(self.cfg.port)))
        self._sock = sock
        self._connected = True

    def read_sensors(self) -> Optional[SensorFrame]:
        if not self._connected or self._sock is None:
            return None

        packet = (
            f"Speed:{self._speed_cmd},Steering:{self._steer_cmd},"
            f"ImageStatus:1,SensorStatus:1,GetSpeed:1,SensorAngle:{self._sensor_angle_deg}\n"
        )
        try:
            self._sock.sendall(packet.encode("utf-8"))
        except OSError:
            return None

        buffer = bytearray()
        while True:
            try:
                chunk = self._sock.recv(131072)
                if not chunk:
                    break
                buffer.extend(chunk)
                if b"<EOF>" in buffer:
                    break
            except socket.timeout:
                break
            except OSError:
                return None

        if b"<EOF>" not in buffer:
            return None

        cv_img: Optional[np.ndarray] = None
        img_start = buffer.find(b"<image>")
        if img_start != -1:
            img_end = buffer.find(b"</image>", img_start)
            if img_end != -1:
                try:
                    img_b64 = bytes(buffer[img_start + 7 : img_end])
                    img_bytes = base64.b64decode(img_b64)
                    np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                    cv_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                except Exception:
                    cv_img = None

        if cv_img is None:
            return None

        # Parse speed <speed>...</speed>
        spd_start = buffer.find(b"<speed>")
        if spd_start != -1:
            spd_end = buffer.find(b"</speed>", spd_start)
            if spd_end != -1:
                spd_str = bytes(buffer[spd_start + 7 : spd_end]).decode("utf-8", errors="ignore").strip()
                m_spd = re.search(r"[-+]?\d+(?:\.\d+)?", spd_str)
                if m_spd:
                    self._last_speed_kmh = float(m_spd.group(0))

        # Parse distance rays: <sensors>...</sensors> or <sensor>...</sensor> in cm
        lidar: Any = np.empty((0, 3), dtype=np.float32)
        sens_raw: Optional[bytes] = None
        for tag_open, tag_close in ((b"<sensors>", b"</sensors>"), (b"<sensor>", b"</sensor>")):
            s_start = buffer.find(tag_open)
            if s_start != -1:
                s_end = buffer.find(tag_close, s_start)
                if s_end != -1:
                    sens_raw = bytes(buffer[s_start + len(tag_open) : s_end])
                    break

        if sens_raw is not None:
            sens_str = sens_raw.decode("utf-8", errors="ignore")
            vals = [float(v) for v in re.findall(r"[-+]?\d+(?:\.\d+)?", sens_str)]
            if len(vals) >= 3:
                ang_rad = math.radians(float(self._sensor_angle_deg))
                ray_angles_rad = [ang_rad, 0.0, -ang_rad]
                pts = []
                for dist_cm, ang in zip(vals[:3], ray_angles_rad):
                    dist_m = float(dist_cm) / 100.0
                    if self.cfg.lidar_min_range_m <= dist_m < 14.5:
                        cx = dist_m * math.cos(ang)
                        cy = dist_m * math.sin(ang)
                        for dy in (-0.15, -0.05, 0.05, 0.15):
                            pts.append([cx, cy + dy, 0.7])
                if pts:
                    lidar = np.array(pts, dtype=np.float32)

        return SensorFrame(image_bgr=cv_img, lidar=lidar, speed_kmh=self._last_speed_kmh)

    def apply_control(self, cmd: ControlOutput) -> None:
        if not self._connected:
            return
        # AVIS Engine steering convention: negative = LEFT, positive = RIGHT (-100..100)
        max_steer_rad = math.radians(self.cfg.max_steer_deg)
        self._steer_cmd = int(
            np.clip((-cmd.steering_rad / max(1e-3, max_steer_rad)) * 100.0, -100.0, 100.0)
        )

        # Avoid sending negative Speed when already stopped (AVIS Engine reverses on negative Speed)
        if cmd.brake >= 0.9:
            self._speed_cmd = -100 if self._last_speed_kmh > 3.0 else 0
        elif cmd.brake > 0.0:
            self._speed_cmd = (
                int(np.clip(-cmd.brake * 95.0, -85.0, 0.0)) if self._last_speed_kmh > 3.0 else 0
            )
        elif cmd.target_speed_kmh <= 0.0:
            self._speed_cmd = 0
        else:
            self._speed_cmd = int(np.clip(cmd.throttle * 100.0, 20.0, 100.0))

    def stop(self) -> None:
        if self._connected and self._sock is not None:
            try:
                stop_pkt = (
                    f"Speed:0,Steering:0,ImageStatus:0,SensorStatus:0,GetSpeed:0,"
                    f"SensorAngle:{self._sensor_angle_deg}\n"
                )
                self._sock.sendall(stop_pkt.encode("utf-8"))
                self._sock.sendall(b"stop")
            except OSError:
                pass
            finally:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
                self._connected = False
                self._speed_cmd = 0
                self._steer_cmd = 0


@dataclass
class MockObstacle:
    x_world: float  # forward along track (m)
    y_world: float  # lateral (+left, -right, m; 0 = center of middle lane)
    width_m: float = 1.8
    length_m: float = 4.2
    height_m: float = 1.4
    speed_mps: float = 0.0


class MockAvisCar:
    """Closed-loop kinematic + rendered-camera + LiDAR mock for offline verification."""

    def __init__(
        self,
        config: Optional[RacingConfig] = None,
        obstacles: Optional[List[MockObstacle]] = None,
        inject_lidar_noise: bool = True,
        inject_road_shadows: bool = True,
        seed: int = 42,
    ):
        self.cfg = config or RacingConfig()
        self.obstacles: List[MockObstacle] = obstacles or []
        self.inject_lidar_noise = inject_lidar_noise
        self.inject_road_shadows = inject_road_shadows
        self._rng = np.random.default_rng(seed)

        # Vehicle state (world: +x forward, +y left)
        self.x_world: float = 0.0
        self.y_world: float = 0.0
        self.yaw_rad: float = 0.0
        self.speed_kmh: float = 50.0
        self.time_s: float = 0.0
        self.wheelbase_m: float = 2.6

    def connect(self) -> None:
        pass

    def step_physics(self, cmd: ControlOutput, dt: float = 0.05) -> None:
        self.time_s += dt
        if cmd.brake >= 0.9:
            self.speed_kmh = max(0.0, self.speed_kmh - 38.0 * dt)
        elif cmd.brake > 0.0:
            self.speed_kmh = max(0.0, self.speed_kmh - 22.0 * cmd.brake * dt)
        else:
            accel = 18.0 * (cmd.target_speed_kmh - self.speed_kmh) / max(20.0, cmd.target_speed_kmh)
            self.speed_kmh = max(0.0, self.speed_kmh + accel * dt)

        v_mps = self.speed_kmh / 3.6
        self.x_world += v_mps * math.cos(self.yaw_rad) * dt
        self.y_world += v_mps * math.sin(self.yaw_rad) * dt
        self.yaw_rad += (v_mps / self.wheelbase_m) * math.tan(cmd.steering_rad) * dt

        for obs in self.obstacles:
            obs.x_world += obs.speed_mps * dt

    def _project_world_to_bev_px(self, x_fwd: float, y_lat: float) -> Tuple[int, int]:
        bh = float(self.cfg.bev_height)
        bw = float(self.cfg.bev_width)
        px = int(round(0.5 * bw - y_lat / self.cfg.meters_per_pixel_x))
        py = int(round(bh - 1.0 - x_fwd / self.cfg.meters_per_pixel_y))
        return px, py

    def _render_camera(self) -> np.ndarray:
        """Render a synthetic perspective multi-lane road image matching the IPM calibration."""
        h, w = self.cfg.img_height, self.cfg.img_width
        bh, bw = self.cfg.bev_height, self.cfg.bev_width

        # Draw road in BEV first, then warp back to camera perspective for exact geometry
        bev = np.full((bh, bw, 3), (50, 50, 50), dtype=np.uint8)

        # World lane boundaries at y = -5.25, -1.75 (right), +1.75 (left), +5.25
        lw = self.cfg.lane_width_m
        lane_lines_y = [1.5 * lw, 0.5 * lw, -0.5 * lw, -1.5 * lw]

        for line_idx, y_w in enumerate(lane_lines_y):
            pts = []
            for x_fwd in np.linspace(0.0, self.cfg.bev_meters_y, 20):
                # Transform world point (x_world + x_fwd_aligned, y_w) into vehicle frame
                # Approximate local line in vehicle frame
                dx = x_fwd
                dy = y_w - self.y_world
                vx = dx * math.cos(-self.yaw_rad) - dy * math.sin(-self.yaw_rad)
                vy = dx * math.sin(-self.yaw_rad) + dy * math.cos(-self.yaw_rad)
                pts.append(self._project_world_to_bev_px(vx, vy))

            color = (0, 210, 230) if line_idx == 0 else (245, 245, 245)
            dashed = line_idx in (1, 2)
            for i in range(len(pts) - 1):
                if dashed and ((i + int(self.x_world)) % 2 == 1):
                    continue
                cv2.line(bev, pts[i], pts[i + 1], color, thickness=5)

        if self.inject_road_shadows:
            cv2.rectangle(bev, (0, 120), (bw, 190), (30, 30, 30), thickness=-1)

        src_norm = np.array(self.cfg.ipm_src_norm, dtype=np.float32)
        cam_pts = np.column_stack([src_norm[:, 0] * w, src_norm[:, 1] * h]).astype(np.float32)
        half_lane_frac = 0.5 * (lw / self.cfg.bev_meters_x)
        bev_pts = np.array(
            [
                [(0.5 - half_lane_frac) * bw, 0.0],
                [(0.5 + half_lane_frac) * bw, 0.0],
                [(0.5 + half_lane_frac) * bw, bh - 1.0],
                [(0.5 - half_lane_frac) * bw, bh - 1.0],
            ],
            dtype=np.float32,
        )
        M_inv = cv2.getPerspectiveTransform(bev_pts, cam_pts)
        cam = cv2.warpPerspective(bev, M_inv, (w, h), borderValue=(80, 130, 80))
        # Sky / horizon aligned above IPM trapezoid top
        min_y_norm = min(p[1] for p in self.cfg.ipm_src_norm)
        cam[: int(max(0.0, min_y_norm - 0.01) * h), :] = (180, 150, 120)
        return cam

    def _generate_lidar(self) -> np.ndarray:
        pts: List[List[float]] = []

        # Guardrails outside road at y = ±7.5 m (should be ignored by corridor ROI)
        for xg in np.linspace(2.0, 35.0, 18):
            for yg in (-7.5, 7.5):
                dx = xg
                dy = yg - self.y_world
                vx = dx * math.cos(-self.yaw_rad) - dy * math.sin(-self.yaw_rad)
                vy = dx * math.sin(-self.yaw_rad) + dy * math.cos(-self.yaw_rad)
                if vx > 1.0:
                    pts.append([vx, vy, 0.8])

        # Obstacles
        for obs in self.obstacles:
            dx = obs.x_world - self.x_world
            dy = obs.y_world - self.y_world
            vx = dx * math.cos(-self.yaw_rad) - dy * math.sin(-self.yaw_rad)
            vy = dx * math.sin(-self.yaw_rad) + dy * math.cos(-self.yaw_rad)
            if 0.8 < vx < self.cfg.lidar_max_range_m:
                for oy in np.linspace(-0.5 * obs.width_m, 0.5 * obs.width_m, 8):
                    pts.append([vx, vy + oy, 0.7])

        # Single-point random LiDAR noise (should be rejected by clustering & temporal gate)
        if self.inject_lidar_noise:
            for _ in range(3):
                nx = float(self._rng.uniform(4.0, 28.0))
                ny = float(self._rng.uniform(-4.0, 4.0))
                pts.append([nx, ny, 0.5])

        return np.array(pts, dtype=np.float32) if pts else np.empty((0, 3), dtype=np.float32)

    def read_sensors(self) -> SensorFrame:
        return SensorFrame(
            image_bgr=self._render_camera(),
            lidar=self._generate_lidar(),
            speed_kmh=self.speed_kmh,
            timestamp_s=self.time_s,
        )

    def apply_control(self, cmd: ControlOutput) -> None:
        self.step_physics(cmd, dt=1.0 / self.cfg.control_hz)

    def stop(self) -> None:
        self.speed_kmh = 0.0
