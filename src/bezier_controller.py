#!/usr/bin/env python3
"""
bezier_lateral_longitudinal_controller.py
Calibrated Lateral & Longitudinal Controller for Highway and Urban Lane Tracking.

Uses:
1. Multi-horizon Lateral Pure Pursuit + Curvature Feedforward
2. Curvature-Adaptive Longitudinal Speed Regulation (slows down smoothly for curves)
3. Slew-rate limiting to prevent oscillations / twitchiness
"""

import time
import math
import numpy as np
from typing import Dict, Any, Tuple, Optional


class BezierLateralLongitudinalController:
    """
    Precision Lateral PID & Curvature-Feedforward Steering + Speed Controller.
    Features:
    - Exponential Moving Average (EMA) anti-glitch steering filter
    - Rate-of-change smoothing to eliminate oscillations and steering wheel jitter
    - Smooth curvature-adaptive speed regulation (40 - 55 km/h)
    """

    def __init__(self,
                 target_speed_kmh: float = 50.0,
                 min_speed_kmh: float = 25.0,
                 kp_lat: float = 0.55,
                 kd_lat: float = 0.04,
                 k_heading: float = 0.25,
                 k_curv_ff: float = 0.8,
                 max_steer_angle: float = 0.45,
                 max_steer_rate: float = 1.0,
                 ema_alpha: float = 0.22):
        self.target_speed = float(target_speed_kmh)
        self.min_speed = float(min_speed_kmh)

        # Lateral Steering Gains
        self.kp_lat = kp_lat
        self.kd_lat = kd_lat
        self.k_heading = k_heading
        self.k_curv_ff = k_curv_ff
        self.max_steer_angle = max_steer_angle
        self.max_steer_rate = max_steer_rate
        self.ema_alpha = ema_alpha

        # Controller Temporal States
        self.last_steer = 0.0
        self.ema_steer = 0.0
        self.last_lat_err = 0.0
        self.d_filter_val = 0.0
        self.last_time = time.time()

        # Longitudinal Speed Regulation
        self.speed_integral = 0.0

    def compute_control(self,
                        metrics: Dict[str, Any],
                        current_speed_kmh: float,
                        dt: Optional[float] = None) -> Tuple[float, float, float, float]:
        """
        Calculates (steering_angle_rad, target_speed_kmh, throttle, brake).
        """
        now = time.time()
        if dt is None:
            dt = max(0.005, min(0.1, now - self.last_time))
        self.last_time = now

        confidence = metrics.get('confidence', 0.0)
        if confidence <= 0.0:
            # Degraded/lost mode: decay steering smoothly, maintain forward momentum
            self.ema_steer *= 0.95
            self.last_steer = self.ema_steer
            return self.ema_steer, self.min_speed, 0.4, 0.0

        lat_err = metrics.get('lat_err', 0.0)
        target_angle = metrics.get('target_angle', 0.0)
        heading_err = metrics.get('heading_err_rad', 0.0)
        curv = metrics.get('curvature', 0.0)

        # 1. Heavily low-pass filtered rate of change to reject pixel noise
        raw_d_err = (lat_err - self.last_lat_err) / max(0.01, dt)
        self.d_filter_val = 0.15 * raw_d_err + 0.85 * self.d_filter_val
        self.last_lat_err = lat_err

        # 2. Raw Lateral Command
        raw_steer = (
            self.kp_lat * target_angle +
            self.kd_lat * np.tanh(self.d_filter_val / 300.0) +
            self.k_heading * heading_err +
            self.k_curv_ff * np.clip(curv, -0.05, 0.05)
        )
        raw_steer = float(np.clip(raw_steer, -self.max_steer_angle, self.max_steer_angle))

        # 3. Anti-Glitch Exponential Moving Average (EMA) Filter
        self.ema_steer = self.ema_alpha * raw_steer + (1.0 - self.ema_alpha) * self.ema_steer

        # 4. Slew-rate limiting for natural, mechanical wheel movement
        max_delta = self.max_steer_rate * dt
        steer = float(np.clip(self.ema_steer, self.last_steer - max_delta, self.last_steer + max_delta))
        self.last_steer = steer

        # 5. Smooth Curvature-Adaptive Speed Regulation
        # Mild speed reduction only on actual sharp bends
        curv_severity = 1.0 + 35.0 * abs(curv)
        desired_speed = max(self.min_speed, self.target_speed / curv_severity)

        # Smooth throttle / brake (no sudden wheel locking)
        speed_err = desired_speed - current_speed_kmh
        if speed_err >= -2.0:
            throttle = float(np.clip(0.40 + 0.05 * speed_err, 0.1, 1.0))
            brake = 0.0
        else:
            throttle = 0.0
            brake = float(np.clip(-0.04 * speed_err, 0.0, 0.3))

        return steer, desired_speed, throttle, brake

    def reset(self):
        """Reset internal controller state."""
        self.last_steer = 0.0
        self.ema_steer = 0.0
        self.last_lat_err = 0.0
        self.d_filter_val = 0.0
        self.speed_integral = 0.0
        self.last_time = time.time()
