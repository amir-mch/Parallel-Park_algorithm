"""Lateral & Longitudinal Racing Controller for AVIS Engine."""

from dataclasses import dataclass
import math
import time
from typing import Optional
import numpy as np

from .behavior_planner import BehaviorCommand
from .config import RacingConfig
from .lane_detector import LaneDetectionResult


@dataclass
class ControlOutput:
    steering_rad: float
    steering_cmd: float  # deg or rad according to config.steer_unit
    target_speed_kmh: float
    throttle: float
    brake: float


class RacingController:
    """Metric Pure Pursuit / Stanley + Curvature Feedforward + Emergency Brake Controller."""

    def __init__(self, config: Optional[RacingConfig] = None):
        self.cfg = config or RacingConfig()
        self._last_steer_rad: float = 0.0
        self._ema_steer_rad: float = 0.0
        self._k_pp_filt: float = 0.0
        self._k_pp_slow: float = 0.0
        self._k_spd_filt: float = 0.0
        self._k_cand_hist: list = []
        self._target_speed_ema: float = float(self.cfg.cruise_speed_kmh)
        self._last_throttle: float = 0.0
        self._last_brake: float = 0.0
        self._last_time: float = time.monotonic()

    def compute(
        self,
        lane: LaneDetectionResult,
        behavior: BehaviorCommand,
        current_speed_kmh: float,
        dt: Optional[float] = None,
    ) -> ControlOutput:
        now = time.monotonic()
        if dt is None:
            dt = max(0.005, min(0.1, now - self._last_time))
        self._last_time = now

        max_steer_rad = math.radians(self.cfg.max_steer_deg)
        k_geom_abs = 0.0

        # 1. Lateral Steering Control
        if lane.confidence <= 0.0:
            # Degraded mode: gently decay steering toward straight and reset curvature filters
            self._ema_steer_rad *= 0.90
            self._k_pp_filt *= 0.85
            self._k_pp_slow *= 0.85
            self._k_spd_filt *= 0.85
            self._k_cand_hist.clear()
            steer_rad = self._ema_steer_rad
        else:
            in_lc = abs(behavior.target_lane_offset_m) > 0.15
            if in_lc:
                e_look = lane.lookahead_lat_err_m + behavior.target_lane_offset_m
                l_d = max(2.5, self.cfg.lookahead_dist_m)
                raw_steer = math.atan2(
                    2.0 * self.cfg.wheelbase_m * e_look, l_d * l_d + e_look * e_look
                )
                raw_steer = float(np.clip(raw_steer, -max_steer_rad, max_steer_rad))
                alpha = 0.35
                rate_limit = self.cfg.lane_change_steer_rate_rad_s
            else:
                v_mps = max(3.0, current_speed_kmh / 3.6)
                tau_s = self.cfg.latency_comp_sec
                e_near = lane.lat_err_m + behavior.target_lane_offset_m

                base_ld = self.cfg.pp_ld_base_m + self.cfg.pp_ld_speed_gain * v_mps
                l_d = float(
                    np.clip(
                        base_ld / (1.0 + self.cfg.pp_ld_curv_gain * abs(self._k_pp_slow)),
                        self.cfg.pp_ld_min_m,
                        self.cfg.pp_ld_max_m,
                    )
                )

                if lane.center_poly_m is not None and len(lane.center_poly_m) == 3:
                    a_m, b_m, c_m = lane.center_poly_m
                    y_t = (
                        float(a_m * (l_d ** 2) + b_m * l_d + c_m)
                        + behavior.target_lane_offset_m
                    )
                    if self.cfg.bev_x_offset_m > 0.0 and lane.mode not in ("CORRIDOR", "RIGHT_LANE"):
                        x0 = float(self.cfg.bev_x_offset_m)
                        y2, y6, y10, y16 = (
                            float(a_m * (x ** 2) + b_m * x + c_m)
                            for x in (x0, x0 + 3.0, x0 + 6.0, x0 + 9.0)
                        )
                        k_turn = abs(
                            math.atan2(y16 - y10, 3.0) - math.atan2(y6 - y2, 3.0)
                        ) / 6.0
                        dy15 = 2.0 * a_m * x0 + b_m
                    else:
                        y2, y5, y8, y11 = (
                            float(a_m * (x ** 2) + b_m * x + c_m)
                            for x in (2.0, 5.0, 8.0, 11.0)
                        )
                        k_turn = abs(
                            math.atan2(y11 - y8, 3.0) - math.atan2(y5 - y2, 3.0)
                        ) / 6.0
                        dy15 = 2.0 * a_m * 1.5 + b_m
                    k_near_cap = 0.28 if lane.mode == "RIGHT_LANE" else 0.14
                    k_near = float(
                        np.clip((2.0 * a_m) / ((1.0 + dy15 * dy15) ** 1.5), -k_near_cap, k_near_cap)
                    )
                    k_geom_abs = (
                        max(
                            k_turn,
                            abs(k_near),
                            abs(lane.curvature),
                            abs(lane.preview_curvature),
                        )
                        if lane.mode == "RIGHT_LANE"
                        else max(k_turn, abs(k_near))
                    )
                else:
                    l_d = max(2.5, self.cfg.lookahead_dist_m)
                    y_t = lane.lookahead_lat_err_m + behavior.target_lane_offset_m
                    k_near = float(np.clip(lane.curvature, -0.14, 0.14))
                    k_geom_abs = abs(k_near)

                k_pp_cap = 0.28 if lane.mode == "RIGHT_LANE" else 0.22
                k_pp_raw = float(
                    np.clip((2.0 * y_t) / max(4.0, l_d * l_d + y_t * y_t), -k_pp_cap, k_pp_cap)
                )
                k_slow_a = 0.40 if lane.mode == "RIGHT_LANE" else 0.18
                self._k_pp_slow = k_slow_a * k_pp_raw + (1.0 - k_slow_a) * self._k_pp_slow
                blend = min(
                    1.0,
                    max(
                        0.0,
                        (abs(self._k_pp_slow) - 0.020) / 0.025,
                        (abs(e_near) - self.cfg.soft_zone_lat_err_m) / 0.40,
                    ),
                )
                k_turn_sig = max(abs(self._k_pp_slow), 0.75 * abs(lane.curvature))
                curv_blend = min(
                    1.0,
                    max(
                        0.0,
                        (k_turn_sig - 0.030) / 0.040,
                        (abs(e_near) - 0.65) / 0.45,
                    ),
                )
                ctrl_blend = curv_blend if lane.mode == "RIGHT_LANE" else blend
                k_alpha = (
                    self.cfg.pp_k_alpha_straight
                    + (self.cfg.pp_k_alpha_curve - self.cfg.pp_k_alpha_straight) * blend
                )
                self._k_pp_filt = k_alpha * k_pp_raw + (1.0 - k_alpha) * self._k_pp_filt

                k_ref = (
                    math.copysign(
                        min(1.30 * abs(k_near), abs(self._k_pp_filt)), self._k_pp_filt
                    )
                    if (k_near * self._k_pp_filt > 0.0)
                    else 0.0
                )
                yaw_rate_pred = (v_mps / max(1.0, self.cfg.wheelbase_m)) * math.tan(
                    self._last_steer_rad
                )
                d_psi = (yaw_rate_pred - v_mps * k_ref) * tau_s
                e_pred = e_near - 0.5 * v_mps * d_psi * tau_s

                pp_gain_straight = min(1.0, self.cfg.pp_gain)
                pp_gain_eff = pp_gain_straight + (self.cfg.pp_gain - pp_gain_straight) * ctrl_blend
                pp_steer = math.atan(
                    pp_gain_eff * self.cfg.wheelbase_m * self._k_pp_filt
                )
                smith_gain_eff = (
                    self.cfg.pp_smith_gain * (1.0 - 0.75 * ctrl_blend)
                    if lane.mode == "RIGHT_LANE"
                    else self.cfg.pp_smith_gain
                )
                smith_damp = -smith_gain_eff * d_psi
                prog = 0.45 + 0.55 * min(
                    1.0, abs(e_pred) / max(0.05, self.cfg.soft_zone_lat_err_m)
                )
                cte_steer = math.atan2(
                    self.cfg.pp_kp_cte * prog * e_pred, v_mps + 2.5
                )
                raw_steer = float(
                    np.clip(
                        pp_steer + cte_steer + smith_damp,
                        -max_steer_rad,
                        max_steer_rad,
                    )
                )

                alpha = (
                    self.cfg.steer_ema_alpha
                    + (self.cfg.curve_steer_ema_alpha - self.cfg.steer_ema_alpha)
                    * ctrl_blend
                )
                rate_limit = (
                    self.cfg.max_steer_rate_rad_s
                    + (self.cfg.curve_steer_rate_rad_s - self.cfg.max_steer_rate_rad_s)
                    * ctrl_blend
                )

            self._ema_steer_rad = alpha * raw_steer + (1.0 - alpha) * self._ema_steer_rad
            max_delta = rate_limit * dt
            steer_rad = float(
                np.clip(
                    self._ema_steer_rad,
                    self._last_steer_rad - max_delta,
                    self._last_steer_rad + max_delta,
                )
            )

        self._last_steer_rad = steer_rad
        steer_cmd = (
            math.degrees(steer_rad) if self.cfg.steer_unit == "deg" else steer_rad
        )

        # 2. Longitudinal Speed & Emergency Brake Control
        if behavior.emergency_brake:
            self._last_throttle = 0.0
            self._last_brake = 1.0
            return ControlOutput(
                steering_rad=steer_rad,
                steering_cmd=steer_cmd,
                target_speed_kmh=0.0,
                throttle=0.0,
                brake=1.0,
            )

        # Physics-based lateral-G corner speed limiter with bow-free geometric preview
        if lane.confidence > 0.0 and abs(behavior.target_lane_offset_m) <= 0.15:
            k_spd_cap = 0.28 if lane.mode == "RIGHT_LANE" else 0.14
            k_cand = min(k_spd_cap, k_geom_abs)
            self._k_cand_hist.append(k_cand)
            if len(self._k_cand_hist) > 3:
                self._k_cand_hist.pop(0)
            k_med = sorted(self._k_cand_hist)[len(self._k_cand_hist) // 2]
            k_use_spd = max(k_med, k_cand) if k_cand >= 0.14 else k_med
            if k_use_spd > self._k_spd_filt:
                self._k_spd_filt = 0.50 * k_use_spd + 0.50 * self._k_spd_filt
            else:
                self._k_spd_filt = 0.48 * k_use_spd + 0.52 * self._k_spd_filt
        k_steer = abs(math.tan(steer_rad)) / max(1.0, self.cfg.wheelbase_m)
        k_eff = max(self._k_spd_filt, abs(self._k_pp_filt), 0.90 * k_steer)
        if k_eff > 0.012:
            a_lat = self.cfg.max_lateral_accel_mps2
            if lane.mode == "RIGHT_LANE" and k_eff > 0.10:
                hp_blend = min(1.0, (k_eff - 0.10) / 0.12)
                a_lat = a_lat + (1.55 - a_lat) * hp_blend
            elif k_eff > 0.155 and a_lat > 3.10:
                hp_blend = min(1.0, (k_eff - 0.155) / 0.075)
                a_lat = a_lat + (3.10 - a_lat) * hp_blend
            v_corner_mps = math.sqrt(a_lat / k_eff)
            curv_speed = max(
                self.cfg.min_curve_speed_kmh,
                min(self.cfg.cruise_speed_kmh, v_corner_mps * 3.6),
            )
        else:
            curv_speed = self.cfg.cruise_speed_kmh

        raw_target = min(behavior.speed_limit_kmh, curv_speed)
        if lane.confidence <= 0.0:
            lost_crawl_kmh = min(22.0, max(6.0, 0.35 * self.cfg.cruise_speed_kmh))
            raw_target = min(raw_target, lost_crawl_kmh)

        # Smooth ramp on target speed to prevent abrupt gas/brake jolts
        if raw_target < self._target_speed_ema:
            self._target_speed_ema = 0.72 * raw_target + 0.28 * self._target_speed_ema
        else:
            self._target_speed_ema = 0.35 * raw_target + 0.65 * self._target_speed_ema
        target_speed = min(behavior.speed_limit_kmh, self._target_speed_ema)

        speed_err = target_speed - current_speed_kmh
        if speed_err >= -0.4:
            raw_throttle = float(np.clip(0.32 + 0.03 * speed_err, 0.12, 1.0))
            raw_brake = 0.0
        elif speed_err >= -1.8:
            raw_throttle = 0.0
            raw_brake = 0.0
        else:
            raw_throttle = 0.0
            raw_brake = float(np.clip(-0.065 * (speed_err + 1.0), 0.0, 0.85))

        throttle = 0.45 * raw_throttle + 0.55 * self._last_throttle
        brake = 0.45 * raw_brake + 0.55 * self._last_brake
        if throttle < 0.01:
            throttle = 0.0
        if brake < 0.01:
            brake = 0.0
        self._last_throttle = throttle
        self._last_brake = brake

        return ControlOutput(
            steering_rad=steer_rad,
            steering_cmd=steer_cmd,
            target_speed_kmh=target_speed,
            throttle=throttle,
            brake=brake,
        )

    def reset(self) -> None:
        self._last_steer_rad = 0.0
        self._ema_steer_rad = 0.0
        self._k_pp_filt = 0.0
        self._k_pp_slow = 0.0
        self._k_spd_filt = 0.0
        self._target_speed_ema = float(self.cfg.cruise_speed_kmh)
        self._last_throttle = 0.0
        self._last_brake = 0.0
        self._last_time = time.monotonic()
