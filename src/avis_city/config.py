"""Configuration for the Webots City autonomous driving stack (Phase 2)."""

from dataclasses import dataclass

from avis_racing.config import RacingConfig


@dataclass
class CityConfig(RacingConfig):
    """Tunable parameters for urban driving in webots-rc-car-ros2 (city_mat.wbt)."""

    city_mode: bool = True

    # Crosswalk detection & 5-10 cm precision stop parameters
    enable_crosswalk_stop: bool = True
    front_bumper_x_m: float = 3.01
    crosswalk_target_gap_m: float = 0.075
    crosswalk_brake_lead_m: float = 0.25
    crosswalk_approach_dist_m: float = 10.0
    crosswalk_blind_lock_m: float = 2.20
    crosswalk_creep_speed_kmh: float = 6.0
    crosswalk_stop_duration_s: float = 3.0
    crosswalk_cooldown_m: float = 9.0
    crosswalk_yolo_model_path: str = ""

    @classmethod
    def for_webots_city(
        cls, cruise_speed_kmh: float = 22.0, use_yolo: bool = False
    ) -> "CityConfig":
        """Factory preset calibrated for webots-rc-car-ros2 worlds/city_mat.wbt (CitroenCZero).

        Calibrated for CitroenCZero (wheelbase 2.55 m, length 3.47 m, width 1.475 m) with
        roof camera (sensorsSlotTop translation 0.90 0 0.45, pitch 0.25 rad, fov 1.2 rad)
        and 3.08 m urban lane width.
        """
        capped_speed = float(max(5.0, min(35.0, cruise_speed_kmh)))
        return cls(
            control_hz=30.0,
            steer_unit="rad",
            max_steer_deg=31.51,
            img_width=640,
            img_height=540,
            bev_width=400,
            bev_height=400,
            ipm_src_norm=(
                (0.4311, 0.3943),
                (0.5689, 0.3943),
                (0.9064, 0.9600),
                (0.0936, 0.9600),
            ),
            lane_width_m=3.08,
            bev_meters_y=14.0,
            bev_meters_x=20.0,
            min_pixels_recenter=12,
            min_lane_pixels=45,
            max_poly_quad_coeff=0.0050,
            bev_x_offset_m=4.294,
            enable_corridor_fallback=True,
            city_mode=True,
            prefer_right_of_yellow=False,
            mask_ego_hood=False,
            cruise_speed_kmh=capped_speed,
            min_curve_speed_kmh=7.0,
            max_lateral_accel_mps2=1.90,
            lane_change_speed_kmh=min(20.0, capped_speed),
            follow_min_speed_kmh=8.0,
            use_yolo=use_yolo,
            wheelbase_m=2.55,
            max_steer_rate_rad_s=2.40,
            curve_steer_rate_rad_s=4.50,
            lane_change_steer_rate_rad_s=2.80,
            steer_ema_alpha=0.45,
            curve_steer_ema_alpha=0.85,
            latency_comp_sec=0.08,
            lookahead_dist_m=5.0,
            soft_zone_lat_err_m=0.20,
            pp_gain=1.45,
            pp_kp_cte=1.35,
            pp_smith_gain=0.25,
            pp_ld_base_m=4.2,
            pp_ld_speed_gain=0.22,
            pp_ld_curv_gain=3.5,
            pp_ld_min_m=3.2,
            pp_ld_max_m=7.8,
            pp_k_alpha_straight=0.45,
            pp_k_alpha_curve=0.85,
        )
