"""Centralized configuration for the AVIS Engine autonomous racing pipeline."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class RacingConfig:
    """All tunable parameters for perception, fusion, planning, and control."""

    # --- AVIS Engine Connection ---
    host: str = "127.0.0.1"
    port: int = 25001
    control_hz: float = 30.0
    steer_unit: str = "deg"  # "deg" or "rad"
    max_steer_deg: float = 35.0

    # --- Camera & Bird's-Eye View (IPM) Calibration ---
    img_width: int = 640
    img_height: int = 480
    bev_width: int = 400
    bev_height: int = 400
    # Normalized (x, y) trapezoid on camera image: TL, TR, BR, BL
    ipm_src_norm: Tuple[Tuple[float, float], ...] = (
        (0.430, 0.395),
        (0.570, 0.395),
        (0.995, 0.940),
        (0.005, 0.940),
    )
    lane_width_m: float = 3.5
    bev_meters_y: float = 18.6  # Forward distance covered by BEV height
    bev_meters_x: float = 18.0  # Lateral width covered by BEV width

    # --- Lane Detection & Smoothing ---
    n_sliding_windows: int = 10
    window_margin_px: int = 28
    min_pixels_recenter: int = 16
    min_lane_pixels: int = 60
    poly_ema_alpha: float = 0.50
    poly_relock_ema_alpha: float = 0.75
    curv_ema_alpha: float = 0.25
    max_coast_frames: int = 4
    max_poly_jump_px: float = 42.0
    max_prior_fit_rmse_px: float = 10.0
    min_poly_y_span_frac: float = 0.38
    min_road_dark_frac: float = 0.20
    prefer_right_of_yellow: bool = True
    mask_ego_hood: bool = True
    max_poly_quad_coeff: float = 0.0028
    bev_x_offset_m: float = 0.0
    enable_corridor_fallback: bool = False

    # --- Speed & Safety Profile (Balanced 40-80 km/h) ---
    cruise_speed_kmh: float = 75.0
    min_curve_speed_kmh: float = 24.0
    max_lateral_accel_mps2: float = 3.5
    lane_change_speed_kmh: float = 55.0
    follow_min_speed_kmh: float = 15.0

    decision_distance_m: float = 26.0
    emergency_stop_distance_m: float = 7.5
    min_ttc_sec: float = 0.85
    safe_adjacent_front_m: float = 26.0
    safe_adjacent_rear_margin_m: float = 3.0

    # --- Zero-False-Positive Obstacle Fusion ---
    lidar_min_range_m: float = 0.8
    lidar_max_range_m: float = 45.0
    lidar_min_height_m: float = 0.12
    lidar_max_height_m: float = 2.4
    lidar_cluster_eps_m: float = 0.75
    min_lidar_cluster_points: int = 4
    min_obstacle_width_m: float = 0.25

    confirm_frames: int = 3
    fusion_confirm_frames: int = 2
    tracker_max_missed_frames: int = 2
    tracker_assoc_dist_m: float = 1.8
    clear_frames: int = 5

    use_yolo: bool = True
    yolo_stride: int = 2
    yolo_model_path: str = "yolov8n.pt"
    yolo_candidate_paths: Tuple[str, ...] = (
        "/media/amir/New Volume/Project/Self Driving Car/Traffic-sign-detection/yolov8n.pt",
        "yolov8n.pt",
    )
    yolo_conf_threshold: float = 0.45
    yolo_target_classes: Tuple[str, ...] = (
        "car",
        "truck",
        "bus",
        "motorcycle",
        "bicycle",
        "person",
        "stop sign",
    )

    # --- Behavior & Lane Change ---
    lane_change_duration_sec: float = 1.35
    lane_change_cooldown_sec: float = 1.5
    preferred_overtake_side: str = "left"  # "left" or "right"

    # --- Lateral & Longitudinal Controller ---
    wheelbase_m: float = 2.6
    kp_lat: float = 1.45
    kd_lat: float = 0.03
    k_heading: float = 0.60
    k_curv_ff: float = 2.40
    curv_deadband: float = 0.010
    max_steer_rate_rad_s: float = 0.36
    curve_steer_rate_rad_s: float = 1.40
    lane_change_steer_rate_rad_s: float = 1.40
    steer_ema_alpha: float = 0.16
    curve_steer_ema_alpha: float = 0.32
    latency_comp_sec: float = 0.18
    heading_speed_damp: float = 0.055
    lookahead_dist_m: float = 6.5
    soft_zone_lat_err_m: float = 0.30
    pp_gain: float = 1.04
    pp_kp_cte: float = 0.22
    pp_smith_gain: float = 1.10
    pp_ld_base_m: float = 6.8
    pp_ld_speed_gain: float = 0.35
    pp_ld_curv_gain: float = 6.0
    pp_ld_min_m: float = 6.5
    pp_ld_max_m: float = 14.0
    pp_k_alpha_straight: float = 0.15
    pp_k_alpha_curve: float = 0.55

    @property
    def meters_per_pixel_y(self) -> float:
        return self.bev_meters_y / float(self.bev_height)

    @property
    def meters_per_pixel_x(self) -> float:
        return self.bev_meters_x / float(self.bev_width)

    @property
    def expected_lane_width_px(self) -> float:
        return self.lane_width_m / self.meters_per_pixel_x

    @classmethod
    def for_webots_race(
        cls, cruise_speed_kmh: float = 90.0, use_yolo: bool = False
    ) -> "RacingConfig":
        """Factory preset calibrated for webots-rc-car-ros2 worlds/race.wbt (CitroenCZero)."""
        capped_speed = float(max(5.0, min(90.0, cruise_speed_kmh)))
        return cls(
            control_hz=30.0,
            steer_unit="rad",
            max_steer_deg=31.51,
            img_width=640,
            img_height=540,
            bev_width=400,
            bev_height=400,
            ipm_src_norm=(
                (0.4132, 0.3546),
                (0.5868, 0.3546),
                (0.8650, 0.9800),
                (0.1350, 0.9800),
            ),
            lane_width_m=3.72,
            bev_meters_y=9.79,
            bev_meters_x=20.0,
            min_pixels_recenter=12,
            min_lane_pixels=45,
            max_poly_quad_coeff=0.0050,
            bev_x_offset_m=4.51,
            enable_corridor_fallback=True,
            prefer_right_of_yellow=False,
            mask_ego_hood=False,
            cruise_speed_kmh=capped_speed,
            min_curve_speed_kmh=12.5,
            max_lateral_accel_mps2=3.20,
            lane_change_speed_kmh=min(28.0, capped_speed),
            follow_min_speed_kmh=10.0,
            use_yolo=use_yolo,
            wheelbase_m=2.55,
            max_steer_rate_rad_s=1.25,
            curve_steer_rate_rad_s=5.50,
            lane_change_steer_rate_rad_s=2.80,
            steer_ema_alpha=0.20,
            curve_steer_ema_alpha=0.78,
            latency_comp_sec=0.09,
            lookahead_dist_m=4.5,
            soft_zone_lat_err_m=0.30,
            pp_gain=1.52,
            pp_kp_cte=0.52,
            pp_smith_gain=1.00,
            pp_ld_base_m=5.0,
            pp_ld_speed_gain=0.38,
            pp_ld_curv_gain=6.0,
            pp_ld_min_m=2.6,
            pp_ld_max_m=9.0,
            pp_k_alpha_straight=0.14,
            pp_k_alpha_curve=0.72,
        )
