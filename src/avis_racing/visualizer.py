"""Real-time OpenCV HUD & Bird's-Eye View LiDAR Radar Visualizer."""

from typing import Optional
import cv2
import numpy as np

from .behavior_planner import BehaviorCommand, BehaviorState
from .config import RacingConfig
from .lane_detector import LaneDetectionResult
from .obstacle_fusion import FusionResult
from .racing_controller import ControlOutput


class RacingHUD:
    """Draws lane polynomials, LiDAR BEV radar, behavior state, and FP-rejection stats."""

    def __init__(self, config: Optional[RacingConfig] = None):
        self.cfg = config or RacingConfig()

    def render_waiting_screen(self, host: str, port: int, elapsed_s: float) -> np.ndarray:
        """Render a status screen while waiting for AVIS Engine simulator TCP server."""
        vis = np.full((480, 640, 3), (22, 26, 34), dtype=np.uint8)
        cv2.rectangle(vis, (24, 24), (616, 456), (55, 65, 80), 2)
        cv2.putText(
            vis,
            "AVIS AUTONOMOUS RACING HUD",
            (48, 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (0, 220, 140),
            2,
        )
        cv2.putText(
            vis,
            f"Waiting for AVIS Engine TCP server at {host}:{port} ({elapsed_s:.0f}s)...",
            (48, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 210, 255),
            1,
        )
        cv2.putText(
            vis,
            "1. Select a track in AVIS Engine",
            (48, 225),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (235, 235, 235),
            1,
        )
        cv2.putText(
            vis,
            "2. Click 'Start Server' in AVIS Engine top bar",
            (48, 268),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (235, 235, 235),
            1,
        )
        cv2.putText(
            vis,
            "Press 'q' to quit",
            (48, 360),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (170, 185, 200),
            1,
        )
        return vis

    def render(
        self,
        bgr_frame: np.ndarray,
        lane: LaneDetectionResult,
        fusion: FusionResult,
        behavior: BehaviorCommand,
        control: ControlOutput,
        speed_kmh: float,
        ipm_inv: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        vis = bgr_frame.copy()
        h, w = vis.shape[:2]

        # 1. Project detected curved lane mask / polygon & center trajectory onto camera view
        if lane.lane_mask_bev is not None and ipm_inv is not None:
            hy = max(0, int(self.cfg.ipm_src_norm[0][1] * h))
            roi_h = h - hy
            t_shift = np.array(
                [[1.0, 0.0, 0.0], [0.0, 1.0, -float(hy)], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            mask_roi = cv2.warpPerspective(lane.lane_mask_bev, t_shift @ ipm_inv, (w, roi_h))
            mask_roi = cv2.GaussianBlur(mask_roi, (3, 3), 0)
            alpha = mask_roi.astype(np.float32) * (0.34 / 255.0)
            alpha[alpha < 0.06] = 0.0
            roi_u8 = vis[hy:, :, :]
            # Never tint bright white road markings so lane lines stay crisp and bleed-free
            white_paint = (
                (roi_u8[:, :, 0] > 145)
                & (roi_u8[:, :, 1] > 145)
                & (roi_u8[:, :, 2] > 145)
            )
            alpha[white_paint] = 0.0
            inv_alpha = 1.0 - alpha
            roi_f = roi_u8.astype(np.float32)
            roi_f[:, :, 0] *= inv_alpha
            roi_f[:, :, 1] = roi_f[:, :, 1] * inv_alpha + 195.0 * alpha
            roi_f[:, :, 2] = roi_f[:, :, 2] * inv_alpha + 75.0 * alpha
            vis[hy:, :, :] = np.clip(roi_f, 0.0, 255.0).astype(np.uint8)

            if lane.lane_center_bev is not None and len(lane.lane_center_bev) >= 2:
                pts_cam = cv2.perspectiveTransform(
                    lane.lane_center_bev.reshape(1, -1, 2).astype(np.float32),
                    ipm_inv,
                )[0]
                valid_pt = (
                    np.isfinite(pts_cam[:, 0])
                    & np.isfinite(pts_cam[:, 1])
                    & (pts_cam[:, 0] >= -w)
                    & (pts_cam[:, 0] <= 2 * w)
                    & (pts_cam[:, 1] >= hy)
                    & (pts_cam[:, 1] <= 2 * h)
                )
                pts_cam = pts_cam[valid_pt]
                if len(pts_cam) >= 2:
                    pts_sub = np.rint(pts_cam * 16.0).astype(np.int32)
                    cv2.polylines(
                        vis,
                        [pts_sub],
                        False,
                        (255, 255, 0),
                        2,
                        cv2.LINE_AA,
                        shift=4,
                    )
        elif lane.left_poly_px is not None and lane.right_poly_px is not None and ipm_inv is not None:
            bh = self.cfg.bev_height
            plot_y = np.linspace(0, bh - 1, 30)
            lx = np.polyval(lane.left_poly_px, plot_y)
            rx = np.polyval(lane.right_poly_px, plot_y)
            pts_left = np.column_stack([lx, plot_y])
            pts_right = np.column_stack([rx, plot_y])[::-1]
            poly_bev = np.vstack([pts_left, pts_right]).reshape(1, -1, 2).astype(np.float32)
            poly_cam = cv2.perspectiveTransform(poly_bev, ipm_inv).astype(np.int32)
            overlay = vis.copy()
            cv2.fillPoly(overlay, [poly_cam[0]], (0, 180, 90))
            cv2.addWeighted(overlay, 0.25, vis, 0.75, 0, vis)

            if lane.center_poly_px is not None:
                cx = np.polyval(lane.center_poly_px, plot_y)
                pts_center = np.column_stack([cx, plot_y]).reshape(1, -1, 2).astype(np.float32)
                center_cam = cv2.perspectiveTransform(pts_center, ipm_inv).astype(np.int32)
                cv2.polylines(vis, [center_cam[0]], False, (255, 255, 0), 2)

        has_fusion_data = bool(
            fusion.raw_clusters_bev
            or fusion.confirmed_obstacles
            or fusion.rejected_noise_clusters
            or fusion.rejected_offroad_clusters
            or fusion.rejected_camera_only
        )

        # 2. Mini BEV LiDAR Radar in top-right corner (shown only when fusion data is active)
        radar_size = min(160, max(120, w // 4))
        if has_fusion_data:
            radar = np.full((radar_size, radar_size, 3), (20, 24, 28), dtype=np.uint8)
            scale_y = radar_size / 30.0  # 30 m forward
            scale_x = radar_size / 14.0  # ±7 m lateral

            def to_radar(xf: float, yl: float):
                rx = int(radar_size * 0.5 - yl * scale_x)
                ry = int(radar_size - 10 - xf * scale_y)
                return rx, ry

            # Draw ego & adjacent lane corridor lines
            for lane_idx, col in [(0, (0, 180, 0)), (1, (80, 80, 80)), (-1, (80, 80, 80))]:
                for xf in range(2, 28, 3):
                    cy = lane.corridor_center_y_m(float(xf), lane_idx)
                    p1 = to_radar(float(xf), cy + 0.46 * self.cfg.lane_width_m)
                    p2 = to_radar(float(xf), cy - 0.46 * self.cfg.lane_width_m)
                    cv2.circle(radar, p1, 1, col, -1)
                    cv2.circle(radar, p2, 1, col, -1)

            # Raw clusters (gray = offroad, yellow = unconfirmed, red = confirmed)
            for xf, yl, l_idx in fusion.raw_clusters_bev:
                pt = to_radar(xf, yl)
                col = (90, 90, 90) if l_idx is None else (0, 200, 255)
                cv2.circle(radar, pt, 3, col, -1)

            for obs in fusion.confirmed_obstacles:
                pt = to_radar(obs.x_fwd_m, obs.y_lat_m)
                cv2.circle(radar, pt, 6, (0, 0, 255), -1)
                cv2.putText(
                    radar,
                    f"{obs.x_fwd_m:.1f}m",
                    (pt[0] + 6, pt[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            # Ego car icon
            cv2.rectangle(
                radar,
                (radar_size // 2 - 5, radar_size - 16),
                (radar_size // 2 + 5, radar_size - 4),
                (255, 200, 0),
                -1,
            )
            vis[10 : 10 + radar_size, w - radar_size - 10 : w - 10] = radar

        # 3. Telemetry Banner (compact semi-transparent card, bounded cleanly left of radar if shown)
        state_col = (
            (0, 0, 255)
            if behavior.state == BehaviorState.EMERGENCY_STOP
            else (0, 200, 255)
            if "LANE_CHANGE" in behavior.state.value
            else (0, 230, 120)
        )
        max_bw = (w - radar_size - 24) if has_fusion_data else (w - 20)
        banner_w = min(350, max(220, max_bw))
        banner_h = 122 if has_fusion_data else 102
        bx1, by1 = 10, 10
        bx2, by2 = min(w - 1, bx1 + banner_w), min(h - 1, by1 + banner_h)
        roi = vis[by1:by2, bx1:bx2].astype(np.float32)
        vis[by1:by2, bx1:bx2] = (
            roi * 0.28 + np.array([20.0, 15.0, 15.0], dtype=np.float32) * 0.72
        ).astype(np.uint8)
        cv2.rectangle(vis, (bx1, by1), (bx2, by2), (90, 75, 65), 1)
        cv2.putText(
            vis,
            f"STATE: {behavior.state.value}",
            (18, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            state_col,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            f"SPD: {speed_kmh:.1f}->{control.target_speed_kmh:.0f}km/h STR:{control.steering_cmd:+.1f}",
            (18, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            f"LAT:{lane.lat_err_m:+.2f}m CURV:{lane.curvature:+.4f}",
            (18, 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (140, 240, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            f"{lane.mode} ({lane.processing_ms:.1f}ms) | {behavior.reason[:24]}",
            (18, 94),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (200, 220, 255),
            1,
            cv2.LINE_AA,
        )
        if has_fusion_data:
            cv2.putText(
                vis,
                f"FP Rej: n={fusion.rejected_noise_clusters} off={fusion.rejected_offroad_clusters} cam={fusion.rejected_camera_only}",
                (18, 114),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.39,
                (180, 255, 180),
                1,
                cv2.LINE_AA,
            )
        return vis
