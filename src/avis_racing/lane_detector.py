"""Lightweight, high-FPS classical CV + IPM Bird's-Eye View lane detector.

Replaces BézierLaneNet with a deterministic, CPU-friendly pipeline:
1. Shadow-resistant color (white/yellow) + Morphological Top-Hat + Sobel-X masking
2. Inverse Perspective Mapping (IPM) to Bird's-Eye View (BEV)
3. Histogram + sliding-window (or prior-poly margin) 2nd-order polynomial fit
4. Symmetrical width coupling & temporal EMA smoothing
5. Curved lane-corridor geometry in vehicle coordinates (+X forward, +Y left)
"""

from dataclasses import dataclass
import math
from typing import Optional, Tuple
import time
import cv2
import numpy as np

from .config import RacingConfig


@dataclass
class LaneDetectionResult:
    """Structured output from FastLaneDetector in vehicle coordinates (+X fwd, +Y left)."""

    confidence: float
    lat_err_m: float
    lookahead_lat_err_m: float
    heading_err_rad: float
    curvature: float  # signed 1/R in m^-1 (+left, -right)
    left_poly_px: Optional[np.ndarray]
    right_poly_px: Optional[np.ndarray]
    center_poly_px: Optional[np.ndarray]
    bev_mask: Optional[np.ndarray]
    processing_ms: float
    mode: str  # "DUAL_TRACK", "SINGLE_LEFT", "SINGLE_RIGHT", "RIGHT_LANE", "LOST"

    # Vehicle-frame center polynomial x_fwd -> y_lat (meters): y_lat = a*x^2 + b*x + c
    center_poly_m: Optional[np.ndarray] = None
    lane_width_m: float = 3.5
    lane_mask_bev: Optional[np.ndarray] = None  # uint8 (bev_h, bev_w) 0..255 curved lane mask
    lane_center_bev: Optional[np.ndarray] = None  # float32 (N, 2) BEV (x_px, y_px) centerline
    preview_curvature: float = 0.0  # unsigned upcoming corner curvature preview (m^-1)

    def corridor_center_y_m(self, x_fwd_m: float, lane_index: int = 0) -> float:
        """Return lateral center (meters, +left) at forward distance x_fwd_m.

        lane_index: 0 = ego lane, +1 = left adjacent lane, -1 = right adjacent lane.
        """
        base_y = 0.0
        if self.center_poly_m is not None:
            a, b, c = self.center_poly_m
            base_y = float(a * (x_fwd_m ** 2) + b * x_fwd_m + c)
        return base_y + float(lane_index) * self.lane_width_m


class FastLaneDetector:
    """Fast Bird's-Eye View polynomial lane detector for AVIS Engine."""

    def __init__(self, config: Optional[RacingConfig] = None):
        self.cfg = config or RacingConfig()
        self._M: Optional[np.ndarray] = None
        self._M_inv: Optional[np.ndarray] = None
        self._cached_shape: Optional[Tuple[int, int]] = None

        self._left_poly_ema: Optional[np.ndarray] = None
        self._right_poly_ema: Optional[np.ndarray] = None
        self._left_is_yellow: bool = False
        self._lost_frames: int = 0
        self._curv_ema: Optional[float] = None
        self._corridor_cache = None
        self._fast_iso_cache = None
        self._last_gray_roi = None
        self._corridor_k_ema: float = 0.0
        self._corridor_k_prev_ema: float = 0.0
        self._corridor_k_disp_ema: Optional[float] = None
        self._lat_err_ema: float = 0.0
        self._hp_approach_frames: int = 0
        self._rl_mask_ema: Optional[np.ndarray] = None
        self._tophat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        self._open_kernel = np.ones((2, 2), dtype=np.uint8)
        self._k_close15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self._k_close7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._k_snap11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        self._k_dil5 = np.ones((5, 5), dtype=np.uint8)
        self._k_dil3 = np.ones((3, 3), dtype=np.uint8)
        self._k_geo7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._k_geo5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.last_raw_mask: Optional[np.ndarray] = None
        self.last_yellow_mask: Optional[np.ndarray] = None

    def _ensure_ipm_matrices(self, img_h: int, img_w: int) -> None:
        if self._cached_shape == (img_h, img_w) and self._M is not None:
            return

        src_norm = np.array(self.cfg.ipm_src_norm, dtype=np.float32)
        src_pts = np.column_stack([src_norm[:, 0] * img_w, src_norm[:, 1] * img_h]).astype(np.float32)

        bw, bh = float(self.cfg.bev_width), float(self.cfg.bev_height)
        # Map the road trapezoid to ~1 lane width centered in BEV
        half_lane_frac = 0.5 * (self.cfg.lane_width_m / self.cfg.bev_meters_x)
        left_x = (0.5 - half_lane_frac) * bw
        right_x = (0.5 + half_lane_frac) * bw
        dst_pts = np.array(
            [
                [left_x, 0.0],
                [right_x, 0.0],
                [right_x, bh - 1.0],
                [left_x, bh - 1.0],
            ],
            dtype=np.float32,
        )

        self._M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        self._M_inv = cv2.getPerspectiveTransform(dst_pts, src_pts)
        self._cached_shape = (img_h, img_w)
        self._corridor_cache = None
        self._fast_iso_cache = None

    def _mask_ego_hood(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Mask out the ego vehicle hood in bottom-center of chase camera views."""
        if not self.cfg.mask_ego_hood:
            return bgr_frame
        h, w = bgr_frame.shape[:2]
        masked = bgr_frame.copy()
        hood_pts = np.array(
            [
                [int(0.14 * w), h],
                [int(0.27 * w), int(0.74 * h)],
                [int(0.73 * w), int(0.74 * h)],
                [int(0.86 * w), h],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(masked, [hood_pts], (35, 35, 35))
        return masked

    def _extract_lane_and_yellow_masks(
        self, bgr_frame: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create shadow-robust binary lane and yellow-centerline masks."""
        h, w = bgr_frame.shape[:2]
        if self.cfg.enable_corridor_fallback:
            # Webots white-on-asphalt path: restrict below horizon to reject sky/mountains and speckle logos
            horizon_y = max(0, int((self.cfg.ipm_src_norm[0][1] - 0.015) * h))
            roi = bgr_frame[horizon_y:, :]
            rh, rw = roi.shape[:2]
            b_ch, g_ch, r_ch = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
            c_max = cv2.max(cv2.max(b_ch, g_ch), r_ch)
            c_min = cv2.min(cv2.min(b_ch, g_ch), r_ch)
            chroma = cv2.subtract(c_max, c_min)
            gray = cv2.addWeighted(c_max, 0.5, c_min, 0.5, 0)

            gray_cap = cv2.min(gray, 165)
            g_ds = cv2.resize(
                gray_cap,
                (max(16, rw // 2), max(16, rh // 2)),
                interpolation=cv2.INTER_AREA,
            )
            bg_h = cv2.blur(g_ds, (41, 3))
            bg_v = cv2.blur(g_ds, (3, 41))
            bg_l = cv2.resize(
                cv2.min(bg_h, bg_v), (rw, rh), interpolation=cv2.INTER_LINEAR
            )

            contrast = cv2.subtract(gray, bg_l)
            roi_mask = (
                (
                    ((gray >= 135) & (chroma <= 45) & (contrast >= 42))
                    | ((gray >= 195) & (chroma <= 42))
                )
                & (bg_l < 115)
            ).astype(np.uint8) * 255
            roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, self._open_kernel)

            mask = np.zeros((h, w), dtype=np.uint8)
            mask[horizon_y:, :] = roi_mask
            yellow_mask = np.zeros((h, w), dtype=np.uint8)
            self._last_gray_roi = (horizon_y, gray)
            return mask, yellow_mask

        hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)
        hls = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HLS)
        gray = hls[:, :, 1]

        # Dual-orientation road-darkness context preserves wide/horizontal curves while rejecting bright gravel
        gray_cap = np.minimum(gray, 165)
        bg_h = cv2.blur(gray_cap, (81, 7))
        bg_v = cv2.blur(gray_cap, (7, 81))
        bg_l = np.minimum(bg_h, bg_v)
        dark_road_ctx = (bg_l < 115).astype(np.uint8) * 255

        # Yellow markings: hue 14-38, decent saturation & value
        yellow_mask = cv2.inRange(hsv, np.array([14, 75, 80]), np.array([38, 255, 255]))

        # White markings: high lightness, low saturation inside dark-asphalt context
        white_raw = cv2.inRange(hls, np.array([0, 175, 0]), np.array([180, 255, 90]))
        white_mask = cv2.bitwise_and(white_raw, dark_road_ctx)

        # Morphological Top-Hat isolates thin bright lane lines even under shadows
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, self._tophat_kernel)
        _, tophat_bin = cv2.threshold(tophat, 32, 255, cv2.THRESH_BINARY)
        tophat_bin = cv2.bitwise_and(tophat_bin, dark_road_ctx)

        # Isotropic Sobel gradient magnitude with absolute threshold (never normalized by max)
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        sobel_bin = (np.hypot(sobel_x, sobel_y) >= 55.0).astype(np.uint8) * 255
        sobel_bin = cv2.bitwise_and(sobel_bin, dark_road_ctx)

        color_mask = cv2.bitwise_or(white_mask, yellow_mask)
        combined = cv2.bitwise_or(
            cv2.bitwise_and(color_mask, cv2.bitwise_or(tophat_bin, sobel_bin)),
            cv2.bitwise_and(tophat_bin, sobel_bin),
        )
        strong_color = cv2.bitwise_or(
            cv2.bitwise_and(
                cv2.inRange(hls, np.array([0, 200, 0]), np.array([180, 255, 65])),
                dark_road_ctx,
            ),
            cv2.inRange(hsv, np.array([15, 110, 110]), np.array([36, 255, 255])),
        )
        mask = cv2.bitwise_or(combined, strong_color)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._open_kernel)

        # Zero out ego hood AFTER filtering so hood border creates zero synthetic edges
        if self.cfg.mask_ego_hood:
            hood_pts = np.array(
                [
                    [int(0.12 * w), h],
                    [int(0.25 * w), int(0.73 * h)],
                    [int(0.75 * w), int(0.73 * h)],
                    [int(0.88 * w), h],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [hood_pts], 0)
            cv2.fillPoly(yellow_mask, [hood_pts], 0)

        return mask, yellow_mask

    def _extract_lane_mask(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Create a shadow-robust binary mask of white and yellow lane markings."""
        mask, _ = self._extract_lane_and_yellow_masks(bgr_frame)
        return mask

    def _poly_yellow_hits(
        self, poly: Optional[np.ndarray], yellow_bev: Optional[np.ndarray]
    ) -> int:
        """Count sample rows along poly that land on yellow centerline pixels."""
        if poly is None or yellow_bev is None:
            return 0
        ys_chk = np.linspace(
            self.cfg.bev_height * 0.25, self.cfg.bev_height * 0.90, 20
        ).astype(int)
        xs_chk = np.clip(
            np.polyval(poly, ys_chk).astype(int), 0, self.cfg.bev_width - 1
        )
        return sum(
            1
            for y_i, x_i in zip(ys_chk, xs_chk)
            if np.any(yellow_bev[max(0, y_i - 2) : y_i + 3, max(0, x_i - 8) : x_i + 9] > 0)
        )

    def _fit_poly_safe(
        self, ys: np.ndarray, xs: np.ndarray, bh: int
    ) -> Optional[np.ndarray]:
        """Fit degree-2 polynomial when vertical span is adequate; otherwise degree-1."""
        if len(ys) < self.cfg.min_lane_pixels:
            return None
        y_span = float(np.max(ys) - np.min(ys))
        if y_span < 0.25 * float(bh):
            return None
        if y_span < self.cfg.min_poly_y_span_frac * float(bh):
            slope, intercept = np.polyfit(ys, xs, 1)
            return np.array([0.0, float(slope), float(intercept)], dtype=np.float64)
        poly = np.polyfit(ys, xs, 2)
        cap = float(self.cfg.max_poly_quad_coeff)
        if abs(poly[0]) > cap:
            a_clip = float(np.clip(poly[0], -cap, cap))
            b_lin, c_lin = np.polyfit(ys, xs - a_clip * (ys ** 2), 1)
            poly = np.array([a_clip, float(b_lin), float(c_lin)], dtype=np.float64)
        return poly

    def _is_jump_outlier(
        self, new_poly: Optional[np.ndarray], prior_poly: Optional[np.ndarray]
    ) -> bool:
        """Reject single-frame outlier fits that jump abruptly from the prior."""
        if new_poly is None or prior_poly is None:
            return False
        y_bot = float(self.cfg.bev_height - 1)
        y_mid = 0.5 * float(self.cfg.bev_height)
        d_bot = abs(float(np.polyval(new_poly, y_bot) - np.polyval(prior_poly, y_bot)))
        d_mid = abs(float(np.polyval(new_poly, y_mid) - np.polyval(prior_poly, y_mid)))
        return d_bot > self.cfg.max_poly_jump_px or d_mid > self.cfg.max_poly_jump_px

    def _find_band_peaks(
        self,
        bev_mask: np.ndarray,
        y_lo: int,
        y_hi: int,
        min_sep_px: float,
        min_val: float = 4.0,
    ) -> list:
        """Find separated column histogram peaks inside horizontal band [y_lo, y_hi)."""
        hist = np.sum(bev_mask[y_lo:y_hi, :] > 0, axis=0)
        kernel = np.ones(7, dtype=np.float64) / 7.0
        sm = np.convolve(hist.astype(np.float64), kernel, mode="same")
        peaks = []
        work = sm.copy()
        sep = max(1, int(min_sep_px))
        while True:
            idx = int(np.argmax(work))
            if work[idx] < min_val:
                break
            peaks.append((idx, float(work[idx])))
            lo = max(0, idx - sep)
            hi = min(len(work), idx + sep + 1)
            work[lo:hi] = 0.0
        peaks.sort(key=lambda p: p[0])
        return peaks

    def _trace_line_bidirectional(
        self,
        nonzero_y: np.ndarray,
        nonzero_x: np.ndarray,
        x_seed: float,
        y_seed_row: int,
        bh: int,
    ) -> Tuple[Optional[np.ndarray], Optional[Tuple[np.ndarray, np.ndarray]]]:
        """Trace a curved lane boundary both upward and downward using momentum."""
        n_win = self.cfg.n_sliding_windows
        win_h = bh // n_win
        margin = self.cfg.window_margin_px
        minpix = self.cfg.min_pixels_recenter
        seed_w = max(0, min(n_win - 1, (bh - 1 - y_seed_row) // max(1, win_h)))

        def _walk(start_w: int, step: int, init_x: float) -> Tuple[list, int]:
            x_curr = float(init_x)
            dx_vel = 0.0
            inds_list = []
            active = 0
            w_idx = start_w
            while 0 <= w_idx < n_win:
                y_low = bh - (w_idx + 1) * win_h
                y_high = bh - w_idx * win_h
                x_pred = x_curr + dx_vel
                good = (
                    (nonzero_y >= y_low)
                    & (nonzero_y < y_high)
                    & (nonzero_x >= x_pred - margin)
                    & (nonzero_x < x_pred + margin)
                ).nonzero()[0]
                if len(good) >= minpix:
                    new_x = float(np.mean(nonzero_x[good]))
                    if active > 0:
                        dx_vel = 0.6 * (new_x - x_curr) + 0.4 * dx_vel
                        dx_vel = float(np.clip(dx_vel, -margin * 1.6, margin * 1.6))
                    x_curr = new_x
                    inds_list.append(good)
                    active += 1
                else:
                    x_curr = x_pred
                    dx_vel *= 0.85
                w_idx += step
            return inds_list, active

        up_inds, up_act = _walk(seed_w, 1, float(x_seed))
        dn_inds, dn_act = _walk(seed_w - 1, -1, float(x_seed)) if seed_w > 0 else ([], 0)
        all_lists = up_inds + dn_inds
        total_act = up_act + dn_act
        if not all_lists or total_act < 3:
            return None, None

        inds = np.concatenate(all_lists)
        ys, xs = nonzero_y[inds], nonzero_x[inds]
        poly = self._fit_poly_safe(ys, xs, bh)
        if poly is None:
            return None, None
        return poly, (ys, xs)

    def _fit_sliding_windows(
        self,
        bev_mask: np.ndarray,
        yellow_bev_mask: Optional[np.ndarray] = None,
        allow_left_of_yellow: bool = False,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Band-sliced peak search + bidirectional momentum tracing + yellow-aware pairing."""
        bh, bw = bev_mask.shape
        nonzero_y, nonzero_x = bev_mask.nonzero()
        if len(nonzero_x) < self.cfg.min_lane_pixels:
            return None, None

        lane_w_px = self.cfg.expected_lane_width_px
        candidates = []  # (poly, xm, y_ratio, n_pts, xb)

        bands = (
            (int(bh * 0.70), bh),
            (int(bh * 0.42), int(bh * 0.70)),
        )
        for y_lo, y_hi in bands:
            y_seed = (y_lo + y_hi) // 2
            peaks = self._find_band_peaks(
                bev_mask, y_lo, y_hi, min_sep_px=0.50 * lane_w_px, min_val=4.0
            )
            for px, _ in peaks:
                poly, pts = self._trace_line_bidirectional(
                    nonzero_y, nonzero_x, float(px), y_seed, bh
                )
                if poly is None or pts is None:
                    continue
                ys, xs = pts
                xm = float(np.polyval(poly, bh * 0.55))
                xb = float(np.polyval(poly, bh * 0.85))
                if any(
                    abs(xm - c[1]) < 0.45 * lane_w_px and abs(xb - c[4]) < 0.45 * lane_w_px
                    for c in candidates
                ):
                    continue
                y_ratio = (
                    float(np.mean(yellow_bev_mask[ys, xs] > 0))
                    if yellow_bev_mask is not None
                    else 0.0
                )
                candidates.append((poly, xm, y_ratio, len(ys), xb))

        if not candidates:
            return None, None

        candidates.sort(key=lambda c: c[1])

        min_w = 0.50 * lane_w_px
        max_w = 1.85 * lane_w_px
        prior_ctr_b: Optional[float] = None
        if self._left_poly_ema is not None and self._right_poly_ema is not None:
            prior_ctr_b = 0.5 * (
                float(np.polyval(self._left_poly_ema, bh * 0.85))
                + float(np.polyval(self._right_poly_ema, bh * 0.85))
            )

        enforce_right = self.cfg.prefer_right_of_yellow and not allow_left_of_yellow
        best_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
        best_cost = float("inf")
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                pl, xml, yrl, _, xbl = candidates[i]
                pr, xmr, yrr, _, xbr = candidates[j]
                wm = xmr - xml
                wb = xbr - xbl
                if not ((min_w <= wm <= max_w) and (min_w <= wb <= max_w)):
                    continue
                if enforce_right and yrr >= 0.35 and yrl < 0.30:
                    continue
                ctr_m = 0.5 * (xml + xmr)
                ctr_b = 0.5 * (xbl + xbr)
                cost = (
                    abs(ctr_b - 0.5 * bw)
                    + 0.4 * abs(ctr_m - 0.5 * bw)
                    + 0.3 * abs(wm - lane_w_px)
                )
                if prior_ctr_b is not None:
                    cost += 0.6 * abs(ctr_b - prior_ctr_b)
                if enforce_right and yrl >= 0.35 and yrr < 0.30:
                    cost -= 25.0
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (pl, pr)

        if best_pair is not None:
            return best_pair

        if enforce_right:
            yellow_cands = [c for c in candidates if c[2] >= 0.35]
            if yellow_cands:
                best_y = min(yellow_cands, key=lambda c: abs(c[4] - 0.5 * bw))
                return best_y[0], None

        best_c = min(candidates, key=lambda c: abs(c[4] - 0.5 * bw))
        poly, _, _, _, xb = best_c
        if xb < 0.5 * bw:
            return poly, None
        return None, poly

    def _fit_around_prior(
        self,
        bev_mask: np.ndarray,
        left_prior: np.ndarray,
        right_prior: np.ndarray,
        yellow_bev_mask: Optional[np.ndarray] = None,
        allow_left_of_yellow: bool = False,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Fast margin search around previous frame polynomials with yellow & RMSE guards."""
        bh = bev_mask.shape[0]
        margin = int(self.cfg.window_margin_px * 0.90)

        left_mask = (
            yellow_bev_mask
            if (
                self._left_is_yellow
                and yellow_bev_mask is not None
                and self.cfg.prefer_right_of_yellow
                and not allow_left_of_yellow
            )
            else bev_mask
        )
        ly, lx = left_mask.nonzero()
        ry, rx = bev_mask.nonzero()

        left_inds = np.abs(lx - np.polyval(left_prior, ly)) < margin
        right_inds = np.abs(rx - np.polyval(right_prior, ry)) < margin

        l_ys, l_xs = ly[left_inds], lx[left_inds]
        r_ys, r_xs = ry[right_inds], rx[right_inds]

        left_poly = self._fit_poly_safe(l_ys, l_xs, bh)
        right_poly = self._fit_poly_safe(r_ys, r_xs, bh)

        if left_poly is not None:
            rmse_l = float(np.sqrt(np.mean((l_xs - np.polyval(left_poly, l_ys)) ** 2)))
            if rmse_l > self.cfg.max_prior_fit_rmse_px:
                left_poly = None
        if right_poly is not None:
            rmse_r = float(np.sqrt(np.mean((r_xs - np.polyval(right_poly, r_ys)) ** 2)))
            if rmse_r > self.cfg.max_prior_fit_rmse_px:
                right_poly = None

        return left_poly, right_poly

    def _smooth_poly(
        self,
        new_poly: Optional[np.ndarray],
        ema_poly: Optional[np.ndarray],
        alpha: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        if new_poly is None:
            return ema_poly
        if ema_poly is None:
            return new_poly.copy()
        a = self.cfg.poly_ema_alpha if alpha is None else float(alpha)
        return a * new_poly + (1.0 - a) * ema_poly

    def _bev_px_to_vehicle_poly(self, center_poly_px: np.ndarray) -> np.ndarray:
        """Convert BEV pixel poly x_px(y_px) to vehicle meters y_lat(x_fwd).

        Vehicle frame: +x_fwd forward (bev_x_offset_m at bottom of BEV, 0.0 by default),
        +y_lat left (center of BEV = 0).
        """
        bh = float(self.cfg.bev_height)
        bw = float(self.cfg.bev_width)
        m_y = self.cfg.meters_per_pixel_y
        m_x = self.cfg.meters_per_pixel_x

        y_px_samples = np.linspace(0.0, bh - 1.0, 25)
        x_px_samples = np.polyval(center_poly_px, y_px_samples)

        x_fwd_m = float(self.cfg.bev_x_offset_m) + (bh - 1.0 - y_px_samples) * m_y
        y_lat_m = (0.5 * bw - x_px_samples) * m_x  # +left, -right
        return np.polyfit(x_fwd_m, y_lat_m, 2)

    def _ensure_corridor_grid(self, img_h: int, img_w: int) -> None:
        """Precompute BEV FOV boundary masks and isotropic metric grid (0.10 m/px)."""
        if self._corridor_cache is not None and self._fast_iso_cache is not None:
            return
        bh, bw = self.cfg.bev_height, self.cfg.bev_width
        ones = np.full((img_h, img_w), 255, dtype=np.uint8)
        fov_u8 = (cv2.warpPerspective(ones, self._M, (bw, bh)) > 128).astype(np.uint8)
        fov_eroded = cv2.erode(fov_u8, np.ones((15, 15), np.uint8))
        fov_side_edge = (fov_u8 > 0) & (fov_eroded == 0)
        fov_side_edge[:12, :] = False
        fov_side_edge[-12:, :] = False
        fov_bot_edge = np.zeros_like(fov_side_edge)
        fov_bot_edge[-12:, :] = fov_u8[-12:, :] > 0

        res_m = 0.10
        iso_h = max(32, int(round(self.cfg.bev_meters_y / res_m)))
        iso_w = max(32, int(round(self.cfg.bev_meters_x / res_m)))
        fov_top_edge = np.zeros_like(fov_side_edge)
        fov_top_edge[:12, :] = fov_u8[:12, :] > 0
        fov_iso_raw = cv2.resize(fov_u8, (iso_w, iso_h), interpolation=cv2.INTER_NEAREST) > 0
        fov_iso = cv2.erode(fov_iso_raw.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        fov_iso[-3:, :] = fov_iso_raw[-3:, :]
        yy, xx = np.meshgrid(
            np.arange(iso_h, dtype=np.float32),
            np.arange(iso_w, dtype=np.float32),
            indexing="ij",
        )
        x_m = float(self.cfg.bev_x_offset_m) + (iso_h - 1.0 - yy) * (
            self.cfg.bev_meters_y / float(iso_h - 1)
        )
        y_m = (0.5 * (iso_w - 1.0) - xx) * (self.cfg.bev_meters_x / float(iso_w - 1))
        r_m = np.hypot(x_m, y_m).astype(np.float32)

        # Precompute direct camera->isotropic homography & polar tables
        scale_m = np.array(
            [
                [float(iso_w) / float(bw), 0.0, 0.0],
                [0.0, float(iso_h) / float(bh), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        M_iso = scale_m @ self._M
        fov_u8_iso = (cv2.warpPerspective(ones, M_iso, (iso_w, iso_h)) > 128).astype(np.uint8)
        fov_er_iso = cv2.erode(fov_u8_iso, np.ones((7, 7), np.uint8))
        fov_side_iso = (fov_u8_iso > 0) & (fov_er_iso == 0)
        fov_side_iso[:4, :] = False
        fov_side_iso[-4:, :] = False
        fov_bot_iso = np.zeros_like(fov_side_iso)
        fov_bot_iso[-4:, :] = fov_u8_iso[-4:, :] > 0
        th = np.arctan2(y_m, x_m).astype(np.float32)
        n_bins = 180
        th_min, th_step = -1.35, 2.70 / n_bins
        t_bin = np.clip(((th - th_min) / th_step).astype(np.int32), 0, n_bins - 1)
        self._fast_iso_cache = (M_iso, fov_side_iso, fov_bot_iso, th, t_bin, n_bins)

        self._corridor_cache = (
            fov_u8,
            fov_side_edge,
            fov_bot_edge,
            fov_top_edge,
            iso_w,
            iso_h,
            fov_iso,
            x_m,
            y_m,
            r_m,
        )

    @staticmethod
    def _pick_ego_corridor(
        f_lbl: np.ndarray,
        f_stats: np.ndarray,
        sol_exact_iso: np.ndarray,
        x_m: np.ndarray,
        y_m: np.ndarray,
        iso_h: int,
        r_m: Optional[np.ndarray] = None,
        th: Optional[np.ndarray] = None,
        t_bin: Optional[np.ndarray] = None,
        n_bins: int = 180,
    ) -> Tuple[int, list]:
        """Select the ego-side free-space component enforcing local wall half-planes and polar shadows."""
        if r_m is None:
            r_m = np.hypot(x_m, y_m)
        if th is None or t_bin is None:
            th = np.arctan2(y_m, x_m)
            th_min, th_step = -1.35, 2.70 / n_bins
            t_bin = np.clip(((th - th_min) / th_step).astype(np.int32), 0, n_bins - 1)

        n_sw, sw_lbl, sw_stats, _ = cv2.connectedComponentsWithStats(
            sol_exact_iso, connectivity=8
        )
        halfplanes = []
        all_walls_hp = []
        for sw_id in range(1, n_sw):
            if int(sw_stats[sw_id, cv2.CC_STAT_AREA]) < 8:
                continue
            sx0 = int(sw_stats[sw_id, cv2.CC_STAT_LEFT])
            sy0 = int(sw_stats[sw_id, cv2.CC_STAT_TOP])
            sw_w = int(sw_stats[sw_id, cv2.CC_STAT_WIDTH])
            sw_h = int(sw_stats[sw_id, cv2.CC_STAT_HEIGHT])
            ys_l, xs_l = np.where(sw_lbl[sy0 : sy0 + sw_h, sx0 : sx0 + sw_w] == sw_id)
            ys_n, xs_n = ys_l + sy0, xs_l + sx0
            r_max_w = int(np.max(ys_n))
            sel_w = ys_n >= r_max_w - 16
            if int(np.count_nonzero(sel_w)) < 6:
                continue
            pts = np.column_stack(
                [x_m[ys_n[sel_w], xs_n[sel_w]], y_m[ys_n[sel_w], xs_n[sel_w]]]
            ).astype(np.float32)
            vx, vy, x0, y0 = [float(v) for v in cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()]
            nx, ny = -vy, vx
            sd_ego = nx * (-x0) + ny * (-y0)
            if abs(sd_ego) < 0.25:
                continue
            if sd_ego < 0.0:
                nx, ny, sd_ego = -nx, -ny, -sd_ego
            r_min_w = float(np.min(r_m[ys_n[sel_w], xs_n[sel_w]]))
            all_walls_hp.append((nx, ny, x0, y0, sd_ego, r_min_w))
            th_w = th[ys_n, xs_n]
            th_span = float(np.max(th_w) - np.min(th_w))
            if r_max_w >= iso_h - 10 and len(ys_n) >= 24 and th_span >= 0.14:
                r_w_min = np.full(n_bins, 999.0, dtype=np.float32)
                np.minimum.at(r_w_min, t_bin[ys_n, xs_n], r_m[ys_n, xs_n])
                r_w_min = np.minimum(r_w_min, np.minimum(np.roll(r_w_min, 1), np.roll(r_w_min, -1)))
                r_w_min[0] = min(r_w_min[0], r_w_min[1])
                r_w_min[-1] = min(r_w_min[-1], r_w_min[-2])
                halfplanes.append((nx, ny, x0, y0, r_w_min))
        all_walls_hp.sort(key=lambda h: h[5])

        cands = []
        for depth in (6, 16):
            bot_band = f_lbl[iso_h - depth : iso_h, :]
            cands = [
                int(v)
                for v in np.unique(bot_band)
                if v > 0 and int(f_stats[int(v), cv2.CC_STAT_AREA]) >= 6
            ]
            if cands:
                break
        if not cands:
            return 0, all_walls_hp

        best_cid = 0
        best_score = -1e9
        for cid in cands:
            cx0 = int(f_stats[cid, cv2.CC_STAT_LEFT])
            cy0 = int(f_stats[cid, cv2.CC_STAT_TOP])
            cw_c = int(f_stats[cid, cv2.CC_STAT_WIDTH])
            ch_c = int(f_stats[cid, cv2.CC_STAT_HEIGHT])
            ys_l, xs_l = np.where(f_lbl[cy0 : cy0 + ch_c, cx0 : cx0 + cw_c] == cid)
            ys_c, xs_c = ys_l + cy0, xs_l + cx0
            if len(ys_c) == 0:
                continue
            r_max_c = int(np.max(ys_c))
            sel_loc = ys_c >= r_max_c - 14
            xc_pts, yc_pts = x_m[ys_c[sel_loc], xs_c[sel_loc]], y_m[ys_c[sel_loc], xs_c[sel_loc]]
            violated = False
            for nx, ny, x0, y0, r_w_min in halfplanes:
                if float(np.median(nx * (xc_pts - x0) + ny * (yc_pts - y0))) < -0.15:
                    rc = r_m[ys_c, xs_c]
                    occ = rc > (r_w_min[t_bin[ys_c, xs_c]] + 0.15)
                    near = rc <= 10.5
                    occ_near = float(np.mean(occ[near])) if np.any(near) else float(np.mean(occ))
                    if occ_near >= 0.25 or float(np.mean(occ)) >= 0.35:
                        violated = True
                        break
            if violated:
                continue
            sel_bot = ys_c >= r_max_c - 3
            min_r = float(np.min(r_m[ys_c[sel_bot], xs_c[sel_bot]]))
            if -min_r > best_score:
                best_score = -min_r
                best_cid = cid
        return best_cid, all_walls_hp

    @staticmethod
    def _split_corridor_walls(
        corridor: np.ndarray,
        geo: np.ndarray,
        sol_wall: np.ndarray,
        sol_exact_iso: np.ndarray,
        x_m: np.ndarray,
        y_m: np.ndarray,
        iso_h: int,
        iso_w: int,
    ) -> Optional[Tuple[bool, bool, np.ndarray, np.ndarray, list, list]]:
        """Topologically split corridor boundary into left and right solid walls."""
        contours, _ = cv2.findContours(corridor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        cnt = max(contours, key=cv2.contourArea)[:, 0, :]
        xc, yc = cnt[:, 0].astype(np.float64), cnt[:, 1].astype(np.float64)
        if np.sum(xc * np.roll(yc, -1) - np.roll(xc, -1) * yc) < 0.0:
            cnt = cnt[::-1]

        n_pts = len(cnt)
        g_cnt = geo[cnt[:, 1], cnt[:, 0]]
        sol_adj = cv2.dilate(sol_wall.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        is_sol = sol_adj[cnt[:, 1], cnt[:, 0]]

        e_idxs = np.where(g_cnt == 0)[0]
        e_idx = (
            int(e_idxs[int(np.argmin(np.abs(cnt[e_idxs, 0] - np.mean(cnt[e_idxs, 0]))))])
            if len(e_idxs)
            else int(np.argmin(g_cnt))
        )
        max_g = int(np.max(g_cnt))
        if max_g <= 0:
            return None
        xcands = np.where((g_cnt >= max(1, max_g - 2)) & (~is_sol))[0]
        if len(xcands) == 0:
            xcands = np.where(g_cnt >= max(1, max_g - 2))[0]
        if len(xcands) == 0:
            return None
        x_idx = int(xcands[len(xcands) // 2])

        def _collect_wall(start_i: int, stop_i: int) -> Tuple[np.ndarray, list]:
            w_cnt = np.zeros((iso_h, iso_w), np.uint8)
            pts_ord = []
            idx = start_i
            while idx != stop_i:
                if is_sol[idx]:
                    col, row = int(cnt[idx, 0]), int(cnt[idx, 1])
                    w_cnt[row, col] = 255
                    pts_ord.append((float(x_m[row, col]), float(y_m[row, col])))
                idx = (idx + 1) % n_pts
            return w_cnt, pts_ord

        wall_L_cnt, pts_L_ord = _collect_wall(e_idx, x_idx)
        wall_R_cnt, pts_R_ord = _collect_wall(x_idx, e_idx)

        k_snap = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

        def _snap_wall(w_cnt: np.ndarray) -> Tuple[bool, np.ndarray]:
            if int(np.count_nonzero(w_cnt)) < 8:
                return False, np.zeros((iso_h, iso_w), dtype=bool)
            snapped = (sol_exact_iso > 0) & (cv2.dilate(w_cnt, k_snap) > 0)
            if not np.any(snapped):
                snapped = w_cnt > 0
            return int(np.count_nonzero(snapped)) >= 6, snapped

        has_L, wall_L = _snap_wall(wall_L_cnt)
        has_R, wall_R = _snap_wall(wall_R_cnt)
        return has_L, has_R, wall_L, wall_R, pts_L_ord, pts_R_ord

    @staticmethod
    def _clean_bev_mask(bev_mask: np.ndarray) -> np.ndarray:
        """Remove tiny BEV speckles and wide/compact off-track logo blobs."""
        n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(bev_mask, connectivity=8)
        if n_cc <= 1:
            return bev_mask
        cleaned = np.zeros_like(bev_mask)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        for i in range(1, n_cc):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 25:
                continue
            x, y = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
            bw_c, bh_c = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
            sub = lbl[y : y + bh_c, x : x + bw_c] == i
            if bw_c > 18 and bh_c > 18 and area >= 180:
                sub_u8 = sub.astype(np.uint8) * 255
                pad = cv2.copyMakeBorder(sub_u8, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=0)
                closed = cv2.morphologyEx(pad, cv2.MORPH_CLOSE, k_close)
                if float(np.max(cv2.distanceTransform(closed, cv2.DIST_L2, 3))) > 9.5:
                    continue
            cleaned[y : y + bh_c, x : x + bw_c][sub] = 255
        return cleaned

    def _clean_iso_mask(self, iso_mask: np.ndarray) -> np.ndarray:
        """Remove tiny speckles (<4 px) and dense compact off-track logos on 0.10m/px grid."""
        n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(iso_mask, connectivity=8)
        if n_cc <= 1:
            return iso_mask
        cleaned = np.zeros_like(iso_mask)
        for i in range(1, n_cc):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 4:
                continue
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            bw_c = int(stats[i, cv2.CC_STAT_WIDTH])
            bh_c = int(stats[i, cv2.CC_STAT_HEIGHT])
            sub = lbl[y : y + bh_c, x : x + bw_c] == i
            if bw_c > 8 and bh_c > 8 and area >= 36:
                sub_u8 = sub.astype(np.uint8) * 255
                pad = cv2.copyMakeBorder(sub_u8, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=0)
                closed = cv2.morphologyEx(pad, cv2.MORPH_CLOSE, self._k_close7)
                if float(np.max(cv2.distanceTransform(closed, cv2.DIST_L2, 3))) > 4.3:
                    continue
            cleaned[y : y + bh_c, x : x + bw_c][sub] = 255
        return cleaned

    @staticmethod
    def _extend_wall_to_bottom(
        wall_mask: np.ndarray, fov_iso: np.ndarray, iso_h: int, iso_w: int
    ) -> np.ndarray:
        """Extend a FOV-clipped side border smoothly to the bottom row along its tangent."""
        ys, xs = np.where(wall_mask)
        if len(ys) < 10:
            return wall_mask
        r_max = int(np.max(ys))
        if r_max >= iso_h - 2:
            return wall_mask
        bx_mean = int(round(float(np.mean(xs[ys >= r_max - 2]))))
        patch = fov_iso[
            max(0, r_max - 3) : min(iso_h, r_max + 4),
            max(0, bx_mean - 6) : min(iso_w, bx_mean + 7),
        ]
        if np.all(patch):
            return wall_mask
        sel = ys >= r_max - 16
        if int(np.count_nonzero(sel)) < 6:
            return wall_mask
        pts_px = np.column_stack([xs[sel], ys[sel]]).astype(np.float32)
        vx, vy, x0, y0 = [
            float(v) for v in cv2.fitLine(pts_px, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        ]
        if abs(vy) < 0.45:
            return wall_mask
        if vy < 0.0:
            vx, vy = -vx, -vy
        out = wall_mask.astype(np.uint8) * 255
        p_start = (int(round(x0 + (r_max - y0) * (vx / vy))), r_max)
        r_end = iso_h - 1
        c_end = int(round(x0 + (r_end - y0) * (vx / vy)))
        if -40 <= c_end < iso_w + 40:
            cv2.line(out, p_start, (c_end, r_end), 255, thickness=1)
        return out > 0

    @staticmethod
    def _resample_smooth_polyline(pts: list, step_m: float = 0.45) -> np.ndarray:
        """Resample 2D metric polyline evenly by arc length and smooth gently."""
        if len(pts) < 3:
            return np.array(pts, dtype=np.float32)
        arr = np.array(pts, dtype=np.float32)
        seg = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
        s = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(s[-1])
        if total < step_m * 1.5:
            return arr
        n_out = max(4, int(round(total / step_m)) + 1)
        s_new = np.linspace(0.0, total, n_out)
        xr = np.interp(s_new, s, arr[:, 0])
        yr = np.interp(s_new, s, arr[:, 1])
        if len(xr) >= 5:
            k5 = np.array([0.10, 0.22, 0.36, 0.22, 0.10], dtype=np.float32)
            for _ in range(2):
                xr = np.convolve(np.pad(xr, 2, mode="edge"), k5, mode="valid")
                yr = np.convolve(np.pad(yr, 2, mode="edge"), k5, mode="valid")
        return np.column_stack([xr, yr]).astype(np.float32)

    def _build_right_lane_result(
        self,
        k_use: float,
        k_spd: float,
        bev_mask: np.ndarray,
        rl_u8: Optional[np.ndarray],
        s_lat: Optional[np.ndarray],
        corridor: Optional[np.ndarray],
        lane_shift: float,
        s_hi: float,
        q_draw_m: np.ndarray,
        target_lane_offset_m: float,
        t0: float,
        yp: float = 0.0,
        xp: float = 6.0,
        k_geom: float = 0.0,
        dth_signed: float = 0.0,
        e_true: Optional[float] = None,
    ) -> LaneDetectionResult:
        """Build metric arc result and anti-aliased sub-pixel 2D BEV HUD mask/centerline."""
        s_fit = np.linspace(0.0, 10.0, 24)
        if abs(k_use) < 1e-4:
            xf, yf = s_fit, np.zeros_like(s_fit)
        else:
            radius = 1.0 / k_use
            theta = np.clip(s_fit * k_use, -1.25, 1.25)
            xf = radius * np.sin(theta)
            yf = radius * (1.0 - np.cos(theta))
        poly_m = np.polyfit(xf, yf, 2)
        a_m, b_m, c_m = poly_m
        e_arc = float(a_m * 2.25 + b_m * 1.5 + c_m) + float(target_lane_offset_m)
        lat_err_out = e_arc if e_true is None else float(e_true)

        alpha_p = 0.50 if k_spd > self._corridor_k_prev_ema else 0.25
        self._corridor_k_prev_ema = alpha_p * float(k_spd) + (1.0 - alpha_p) * self._corridor_k_prev_ema

        if abs(dth_signed) >= 0.25 and k_geom > abs(k_use):
            if dth_signed < -0.20:
                sign_use = -1.0
            elif dth_signed > 0.20:
                sign_use = 1.0
            else:
                sign_use = -1.0 if (yp < -0.05 or k_use < -0.01) else (+1.0 if (yp > 0.05 or k_use > 0.01) else math.copysign(1.0, dth_signed))
            k_disp_raw = math.copysign(min(0.22, k_geom), sign_use)
        else:
            k_disp_raw = k_use
        self._corridor_k_disp_ema = (
            float(k_disp_raw)
            if self._corridor_k_disp_ema is None
            else (0.55 * float(k_disp_raw) + 0.45 * self._corridor_k_disp_ema)
        )

        lane_mask_bev: Optional[np.ndarray] = None
        if (
            rl_u8 is not None
            and s_lat is not None
            and corridor is not None
            and np.any(rl_u8)
        ):
            # Render soft anti-aliased mask at isotropic metric resolution and clip EMA to current corridor
            rl_gate = cv2.dilate(rl_u8, self._k_geo5) > 0
            corr_f = corridor.astype(np.float32)
            mask_iso = (
                np.clip((s_lat - (lane_shift + 0.05)) / 0.22, 0.0, 1.0)
                * np.clip((s_hi - s_lat) / 0.22, 0.0, 1.0)
                * corr_f
                * rl_gate.astype(np.float32)
            )
            mask_iso = cv2.GaussianBlur(mask_iso, (5, 5), 0)
            a_m_ema = 0.85 if abs(k_use) > 0.08 else 0.65
            if self._rl_mask_ema is None or self._rl_mask_ema.shape != mask_iso.shape:
                self._rl_mask_ema = mask_iso.copy()
            else:
                self._rl_mask_ema = (
                    a_m_ema * mask_iso + (1.0 - a_m_ema) * self._rl_mask_ema
                ) * corr_f
            mask_u8_iso = np.clip(self._rl_mask_ema * 255.0, 0.0, 255.0).astype(np.uint8)
            lane_mask_bev = cv2.resize(
                mask_u8_iso,
                (self.cfg.bev_width, self.cfg.bev_height),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            self._rl_mask_ema = None

        lane_center_bev: Optional[np.ndarray] = None
        if q_draw_m is not None and len(q_draw_m) >= 2:
            q_vis = q_draw_m[q_draw_m[:, 0] >= float(self.cfg.bev_x_offset_m) + 0.1]
            if len(q_vis) >= 2:
                q_bx = 0.5 * (self.cfg.bev_width - 1.0) - (
                    q_vis[:, 1] / self.cfg.meters_per_pixel_x
                )
                q_by = (self.cfg.bev_height - 1.0) - (
                    (q_vis[:, 0] - float(self.cfg.bev_x_offset_m)) / self.cfg.meters_per_pixel_y
                )
                lane_center_bev = np.column_stack([q_bx, q_by]).astype(np.float32)

        return LaneDetectionResult(
            confidence=0.90,
            lat_err_m=lat_err_out,
            lookahead_lat_err_m=float(yp) + float(target_lane_offset_m),
            heading_err_rad=math.atan2(float(yp), max(1.0, float(xp))),
            curvature=float(self._corridor_k_disp_ema),
            left_poly_px=None,
            right_poly_px=None,
            center_poly_px=None,
            bev_mask=bev_mask,
            processing_ms=(time.perf_counter() - t0) * 1000.0,
            mode="RIGHT_LANE",
            center_poly_m=poly_m,
            lane_width_m=self.cfg.lane_width_m,
            lane_mask_bev=lane_mask_bev,
            lane_center_bev=lane_center_bev,
            preview_curvature=float(self._corridor_k_prev_ema),
        )

    def _lost_right_lane_result(
        self, bev_mask: np.ndarray, t0: float
    ) -> LaneDetectionResult:
        self._rl_mask_ema = None
        self._corridor_k_prev_ema = 0.0
        self._corridor_k_disp_ema = None
        self._lat_err_ema = 0.0
        self._hp_approach_frames = 0
        return LaneDetectionResult(
            confidence=0.0,
            lat_err_m=0.0,
            lookahead_lat_err_m=0.0,
            heading_err_rad=0.0,
            curvature=0.0,
            left_poly_px=None,
            right_poly_px=None,
            center_poly_px=None,
            bev_mask=bev_mask,
            processing_ms=(time.perf_counter() - t0) * 1000.0,
            mode="LOST",
            center_poly_m=None,
            lane_width_m=self.cfg.lane_width_m,
        )

    def _detect_right_lane_2d(
        self,
        iso_mask: np.ndarray,
        iso_gray: np.ndarray,
        dark_frac: float,
        target_lane_offset_m: float,
        img_h: int,
        img_w: int,
        t0: float,
    ) -> LaneDetectionResult:
        """Single-frame 2D geodesic right-lane extractor for curved circuits & hairpins."""
        if dark_frac < self.cfg.min_road_dark_frac:
            self._corridor_k_ema = 0.0
            self._lat_err_ema = 0.0
            return self._lost_right_lane_result(iso_mask, t0)

        self._ensure_corridor_grid(img_h, img_w)
        (
            _fov_u8,
            _fov_side_edge,
            _fov_bot_edge,
            _fov_top_edge,
            iso_w,
            iso_h,
            fov_iso,
            x_m,
            y_m,
            r_m,
        ) = self._corridor_cache
        _M_iso, fov_side_iso, fov_bot_iso, th, t_bin, n_bins = self._fast_iso_cache
        W_lane = self.cfg.lane_width_m
        W_road = 2.0 * W_lane

        all_iso_u8 = self._clean_iso_mask(iso_mask)

        # 1. Dash-safe solid border segmentation directly on isotropic grid (0.10 m/px)
        bridged = cv2.dilate(all_iso_u8, self._k_dil3)
        n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
        sol_iso = np.zeros((iso_h, iso_w), dtype=np.uint8)
        for lbl in range(1, n_cc):
            x = int(cc_stats[lbl, cv2.CC_STAT_LEFT])
            y = int(cc_stats[lbl, cv2.CC_STAT_TOP])
            cw = int(cc_stats[lbl, cv2.CC_STAT_WIDTH])
            ch = int(cc_stats[lbl, cv2.CC_STAT_HEIGHT])
            diag_m = math.hypot(cw * 0.10, ch * 0.10)
            if diag_m < 2.6:
                continue
            comp_sub = cc_lbl[y : y + ch, x : x + cw] == lbl
            if diag_m >= 3.6:
                sol_iso[y : y + ch, x : x + cw][comp_sub] = 255
            else:
                ts_c = (
                    int(np.count_nonzero(comp_sub & fov_side_iso[y : y + ch, x : x + cw])) >= 4
                )
                tb_c = (
                    int(np.count_nonzero(comp_sub & fov_bot_iso[y : y + ch, x : x + cw])) >= 3
                )
                if ts_c and tb_c and (diag_m >= 3.0 or (x + 0.5 * cw > 0.55 * iso_w)):
                    sol_iso[y : y + ch, x : x + cw][comp_sub] = 255

        sol_exact_iso = ((all_iso_u8 > 0) & (sol_iso > 0)).astype(np.uint8)
        sol_wall = cv2.dilate(sol_iso, self._k_dil5) > 0
        free_iso = fov_iso & (~sol_wall) & ((iso_gray < 130) | (all_iso_u8 > 0))
        _, f_lbl, f_stats, _ = cv2.connectedComponentsWithStats(
            free_iso.astype(np.uint8), connectivity=4
        )
        main_lbl, all_walls_hp = self._pick_ego_corridor(
            f_lbl,
            f_stats,
            sol_exact_iso,
            x_m,
            y_m,
            iso_h,
            r_m=r_m,
            th=th,
            t_bin=t_bin,
            n_bins=n_bins,
        )

        def _wall_tangent_fallback() -> LaneDetectionResult:
            if not all_walls_hp:
                return self._lost_right_lane_result(all_iso_u8, t0)
            _nx, ny, _x0, _y0, _sd_ego, r_min_w = all_walls_hp[0]
            if abs(ny) >= 0.18:
                turn_sign = 1.0 if ny > 0.0 else -1.0
            elif abs(self._corridor_k_ema) > 0.05:
                turn_sign = 1.0 if self._corridor_k_ema > 0.0 else -1.0
            else:
                return self._lost_right_lane_result(all_iso_u8, t0)
            k_mag = min(0.22, max(0.19, 1.0 / max(4.5, r_min_w - 0.5)))
            k_use = float(np.clip(0.70 * (turn_sign * k_mag) + 0.30 * self._corridor_k_ema, -0.22, 0.22))
            self._corridor_k_ema = k_use
            return self._build_right_lane_result(
                k_use,
                abs(k_use),
                all_iso_u8,
                None,
                None,
                None,
                0.0,
                W_lane,
                np.empty((0, 2), np.float32),
                target_lane_offset_m,
                t0,
                yp=turn_sign * 3.0,
                xp=5.0,
                e_true=self._lat_err_ema,
            )

        if main_lbl == 0:
            return _wall_tangent_fallback()

        # 2. Single-row bottom geodesic wavefront inside ego road corridor
        corridor = (f_lbl == main_lbl).astype(np.uint8)
        rows_c = np.where(corridor.any(axis=1))[0]
        if len(rows_c) == 0:
            return _wall_tangent_fallback()
        r_bot = int(rows_c[-1])
        geo = np.full((iso_h, iso_w), -1, dtype=np.int32)
        cur_u8 = np.zeros((iso_h, iso_w), dtype=np.uint8)
        cur_u8[r_bot, :] = corridor[r_bot, :]
        geo[cur_u8 > 0] = 0
        gs = 0
        corr_bool = corridor > 0
        while True:
            nxt = (cv2.dilate(cur_u8, self._k_geo7) > 0) & corr_bool & (geo < 0)
            if not np.any(nxt):
                break
            gs += 1
            geo[nxt] = gs
            cur_u8 = nxt.astype(np.uint8)
        if gs == 0:
            return _wall_tangent_fallback()

        split = self._split_corridor_walls(
            corridor, geo, sol_wall, sol_exact_iso, x_m, y_m, iso_h, iso_w
        )
        if split is None:
            return _wall_tangent_fallback()
        has_L, has_R, wall_L, wall_R, pts_L_ord, _pts_R_ord = split

        n_L = int(np.count_nonzero(wall_L))
        n_R = int(np.count_nonzero(wall_R))
        if has_R and has_L and n_R < 25 and n_L >= 60:
            has_R = False
            wall_R = np.zeros_like(wall_R)
        elif has_L and has_R and n_L < 25 and n_R >= 60:
            has_L = False
            wall_L = np.zeros_like(wall_L)

        # 3. Extend FOV-clipped borders and compute continuous interior-weighted s_lat
        wall_L_ext = (
            self._extend_wall_to_bottom(wall_L, fov_iso, iso_h, iso_w) if has_L else wall_L
        )
        wall_R_ext = (
            self._extend_wall_to_bottom(wall_R, fov_iso, iso_h, iso_w) if has_R else wall_R
        )
        d_R = (
            cv2.distanceTransform((~wall_R_ext).astype(np.uint8), cv2.DIST_L2, 5) * 0.10
            if has_R
            else np.full((iso_h, iso_w), 99.0, np.float32)
        )
        d_L = (
            cv2.distanceTransform((~wall_L_ext).astype(np.uint8), cv2.DIST_L2, 5) * 0.10
            if has_L
            else np.full((iso_h, iso_w), 99.0, np.float32)
        )
        if has_R and has_L:
            ys_le, xs_le = np.where(wall_L_ext)
            ys_re, xs_re = np.where(wall_R_ext)
            il_top, il_bot = int(np.argmin(ys_le)), int(np.argmax(ys_le))
            ir_top, ir_bot = int(np.argmin(ys_re)), int(np.argmax(ys_re))
            d_end_L = np.full_like(d_L, 99.0)
            if ys_le[il_top] > 2:
                d_end_L = np.minimum(
                    d_end_L,
                    np.hypot(x_m - x_m[ys_le[il_top], xs_le[il_top]], y_m - y_m[ys_le[il_top], xs_le[il_top]]),
                )
            if ys_le[il_bot] < iso_h - 3:
                d_end_L = np.minimum(
                    d_end_L,
                    np.hypot(x_m - x_m[ys_le[il_bot], xs_le[il_bot]], y_m - y_m[ys_le[il_bot], xs_le[il_bot]]),
                )
            d_end_R = np.full_like(d_R, 99.0)
            if ys_re[ir_top] > 2:
                d_end_R = np.minimum(
                    d_end_R,
                    np.hypot(x_m - x_m[ys_re[ir_top], xs_re[ir_top]], y_m - y_m[ys_re[ir_top], xs_re[ir_top]]),
                )
            if ys_re[ir_bot] < iso_h - 3:
                d_end_R = np.minimum(
                    d_end_R,
                    np.hypot(x_m - x_m[ys_re[ir_bot], xs_re[ir_bot]], y_m - y_m[ys_re[ir_bot], xs_re[ir_bot]]),
                )
            w_int_L = np.clip(np.maximum(0.0, d_end_L - d_L) / 0.35, 0.01, 1.0)
            w_int_R = np.clip(np.maximum(0.0, d_end_R - d_R) / 0.35, 0.01, 1.0)
            both_int = corr_bool & (w_int_L > 0.5) & (w_int_R > 0.5)
            med_w = (
                float(np.median((d_R + d_L)[both_int]))
                if int(np.count_nonzero(both_int)) >= 20
                else W_road
            )
            if 0.65 * W_lane <= med_w <= 1.38 * W_lane:
                s_lat = W_lane * (d_R / np.maximum(0.5, d_R + d_L))
            else:
                s_lat = (w_int_R * d_R + w_int_L * (W_road - d_L)) / (w_int_R + w_int_L)
        elif has_R:
            s_lat = d_R.copy()
        elif has_L:
            s_lat = W_road - d_L
        else:
            return _wall_tangent_fallback()

        # 4. Right-lane ribbon extraction & vectorized geodesic centerline trace
        lane_shift = max(0.0, float(target_lane_offset_m))
        s_lo = lane_shift - 0.05
        s_hi = lane_shift + W_lane
        valid_reach = corr_bool & ((d_R <= s_hi + 1.0) | (d_L <= W_road + 0.6))
        rl_u8 = (valid_reach & (s_lat >= s_lo) & (s_lat <= s_hi)).astype(np.uint8)
        nr, r_lbl, r_stats, _ = cv2.connectedComponentsWithStats(rl_u8, connectivity=8)
        if nr > 1:
            valid_lids = [
                lid for lid in range(1, nr) if int(r_stats[lid, cv2.CC_STAT_AREA]) >= 16
            ]
            if valid_lids:
                min_geos = {lid: int(np.min(geo[r_lbl == lid])) for lid in valid_lids}
                best_g = min(min_geos.values())
                near_lids = [lid for lid in valid_lids if min_geos[lid] <= best_g + 10]
                rl_best = max(near_lids, key=lambda lid: int(r_stats[lid, cv2.CC_STAT_AREA]))
            else:
                rl_best = max(
                    range(1, nr), key=lambda lid: int(r_stats[lid, cv2.CC_STAT_AREA])
                )
            rl_u8 = (r_lbl == rl_best).astype(np.uint8)
        else:
            rl_u8 = np.zeros((iso_h, iso_w), np.uint8)

        rl_geo: Optional[np.ndarray] = None
        ks = 0
        rl_bool = rl_u8 > 0
        if int(np.count_nonzero(rl_bool)) >= 16:
            g_min = int(np.min(geo[rl_bool]))
            rl_geo = np.full((iso_h, iso_w), -1, dtype=np.int32)
            cur_u8 = (rl_bool & (geo <= g_min + 2)).astype(np.uint8)
            rl_geo[cur_u8 > 0] = 0
            while True:
                nxt = (cv2.dilate(cur_u8, self._k_geo7) > 0) & rl_bool & (rl_geo < 0)
                if not np.any(nxt):
                    break
                ks += 1
                rl_geo[nxt] = ks
                cur_u8 = nxt.astype(np.uint8)

        def _trace_centerline(target_s: float, use_full_corr: bool = False) -> list:
            g_map = geo if use_full_corr else rl_geo
            g_max = gs if use_full_corr else ks
            if g_map is None:
                return []
            ys_rl, xs_rl = np.where(g_map >= 0)
            if len(ys_rl) < 8:
                return []
            rings = g_map[ys_rl, xs_rl]
            n_r = g_max + 1
            counts = np.bincount(rings, minlength=n_r)
            top_hits = np.bincount(
                rings, weights=(ys_rl <= 2).astype(np.float64), minlength=n_r
            )
            err = np.abs(s_lat[ys_rl, xs_rl] - target_s)
            min_err = np.full(n_r, 99.0, dtype=np.float32)
            np.minimum.at(min_err, rings, err)
            w = np.exp(-0.5 * (err / 0.25) ** 2)
            w_sum = np.bincount(rings, weights=w, minlength=n_r)
            wx_sum = np.bincount(rings, weights=w * x_m[ys_rl, xs_rl], minlength=n_r)
            wy_sum = np.bincount(rings, weights=w * y_m[ys_rl, xs_rl], minlength=n_r)
            pts = []
            for s in range(n_r):
                if counts[s] < 8 or min_err[s] > 0.75 or w_sum[s] < 1e-4:
                    continue
                if s >= 2 and (top_hits[s] / counts[s]) > 0.20:
                    continue
                pts.append((float(wx_sum[s] / w_sum[s]), float(wy_sum[s] / w_sum[s])))
            return pts

        cx_i = iso_w // 2
        col_mid = corridor[:, max(0, cx_i - 2) : min(iso_w, cx_i + 3)].max(axis=1)
        str_clr = float(self.cfg.bev_x_offset_m)
        for ri in range(iso_h - 1, -1, -1):
            if col_mid[ri] > 0:
                str_clr = float(x_m[ri, cx_i])
            elif ri < iso_h - 4:
                break

        base_s = 0.50 * W_lane + float(target_lane_offset_m)
        Q_vis_pts = _trace_centerline(base_s)
        dth_signed = 0.0
        k_geom = 0.0
        if len(Q_vis_pts) >= 5:
            Qv = np.array(Q_vis_pts, np.float32)
            Qt = Qv[1:-1] if len(Qv) >= 8 else Qv
            arc_len = float(np.sum(np.hypot(np.diff(Qt[:, 0]), np.diff(Qt[:, 1]))))
            if arc_len >= 2.2:
                kn = min(3, max(1, len(Qt) // 4))
                th0 = math.atan2(float(Qt[kn, 1] - Qt[0, 1]), float(Qt[kn, 0] - Qt[0, 0]))
                th1 = math.atan2(float(Qt[-1, 1] - Qt[-1 - kn, 1]), float(Qt[-1, 0] - Qt[-1 - kn, 0]))
                dth_signed = math.atan2(math.sin(th1 - th0), math.cos(th1 - th0))
                dy_net = float(Qt[-1, 1] - Qt[0, 1])
                if dy_net < -0.30:
                    dth_signed = -abs(dth_signed)
                elif dy_net > 0.30:
                    dth_signed = abs(dth_signed)
                k_geom = abs(dth_signed) / max(2.2, arc_len * 0.80)

        turn_in_clr = 8.8
        wide_s_frac = 0.78
        in_tight_right_apex = (
            has_L and (not has_R) and (str_clr <= turn_in_clr and len(Q_vis_pts) < 22)
        )
        # Latch ONLY genuine 180-deg tight right hairpins (not 90-deg bends) while approaching with right wall visible
        if (
            abs(target_lane_offset_m) < 0.15
            and has_R
            and str_clr > turn_in_clr
            and dth_signed < -0.55
            and k_geom > 0.095
        ):
            self._hp_approach_frames = 45
        elif str_clr <= turn_in_clr:
            self._hp_approach_frames = 0
        else:
            self._hp_approach_frames = max(0, self._hp_approach_frames - 1)

        hold_wide_entry = (
            abs(target_lane_offset_m) < 0.15
            and self._hp_approach_frames > 0
            and str_clr > turn_in_clr
        )
        # Smooth continuous Ackermann rear-axle off-tracking cushion on right turns (stays inside right lane)
        right_k_ema = max(0.0, -self._corridor_k_ema)
        offtrack_m = (
            float(np.clip(6.5 * right_k_ema, 0.0, 0.65))
            if abs(target_lane_offset_m) < 0.15
            else 0.0
        )
        effective_s = base_s + offtrack_m
        if hold_wide_entry:
            target_s = wide_s_frac * W_lane
            effective_s = target_s
            Q_pts = _trace_centerline(target_s, use_full_corr=True)
            if len(Q_pts) < 3:
                Q_pts = Q_vis_pts
        elif abs(target_lane_offset_m) < 0.15 and (
            offtrack_m > 0.12 or (dth_signed < -0.30 and k_geom > 0.08)
        ):
            if dth_signed < -0.30 and k_geom > 0.08:
                blend_apex = float(np.clip((str_clr - 5.5) / 3.5, 0.0, 1.0))
                target_s = max(
                    effective_s, (0.58 + (wide_s_frac - 0.58) * blend_apex) * W_lane
                )
            else:
                target_s = effective_s
            effective_s = target_s
            Q_pts = _trace_centerline(target_s, use_full_corr=True)
            if len(Q_pts) < 3:
                Q_pts = Q_vis_pts
        else:
            Q_pts = Q_vis_pts

        if len(Q_pts) < 3 and has_L and (not has_R) and len(pts_L_ord) >= 6:
            pts_l = np.array(pts_L_ord, np.float32)
            ps = pts_l[:: max(1, len(pts_l) // 16)]
            if len(ps) >= 3:
                if len(ps) >= 5:
                    k_sm = np.array([0.15, 0.2, 0.3, 0.2, 0.15], np.float32)
                    ps = np.column_stack(
                        [
                            np.convolve(np.pad(ps[:, 0], 2, mode="edge"), k_sm, mode="valid"),
                            np.convolve(np.pad(ps[:, 1], 2, mode="edge"), k_sm, mode="valid"),
                        ]
                    )
                dp = np.gradient(ps, axis=0)
                norms = np.maximum(1e-4, np.hypot(dp[:, 0], dp[:, 1]))
                nx, ny = dp[:, 1] / norms, -dp[:, 0] / norms
                if float(np.median(nx * (-ps[:, 0]) + ny * (-ps[:, 1]))) < 0.0:
                    nx, ny = -nx, -ny
                offset = max(0.8, (W_road - base_s) - 0.35)
                q_off = np.column_stack([ps[:, 0] + offset * nx, ps[:, 1] + offset * ny])
                q_off_f = q_off[q_off[:, 0] >= 1.0]
                if len(q_off_f) >= 2:
                    Q_pts = [(float(p[0]), float(p[1])) for p in q_off_f]
                elif len(q_off) >= 2:
                    Q_pts = [(float(max(1.8, p[0])), float(p[1])) for p in q_off]

        if len(Q_pts) < 2:
            return _wall_tangent_fallback()
        Q = self._resample_smooth_polyline(Q_pts, step_m=0.45)

        if k_geom == 0.0 and len(Q) >= 4:
            arc_len = float(np.sum(np.hypot(np.diff(Q[:, 0]), np.diff(Q[:, 1]))))
            if arc_len >= 2.0:
                kn = min(3, len(Q) - 1)
                th0 = math.atan2(float(Q[kn, 1] - Q[0, 1]), float(Q[kn, 0] - Q[0, 0]))
                th1 = math.atan2(float(Q[-1, 1] - Q[-1 - kn, 1]), float(Q[-1, 0] - Q[-1 - kn, 0]))
                dth = math.atan2(math.sin(th1 - th0), math.cos(th1 - th0))
                dy_q = float(Q[-1, 1] - Q[0, 1])
                y_mean_q = float(np.mean(Q[:, 1]))
                if dy_q < -0.30 or y_mean_q < -0.15:
                    dth_signed = -abs(dth)
                elif dy_q > 0.30 or y_mean_q > 0.15:
                    dth_signed = abs(dth)
                else:
                    dth_signed = math.copysign(abs(dth), y_mean_q if abs(y_mean_q) > 1e-3 else -1.0)
                k_geom = abs(dth_signed) / max(2.0, arc_len * 0.80)

        # True vehicle-frame lateral deviation (+left / -right error relative to desired lane center)
        bot_ego_mask = corr_bool[iso_h - 8 :, max(0, cx_i - 4) : min(iso_w, cx_i + 5)]
        if np.any(bot_ego_mask):
            s_ego = float(
                np.median(
                    s_lat[iso_h - 8 :, max(0, cx_i - 4) : min(iso_w, cx_i + 5)][bot_ego_mask]
                )
            )
            y_bot = effective_s - s_ego
            th_near = 0.0
            if len(Q) >= 3:
                kn_t = min(3, len(Q) - 1)
                th_near = math.atan2(
                    float(Q[kn_t, 1] - Q[0, 1]),
                    max(0.25, float(Q[kn_t, 0] - Q[0, 0])),
                )
                th_near = float(np.clip(th_near, -0.70, 0.70))
            if hold_wide_entry:
                # Damped lateral error during wide-entry setup so pp_steer + cte_steer never double-count
                e_true_raw = float(np.clip(0.35 * y_bot, -0.45, 0.45))
            elif (not in_tight_right_apex) and len(Q) >= 3:
                x_bot = float(
                    np.median(
                        x_m[iso_h - 8 :, max(0, cx_i - 4) : min(iso_w, cx_i + 5)][bot_ego_mask]
                    )
                )
                dx_proj = max(0.0, x_bot - 3.3)
                e_proj = y_bot * math.cos(th_near) - dx_proj * math.sin(th_near)
                e_true_raw = float(np.clip(e_proj, -3.5, 3.5))
            else:
                e_true_raw = float(np.clip(y_bot, -3.5, 3.5))
                if in_tight_right_apex:
                    e_true_raw = min(e_true_raw, 0.0)
        else:
            e_true_raw = float(np.clip(Q[0, 1], -3.5, 3.5))
        self._lat_err_ema = 0.55 * e_true_raw + 0.45 * self._lat_err_ema

        # 5. Pure Pursuit curvature + physics-calibrated Ackermann curb-clearance bound
        dists = np.hypot(Q[:, 0], Q[:, 1])
        k_curve_est = max(abs(self._corridor_k_ema), k_geom)
        ld_min = max(5.2, float(self.cfg.bev_x_offset_m) + 0.9)
        ld_max = max(6.8, float(self.cfg.bev_x_offset_m) + 2.3)
        ld_base = float(np.clip(ld_max / (1.0 + 1.8 * k_curve_est), ld_min, ld_max))
        if hold_wide_entry:
            ld_tgt = float(self.cfg.bev_x_offset_m) + 0.5
        elif str_clr > 7.5 and k_geom > 0.08:
            ld_tgt = min(ld_base, max(ld_min, str_clr - 1.5))
        else:
            ld_tgt = ld_base
        idx_pp = int(np.argmin(np.abs(dists - ld_tgt)))
        xp, yp = float(Q[idx_pp, 0]), float(Q[idx_pp, 1])
        k_pp = float(np.clip((2.0 * yp) / max(4.0, xp * xp + yp * yp), -0.22, 0.22))

        if hold_wide_entry:
            # Heading-damped gentle wide-entry drift: max +0.028 left (<= servo -2), freely straightens right if overshot
            k_wide_pd = (
                0.028 * (effective_s - s_ego) + 0.09 * th_near
                if np.any(bot_ego_mask)
                else 0.0
            )
            k_pp = float(np.clip(k_wide_pd, -0.045, 0.028))
        else:
            if in_tight_right_apex:
                far_mask = (dists >= ld_tgt) & (dists <= 9.5)
                if np.any(far_mask):
                    qf = Q[far_mask]
                    k_far = float(
                        np.min((2.0 * qf[:, 1]) / np.maximum(4.0, qf[:, 0] ** 2 + qf[:, 1] ** 2))
                    )
                    if k_far < k_pp:
                        k_pp = float(np.clip(0.30 * k_pp + 0.70 * k_far, -0.22, 0.22))
                k_wall = min(0.22, 1.0 / max(3.5, str_clr - 4.5))
                k_pp = min(k_pp, -k_wall)

            # Decisive turn-in authority once outer curve reaches turn_in_clr
            if str_clr <= turn_in_clr and k_geom > 0.085 and abs(dth_signed) > 0.40:
                k_bend = math.copysign(min(0.22, 1.50 * k_geom), dth_signed)
                if dth_signed < 0.0:
                    k_pp = min(k_pp, k_bend)
                else:
                    k_pp = max(k_pp, k_bend)

        # Early speed-only deceleration preview so coasting BmwX5 slows down before hairpin entry
        k_clr_spd = (
            min(0.22, max(0.0, (14.0 - str_clr) / 4.2) * 0.22)
            if str_clr < 14.0
            else 0.0
        )

        if has_R and abs(target_lane_offset_m) < 0.15 and (not in_tight_right_apex):
            wR_mask = wall_R & (x_m <= 5.6)
            if np.any(wR_mask):
                xw = x_m[wR_mask]
                yw = y_m[wR_mask]
                c_min = 1.05 if hold_wide_entry else 0.75
                denom = np.maximum(4.0, xw * xw + yw * yw - c_min * c_min)
                k_right_lim = float(np.clip(np.max((2.0 * (yw + c_min)) / denom), -0.22, 0.08))
                if k_pp < k_right_lim:
                    k_pp = k_right_lim

        self._corridor_k_ema = 0.78 * k_pp + 0.22 * self._corridor_k_ema
        k_use = float(np.clip(self._corridor_k_ema, -0.22, 0.22))
        k_spd = max(
            abs(k_use),
            min(0.22, 1.15 * k_geom),
            k_clr_spd,
            0.14 if hold_wide_entry else 0.0,
        )
        q_draw_m = (
            self._resample_smooth_polyline(Q_vis_pts, step_m=0.45)
            if len(Q_vis_pts) >= 2
            else np.empty((0, 2), np.float32)
        )
        return self._build_right_lane_result(
            k_use,
            k_spd,
            all_iso_u8,
            rl_u8,
            s_lat,
            corridor,
            lane_shift,
            s_hi,
            q_draw_m,
            target_lane_offset_m,
            t0,
            yp=yp,
            xp=xp,
            k_geom=k_geom,
            dth_signed=dth_signed,
            e_true=self._lat_err_ema,
        )

    def process_frame(
        self,
        bgr_frame: np.ndarray,
        target_lane_offset_m: float = 0.0,
        allow_left_of_yellow: bool = False,
    ) -> LaneDetectionResult:
        """Detect ego lane boundaries and compute metric control & corridor geometry."""
        t0 = time.perf_counter()
        img_h, img_w = bgr_frame.shape[:2]
        self._ensure_ipm_matrices(img_h, img_w)

        raw_mask, yellow_mask = self._extract_lane_and_yellow_masks(bgr_frame)
        self.last_raw_mask = raw_mask
        self.last_yellow_mask = yellow_mask
        if self.cfg.enable_corridor_fallback:
            self._ensure_corridor_grid(img_h, img_w)
            _fov_u8, _, _, _, iso_w, iso_h, _, _, _, _ = self._corridor_cache
            M_iso = self._fast_iso_cache[0]
            hy, gray_roi = self._last_gray_roi
            gray_full = np.zeros((img_h, img_w), dtype=np.uint8)
            gray_full[hy:, :] = gray_roi
            iso_mask = (
                cv2.warpPerspective(
                    raw_mask, M_iso, (iso_w, iso_h), flags=cv2.INTER_LINEAR
                )
                > 25
            ).astype(np.uint8) * 255
            iso_gray = cv2.warpPerspective(
                gray_full, M_iso, (iso_w, iso_h), flags=cv2.INTER_LINEAR
            )
            valid_iso = iso_gray > 5
            dark_frac = (
                float(np.mean(iso_gray[valid_iso] < 105)) if np.any(valid_iso) else 0.0
            )
            return self._detect_right_lane_2d(
                iso_mask=iso_mask,
                iso_gray=iso_gray,
                dark_frac=dark_frac,
                target_lane_offset_m=target_lane_offset_m,
                img_h=img_h,
                img_w=img_w,
                t0=t0,
            )

        bev_mask = cv2.warpPerspective(
            raw_mask, self._M, (self.cfg.bev_width, self.cfg.bev_height)
        )
        yellow_bev = cv2.warpPerspective(
            yellow_mask, self._M, (self.cfg.bev_width, self.cfg.bev_height)
        )

        # Surface road-darkness check: reject light-gray off-road gravel before fitting
        bev_gray = cv2.warpPerspective(
            cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY),
            self._M,
            (self.cfg.bev_width, self.cfg.bev_height),
        )
        valid_bev = bev_gray > 5
        dark_frac = float(np.mean(bev_gray[valid_bev] < 105)) if np.any(valid_bev) else 0.0

        lane_w_px = self.cfg.expected_lane_width_px
        y_bot = float(self.cfg.bev_height - 1)
        y_mid = 0.5 * float(self.cfg.bev_height)
        min_w = 0.48 * lane_w_px
        max_w = 1.85 * lane_w_px
        enforce_right = self.cfg.prefer_right_of_yellow and not allow_left_of_yellow

        # Try fast prior-poly search if road surface is valid; fallback cleanly to sliding windows
        left_poly, right_poly = None, None
        from_sliding = False
        if dark_frac >= self.cfg.min_road_dark_frac:
            if self._left_poly_ema is not None and self._right_poly_ema is not None:
                lp, rp = self._fit_around_prior(
                    bev_mask,
                    self._left_poly_ema,
                    self._right_poly_ema,
                    yellow_bev_mask=yellow_bev,
                    allow_left_of_yellow=allow_left_of_yellow,
                )
                if lp is not None and rp is not None:
                    wb = float(np.polyval(rp, y_bot) - np.polyval(lp, y_bot))
                    wm = float(np.polyval(rp, y_mid) - np.polyval(lp, y_mid))
                    if (min_w <= wb <= max_w) and (min_w <= wm <= max_w):
                        left_poly, right_poly = lp, rp

            if left_poly is None or right_poly is None:
                sw_l, sw_r = self._fit_sliding_windows(
                    bev_mask,
                    yellow_bev_mask=yellow_bev,
                    allow_left_of_yellow=allow_left_of_yellow,
                )
                sw_dual_valid = False
                if sw_l is not None and sw_r is not None:
                    wb = float(np.polyval(sw_r, y_bot) - np.polyval(sw_l, y_bot))
                    wm = float(np.polyval(sw_r, y_mid) - np.polyval(sw_l, y_mid))
                    sw_dual_valid = (min_w <= wb <= max_w) and (min_w <= wm <= max_w)

                if sw_dual_valid:
                    left_poly, right_poly = sw_l, sw_r
                    from_sliding = True
                elif left_poly is None and right_poly is None:
                    sw_l_yellow = (
                        self._poly_yellow_hits(sw_l, yellow_bev) >= 6
                        if (enforce_right and sw_l is not None)
                        else False
                    )
                    if self._lost_frames < 1:
                        if not sw_l_yellow and self._is_jump_outlier(sw_l, self._left_poly_ema):
                            sw_l = None
                        if self._is_jump_outlier(sw_r, self._right_poly_ema):
                            sw_r = None
                    left_poly, right_poly = sw_l, sw_r
                    from_sliding = True

        l_yhits = self._poly_yellow_hits(left_poly, yellow_bev)
        r_yhits = self._poly_yellow_hits(right_poly, yellow_bev)
        # Guard prior-poly tracking against locking onto the oncoming lane when yellow is on the right
        if enforce_right and right_poly is not None and r_yhits >= 6 and l_yhits < 4:
            left_poly = right_poly
            right_poly = None
            l_yhits = r_yhits
            r_yhits = 0
            from_sliding = True
        if left_poly is not None:
            self._left_is_yellow = l_yhits >= 6

        # Determine tracking mode & symmetrical width coupling
        coasting = False
        if left_poly is not None and right_poly is not None:
            # Sanity check: right boundary must be to the right of left boundary at bottom & mid
            w_bot = float(np.polyval(right_poly, y_bot) - np.polyval(left_poly, y_bot))
            w_mid = float(np.polyval(right_poly, y_mid) - np.polyval(left_poly, y_mid))
            if (min_w <= w_bot <= max_w) and (min_w <= w_mid <= max_w):
                mode = "DUAL_TRACK"
                confidence = 1.0
            else:
                keep_left = True
                if self._left_poly_ema is not None and self._right_poly_ema is not None:
                    err_l = abs(float(np.polyval(left_poly, y_bot) - np.polyval(self._left_poly_ema, y_bot)))
                    err_r = abs(float(np.polyval(right_poly, y_bot) - np.polyval(self._right_poly_ema, y_bot)))
                    keep_left = err_l <= err_r
                if keep_left:
                    mode = "SINGLE_LEFT"
                    right_poly = left_poly.copy()
                    right_poly[2] += lane_w_px
                else:
                    mode = "SINGLE_RIGHT"
                    left_poly = right_poly.copy()
                    left_poly[2] -= lane_w_px
                confidence = 0.65
        elif left_poly is not None:
            mode = "SINGLE_LEFT"
            right_poly = left_poly.copy()
            right_poly[2] += lane_w_px
            confidence = 0.70
        elif right_poly is not None:
            mode = "SINGLE_RIGHT"
            left_poly = right_poly.copy()
            left_poly[2] -= lane_w_px
            confidence = 0.70
        else:
            self._lost_frames += 1
            if (
                self._left_poly_ema is not None
                and self._right_poly_ema is not None
                and self._lost_frames <= self.cfg.max_coast_frames
            ):
                coasting = True
                mode = "COASTING"
                confidence = max(
                    0.2,
                    0.6 * (1.0 - self._lost_frames / float(self.cfg.max_coast_frames + 1)),
                )
            else:
                mode = "LOST"
                confidence = 0.0

        if confidence > 0.0:
            if not coasting:
                self._lost_frames = 0
                poly_alpha = (
                    self.cfg.poly_relock_ema_alpha
                    if from_sliding
                    else self.cfg.poly_ema_alpha
                )
                self._left_poly_ema = self._smooth_poly(
                    left_poly, self._left_poly_ema, alpha=poly_alpha
                )
                self._right_poly_ema = self._smooth_poly(
                    right_poly, self._right_poly_ema, alpha=poly_alpha
                )
        else:
            self._left_poly_ema = None
            self._right_poly_ema = None
            self._curv_ema = None
            self._left_is_yellow = False

        if self._left_poly_ema is None or self._right_poly_ema is None:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return LaneDetectionResult(
                confidence=0.0,
                lat_err_m=0.0,
                lookahead_lat_err_m=0.0,
                heading_err_rad=0.0,
                curvature=0.0,
                left_poly_px=None,
                right_poly_px=None,
                center_poly_px=None,
                bev_mask=bev_mask,
                processing_ms=elapsed_ms,
                mode="LOST",
                center_poly_m=None,
                lane_width_m=self.cfg.lane_width_m,
            )

        center_poly_px = 0.5 * (self._left_poly_ema + self._right_poly_ema)
        center_poly_m = self._bev_px_to_vehicle_poly(center_poly_px)
        a_m, b_m, c_m = center_poly_m

        # Lateral error at near-vehicle (inside BEV fit domain) and lookahead, shifted by target_lane_offset_m
        x_near = max(1.5, float(self.cfg.bev_x_offset_m))
        x_look = max(x_near + 1.0, float(self.cfg.lookahead_dist_m))
        lat_err_m = float(a_m * x_near ** 2 + b_m * x_near + c_m) + target_lane_offset_m
        lookahead_lat_err_m = float(a_m * x_look ** 2 + b_m * x_look + c_m) + target_lane_offset_m

        # Heading error: dy/dx at x_near (positive means lane curves/points left)
        dy_dx = 2.0 * a_m * x_near + b_m
        heading_err_rad = float(np.arctan(dy_dx))

        # Signed curvature kappa = y'' / (1 + y'^2)^(3/2) smoothed with EMA
        y_pp = 2.0 * a_m
        raw_curv = float(y_pp / ((1.0 + dy_dx ** 2) ** 1.5))
        if self._curv_ema is None:
            self._curv_ema = raw_curv
        else:
            self._curv_ema = (
                self.cfg.curv_ema_alpha * raw_curv
                + (1.0 - self.cfg.curv_ema_alpha) * self._curv_ema
            )
        curvature = self._curv_ema

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return LaneDetectionResult(
            confidence=confidence,
            lat_err_m=lat_err_m,
            lookahead_lat_err_m=lookahead_lat_err_m,
            heading_err_rad=heading_err_rad,
            curvature=curvature,
            left_poly_px=self._left_poly_ema.copy(),
            right_poly_px=self._right_poly_ema.copy(),
            center_poly_px=center_poly_px,
            bev_mask=bev_mask,
            processing_ms=elapsed_ms,
            mode=mode,
            center_poly_m=center_poly_m,
            lane_width_m=self.cfg.lane_width_m,
        )

    def reset(self) -> None:
        self._left_poly_ema = None
        self._right_poly_ema = None
        self._left_is_yellow = False
        self._lost_frames = 0
        self._curv_ema = None
        self._corridor_k_ema = 0.0
        self._corridor_k_prev_ema = 0.0
        self._corridor_k_disp_ema = None
        self._lat_err_ema = 0.0
        self._hp_approach_frames = 0
        self._rl_mask_ema = None

    @property
    def ipm_inverse_matrix(self) -> Optional[np.ndarray]:
        return self._M_inv
