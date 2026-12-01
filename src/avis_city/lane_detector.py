"""Urban 2D geodesic right-lane detector for Webots City (city_mat.wbt).

Built on the Race FastLaneDetector foundation while keeping City-specific urban
perception isolated in its own class:
1. Zebra-crossing & urban logo filtering on the isotropic BEV grid
2. Straight-through 4-way intersection wall sealing (horizontal cross-street removal + vertical bridging)
3. Symmetric T-junction right-branch selection and progressive 90-degree turn-in
"""

import math
from typing import Optional, Tuple
import cv2
import numpy as np

from avis_racing.lane_detector import FastLaneDetector, LaneDetectionResult
from .config import CityConfig


class CityLaneDetector(FastLaneDetector):
    """Dedicated urban lane detector for the Webots City environment."""

    def __init__(self, config: Optional[CityConfig] = None):
        super().__init__(config or CityConfig.for_webots_city())
        self._k_zebra_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self._k_zebra_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self._k_horiz11 = np.ones((1, 11), dtype=np.uint8)
        self.last_iso_mask_raw: Optional[np.ndarray] = None
        self.last_iso_x_m: Optional[np.ndarray] = None
        self.last_iso_y_m: Optional[np.ndarray] = None
        self.last_M_iso: Optional[np.ndarray] = None

    def _clean_iso_mask(self, iso_mask: np.ndarray) -> np.ndarray:
        """Remove zebra crossings, compact off-track logos, and tiny speckles on 0.10m/px grid."""
        pad = cv2.copyMakeBorder(iso_mask, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=0)
        closed = cv2.morphologyEx(pad, cv2.MORPH_CLOSE, self._k_zebra_close)
        dt = cv2.distanceTransform(closed, cv2.DIST_L2, 3)[10:-10, 10:-10]
        dense_core = (dt >= 3.6).astype(np.uint8) * 255
        work_mask = iso_mask
        if np.any(dense_core):
            zebra_zone = cv2.dilate(dense_core, self._k_zebra_dil)
            work_mask = iso_mask.copy()
            work_mask[zebra_zone > 0] = 0
        return super()._clean_iso_mask(work_mask)

    @staticmethod
    def _split_city_corridor_walls(
        corridor: np.ndarray,
        geo: np.ndarray,
        sol_wall: np.ndarray,
        sol_exact_iso: np.ndarray,
        x_m: np.ndarray,
        y_m: np.ndarray,
        iso_h: int,
        iso_w: int,
        prefer_right_branch: bool = False,
    ) -> Optional[Tuple[bool, bool, np.ndarray, np.ndarray, list, list]]:
        """Topologically split corridor boundary with consistent right-branch selection at T-junctions."""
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
        if e_idx != 0:
            cnt = np.roll(cnt, -e_idx, axis=0)
            g_cnt = np.roll(g_cnt, -e_idx, axis=0)
            is_sol = np.roll(is_sol, -e_idx, axis=0)
            e_idx = 0
        max_g = int(np.max(g_cnt))
        if max_g <= 0:
            return None
        xcands = np.where((g_cnt >= max(1, max_g - 2)) & (~is_sol))[0]
        if len(xcands) == 0:
            xcands = np.where(g_cnt >= max(1, max_g - 2))[0]
        if len(xcands) == 0:
            return None

        if prefer_right_branch:
            y_all = y_m[cnt[:, 1], cnt[:, 0]]
            right_open = np.where(
                (~is_sol) & (y_all < -1.5) & (g_cnt >= max(4, int(0.45 * max_g)))
            )[0]
            if len(right_open) > 0:
                max_gr = int(np.max(g_cnt[right_open]))
                xcands = right_open[g_cnt[right_open] >= max(1, max_gr - 2)]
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
    def _extend_city_wall_to_bottom(
        wall_mask: np.ndarray,
        fov_iso: np.ndarray,
        iso_h: int,
        iso_w: int,
        allow_interior_extend: bool = False,
    ) -> np.ndarray:
        """Extend a FOV-clipped or intersection-gapped side border smoothly to the bottom row."""
        ys, xs = np.where(wall_mask)
        if len(ys) < 10:
            return wall_mask
        r_max = int(np.max(ys))
        if r_max >= iso_h - 2:
            return wall_mask
        if not allow_interior_extend:
            bx_mean = int(round(float(np.mean(xs[ys >= r_max - 2]))))
            patch = fov_iso[
                max(0, r_max - 3) : min(iso_h, r_max + 4),
                max(0, bx_mean - 6) : min(iso_w, bx_mean + 7),
            ]
            if np.all(patch):
                return wall_mask
        sel = ys >= r_max - 20
        if int(np.count_nonzero(sel)) < 6:
            return wall_mask
        pts_px = np.column_stack([xs[sel], ys[sel]]).astype(np.float32)
        vx, vy, x0, y0 = [
            float(v) for v in cv2.fitLine(pts_px, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        ]
        if abs(vy) < (0.70 if allow_interior_extend else 0.45):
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
        """Urban 2D geodesic right-lane extractor handling zebras, 4-way intersections, T-junctions & curves."""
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

        # Snapshot raw BEV mask & metric grids before _clean_iso_mask erases zebra crossings
        self.last_iso_mask_raw = iso_mask.copy()
        self.last_iso_x_m = x_m
        self.last_iso_y_m = y_m
        self.last_M_iso = _M_iso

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
        cx_i = iso_w // 2

        # Distinguish open straight / 4-way intersections from T-junction dead-ends & tight curves
        c_band = sol_wall[int(0.22 * iso_h) :, max(0, cx_i - 12) : min(iso_w, cx_i + 13)]
        dead_end_ahead = bool(np.any(np.sum(c_band, axis=1) >= 12))
        city_straight_open = not dead_end_ahead

        if city_straight_open:
            # Suppress purely horizontal cross-street borders so intersection stubs never pollute walls
            horiz_bars = cv2.morphologyEx(sol_iso, cv2.MORPH_OPEN, self._k_horiz11)
            if np.any(horiz_bars):
                horiz_zone = cv2.dilate(horiz_bars, self._k_dil3) > 0
                sol_iso = sol_iso.copy()
                sol_iso[horiz_zone] = 0
            # Seal vertical road borders straight down across open 4-way intersection gaps before flood-fill
            n_vc, v_lbl, v_stats, _ = cv2.connectedComponentsWithStats(sol_iso, connectivity=8)
            sol_sealed = sol_iso.copy()
            for vid in range(1, n_vc):
                vx0 = int(v_stats[vid, cv2.CC_STAT_LEFT])
                vy0 = int(v_stats[vid, cv2.CC_STAT_TOP])
                vw = int(v_stats[vid, cv2.CC_STAT_WIDTH])
                vh = int(v_stats[vid, cv2.CC_STAT_HEIGHT])
                if vh < 18 or vh < int(1.4 * vw):
                    continue
                r_end_v = vy0 + vh - 1
                if r_end_v >= iso_h - 3:
                    continue
                ys_v, xs_v = np.where(v_lbl[vy0 : vy0 + vh, vx0 : vx0 + vw] == vid)
                ys_v = ys_v + vy0
                xs_v = xs_v + vx0
                if len(ys_v) < 10:
                    continue
                pts_v = np.column_stack([xs_v, ys_v]).astype(np.float32)
                dvx, dvy, lx0, ly0 = [
                    float(v) for v in cv2.fitLine(pts_v, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
                ]
                if abs(dvy) < 0.75:
                    continue
                if dvy < 0.0:
                    dvx, dvy = -dvx, -dvy
                p0 = (int(round(lx0 + (r_end_v - ly0) * (dvx / dvy))), r_end_v)
                c_bot = int(round(lx0 + ((iso_h - 1) - ly0) * (dvx / dvy)))
                if -20 <= c_bot < iso_w + 20:
                    cv2.line(sol_sealed, p0, (c_bot, iso_h - 1), 255, thickness=2)
            sol_iso = sol_sealed
            sol_exact_iso = (sol_iso > 0).astype(np.uint8)
            sol_wall = cv2.dilate(sol_iso, self._k_dil5) > 0

        # Allow drivable pass-through over erased zebra crossings and dashed lines (iso_mask > 0 & ~sol_wall)
        free_iso = fov_iso & (~sol_wall) & ((iso_gray < 130) | (iso_mask > 0))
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
                turn_sign = -1.0
            k_mag = min(0.22, max(0.19, 1.0 / max(4.5, r_min_w - 0.5)))
            k_use = float(
                np.clip(0.70 * (turn_sign * k_mag) + 0.30 * self._corridor_k_ema, -0.22, 0.22)
            )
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

        split = self._split_city_corridor_walls(
            corridor,
            geo,
            sol_wall,
            sol_exact_iso,
            x_m,
            y_m,
            iso_h,
            iso_w,
            prefer_right_branch=not city_straight_open,
        )
        if split is None:
            return _wall_tangent_fallback()
        has_L, has_R, wall_L, wall_R, pts_L_ord, _pts_R_ord = split

        n_L = int(np.count_nonzero(wall_L))
        n_R = int(np.count_nonzero(wall_R))

        # 3. Extend FOV-clipped / intersection-gapped borders and compute s_lat
        wall_L_ext = (
            self._extend_city_wall_to_bottom(
                wall_L, fov_iso, iso_h, iso_w, allow_interior_extend=city_straight_open
            )
            if has_L
            else wall_L
        )
        wall_R_ext = (
            self._extend_city_wall_to_bottom(
                wall_R, fov_iso, iso_h, iso_w, allow_interior_extend=city_straight_open
            )
            if has_R
            else wall_R
        )
        d_R = (
            self._distance_to_wall_top_extended(wall_R_ext, iso_h, iso_w)
            if has_R
            else np.full((iso_h, iso_w), 99.0, np.float32)
        )
        d_L = (
            self._distance_to_wall_top_extended(wall_L_ext, iso_h, iso_w)
            if has_L
            else np.full((iso_h, iso_w), 99.0, np.float32)
        )
        if has_R and has_L:
            c_R = float(np.clip((n_R - 8.0) / 24.0, 0.0, 1.0))
            c_L = float(np.clip((n_L - 8.0) / 24.0, 0.0, 1.0))
            ys_le, xs_le = np.where(wall_L_ext)
            ys_re, xs_re = np.where(wall_R_ext)
            il_top, il_bot = int(np.argmin(ys_le)), int(np.argmax(ys_le))
            ir_top, ir_bot = int(np.argmin(ys_re)), int(np.argmax(ys_re))
            d_end_L = np.full_like(d_L, 99.0)
            if ys_le[il_top] > 10:
                d_end_L = np.minimum(
                    d_end_L,
                    np.hypot(
                        x_m - x_m[ys_le[il_top], xs_le[il_top]],
                        y_m - y_m[ys_le[il_top], xs_le[il_top]],
                    ),
                )
            if ys_le[il_bot] < iso_h - 3:
                d_end_L = np.minimum(
                    d_end_L,
                    np.hypot(
                        x_m - x_m[ys_le[il_bot], xs_le[il_bot]],
                        y_m - y_m[ys_le[il_bot], xs_le[il_bot]],
                    ),
                )
            d_end_R = np.full_like(d_R, 99.0)
            if ys_re[ir_top] > 10:
                d_end_R = np.minimum(
                    d_end_R,
                    np.hypot(
                        x_m - x_m[ys_re[ir_top], xs_re[ir_top]],
                        y_m - y_m[ys_re[ir_top], xs_re[ir_top]],
                    ),
                )
            if ys_re[ir_bot] < iso_h - 3:
                d_end_R = np.minimum(
                    d_end_R,
                    np.hypot(
                        x_m - x_m[ys_re[ir_bot], xs_re[ir_bot]],
                        y_m - y_m[ys_re[ir_bot], xs_re[ir_bot]],
                    ),
                )
            w_int_L = np.clip(np.maximum(0.0, d_end_L - d_L) / 0.35, 0.01, 1.0)
            w_int_R = np.clip(np.maximum(0.0, d_end_R - d_R) / 0.35, 0.01, 1.0)
            w_L = np.maximum(1e-4, c_L * w_int_L)
            w_R = np.maximum(1e-4, c_R * w_int_R)
            both_int = corr_bool & (w_int_L > 0.5) & (w_int_R > 0.5)
            if int(np.count_nonzero(both_int)) >= 20:
                med_w_raw = float(np.median((d_R + d_L)[both_int]))
                self._med_w_ema = (
                    med_w_raw
                    if self._med_w_ema is None
                    else (0.35 * med_w_raw + 0.65 * self._med_w_ema)
                )
            med_w_eff = W_road if self._med_w_ema is None else self._med_w_ema
            beta = float(np.clip((med_w_eff - 1.25 * W_lane) / (0.35 * W_lane), 0.0, 1.0))
            s_1L = W_lane * (d_R / np.maximum(0.5, d_R + d_L))
            s_2L = (w_R * d_R + w_L * (W_road - d_L)) / np.maximum(1e-4, w_R + w_L)
            s_lat = (1.0 - beta) * s_1L + beta * s_2L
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
        valid_reach = corr_bool & ((d_R <= s_hi + 0.75) if has_R else (d_L <= W_road + 0.6))
        rl_u8 = (valid_reach & (s_lat >= s_lo) & (s_lat <= s_hi)).astype(np.uint8)
        rl_u8[:4, :] = 0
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
                rl_best = max(range(1, nr), key=lambda lid: int(r_stats[lid, cv2.CC_STAT_AREA]))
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
            border_mask = (ys_rl <= 6) | (xs_rl <= 5) | (xs_rl >= iso_w - 6)
            side_far_mask = fov_side_iso[ys_rl, xs_rl] & (ys_rl < (iso_h // 2))
            border_hits = np.bincount(rings, weights=border_mask.astype(np.float64), minlength=n_r)
            side_far_hits = np.bincount(
                rings, weights=side_far_mask.astype(np.float64), minlength=n_r
            )
            s_ring = s_lat[ys_rl, xs_rl]
            s_min = np.full(n_r, 99.0, dtype=np.float32)
            s_max = np.full(n_r, -99.0, dtype=np.float32)
            np.minimum.at(s_min, rings, s_ring)
            np.maximum.at(s_max, rings, s_ring)
            err = np.abs(s_ring - target_s)
            min_err = np.full(n_r, 99.0, dtype=np.float32)
            np.minimum.at(min_err, rings, err)
            w = np.exp(-0.5 * (err / 0.25) ** 2)
            w_sum = np.bincount(rings, weights=w, minlength=n_r)
            wx_sum = np.bincount(rings, weights=w * x_m[ys_rl, xs_rl], minlength=n_r)
            wy_sum = np.bincount(rings, weights=w * y_m[ys_rl, xs_rl], minlength=n_r)
            pts = []
            for s in range(n_r):
                if counts[s] < 8 or min_err[s] > 0.50 or w_sum[s] < 1e-4:
                    continue
                if s >= 2 and (border_hits[s] / counts[s]) > 0.04:
                    break
                if s >= 5 and (
                    (side_far_hits[s] / counts[s]) > 0.20
                    or s_min[s] > target_s - 0.05
                    or s_max[s] < target_s + 0.05
                ):
                    break
                pts.append((float(wx_sum[s] / w_sum[s]), float(wy_sum[s] / w_sum[s])))
            for _ in range(3):
                if len(pts) < 5:
                    break
                th_prev = math.atan2(pts[-2][1] - pts[-3][1], pts[-2][0] - pts[-3][0])
                th_tip = math.atan2(pts[-1][1] - pts[-2][1], pts[-1][0] - pts[-2][0])
                d_th = math.atan2(math.sin(th_tip - th_prev), math.cos(th_tip - th_prev))
                if abs(d_th) > 0.25:
                    pts.pop()
                else:
                    break
            return pts

        col_mid = corridor[:, max(0, cx_i - 2) : min(iso_w, cx_i + 3)].max(axis=1)
        str_clr = float(self.cfg.bev_x_offset_m)
        for ri in range(iso_h - 1, -1, -1):
            if col_mid[ri] > 0:
                str_clr = float(x_m[ri, cx_i])
            elif ri < iso_h - 4:
                break

        base_s = 0.56 * W_lane + float(target_lane_offset_m)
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
                th1 = math.atan2(
                    float(Qt[-1, 1] - Qt[-1 - kn, 1]), float(Qt[-1, 0] - Qt[-1 - kn, 0])
                )
                dth_signed = math.atan2(math.sin(th1 - th0), math.cos(th1 - th0))
                dy_net = float(Qt[-1, 1] - Qt[0, 1])
                if dy_net < -0.30:
                    dth_signed = -abs(dth_signed)
                elif dy_net > 0.30:
                    dth_signed = abs(dth_signed)
                k_geom = abs(dth_signed) / max(2.2, arc_len * 0.80)

        turn_in_clr = 9.4
        right_curb_stub = (
            int(
                np.count_nonzero(
                    (all_iso_u8 > 0) & (x_m <= 5.4) & (y_m <= -1.0) & (y_m >= -2.3)
                )
            )
            >= 6
        )
        right_wall_blocking = right_curb_stub or bool(
            has_R and np.any(wall_R & (x_m <= 5.8) & (y_m >= -2.2))
        )
        if self._in_apex_latch:
            in_tight_right_apex = (
                (not right_wall_blocking)
                and has_L
                and (not has_R)
                and (str_clr <= 12.4 and len(Q_vis_pts) < 22)
            )
        else:
            in_tight_right_apex = (
                (not right_wall_blocking)
                and has_L
                and (not has_R)
                and (str_clr <= 8.4 and len(Q_vis_pts) < 22)
            )
        self._in_apex_latch = in_tight_right_apex
        self._hp_approach_frames = 0
        hold_wide_entry = False
        k_right = max(
            0.0,
            -self._corridor_k_ema,
            k_geom if dth_signed < -0.15 else 0.0,
        )
        offtrack_comp = min(0.32, 1.5 * k_right)
        effective_s = base_s + offtrack_comp
        Q_pts = _trace_centerline(effective_s) if offtrack_comp > 0.05 else Q_vis_pts
        if len(Q_pts) < 3:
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
                th1 = math.atan2(
                    float(Q[-1, 1] - Q[-1 - kn, 1]), float(Q[-1, 0] - Q[-1 - kn, 0])
                )
                dth = math.atan2(math.sin(th1 - th0), math.cos(th1 - th0))
                dy_q = float(Q[-1, 1] - Q[0, 1])
                y_mean_q = float(np.mean(Q[:, 1]))
                if dy_q < -0.30 or y_mean_q < -0.15:
                    dth_signed = -abs(dth)
                elif dy_q > 0.30 or y_mean_q > 0.15:
                    dth_signed = abs(dth)
                else:
                    dth_signed = math.copysign(
                        abs(dth), y_mean_q if abs(y_mean_q) > 1e-3 else -1.0
                    )
                k_geom = abs(dth_signed) / max(2.0, arc_len * 0.80)

        # True vehicle-frame lateral deviation
        bot_ego_mask = corr_bool[iso_h - 8 :, max(0, cx_i - 4) : min(iso_w, cx_i + 5)]
        if np.any(bot_ego_mask):
            s_ego = float(
                np.median(
                    s_lat[iso_h - 8 :, max(0, cx_i - 4) : min(iso_w, cx_i + 5)][bot_ego_mask]
                )
            )
            if not has_R:
                # When right wall is missing (T-junction/intersection), d_L from far back-wall
                # can make W_road - d_L negative and invent huge fake +lat (hard-left steer).
                s_ego = max(0.0, s_ego)
            y_bot = effective_s - s_ego
            e_true_raw = float(np.clip(y_bot, -3.5, 3.5))
            if in_tight_right_apex:
                e_true_raw = min(e_true_raw, 0.0)
            if (not city_straight_open) and str_clr <= 12.5:
                e_true_raw = min(e_true_raw, 0.15)
        else:
            e_true_raw = float(np.clip(Q[0, 1], -3.5, 3.5))
            if (not city_straight_open) and str_clr <= 12.5:
                e_true_raw = min(e_true_raw, 0.15)
        if not (has_L and has_R):
            # Reject single-frame intersection gap spikes when a side boundary opens up
            e_true_raw = float(
                np.clip(e_true_raw, self._lat_err_ema - 0.60, self._lat_err_ema + 0.60)
            )
            self._lat_err_ema = 0.30 * e_true_raw + 0.70 * self._lat_err_ema
        else:
            self._lat_err_ema = 0.55 * e_true_raw + 0.45 * self._lat_err_ema

        # 5. Pure Pursuit curvature + urban T-junction turn-in
        dists = np.hypot(Q[:, 0], Q[:, 1])
        k_curve_est = max(abs(self._corridor_k_ema), k_geom)
        ld_min = max(4.6, float(self.cfg.bev_x_offset_m) + 0.4)
        ld_max = max(6.4, float(self.cfg.bev_x_offset_m) + 2.0)
        ld_base = float(np.clip(ld_max / (1.0 + 2.0 * k_curve_est), ld_min, ld_max))
        if str_clr > 7.5 and k_geom > 0.08:
            ld_tgt = min(ld_base, max(ld_min, str_clr - 1.5))
        else:
            ld_tgt = ld_base
        idx_pp = int(np.argmin(np.abs(dists - ld_tgt)))
        xp, yp = float(Q[idx_pp, 0]), float(Q[idx_pp, 1])
        k_pp = float(np.clip((2.0 * yp) / max(4.0, xp * xp + yp * yp), -0.28, 0.28))

        if right_wall_blocking and k_geom > 0.10 and k_pp < -0.020:
            k_pp = -0.020

        if (not right_wall_blocking) and k_geom > 0.06 and abs(dth_signed) > 0.25:
            far_mask_entry = (dists >= ld_tgt) & (dists <= 7.5)
            if np.any(far_mask_entry):
                qf_e = Q[far_mask_entry]
                k_vals = (2.0 * qf_e[:, 1]) / np.maximum(4.0, qf_e[:, 0] ** 2 + qf_e[:, 1] ** 2)
                w_far = 0.45 if (str_clr <= 10.5 or k_geom > 0.12) else 0.30
                if dth_signed < 0.0:
                    k_far_e = float(np.min(k_vals))
                    if k_far_e < k_pp:
                        k_pp = float(np.clip((1.0 - w_far) * k_pp + w_far * k_far_e, -0.28, 0.28))
                else:
                    k_far_e = float(np.max(k_vals))
                    if k_far_e > k_pp:
                        k_pp = float(np.clip((1.0 - w_far) * k_pp + w_far * k_far_e, -0.28, 0.28))

        if in_tight_right_apex:
            far_mask = (dists >= ld_tgt) & (dists <= 9.0)
            if np.any(far_mask):
                qf = Q[far_mask]
                k_far = float(
                    np.min((2.0 * qf[:, 1]) / np.maximum(4.0, qf[:, 0] ** 2 + qf[:, 1] ** 2))
                )
                if k_far < k_pp:
                    k_pp = float(np.clip(0.35 * k_pp + 0.65 * k_far, -0.28, 0.28))
            r_chord = max(
                3.5,
                (str_clr * str_clr - 2.25 * W_lane * W_lane) / max(1.0, 3.0 * W_lane),
            )
            k_wall = min(0.28, 1.0 / r_chord)
            if str_clr <= 11.4:
                k_wall = max(k_wall, 0.21)
            k_pp = min(k_pp, -k_wall)

        if (not right_wall_blocking) and str_clr <= turn_in_clr and k_geom > 0.085 and abs(dth_signed) > 0.35:
            k_bend = math.copysign(min(0.28, 1.50 * k_geom), dth_signed)
            if dth_signed < 0.0:
                k_pp = min(k_pp, k_bend)
            else:
                k_pp = max(k_pp, k_bend)

        # T-junction / 90-deg dead-end progressive turn-in once right corner clears
        if (not city_straight_open) and (not right_wall_blocking) and str_clr <= 10.5:
            turn_dir = 1.0 if dth_signed > 0.35 else -1.0
            k_tj = min(0.28, 1.0 / max(3.6, str_clr - 4.0))
            if turn_dir < 0.0:
                k_pp = min(k_pp, -k_tj)
            else:
                k_pp = max(k_pp, k_tj)

        k_clr_spd = (
            min(0.28, max(0.0, (14.5 - str_clr) / 4.2) * 0.28)
            if str_clr < 14.5
            else 0.0
        )

        self._corridor_k_ema = 0.78 * k_pp + 0.22 * self._corridor_k_ema
        k_use = float(np.clip(self._corridor_k_ema, -0.28, 0.28))
        k_spd = max(
            abs(k_use),
            min(0.28, 1.25 * k_geom),
            k_clr_spd,
        )
        q_draw_m = (
            self._trim_hud_tail_hooks(
                self._resample_smooth_polyline(Q_vis_pts, step_m=0.45), k_use
            )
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
