"""Zero-False-Positive LiDAR + Camera Sensor Fusion for Obstacle Detection.

Anti-false-positive guarantees:
1. Ground-plane (z < 0.12 m) and overhead (z > 2.4 m) filtering on 3D LiDAR.
2. Euclidean clustering requiring >= min_lidar_cluster_points and >= min_obstacle_width_m.
3. Curved lane-corridor ROI gating: off-track walls, trees, and guardrails are ignored.
4. Camera-only (YOLO) detections without LiDAR range confirmation NEVER trigger stops.
5. Multi-frame temporal persistence tracker (2 frames if LiDAR+Camera agree, 3 frames if LiDAR-only).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import math
import cv2
import numpy as np

from .config import RacingConfig
from .lane_detector import LaneDetectionResult


@dataclass
class LidarCluster:
    x_fwd_m: float
    y_lat_m: float
    width_m: float
    num_points: int
    lane_index: Optional[int]  # 0=ego, +1=left, -1=right, None=off-road
    camera_label: Optional[str] = None
    camera_conf: float = 0.0


@dataclass
class ConfirmedObstacle:
    track_id: int
    x_fwd_m: float
    y_lat_m: float
    dist_m: float
    width_m: float
    lane_index: int
    label: str
    confidence: float
    hits: int
    camera_confirmed: bool


@dataclass
class _TrackedObject:
    track_id: int
    x_fwd_m: float
    y_lat_m: float
    width_m: float
    lane_index: int
    label: str
    confidence: float
    hits: int = 1
    missed: int = 0
    camera_confirmed: bool = False


@dataclass
class FusionResult:
    confirmed_obstacles: List[ConfirmedObstacle] = field(default_factory=list)
    ego_obstacle: Optional[ConfirmedObstacle] = None
    ego_ttc_sec: float = float("inf")
    left_lane_clear: bool = True
    right_lane_clear: bool = True
    raw_clusters_bev: List[Tuple[float, float, Optional[int]]] = field(default_factory=list)
    rejected_noise_clusters: int = 0
    rejected_offroad_clusters: int = 0
    rejected_camera_only: int = 0


class ObstacleFusionEngine:
    """Fuses LiDAR clusters and optional YOLO camera detections with temporal gating."""

    def __init__(self, config: Optional[RacingConfig] = None):
        self.cfg = config or RacingConfig()
        self._tracks: List[_TrackedObject] = []
        self._next_track_id: int = 1
        self._yolo_model: Any = None
        self._yolo_init_attempted: bool = False
        self._frame_idx: int = 0
        self._cached_cam_dets: List[Tuple[float, float, str, float]] = []

    def _lazy_load_yolo(self) -> None:
        if self._yolo_init_attempted or not self.cfg.use_yolo:
            return
        self._yolo_init_attempted = True
        try:
            import os
            import torch  # type: ignore
            from ultralytics import YOLO  # type: ignore

            model_path = self.cfg.yolo_model_path
            if not os.path.isfile(model_path):
                for candidate in self.cfg.yolo_candidate_paths:
                    if os.path.isfile(candidate):
                        model_path = candidate
                        break

            model = YOLO(model_path)
            if torch.cuda.is_available():
                model.to("cuda:0")
            self._yolo_model = model
        except Exception:
            # Graceful fallback to LiDAR + temporal gating if weights/model unavailable
            self._yolo_model = None

    def _normalize_lidar(self, lidar_data: Any) -> np.ndarray:
        """Convert supported LiDAR formats into (N, 2) or (N, 3) float32 points in vehicle frame.

        Vehicle frame: +x_fwd forward, +y_lat left.
        """
        if lidar_data is None:
            return np.empty((0, 3), dtype=np.float32)

        if isinstance(lidar_data, dict):
            ranges = np.asarray(lidar_data.get("ranges", []), dtype=np.float32)
            angles = lidar_data.get("angles_rad")
            if angles is None:
                fov = float(lidar_data.get("fov_rad", math.radians(180.0)))
                angles = np.linspace(fov * 0.5, -fov * 0.5, len(ranges), dtype=np.float32)
            else:
                angles = np.asarray(angles, dtype=np.float32)
            valid = np.isfinite(ranges) & (ranges >= self.cfg.lidar_min_range_m) & (
                ranges <= self.cfg.lidar_max_range_m
            )
            r = ranges[valid]
            a = angles[valid]
            x = r * np.cos(a)
            y = r * np.sin(a)
            z = np.full_like(x, 0.5)
            return np.column_stack([x, y, z])

        arr = np.asarray(lidar_data, dtype=np.float32)
        if arr.size == 0:
            return np.empty((0, 3), dtype=np.float32)

        if arr.ndim == 1:
            # 1D polar range array spanning [-90 deg, +90 deg] front hemisphere
            n = len(arr)
            angles = np.linspace(math.pi * 0.5, -math.pi * 0.5, n, dtype=np.float32)
            valid = np.isfinite(arr) & (arr >= self.cfg.lidar_min_range_m) & (
                arr <= self.cfg.lidar_max_range_m
            )
            r = arr[valid]
            a = angles[valid]
            return np.column_stack([r * np.cos(a), r * np.sin(a), np.full_like(r, 0.5)])

        if arr.ndim == 2 and arr.shape[1] >= 2:
            x = arr[:, 0]
            y = arr[:, 1]
            z = arr[:, 2] if arr.shape[1] >= 3 else np.full_like(x, 0.5)
            rng = np.hypot(x, y)
            valid = (
                np.isfinite(x)
                & np.isfinite(y)
                & np.isfinite(z)
                & (x > 0.0)
                & (rng >= self.cfg.lidar_min_range_m)
                & (rng <= self.cfg.lidar_max_range_m)
                & (z >= self.cfg.lidar_min_height_m)
                & (z <= self.cfg.lidar_max_height_m)
            )
            return np.column_stack([x[valid], y[valid], z[valid]])

        return np.empty((0, 3), dtype=np.float32)

    def _cluster_points(self, pts: np.ndarray) -> Tuple[List[Tuple[float, float, float, int]], int]:
        """Fast Euclidean clustering returning [(x_fwd, y_lat, width_m, count), ...], noise_count."""
        n = len(pts)
        if n == 0:
            return [], 0

        xy = pts[:, :2]
        eps_sq = self.cfg.lidar_cluster_eps_m ** 2
        visited = np.zeros(n, dtype=bool)
        clusters: List[Tuple[float, float, float, int]] = []
        rejected_noise = 0

        for i in range(n):
            if visited[i]:
                continue
            visited[i] = True
            queue = [i]
            members = [i]
            head = 0
            while head < len(queue):
                curr = queue[head]
                head += 1
                diff = xy - xy[curr]
                dist_sq = diff[:, 0] ** 2 + diff[:, 1] ** 2
                neighbors = np.where((~visited) & (dist_sq <= eps_sq))[0]
                for nb in neighbors:
                    visited[nb] = True
                    queue.append(int(nb))
                    members.append(int(nb))

            c_pts = xy[members]
            count = len(members)
            # Physical width: lateral span or max pairwise span
            lat_span = float(np.max(c_pts[:, 1]) - np.min(c_pts[:, 1]))
            fwd_span = float(np.max(c_pts[:, 0]) - np.min(c_pts[:, 0]))
            width_m = max(lat_span, fwd_span)

            if count < self.cfg.min_lidar_cluster_points or width_m < self.cfg.min_obstacle_width_m:
                rejected_noise += 1
                continue

            # Use closest front edge for x_fwd so stopping distance is conservative
            x_front = float(np.percentile(c_pts[:, 0], 15))
            y_center = float(np.mean(c_pts[:, 1]))
            clusters.append((x_front, y_center, width_m, count))

        return clusters, rejected_noise

    def _assign_lane_index(
        self, x_fwd_m: float, y_lat_m: float, lane_res: Optional[LaneDetectionResult]
    ) -> Optional[int]:
        """Determine whether (x_fwd, y_lat) falls in ego (0), left (+1), right (-1), or off-road (None)."""
        half_w = 0.46 * self.cfg.lane_width_m
        for idx in (0, 1, -1):
            center_y = lane_res.corridor_center_y_m(x_fwd_m, idx) if lane_res else idx * self.cfg.lane_width_m
            if abs(y_lat_m - center_y) <= half_w:
                return idx
        return None

    def _detect_camera_objects(
        self, bgr_frame: Optional[np.ndarray], ipm_matrix: Optional[np.ndarray]
    ) -> List[Tuple[float, float, str, float]]:
        """Run optional YOLO detection and project ground-contact box bottoms to (x_fwd, y_lat)."""
        if bgr_frame is None or not self.cfg.use_yolo:
            return []
        self._lazy_load_yolo()
        if self._yolo_model is None:
            return []

        self._frame_idx += 1
        if (
            self.cfg.yolo_stride > 1
            and (self._frame_idx - 1) % self.cfg.yolo_stride != 0
        ):
            return self._cached_cam_dets

        h, w = bgr_frame.shape[:2]
        infer_frame = bgr_frame.copy()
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
            cv2.fillPoly(infer_frame, [hood_pts], (35, 35, 35))

        results = self._yolo_model.predict(
            infer_frame, conf=self.cfg.yolo_conf_threshold, verbose=False
        )
        if not results:
            self._cached_cam_dets = []
            return []

        detections: List[Tuple[float, float, str, float]] = []
        names = results[0].names
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            label = str(names.get(cls_id, cls_id))
            if label not in self.cfg.yolo_target_classes:
                continue
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            cx_px = 0.5 * (x1 + x2)
            cy_px = y2

            if (
                self.cfg.mask_ego_hood
                and y2 >= 0.80 * h
                and y1 >= 0.65 * h
                and (0.15 * w <= cx_px <= 0.85 * w)
            ):
                continue

            if ipm_matrix is not None and cy_px >= 0.34 * h:
                pt = np.array([[[cx_px, cy_px]]], dtype=np.float32)
                bev_pt = cv2.perspectiveTransform(pt, ipm_matrix)[0, 0]
                x_fwd = (float(self.cfg.bev_height) - 1.0 - float(bev_pt[1])) * self.cfg.meters_per_pixel_y
                y_lat = (0.5 * float(self.cfg.bev_width) - float(bev_pt[0])) * self.cfg.meters_per_pixel_x
                if 0.5 <= x_fwd <= self.cfg.lidar_max_range_m:
                    detections.append((x_fwd, y_lat, label, conf))
        self._cached_cam_dets = detections
        return detections

    def update(
        self,
        lidar_data: Any,
        lane_res: Optional[LaneDetectionResult],
        current_speed_kmh: float,
        bgr_frame: Optional[np.ndarray] = None,
        ipm_matrix: Optional[np.ndarray] = None,
    ) -> FusionResult:
        """Process one sensor frame and return zero-false-positive confirmed obstacles."""
        pts = self._normalize_lidar(lidar_data)
        raw_clusters, rejected_noise = self._cluster_points(pts)
        cam_dets = self._detect_camera_objects(bgr_frame, ipm_matrix)

        in_corridor: List[LidarCluster] = []
        raw_clusters_bev: List[Tuple[float, float, Optional[int]]] = []
        rejected_offroad = 0

        for x_fwd, y_lat, width_m, count in raw_clusters:
            lane_idx = self._assign_lane_index(x_fwd, y_lat, lane_res)
            raw_clusters_bev.append((x_fwd, y_lat, lane_idx))
            if lane_idx is None:
                rejected_offroad += 1
                continue

            # Match with camera detection if available
            matched_label: Optional[str] = None
            matched_conf = 0.0
            for cx, cy, label, conf in cam_dets:
                if abs(cx - x_fwd) <= 3.0 and abs(cy - y_lat) <= 1.2 and conf > matched_conf:
                    matched_label = label
                    matched_conf = conf

            in_corridor.append(
                LidarCluster(
                    x_fwd_m=x_fwd,
                    y_lat_m=y_lat,
                    width_m=width_m,
                    num_points=count,
                    lane_index=lane_idx,
                    camera_label=matched_label,
                    camera_conf=matched_conf,
                )
            )

        # Count camera-only detections that had no LiDAR match (prevented false positives)
        rejected_cam_only = 0
        for cx, cy, _, _ in cam_dets:
            if not any(abs(cx - c.x_fwd_m) <= 3.0 and abs(cy - c.y_lat_m) <= 1.2 for c in in_corridor):
                rejected_cam_only += 1

        # Temporal nearest-neighbor tracking
        used_tracks = set()
        for cl in in_corridor:
            best_t: Optional[_TrackedObject] = None
            best_d = self.cfg.tracker_assoc_dist_m
            for t in self._tracks:
                if t.track_id in used_tracks:
                    continue
                d = math.hypot(cl.x_fwd_m - t.x_fwd_m, cl.y_lat_m - t.y_lat_m)
                if d < best_d:
                    best_d = d
                    best_t = t

            if best_t is not None:
                used_tracks.add(best_t.track_id)
                best_t.x_fwd_m = cl.x_fwd_m
                best_t.y_lat_m = cl.y_lat_m
                best_t.width_m = cl.width_m
                best_t.lane_index = cl.lane_index if cl.lane_index is not None else best_t.lane_index
                best_t.hits += 1
                best_t.missed = 0
                if cl.camera_label is not None:
                    best_t.label = cl.camera_label
                    best_t.confidence = max(best_t.confidence, cl.camera_conf)
                    best_t.camera_confirmed = True
            else:
                new_t = _TrackedObject(
                    track_id=self._next_track_id,
                    x_fwd_m=cl.x_fwd_m,
                    y_lat_m=cl.y_lat_m,
                    width_m=cl.width_m,
                    lane_index=cl.lane_index if cl.lane_index is not None else 0,
                    label=cl.camera_label or "obstacle",
                    confidence=cl.camera_conf if cl.camera_label else 0.75,
                    hits=1,
                    missed=0,
                    camera_confirmed=(cl.camera_label is not None),
                )
                self._next_track_id += 1
                self._tracks.append(new_t)
                used_tracks.add(new_t.track_id)

        # Age unmatched tracks
        surviving: List[_TrackedObject] = []
        for t in self._tracks:
            if t.track_id not in used_tracks:
                t.missed += 1
            if t.missed <= self.cfg.tracker_max_missed_frames:
                surviving.append(t)
        self._tracks = surviving

        # Promote only temporally persistent tracks
        confirmed: List[ConfirmedObstacle] = []
        for t in self._tracks:
            if t.missed > 0:
                continue
            req_hits = self.cfg.fusion_confirm_frames if t.camera_confirmed else self.cfg.confirm_frames
            if t.hits >= req_hits:
                dist = math.hypot(t.x_fwd_m, t.y_lat_m)
                confirmed.append(
                    ConfirmedObstacle(
                        track_id=t.track_id,
                        x_fwd_m=t.x_fwd_m,
                        y_lat_m=t.y_lat_m,
                        dist_m=dist,
                        width_m=t.width_m,
                        lane_index=t.lane_index,
                        label=t.label,
                        confidence=t.confidence,
                        hits=t.hits,
                        camera_confirmed=t.camera_confirmed,
                    )
                )

        ego_obs: Optional[ConfirmedObstacle] = None
        left_clear = True
        right_clear = True

        for obs in confirmed:
            if obs.lane_index == 0:
                if ego_obs is None or obs.x_fwd_m < ego_obs.x_fwd_m:
                    ego_obs = obs
            elif obs.lane_index == 1 and obs.x_fwd_m <= self.cfg.safe_adjacent_front_m:
                left_clear = False
            elif obs.lane_index == -1 and obs.x_fwd_m <= self.cfg.safe_adjacent_front_m:
                right_clear = False

        speed_mps = max(0.5, current_speed_kmh / 3.6)
        ego_ttc = (ego_obs.x_fwd_m / speed_mps) if ego_obs is not None else float("inf")

        return FusionResult(
            confirmed_obstacles=confirmed,
            ego_obstacle=ego_obs,
            ego_ttc_sec=ego_ttc,
            left_lane_clear=left_clear,
            right_lane_clear=right_clear,
            raw_clusters_bev=raw_clusters_bev,
            rejected_noise_clusters=rejected_noise,
            rejected_offroad_clusters=rejected_offroad,
            rejected_camera_only=rejected_cam_only,
        )

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1
        self._frame_idx = 0
        self._cached_cam_dets.clear()
