"""Finite State Machine (FSM) for dynamic lane keeping, overtaking, and emergency stopping."""

from dataclasses import dataclass
from enum import Enum
import math
import time
from typing import Optional

from .config import RacingConfig
from .obstacle_fusion import FusionResult


class BehaviorState(str, Enum):
    LANE_KEEP = "LANE_KEEP"
    EVALUATE_OVERTAKE = "EVALUATE_OVERTAKE"
    LANE_CHANGE_LEFT = "LANE_CHANGE_LEFT"
    LANE_CHANGE_RIGHT = "LANE_CHANGE_RIGHT"
    FOLLOW_DECEL = "FOLLOW_DECEL"
    EMERGENCY_STOP = "EMERGENCY_STOP"


@dataclass
class BehaviorCommand:
    state: BehaviorState
    target_lane_offset_m: float  # +left, -right relative to current detected ego-lane center
    speed_limit_kmh: float
    emergency_brake: bool
    reason: str
    lane_change_completed: bool = False


class BehaviorPlanner:
    """Coordinates lane keeping, safe overtaking, and deterministic obstacle stopping."""

    def __init__(self, config: Optional[RacingConfig] = None):
        self.cfg = config or RacingConfig()
        self.state: BehaviorState = BehaviorState.LANE_KEEP
        self._lc_elapsed_s: float = 0.0
        self._lc_dir: int = 0  # +1 left, -1 right
        self._clear_counter: int = 0
        self._cooldown_remaining_s: float = 0.0
        self._last_time: float = time.monotonic()

    def _cosine_ramp(self, progress: float) -> float:
        p = max(0.0, min(1.0, progress))
        return 0.5 * (1.0 - math.cos(math.pi * p))

    def update(
        self,
        fusion: FusionResult,
        current_speed_kmh: float,
        dt: Optional[float] = None,
        lane_lat_err_m: Optional[float] = None,
    ) -> BehaviorCommand:
        now = time.monotonic()
        if dt is None:
            dt = max(0.005, min(0.2, now - self._last_time))
        self._last_time = now

        if self._cooldown_remaining_s > 0.0:
            self._cooldown_remaining_s = max(0.0, self._cooldown_remaining_s - dt)

        ego_obs = fusion.ego_obstacle
        obs_dist = ego_obs.x_fwd_m if ego_obs is not None else float("inf")
        ttc = fusion.ego_ttc_sec

        # 1. Hard Emergency Stop Check (highest priority)
        in_lane_change = self.state in (
            BehaviorState.LANE_CHANGE_LEFT,
            BehaviorState.LANE_CHANGE_RIGHT,
        )
        lc_progress = (
            self._lc_elapsed_s / max(0.2, self.cfg.lane_change_duration_sec)
            if in_lane_change
            else 0.0
        )

        # If we are already >50% into a clear adjacent lane, don't abort for the old-lane obstacle
        adj_clear = fusion.left_lane_clear or fusion.right_lane_clear
        too_close_for_lc = obs_dist <= self.cfg.emergency_stop_distance_m or (
            ttc <= self.cfg.min_ttc_sec and (not adj_clear or obs_dist <= 11.0)
        )
        emergency_trigger = (
            ego_obs is not None
            and too_close_for_lc
            and not (in_lane_change and lc_progress >= 0.5)
        )

        if emergency_trigger:
            self.state = BehaviorState.EMERGENCY_STOP
            self._clear_counter = 0
            self._lc_elapsed_s = 0.0
            self._lc_dir = 0
            return BehaviorCommand(
                state=self.state,
                target_lane_offset_m=0.0,
                speed_limit_kmh=0.0,
                emergency_brake=True,
                reason=f"E-STOP: {ego_obs.label} at {obs_dist:.1f}m (TTC={ttc:.2f}s)",
            )

        # 2. Emergency Stop Recovery (require clear_frames consecutive clear frames)
        if self.state == BehaviorState.EMERGENCY_STOP:
            if ego_obs is None or obs_dist > self.cfg.emergency_stop_distance_m + 2.0:
                self._clear_counter += 1
            else:
                self._clear_counter = 0

            if self._clear_counter >= self.cfg.clear_frames:
                self.state = BehaviorState.LANE_KEEP
                self._clear_counter = 0
            else:
                return BehaviorCommand(
                    state=self.state,
                    target_lane_offset_m=0.0,
                    speed_limit_kmh=0.0,
                    emergency_brake=True,
                    reason=f"HOLD STOP (clear {self._clear_counter}/{self.cfg.clear_frames})",
                )

        # 3. Active Lane Change Execution
        if in_lane_change:
            # Verify target lane remains clear during early phase
            target_clear = (
                fusion.left_lane_clear if self._lc_dir > 0 else fusion.right_lane_clear
            )
            if not target_clear and lc_progress < 0.45:
                self.state = BehaviorState.FOLLOW_DECEL
                self._lc_elapsed_s = 0.0
                self._lc_dir = 0
                return BehaviorCommand(
                    state=self.state,
                    target_lane_offset_m=0.0,
                    speed_limit_kmh=self.cfg.follow_min_speed_kmh,
                    emergency_brake=False,
                    reason="Aborted lane change: target lane occupied",
                )

            self._lc_elapsed_s += dt
            progress = self._lc_elapsed_s / max(0.2, self.cfg.lane_change_duration_sec)
            crossed_into_new_lane = (
                progress >= 0.45
                and lane_lat_err_m is not None
                and (float(self._lc_dir) * lane_lat_err_m >= -0.15)
            )
            if progress >= 1.0 or crossed_into_new_lane:
                self.state = BehaviorState.LANE_KEEP
                self._lc_elapsed_s = 0.0
                self._lc_dir = 0
                self._cooldown_remaining_s = self.cfg.lane_change_cooldown_sec
                return BehaviorCommand(
                    state=self.state,
                    target_lane_offset_m=0.0,
                    speed_limit_kmh=self.cfg.cruise_speed_kmh,
                    emergency_brake=False,
                    reason="Lane change complete",
                    lane_change_completed=not crossed_into_new_lane,
                )

            offset = float(self._lc_dir) * self.cfg.lane_width_m * self._cosine_ramp(progress)
            return BehaviorCommand(
                state=self.state,
                target_lane_offset_m=offset,
                speed_limit_kmh=self.cfg.lane_change_speed_kmh,
                emergency_brake=False,
                reason=f"Changing lane ({int(progress * 100)}%)",
            )

        # 4. Obstacle within Decision Distance -> Evaluate Overtake or Follow/Decel
        if ego_obs is not None and obs_dist <= self.cfg.decision_distance_m:
            can_lc = self._cooldown_remaining_s <= 0.0
            pref_left = self.cfg.preferred_overtake_side == "left"

            chosen_dir = 0
            if can_lc:
                if pref_left:
                    if fusion.left_lane_clear:
                        chosen_dir = 1
                    elif fusion.right_lane_clear:
                        chosen_dir = -1
                else:
                    if fusion.right_lane_clear:
                        chosen_dir = -1
                    elif fusion.left_lane_clear:
                        chosen_dir = 1

            if chosen_dir != 0:
                self._lc_dir = chosen_dir
                self._lc_elapsed_s = dt
                self.state = (
                    BehaviorState.LANE_CHANGE_LEFT
                    if chosen_dir > 0
                    else BehaviorState.LANE_CHANGE_RIGHT
                )
                offset = float(chosen_dir) * self.cfg.lane_width_m * self._cosine_ramp(
                    dt / max(0.2, self.cfg.lane_change_duration_sec)
                )
                return BehaviorCommand(
                    state=self.state,
                    target_lane_offset_m=offset,
                    speed_limit_kmh=self.cfg.lane_change_speed_kmh,
                    emergency_brake=False,
                    reason=f"Overtaking {ego_obs.label} at {obs_dist:.1f}m",
                )

            # Adjacent lanes blocked -> smooth deceleration / following
            self.state = BehaviorState.FOLLOW_DECEL
            span = max(1.0, self.cfg.decision_distance_m - self.cfg.emergency_stop_distance_m)
            ratio = max(0.0, min(1.0, (obs_dist - self.cfg.emergency_stop_distance_m) / span))
            follow_speed = self.cfg.follow_min_speed_kmh + ratio * (
                self.cfg.lane_change_speed_kmh - self.cfg.follow_min_speed_kmh
            )
            return BehaviorCommand(
                state=self.state,
                target_lane_offset_m=0.0,
                speed_limit_kmh=follow_speed,
                emergency_brake=False,
                reason=f"Following/Decel ({obs_dist:.1f}m, adj blocked)",
            )

        # 5. Clear Road -> Cruise in Lane
        self.state = BehaviorState.LANE_KEEP
        return BehaviorCommand(
            state=self.state,
            target_lane_offset_m=0.0,
            speed_limit_kmh=self.cfg.cruise_speed_kmh,
            emergency_brake=False,
            reason="Clear track",
        )

    def reset(self) -> None:
        self.state = BehaviorState.LANE_KEEP
        self._lc_elapsed_s = 0.0
        self._lc_dir = 0
        self._clear_counter = 0
        self._cooldown_remaining_s = 0.0
        self._last_time = time.monotonic()
