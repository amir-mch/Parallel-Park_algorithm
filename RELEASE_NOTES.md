# Release Notes

## `v1.0.0-race-final` (Latest Release — 2026-11-27)

### Highlights
- **Strict In-Lane Autonomous Driving (`CitroenCZero`)**:
  - Calibrated for compact `CitroenCZero` (`wheelbase = 2.55 m`, `max_steer = 0.55 rad` / `31.5°`, Ackermann inner wheel `0.629 rad <= 0.631 rad` with zero Webots steering warnings).
  - Removed fake backward-tangent CTE and legacy wide-entry workarounds; added curvature-proportional Ackermann off-tracking compensation (`offtrack_comp`) and inner-curb clearance protection (`right_curb_stub` + `right_wall_blocking`) with tangent-point apex hysteresis.
  - Verified via full-lap ground-truth overhead 4-wheel footprint tracking on `race_track.png` (`lost = 0`, all 4 wheels strictly inside the right lane through both 180° hairpins and both 90° curves).
- **High-Speed Longitudinal Profile & Active Braking**:
  - Straightaway cruise `32 km/h`, 90° curves `~22 km/h` (`max_lateral_accel_mps2 = 3.2 m/s²`), tight 180° hairpins `11.5 km/h` (mean lap speed `18.8 km/h`, `~27 Hz` control loop).
  - Real Webots torque-mode proportional braking (`setThrottle(0.0)` + `setBrakeIntensity`, capped at `0.42` below wheel-lock threshold) for smooth deceleration before hairpins.
  - One-shot Start Gate (`run_webots_race.py`) so the parked Stop Sign never re-triggers after launch.
- **Bleed-Free, Jitter-Free HUD Overlay**:
  - Inset lane ribbon bounds, white-paint alpha suppression, temporal EMA on `_rl_mask_ema`, and interior polyline smoothing in `lane_detector.py` + `visualizer.py` for crisp, flicker-free corner visualization without modifying control behavior.
- **Separated Race & City Stacks**:
  - Standalone `run_webots_race.py` (`avis_racing`) and `run_webots_city.py` (`avis_city`) with `--signs` and `--apriltag` modes.
  - All **28/28** unit tests in `tests/test_avis_racing.py` and `tests/test_avis_city.py` passing.

### Run Commands
```bash
# Race (with Stop-Sign Start Gate)
python3 run_webots_race.py

# City (Traffic Signs or AprilTag 36h11)
python3 run_webots_city.py --signs
python3 run_webots_city.py --apriltag
```

---

## Next Release Roadmap (`v1.1.0` — Planned)

> **Note / یادداشت ریلیز بعدی:**
> در ریلیز بعدی، تمرکز روی پیاده‌سازی **پردازش، تشخیص و عبور از مانع با استفاده از YOLO و/یا Object Detection** خواهد بود (شامل تشخیص موانع و خودروهای ایستا/متحرک در مسیر، ادغام با منطق تغییر لاین و سبقت ایمن در هر دو محیط Race و City).
>
> In the next release, we will implement **obstacle detection and avoidance using YOLO / Object Detection** (detecting static and dynamic obstacles on the track and integrating them cleanly with safe lane-change / overtaking behavior).
