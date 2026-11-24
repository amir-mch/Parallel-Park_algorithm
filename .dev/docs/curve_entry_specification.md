# EGM Specification: Hairpin Curve Entry & Kinematic Cornering Verification
**Author / Context:** The Elephant (Long-Horizon Architecture & Context Session)
**Target Component:** `src/avis_racing/lane_detector.py` & `src/avis_racing/racing_controller.py`
**System Under Test:** Autonomous BMW X5 in Webots `race.wbt` track running TwinLiteNet+ perception stack.

---

## 1. Problem Definition & Physical Invariants

### 1.1. Physical Vehicle Parameters
- Wheelbase: $L = 2.995\text{ m}$
- Maximum Front Wheel Steer Angle: $\delta_{\text{max}} = 0.50\text{ rad} \approx 28.65^\circ$
- Rear Axle Minimum Turning Radius:
  $$R_{\text{min}} = \frac{L}{\tan(\delta_{\text{max}})} = \frac{2.995}{\tan(0.50)} = 5.484\text{ m}$$
- Track Geometry (Hairpin 1):
  - Inner curb radius: $R_{\text{inner}} \approx 3.0\text{ m}$
  - Lane center radius: $R_{\text{center}} \approx 4.5\text{ m}$
  - Outer lane boundary / dashed line: $R_{\text{outer}} \approx 6.0\text{ m}$

### 1.2. The Failure Mode (Pre-Fix)
Prior to the fix (documented in user video `FcurveRec.webm` at $t \approx 21.5\text{s} - 25.0\text{s}$):
- Detection triggered cornering while $12.5\text{ m}$ away on the straight (`str_clr < 12.5`).
- Centerline generator cut inside ($0.45 \times W_{\text{lane}}$) toward the apex too early.
- Resulting trajectory forced the vehicle into a radius $R < 5.48\text{ m}$, leading to inescapable kinematic understeer and off-track ejection.

---

## 2. Invariants & Verification Criteria for Goldfish Audit

The Goldfish auditor must independently verify and certify the following 5 invariants without relying on any developer promises:

1. **Invariant 1: Straightaway Steering Silence**
   While on the straight ($str\_clr \ge 6.5\text{ m}$, bumper $> 1.7\text{ m}$ from apex):
   - Planned curvature $|k_{\text{use}}| \le 0.02\text{ m}^{-1}$
   - Commanded steering $|\delta| \le 0.10\text{ rad}$ (`servo <= +1`)
   - No premature hooking into the right curb.

2. **Invariant 2: Wide-Entry Geometry ($0.58 \times W_{\text{lane}}$)**
   Upon entering the corner:
   - Trajectory generator offsets toward the outer boundary ($0.58 \times W_{\text{lane}}$) rather than cutting inside ($0.45$).
   - Approach radius maintained at $R \ge 6.0\text{ m} > R_{\text{min}}$.

3. **Invariant 3: Late Apex & Full Steering Authority**
   At the apex ($str\_clr < 6.5\text{ m}$):
   - Controller commands full steering authority ($\delta = -0.500\text{ rad}$, `servo = +6`).
   - Speed regulates down to $\le 9.0\text{ km/h}$.

4. **Invariant 4: Track Boundary Integrity (Zero Off-Track Excursions)**
   Throughout the entire hairpin passage (steps 180 to 860):
   - Ground pixels underneath vehicle and side patches must be asphalt, zero grass detection (`grass=False`).
   - Detection status `lost_count == 0`.

5. **Invariant 5: Test Suite Integrity**
   All 27 unit tests in `tests/test_avis_racing.py` and `tests/test_bezier_pipeline.py` must pass with zero failures.
