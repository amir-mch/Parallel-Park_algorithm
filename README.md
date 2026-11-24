# BézierLaneNet Autonomous Lane Keeping System

This repository provides an end-to-end autonomous driving lane-keeping and trajectory tracking system using **BézierLaneNet** parametric cubic curves, replicated and adapted from the `SelfDrivingCar_Sim` architecture.

## Overview

The vehicle perceives the road boundary markings (solid yellow lines and dashed white lane dividers) and models the ego-lane trajectory as continuous **parametric cubic Bézier curves**:
$$B(t) = (1-t)^3 P_0 + 3(1-t)^2 t P_1 + 3(1-t) t^2 P_2 + t^3 P_3, \quad t \in [0, 1]$$

From these curves, analytical lateral deviation $e(t)$, tangent heading error $\Delta\psi(t)$, and signed road curvature $\kappa(t)$ are derived mathematically to compute smooth steering angle $\delta$ and curvature-adaptive longitudinal speeds.

## Key Features

1. **Dual Neural & Analytical Perception Backends:**
   - **ONNX Neural Engine:** Fast, low-latency execution using pre-trained `bezier_lanenet.onnx`.
   - **PyTorch Neural Engine:** Supports trained checkpoints (`bezier_lanenet_weights.pth`).
   - **Analytical CV Symmetrical Width Coupling:** Seamless fallback using Top-Hat morphological filtering, HSV thresholding, and perspective width estimation.
2. **Precision Lateral Pure Pursuit & Curvature Feedforward:**
   - Multi-lookahead lateral steering control ($K_p$, $K_d$, $K_{\text{heading}}$, $K_{\text{curv}}$) preventing oscillations and barrier strikes.
   - Slew-rate limiter ensuring smooth steering transitions.
3. **Curvature-Adaptive Speed Regulation:**
   - Automatically slows down on tight curves based on instantaneous radius $R(t) = \frac{1}{|\kappa(t)|}$.
4. **Webots Simulation Support:**
   - Configured for the `city_bezier.wbt` environment featuring multi-lane roads with curbs, solid yellow lines, and dashed dividers.
   - Custom Python controller [`bezier_autonomous_driver`](file:///media/amir/New%20Volume/Project/Parallel-Park_algorithm/controllers/bezier_autonomous_driver/bezier_autonomous_driver.py) driving the vehicle via the Webots Driver API.
   - Real-time in-cockpit HUD visualization on the vehicle's Display device.
5. **ROS 2 Integration:**
   - [`bezier_lane_detector_ros2_node.py`](file:///media/amir/New%20Volume/Project/Parallel-Park_algorithm/src/bezier_lane_detector_ros2_node.py) publishing `/vehicle/steering_angle`, `/vehicle/target_speed`, and `/bezier_lane/path`.

## Directory Structure

```
Parallel-Park_algorithm/
├── config/
├── controllers/
│   └── bezier_autonomous_driver/
│       └── bezier_autonomous_driver.py   # Webots vehicle controller
├── src/
│   ├── bezier_math.py                    # Analytical Cubic Bézier mathematics
│   ├── bezier_lane_detector.py           # Unified perception engine (ONNX/PyTorch/CV)
│   ├── bezier_controller.py              # Pure Pursuit + Curvature Feedforward
│   ├── bezier_lane_detector_ros2_node.py # ROS 2 node
│   └── bezier_lane_network/              # BézierLaneNet neural network architecture
├── tests/
│   └── test_bezier_pipeline.py           # Unit tests
├── weights/
│   ├── bezier_lanenet.onnx               # ONNX weights
│   └── bezier_lanenet_weights.pth        # PyTorch checkpoint
├── worlds/
│   └── city_bezier.wbt                   # Webots city world
└── run_simulation.py                     # Simulation launcher
```

## Running the Simulation

To launch the autonomous vehicle simulation in Webots:
```bash
python3 run_simulation.py
```

To run in batch/headless mode:
```bash
python3 run_simulation.py --batch --mode=realtime
```

## Running Unit Tests

```bash
python3 -m unittest tests/test_bezier_pipeline.py
```
