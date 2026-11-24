#!/usr/bin/env python3
"""
bezier_autonomous_driver.py
Webots Python Controller for Autonomous Lane Keeping via BézierLaneNet.

Controls vehicle steering, throttle, and braking inside the Webots simulation environment:
- Reads camera image stream from Webots Camera device.
- Runs BézierLaneNet neural / analytical curve perception.
- Computes vehicle lateral steering and adaptive curvature speed.
- Transmits steering and cruise speed commands to Webots Driver API.
- Visualizes lane overlay, Bézier control points, and steering gauge on Webots Display.
"""

import os
import sys
import site
import math
import time

# Ensure host user site-packages are discovered
user_site = site.getusersitepackages()
if os.path.isdir(user_site) and user_site not in sys.path:
    sys.path.insert(0, user_site)

# Fallback for standard local python paths if executed via different subshells
for p in [
    os.path.expanduser("~/.local/lib/python3.12/site-packages"),
    os.path.expanduser("~/.local/lib/python3.10/site-packages"),
    "/usr/local/lib/python3.12/dist-packages",
    "/usr/lib/python3/dist-packages"
]:
    if os.path.isdir(p) and p not in sys.path:
        sys.path.append(p)

import numpy as np
import cv2

# Ensure Webots controller library and local src are on PYTHONPATH
WEBOTS_HOME = os.environ.get("WEBOTS_HOME")
if not WEBOTS_HOME or not os.path.isdir(WEBOTS_HOME):
    for candidate in [
        "/snap/webots/current/usr/share/webots",
        "/snap/webots/27/usr/share/webots",
        "/usr/local/webots",
        "/usr/share/webots"
    ]:
        if os.path.isdir(candidate):
            WEBOTS_HOME = candidate
            break

if WEBOTS_HOME:
    os.environ["WEBOTS_HOME"] = WEBOTS_HOME
    WEBOTS_PYTHON_PATH = os.path.join(WEBOTS_HOME, "lib", "controller", "python")
    if os.path.isdir(WEBOTS_PYTHON_PATH) and WEBOTS_PYTHON_PATH not in sys.path:
        sys.path.insert(0, WEBOTS_PYTHON_PATH)
    controller_lib = os.path.join(WEBOTS_HOME, "lib", "controller")
    curr_ld = os.environ.get("LD_LIBRARY_PATH", "")
    if controller_lib not in curr_ld:
        os.environ["LD_LIBRARY_PATH"] = f"{controller_lib}:{curr_ld}" if curr_ld else controller_lib

CONTROLLER_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CONTROLLER_DIR))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
WEIGHTS_DIR = os.path.join(PROJECT_ROOT, "weights")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from controller import Robot
from vehicle import Driver

from bezier_lane_detector import BezierLaneDetector
from bezier_controller import BezierLateralLongitudinalController
from bezier_math import CubicBezier

# ROS 2 Integration
try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image as RosImage
    from sensor_msgs.msg import LaserScan as RosLaserScan
    from std_msgs.msg import Float32 as RosFloat32
    from std_msgs.msg import String as RosString
    from std_msgs.msg import Bool as RosBool
    from geometry_msgs.msg import Twist as RosTwist
    from ackermann_msgs.msg import AckermannDrive as RosAckermannDrive
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False


def create_ros2_image_msg(img_bgr, frame_id="camera_optical_frame", stamp=None):
    """Converts a BGR numpy array to a sensor_msgs/Image message without cv_bridge."""
    msg = RosImage()
    if stamp is not None:
        msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height, msg.width = img_bgr.shape[:2]
    msg.encoding = "bgr8"
    msg.is_bigendian = False
    msg.step = img_bgr.shape[1] * 3
    msg.data = img_bgr.tobytes()
    return msg


def main():
    print("=" * 68)
    print("   Starting BézierLaneNet Autonomous Vehicle Controller (Webots)   ")
    print("=" * 68)

    # 1. Initialize Webots Driver API
    driver = Driver()
    basic_time_step = int(driver.getBasicTimeStep())
    control_step = max(20, basic_time_step)

    # 2. Query Devices
    camera = None
    lidar = None
    gps = None
    display = None

    for i in range(driver.getNumberOfDevices()):
        dev = driver.getDeviceByIndex(i)
        name = dev.getName()
        node_type = dev.getNodeType()
        if "camera" in name.lower() or node_type == 38:
            camera = dev
        elif "display" in name.lower() or node_type == 40:
            display = dev
        elif "gps" in name.lower() or node_type == 44:
            gps = dev
        elif any(k in name.lower() for k in ["lidar", "hokuyo", "sick", "utm", "lms"]) or node_type == 48:
            lidar = dev

    if camera is None:
        for cam_name in ["camera", "JetBotRaspberryPiCamera", "front_camera"]:
            try:
                camera = driver.getDevice(cam_name)
                if camera is not None:
                    break
            except Exception:
                pass

    if lidar is None:
        for lidar_name in ["Hokuyo UTM-30LX", "lidar", "Sick LMS 291", "sick"]:
            try:
                lidar = driver.getDevice(lidar_name)
                if lidar is not None:
                    break
            except Exception:
                pass

    if display is None:
        try:
            display = driver.getDevice("display")
        except Exception:
            pass

    if gps is None:
        try:
            gps = driver.getDevice("gps")
        except Exception:
            pass

    if camera is not None:
        camera.enable(control_step)
        cam_w = camera.getWidth()
        cam_h = camera.getHeight()
        cam_fov = camera.getFov()
        print(f"[INFO] Camera initialized ({camera.getName()}): {cam_w}x{cam_h}, FOV: {cam_fov:.2f} rad")
    else:
        print("[ERROR] No camera device found! Cannot execute visual lane detection.")
        return

    if lidar is not None:
        lidar.enable(control_step)
        lidar_res = lidar.getHorizontalResolution()
        lidar_fov = lidar.getFov()
        print(f"[INFO] LiDAR initialized ({lidar.getName()}): {lidar_res} rays, FOV: {math.degrees(lidar_fov):.1f}°")

    if gps is not None:
        gps.enable(control_step)
        print("[INFO] GPS device initialized.")

    disp_w, disp_h = 0, 0
    if display is not None:
        disp_w = display.getWidth()
        disp_h = display.getHeight()
        print(f"[INFO] Display HUD initialized: {disp_w}x{disp_h}")

    # 3. Initialize Bézier Perception & Controller
    onnx_path = os.path.join(WEIGHTS_DIR, "bezier_lanenet.onnx")
    pth_path = os.path.join(WEIGHTS_DIR, "bezier_lanenet_weights.pth")

    detector = BezierLaneDetector(
        onnx_model_path=onnx_path if os.path.isfile(onnx_path) else None,
        pytorch_model_path=pth_path if os.path.isfile(pth_path) else None,
        input_width=820,
        input_height=295,
        max_lane=4,
        degree=3
    )
    print(f"[INFO] Bézier Perception Engine Active Mode: {detector.backend_mode}")

    controller = BezierLateralLongitudinalController(
        target_speed_kmh=50.0,
        min_speed_kmh=35.0,
        kp_lat=0.55,
        kd_lat=0.04,
        k_heading=0.25,
        k_curv_ff=0.8,
        max_steer_angle=0.45,
        max_steer_rate=1.0,
        ema_alpha=0.22
    )

    # 4. Initialize ROS 2 Node & Publishers (if available)
    ros_node = None
    pub_camera = None
    pub_overlay = None
    pub_scan = None
    pub_steer = None
    pub_speed = None
    pub_ackermann = None
    pub_twist = None
    pub_status = None
    pub_obstacle = None
    pub_dist = None

    if ROS2_AVAILABLE:
        try:
            if not rclpy.ok():
                rclpy.init(args=None)
            ros_node = rclpy.create_node('bezier_autonomous_vehicle')
            pub_camera = ros_node.create_publisher(RosImage, '/camera/image_raw', 10)
            pub_overlay = ros_node.create_publisher(RosImage, '/camera/lane_overlay', 10)
            pub_scan = ros_node.create_publisher(RosLaserScan, '/scan', 10)
            pub_steer = ros_node.create_publisher(RosFloat32, '/vehicle/steering_angle', 10)
            pub_speed = ros_node.create_publisher(RosFloat32, '/vehicle/speed_kmh', 10)
            pub_ackermann = ros_node.create_publisher(RosAckermannDrive, '/cmd_ackermann', 10)
            pub_twist = ros_node.create_publisher(RosTwist, '/cmd_vel', 10)
            pub_status = ros_node.create_publisher(RosString, '/lane/status', 10)
            pub_obstacle = ros_node.create_publisher(RosBool, '/vehicle/obstacle_detected', 10)
            pub_dist = ros_node.create_publisher(RosFloat32, '/vehicle/front_distance', 10)
            print("[INFO] ROS 2 Node initialized: '/bezier_autonomous_vehicle'")
            print("[INFO] ROS 2 Topics: /camera/*, /scan, /cmd_ackermann, /cmd_vel, /vehicle/*")
        except Exception as e:
            print(f"[WARN] Failed to initialize ROS 2: {e}")
            ros_node = None

    # 5. Engage Vehicle Systems
    driver.setHazardFlashers(False)
    driver.setDippedBeams(True)
    driver.setAntifogLights(True)
    driver.setCruisingSpeed(45.0)

    # 6. Obstacle Avoidance & 3-Second Auto-Resume State Machine
    OBSTACLE_STOP_DISTANCE = 5.0     # Stop when obstacle is <= 5.0m in front
    RESUME_HOLD_DURATION = 3.0       # Wait 3.0 seconds after clearance before resume

    obstacle_state = "CLEAR"         # "CLEAR", "BLOCKED", "HOLDING_TO_RESUME"
    clearance_start_time = None
    min_front_dist = 999.0

    step_count = 0
    last_print_time = time.time()

    print("[INFO] Vehicle autonomous loop running. Maintaining lane center...")

    # 7. Main Simulation Loop
    while driver.step() != -1:
        step_count += 1

        # Fetch Camera Frame
        raw_img = camera.getImage()
        if raw_img is None:
            continue

        # Convert Webots BGRA raw buffer into BGR numpy array
        frame_bgra = np.frombuffer(raw_img, np.uint8).reshape((cam_h, cam_w, 4))
        frame_bgr = frame_bgra[:, :, :3].copy()

        # Get Current Speed from Driver / GPS
        current_speed_kmh = driver.getCurrentSpeed()
        if math.isnan(current_speed_kmh) or current_speed_kmh is None:
            if gps is not None:
                current_speed_kmh = gps.getSpeed() * 3.6
            else:
                current_speed_kmh = 20.0

        # Execute Bézier Lane Detection
        left_c, right_c, center_c, metrics, debug_mask = detector.process_frame(frame_bgr)

        # Compute Lateral Steering & Longitudinal Cruise Speed
        steer_cmd, target_speed_cmd, throttle, brake = controller.compute_control(metrics, current_speed_kmh)

        # Fetch LiDAR Scan & Evaluate Front Obstacle Distance
        scan_ranges = None
        min_front_dist = 999.0
        obstacle_in_zone = False

        if lidar is not None:
            scan_ranges = lidar.getRangeImage()
            if scan_ranges is not None and len(scan_ranges) > 0:
                mid_idx = len(scan_ranges) // 2
                # Evaluate +/- 15 degree forward cone (approx 60 rays for Hokuyo 1080 rays)
                cone_span = max(10, int(len(scan_ranges) * (30.0 / 270.0) / 2.0))
                front_slice = scan_ranges[mid_idx - cone_span : mid_idx + cone_span]
                valid_front = [float(r) for r in front_slice if not math.isnan(r) and not math.isinf(r) and r > 0.25]
                if valid_front:
                    min_front_dist = min(valid_front)
                    if min_front_dist <= OBSTACLE_STOP_DISTANCE:
                        obstacle_in_zone = True

        # State Machine: Stop on Obstacle & Resume after 3 Seconds
        now_time = time.time()
        if obstacle_in_zone:
            if obstacle_state != "BLOCKED":
                print(f"\n[LIDAR ALERT] Obstacle detected at {min_front_dist:.2f} m! Emergency Full Stop.")
            obstacle_state = "BLOCKED"
            clearance_start_time = None
        else:
            if obstacle_state == "BLOCKED":
                obstacle_state = "HOLDING_TO_RESUME"
                clearance_start_time = now_time
                print(f"\n[LIDAR INFO] Obstacle cleared! Holding stop for {RESUME_HOLD_DURATION}s before resuming...")
            elif obstacle_state == "HOLDING_TO_RESUME":
                elapsed = now_time - clearance_start_time
                if elapsed >= RESUME_HOLD_DURATION:
                    obstacle_state = "CLEAR"
                    clearance_start_time = None
                    print("\n[LIDAR INFO] 3 seconds elapsed. Resuming autonomous driving!\n")

        # Actuate Webots Vehicle Driver based on Obstacle State
        if obstacle_state in ("BLOCKED", "HOLDING_TO_RESUME"):
            # Full Stop: engage 100% brake, zero cruise speed, active hazard flashers
            driver.setHazardFlashers(True)
            driver.setBrakeIntensity(1.0)
            driver.setCruisingSpeed(0.0)
        else:
            driver.setHazardFlashers(False)
            driver.setSteeringAngle(steer_cmd)
            if brake > 0.40:
                driver.setBrakeIntensity(brake)
                driver.setCruisingSpeed(25.0)
            else:
                driver.setBrakeIntensity(0.0)
                driver.setCruisingSpeed(max(35.0, target_speed_cmd))

        # Update Display HUD
        if display is not None and disp_w > 0 and disp_h > 0 and (step_count % 2 == 0):
            # Create composite visualization frame
            vis_frame = frame_bgr.copy()

            # Render fitted Bézier curves
            ts = np.linspace(0.0, 1.0, 20)
            if left_c is not None:
                pts_l = left_c.eval_multi(ts).astype(np.int32)
                cv2.polylines(vis_frame, [pts_l], isClosed=False, color=(0, 255, 255), thickness=2)  # Yellow
            if right_c is not None:
                pts_r = right_c.eval_multi(ts).astype(np.int32)
                cv2.polylines(vis_frame, [pts_r], isClosed=False, color=(255, 255, 255), thickness=2)  # White
            if center_c is not None:
                pts_c = center_c.eval_multi(ts).astype(np.int32)
                cv2.polylines(vis_frame, [pts_c], isClosed=False, color=(0, 255, 0), thickness=2)  # Green

            # Target lookahead point
            tgt_pt = metrics.get('target_pt', (int(cam_w * 0.5), int(cam_h * 0.7)))
            cv2.circle(vis_frame, tgt_pt, 3, (0, 0, 255), -1)

            # Resize to fit Display dimensions
            hud_resized = cv2.resize(vis_frame, (disp_w, disp_h))

            # Overlay HUD status text with obstacle alerts
            if obstacle_state == "BLOCKED":
                hud_info = f"STOPPED (Obstacle {min_front_dist:.1f}m)"
                hud_color = (0, 0, 255)  # Red
            elif obstacle_state == "HOLDING_TO_RESUME":
                rem_sec = max(0.0, RESUME_HOLD_DURATION - (now_time - clearance_start_time))
                hud_info = f"HOLDING ({rem_sec:.1f}s to resume)"
                hud_color = (0, 255, 255)  # Yellow
            else:
                hud_info = f"Spd:{current_speed_kmh:.1f} Steer:{steer_cmd:.2f}"
                hud_color = (0, 255, 0)  # Green

            cv2.putText(hud_resized, hud_info, (5, disp_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, hud_color, 1)

            # Convert BGR to RGBA for Webots display
            hud_rgba = cv2.cvtColor(hud_resized, cv2.COLOR_BGR2RGBA)
            img_ref = display.imageNew(hud_rgba.tobytes(), display.RGBA, disp_w, disp_h)
            display.imagePaste(img_ref, 0, 0, False)
            display.imageDelete(img_ref)

        # Publish ROS 2 Topics
        if ros_node is not None:
            now_stamp = ros_node.get_clock().now().to_msg()

            # Raw Camera Image
            msg_raw = create_ros2_image_msg(frame_bgr, "camera_optical_frame", now_stamp)
            pub_camera.publish(msg_raw)

            # Hokuyo 2D LiDAR Scan
            if lidar is not None and pub_scan is not None:
                scan_ranges = lidar.getRangeImage()
                if scan_ranges is not None and len(scan_ranges) > 0:
                    scan_msg = RosLaserScan()
                    scan_msg.header.stamp = now_stamp
                    scan_msg.header.frame_id = "laser_link"
                    fov = lidar.getFov()
                    scan_msg.angle_min = -fov / 2.0
                    scan_msg.angle_max = fov / 2.0
                    scan_msg.angle_increment = fov / float(max(1, len(scan_ranges) - 1))
                    scan_msg.time_increment = 0.0
                    scan_msg.scan_time = control_step / 1000.0
                    scan_msg.range_min = float(lidar.getMinRange())
                    scan_msg.range_max = float(lidar.getMaxRange())
                    scan_msg.ranges = [float(r) for r in scan_ranges]
                    pub_scan.publish(scan_msg)

            # Steering and Speed Telemetry
            msg_steer = RosFloat32()
            msg_steer.data = float(steer_cmd)
            pub_steer.publish(msg_steer)

            msg_spd = RosFloat32()
            msg_spd.data = float(current_speed_kmh)
            pub_speed.publish(msg_spd)

            # Ackermann and Twist Commands
            msg_ack = RosAckermannDrive()
            msg_ack.steering_angle = float(steer_cmd)
            msg_ack.speed = float(target_speed_cmd / 3.6)
            msg_ack.acceleration = float(throttle)
            pub_ackermann.publish(msg_ack)

            msg_tw = RosTwist()
            msg_tw.linear.x = float(target_speed_cmd / 3.6)
            msg_tw.angular.z = float(steer_cmd)
            pub_twist.publish(msg_tw)

            # Perception & Controller Status
            msg_st = RosString()
            msg_st.data = f"Mode: {metrics['mode']} | State: {obstacle_state} | FrontDist: {min_front_dist:.2f}m | Speed: {current_speed_kmh:.1f} km/h"
            pub_status.publish(msg_st)

            # Obstacle & Distance Telemetry
            if pub_obstacle is not None:
                msg_obs = RosBool()
                msg_obs.data = bool(obstacle_state in ("BLOCKED", "HOLDING_TO_RESUME"))
                pub_obstacle.publish(msg_obs)

            if pub_dist is not None:
                msg_d = RosFloat32()
                msg_d.data = float(min_front_dist)
                pub_dist.publish(msg_d)

            # Lane Overlay Image (HUD)
            if 'vis_frame' in locals() and vis_frame is not None:
                msg_vis = create_ros2_image_msg(vis_frame, "camera_optical_frame", now_stamp)
                pub_overlay.publish(msg_vis)

            rclpy.spin_once(ros_node, timeout_sec=0)

        # Console Diagnostic Heartbeat
        if time.time() - last_print_time >= 3.0:
            last_print_time = time.time()
            print(
                f"[BézierLaneNet] Mode: {metrics['mode']} | "
                f"Speed: {current_speed_kmh:.1f}/{target_speed_cmd:.1f} km/h | "
                f"Steer: {steer_cmd:+.3f} rad | LatErr: {metrics['lat_err']:+.1f} px | "
                f"Curv: {metrics['curvature']:+.4f}"
            )

    driver.setCruisingSpeed(0.0)
    driver.setBrakeIntensity(1.0)
    if ros_node is not None:
        try:
            ros_node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass
    print("[INFO] Bézier Autonomous Driver completed.")


if __name__ == '__main__':
    main()
