#!/usr/bin/env python3
"""
bezier_lane_detector_ros2_node.py
ROS 2 Humble / Jazzy Node for BézierLaneNet Lane Detection and Trajectory Extraction.

Subscribes to:
- /camera/image_raw (sensor_msgs/msg/Image)

Publishes:
- /vehicle/steering_angle (std_msgs/msg/Float32)
- /vehicle/target_speed (std_msgs/msg/Float32)
- /bezier_lane/path (nav_msgs/msg/Path)
- /bezier_lane/debug_image (sensor_msgs/msg/Image)
- /bezier_lane/status (std_msgs/msg/String)
"""

import os
import sys
import time
import math
import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, String
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from bezier_lane_detector import BezierLaneDetector
from bezier_controller import BezierLateralLongitudinalController
from bezier_math import CubicBezier


class BezierLaneDetectorROS2Node(Node):
    def __init__(self):
        super().__init__('bezier_lane_detector_node')

        # Real-time QoS profiles
        rt_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        pub_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Parameters
        self.declare_parameter('camera_topic', '/camera/image_raw')
        self.declare_parameter('onnx_model_path', os.path.join(PROJECT_ROOT, 'weights', 'bezier_lanenet.onnx'))
        self.declare_parameter('pytorch_model_path', os.path.join(PROJECT_ROOT, 'weights', 'bezier_lanenet_weights.pth'))
        self.declare_parameter('target_speed_kmh', 40.0)
        self.declare_parameter('min_speed_kmh', 18.0)

        camera_topic = self.get_parameter('camera_topic').value
        onnx_path = self.get_parameter('onnx_model_path').value
        pth_path = self.get_parameter('pytorch_model_path').value
        target_spd = self.get_parameter('target_speed_kmh').value
        min_spd = self.get_parameter('min_speed_kmh').value

        # Initialize detector and controller
        self.detector = BezierLaneDetector(
            onnx_model_path=onnx_path if os.path.isfile(onnx_path) else None,
            pytorch_model_path=pth_path if os.path.isfile(pth_path) else None,
            input_width=820,
            input_height=295,
            max_lane=4,
            degree=3
        )
        self.controller = BezierLateralLongitudinalController(
            target_speed_kmh=target_spd,
            min_speed_kmh=min_spd
        )

        # Publishers
        self.pub_steer = self.create_publisher(Float32, '/vehicle/steering_angle', pub_qos)
        self.pub_speed = self.create_publisher(Float32, '/vehicle/target_speed', pub_qos)
        self.pub_path = self.create_publisher(Path, '/bezier_lane/path', pub_qos)
        self.pub_status = self.create_publisher(String, '/bezier_lane/status', pub_qos)
        self.pub_debug = self.create_publisher(Image, '/bezier_lane/debug_image', pub_qos)

        # Subscriber
        self.sub_cam = self.create_subscription(
            Image,
            camera_topic,
            self._image_callback,
            rt_qos
        )

        self.get_logger().info(
            f"BezierLaneDetectorROS2Node online on '{camera_topic}' (Perception Backend: {self.detector.backend_mode})"
        )

    def _image_callback(self, msg: Image):
        # Zero cv_bridge decoding
        h, w = msg.height, msg.width
        raw_bytes = np.frombuffer(msg.data, dtype=np.uint8)

        if msg.encoding in ('bgr8', 'rgb8'):
            img = raw_bytes.reshape((h, w, 3))
            if msg.encoding == 'rgb8':
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif msg.encoding in ('bgra8', 'rgba8'):
            img = raw_bytes.reshape((h, w, 4))[:, :, :3]
            if msg.encoding == 'rgba8':
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            self.get_logger().warn(f"Unsupported image encoding: {msg.encoding}")
            return

        # Execute Bézier lane detection
        left_c, right_c, center_c, metrics, debug_mask = self.detector.process_frame(img)

        # Compute controls
        steer, target_spd, throttle, brake = self.controller.compute_control(metrics, current_speed_kmh=25.0)

        # Publish commands
        steer_msg = Float32()
        steer_msg.data = float(steer)
        self.pub_steer.publish(steer_msg)

        spd_msg = Float32()
        spd_msg.data = float(target_spd)
        self.pub_speed.publish(spd_msg)

        status_msg = String()
        status_msg.data = f"Mode:{metrics['mode']}, LatErr:{metrics['lat_err']:.2f}, Curv:{metrics['curvature']:.4f}"
        self.pub_status.publish(status_msg)

        # Publish Bézier Path
        if center_c is not None:
            path_msg = Path()
            path_msg.header.stamp = self.get_clock().now().to_msg()
            path_msg.header.frame_id = 'base_link'

            ts = np.linspace(0.0, 1.0, 25)
            pts = center_c.eval_multi(ts)
            for pt in pts:
                pose = PoseStamped()
                pose.header = path_msg.header
                # Approximate planar projection: X forward, Y left
                pose.pose.position.x = float((h - pt[1]) * 0.05)
                pose.pose.position.y = float((w * 0.5 - pt[0]) * 0.05)
                pose.pose.position.z = 0.0
                path_msg.poses.append(pose)
            self.pub_path.publish(path_msg)


def main(args=None):
    rclpy.init(args=args)
    node = BezierLaneDetectorROS2Node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
