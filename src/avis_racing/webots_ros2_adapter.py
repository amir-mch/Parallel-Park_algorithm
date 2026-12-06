"""ROS 2 Digital Twin Adapter for webots-rc-car-ros2 (my_driver.py topics)."""

import math
import time
from typing import Any, Callable, Optional, Tuple
import numpy as np

from .avis_adapter import SensorFrame
from .behavior_planner import BehaviorState
from .config import RacingConfig
from .racing_controller import ControlOutput


class WebotsRos2Adapter:
    """Bridges FastLaneDetector/RacingController with my_driver.py over ROS 2 topics.

    Topics matching webots-rc-car-ros2 controllers/my_driver/my_driver.py:
      - Subscribes: /camera_raw (sensor_msgs/Image bgr8), /motor_status (std_msgs/Int8),
                    /wheel_speed (std_msgs/Float32 km/h)
      - Publishes:  /servo (Int8 [-6..6]), /motor_speed (Int16 [-500..500]),
                    /motor_cmd (String 'x'), /LEDs (Int8 [0..7]), /brake_light (Bool)
    """

    MAX_STEERING_ANGLE_RAD: float = 0.55
    MAX_SERVO_STEPS: int = 6
    MAX_KMH: float = 90.0
    MAX_RPM: float = 500.0

    def __init__(self, config: Optional[RacingConfig] = None):
        self.cfg = config or RacingConfig.for_webots_race()
        self._rclpy: Any = None
        self._owns_rclpy: bool = False
        self._node: Any = None
        self._msg_types: dict = {}

        self._pub_servo: Any = None
        self._pub_steering_rad: Any = None
        self._pub_motor_cmd: Any = None
        self._pub_motor_speed: Any = None
        self._pub_leds: Any = None
        self._pub_brake_light: Any = None

        # Perception & mask debug image publishers for rqt_image_view / ros2 bag
        self._pub_img_hud: Any = None
        self._pub_img_bev: Any = None
        self._pub_img_corridor: Any = None
        self._pub_img_da: Any = None
        self._pub_img_ll: Any = None
        self._pub_img_edges: Any = None
        self._pub_img_yellow: Any = None

        self._latest_frame: Optional[np.ndarray] = None
        self._latest_raw_msg: Any = None
        self._frame_dirty: bool = False
        self._latest_stamp_s: float = 0.0
        self._motor_status: int = 0
        self._est_speed_kmh: float = 0.0
        self._wheel_speed_kmh: Optional[float] = None
        self._wheel_speed_stamp_s: float = -1.0
        self._wheel_speed_timeout_s: float = 0.5

        self._last_ctrl_t: Optional[float] = None
        self._last_servo: int = 0
        self._last_servo_pub_t: float = 0.0
        self._last_rpm: Optional[int] = None
        self._last_rpm_pub_t: float = 0.0
        self._last_brake_on: Optional[bool] = None
        self._last_stopped: Optional[bool] = None
        self._last_led_signal: Optional[int] = None
        self._connected: bool = False

    @classmethod
    def steering_rad_to_servo(
        cls,
        steering_rad: float,
        prev_servo: int = 0,
        hysteresis: float = 0.03,
    ) -> int:
        """Convert internal steering (+left / -right rad) to Webots /servo [-6..6].

        In my_driver.py: -6 = full LEFT (-0.5 rad), +6 = full RIGHT (+0.5 rad).
        Hysteresis around the current integer bin avoids rapid servo chattering.
        """
        cont = float(
            np.clip(
                (-float(steering_rad) / cls.MAX_STEERING_ANGLE_RAD) * cls.MAX_SERVO_STEPS,
                -float(cls.MAX_SERVO_STEPS),
                float(cls.MAX_SERVO_STEPS),
            )
        )
        if abs(cont - float(prev_servo)) < 0.5 + float(hysteresis):
            return int(max(-cls.MAX_SERVO_STEPS, min(cls.MAX_SERVO_STEPS, prev_servo)))
        return int(np.clip(round(cont), -cls.MAX_SERVO_STEPS, cls.MAX_SERVO_STEPS))

    @classmethod
    def speed_kmh_to_rpm(cls, target_speed_kmh: float) -> int:
        """Map [0..50] km/h linearly to [0..500] motor RPM."""
        rpm = (float(target_speed_kmh) / cls.MAX_KMH) * cls.MAX_RPM
        return int(round(np.clip(rpm, 0.0, cls.MAX_RPM)))

    @staticmethod
    def decode_ros_image(
        width: int, height: int, encoding: str, data: Any
    ) -> Optional[np.ndarray]:
        """Decode sensor_msgs/Image buffer into BGR uint8 numpy array without cv_bridge."""
        if width <= 0 or height <= 0 or data is None:
            return None
        enc = (encoding or "").lower()
        n_px = int(width) * int(height)
        try:
            buf = np.frombuffer(data, dtype=np.uint8)
        except (TypeError, BufferError):
            if not data:
                return None
            buf = np.frombuffer(bytes(data), dtype=np.uint8)
        if buf.size == 0:
            return None
        if enc in ("bgr8", "8uc3"):
            if buf.size < n_px * 3:
                return None
            return buf[: n_px * 3].reshape((height, width, 3)).copy()
        if enc == "rgb8":
            if buf.size < n_px * 3:
                return None
            return buf[: n_px * 3].reshape((height, width, 3))[:, :, ::-1].copy()
        if enc == "bgra8":
            if buf.size < n_px * 4:
                return None
            return buf[: n_px * 4].reshape((height, width, 4))[:, :, :3].copy()
        if enc == "rgba8":
            if buf.size < n_px * 4:
                return None
            return buf[: n_px * 4].reshape((height, width, 4))[:, :, 2::-1].copy()
        return None

    def _on_camera(self, msg: Any) -> None:
        if msg is not None and msg.width > 0 and msg.height > 0:
            self._latest_raw_msg = msg
            self._latest_stamp_s = time.monotonic()
            self._frame_dirty = True

    def _on_motor_status(self, msg: Any) -> None:
        self._motor_status = int(msg.data)

    def _on_wheel_speed(self, msg: Any) -> None:
        """Store latest actual vehicle speed (km/h) from /wheel_speed."""
        val = float(msg.data)
        if math.isfinite(val):
            spd = max(0.0, val)
            self._wheel_speed_kmh = spd
            self._wheel_speed_stamp_s = time.monotonic()
            self._est_speed_kmh = spd

    def has_real_wheel_speed(self, now: Optional[float] = None) -> bool:
        """Return True when fresh /wheel_speed telemetry has been received recently."""
        if self._wheel_speed_kmh is None:
            return False
        ref_t = time.monotonic() if now is None else float(now)
        return (ref_t - self._wheel_speed_stamp_s) <= self._wheel_speed_timeout_s

    def _publish_int8(self, pub: Any, val: int) -> None:
        msg = self._msg_types["Int8"]()
        msg.data = int(val)
        pub.publish(msg)

    def _publish_int16(self, pub: Any, val: int) -> None:
        msg = self._msg_types["Int16"]()
        msg.data = int(val)
        pub.publish(msg)

    def _publish_bool(self, pub: Any, val: bool) -> None:
        msg = self._msg_types["Bool"]()
        msg.data = bool(val)
        pub.publish(msg)

    def _publish_str(self, pub: Any, val: str) -> None:
        msg = self._msg_types["String"]()
        msg.data = str(val)
        pub.publish(msg)

    def connect(
        self,
        timeout_s: float = 30.0,
        on_wait_tick: Optional[Callable[[float], bool]] = None,
    ) -> None:
        """Initialize ROS 2 node and wait for the first /camera_raw image."""
        import rclpy
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import Image
        from std_msgs.msg import Bool, Float32, Int8, Int16, String

        self._rclpy = rclpy
        self._msg_types = {
            "Image": Image,
            "Bool": Bool,
            "Float32": Float32,
            "Int8": Int8,
            "Int16": Int16,
            "String": String,
        }
        if not rclpy.ok():
            rclpy.init(args=None)
            self._owns_rclpy = True

        self._node = rclpy.create_node("avis_racing_webots_bridge")

        qos_cam = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self._node.create_subscription(Image, "/camera_raw", self._on_camera, qos_cam)
        self._node.create_subscription(
            Int8, "/motor_status", self._on_motor_status, qos_be
        )
        self._node.create_subscription(
            Float32, "/wheel_speed", self._on_wheel_speed, qos_be
        )

        self._pub_servo = self._node.create_publisher(Int8, "/servo", qos_be)
        self._pub_steering_rad = self._node.create_publisher(Float32, "/steering_rad", qos_be)
        self._pub_motor_cmd = self._node.create_publisher(String, "/motor_cmd", qos_be)
        self._pub_motor_speed = self._node.create_publisher(Int16, "/motor_speed", qos_be)
        self._pub_leds = self._node.create_publisher(Int8, "/LEDs", qos_be)
        self._pub_brake_light = self._node.create_publisher(Bool, "/brake_light", qos_be)

        qos_img = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )
        self._pub_img_hud = self._node.create_publisher(Image, "/avis/hud", qos_img)
        self._pub_img_bev = self._node.create_publisher(Image, "/avis/bev_mask", qos_img)
        self._pub_img_corridor = self._node.create_publisher(Image, "/avis/lane_corridor", qos_img)
        self._pub_img_da = self._node.create_publisher(Image, "/avis/drivable_area", qos_img)
        self._pub_img_ll = self._node.create_publisher(Image, "/avis/lane_lines", qos_img)
        self._pub_img_edges = self._node.create_publisher(Image, "/avis/filtered_edges", qos_img)
        self._pub_img_yellow = self._node.create_publisher(Image, "/avis/yellow_mask", qos_img)

        start_t = time.monotonic()
        deadline = start_t + float(timeout_s)
        last_log_t = -10.0

        while self._latest_raw_msg is None and self._latest_frame is None:
            rclpy.spin_once(self._node, timeout_sec=0.05)
            elapsed = time.monotonic() - start_t
            if on_wait_tick is not None and not on_wait_tick(elapsed):
                self.stop()
                raise KeyboardInterrupt("Aborted while waiting for Webots /camera_raw")
            if time.monotonic() >= deadline:
                self.stop()
                raise TimeoutError(
                    f"Timed out after {timeout_s:.0f}s waiting for /camera_raw from my_driver"
                )
            if elapsed - last_log_t >= 3.0:
                print("[INFO] Waiting for /camera_raw from Webots my_driver controller...")
                last_log_t = elapsed

        self._connected = True
        self._publish_int8(self._pub_leds, 4)  # Headlights ON
        self._publish_int8(self._pub_servo, 0)
        rclpy.spin_once(self._node, timeout_sec=0.0)

    def read_sensors(self, timeout_s: float = 0.1) -> Optional[SensorFrame]:
        """Spin ROS 2, drain any queued camera frames, and decode the freshest frame."""
        if not self._connected or self._node is None:
            return None

        deadline = time.monotonic() + max(0.01, float(timeout_s))
        while not self._frame_dirty:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            self._rclpy.spin_once(self._node, timeout_sec=min(0.02, rem))

        if not self._frame_dirty:
            return None

        # Drain queued /camera_raw and /motor_status messages so decoding runs once on newest frame
        for _ in range(16):
            msg_before = self._latest_raw_msg
            self._rclpy.spin_once(self._node, timeout_sec=0.0)
            if self._latest_raw_msg is msg_before:
                break

        raw_msg = self._latest_raw_msg
        if raw_msg is not None:
            img = self.decode_ros_image(
                raw_msg.width, raw_msg.height, raw_msg.encoding, raw_msg.data
            )
            if img is not None:
                self._latest_frame = img
            self._latest_raw_msg = None

        if self._latest_frame is None:
            self._frame_dirty = False
            return None

        self._frame_dirty = False
        speed_kmh = (
            float(self._wheel_speed_kmh)
            if self.has_real_wheel_speed()
            else float(self._est_speed_kmh)
        )
        return SensorFrame(
            image_bgr=self._latest_frame,
            lidar=np.empty((0, 3), dtype=np.float32),
            speed_kmh=speed_kmh,
            timestamp_s=self._latest_stamp_s,
        )

    def apply_control(
        self, cmd: ControlOutput, behavior_state: Optional[BehaviorState] = None
    ) -> Tuple[int, int]:
        """Publish steering, speed, brake, and LED commands; return (servo, rpm)."""
        if not self._connected or self._node is None:
            return self._last_servo, self._last_rpm or 0

        now = time.monotonic()
        dt = 0.033 if self._last_ctrl_t is None else max(0.005, min(0.2, now - self._last_ctrl_t))
        self._last_ctrl_t = now

        servo = self.steering_rad_to_servo(
            cmd.steering_rad, prev_servo=self._last_servo
        )
        if servo != self._last_servo or (now - self._last_servo_pub_t) >= 1.0:
            self._publish_int8(self._pub_servo, servo)
            self._last_servo = servo
            self._last_servo_pub_t = now
        if self._pub_steering_rad is not None:
            steer_msg = self._msg_types["Float32"]()
            steer_msg.data = float(
                np.clip(-cmd.steering_rad, -self.MAX_STEERING_ANGLE_RAD, self.MAX_STEERING_ANGLE_RAD)
            )
            self._pub_steering_rad.publish(steer_msg)

        emergency_stop = cmd.brake >= 0.9 or cmd.target_speed_kmh <= 0.1
        if emergency_stop:
            rpm = 0
            target_v = 0.0
            if self._last_stopped is not True or (now - self._last_rpm_pub_t) >= 0.5:
                self._publish_str(self._pub_motor_cmd, "x")
                self._publish_bool(self._pub_brake_light, True)
                self._publish_int8(self._pub_leds, 3)
                self._last_stopped = True
                self._last_brake_on = True
                self._last_led_signal = 3
                self._last_rpm = 0
                self._last_rpm_pub_t = now
        else:
            # Release physical brakes before commanding forward speed (my_driver maps /brake_light=True to 100% brake)
            if self._last_brake_on is not False:
                self._publish_bool(self._pub_brake_light, False)
                self._last_brake_on = False

            rpm = self.speed_kmh_to_rpm(cmd.target_speed_kmh)
            target_v = (float(rpm) / self.MAX_RPM) * self.MAX_KMH
            need_rpm = (
                self._last_stopped is True
                or self._last_rpm is None
                or abs(rpm - self._last_rpm) >= 5
                or (now - self._last_rpm_pub_t) >= 0.5
            )
            if need_rpm:
                self._publish_int16(self._pub_motor_speed, rpm)
                self._last_rpm = rpm
                self._last_rpm_pub_t = now
            self._last_stopped = False

            if behavior_state == BehaviorState.LANE_CHANGE_LEFT:
                led_sig = 1
            elif behavior_state == BehaviorState.LANE_CHANGE_RIGHT:
                led_sig = 2
            else:
                led_sig = 0
            if led_sig != self._last_led_signal:
                self._publish_int8(self._pub_leds, led_sig)
                self._last_led_signal = led_sig

        # Prefer fresh /wheel_speed telemetry; fall back to open-loop observer when absent or stale
        if not self.has_real_wheel_speed(now):
            if rpm == 0 and self._motor_status == 0 and self._est_speed_kmh < 2.0:
                self._est_speed_kmh = 0.0
            elif target_v >= self._est_speed_kmh:
                self._est_speed_kmh = min(target_v, self._est_speed_kmh + 20.0 * dt)
            else:
                self._est_speed_kmh = max(target_v, self._est_speed_kmh - 36.0 * dt)

        return servo, rpm

    @property
    def estimated_speed_kmh(self) -> float:
        if self.has_real_wheel_speed():
            return float(self._wheel_speed_kmh)
        return self._est_speed_kmh

    @property
    def last_servo(self) -> int:
        return self._last_servo

    @property
    def last_rpm(self) -> int:
        return int(self._last_rpm or 0)

    @staticmethod
    def _pub_has_subscribers(pub: Any) -> bool:
        """Return True when publisher is valid and has at least one active subscriber (if inspectable)."""
        if pub is None:
            return False
        if hasattr(pub, "get_subscription_count"):
            return int(pub.get_subscription_count()) > 0
        return True

    def has_hud_subscribers(self) -> bool:
        return self._pub_has_subscribers(self._pub_img_hud)

    def has_vis_subscribers(self) -> bool:
        return (
            self._pub_has_subscribers(self._pub_img_hud)
            or self._pub_has_subscribers(self._pub_img_bev)
            or self._pub_has_subscribers(self._pub_img_corridor)
        )

    def has_yellow_mask_subscribers(self) -> bool:
        return self._pub_has_subscribers(self._pub_img_yellow)

    def publish_image(
        self, pub: Any, img: Optional[np.ndarray], frame_id: str = "camera_link"
    ) -> None:
        """Publish a 2D or 3D numpy image buffer to ROS 2 as sensor_msgs/Image."""
        if not self._pub_has_subscribers(pub) or img is None or img.size == 0 or self._node is None:
            return
        msg = self._msg_types["Image"]()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.header.frame_id = frame_id
        h, w = img.shape[:2]
        msg.height = int(h)
        msg.width = int(w)
        msg.is_bigendian = 0
        if img.ndim == 2:
            if img.dtype == bool:
                u8_img = (img.astype(np.uint8) * 255)
            elif img.dtype != np.uint8:
                u8_img = np.clip(img * 255.0 if float(img.max() or 0) <= 1.0 else img, 0, 255).astype(np.uint8)
            else:
                u8_img = img
            msg.encoding = "mono8"
            msg.step = int(w)
            msg.data = u8_img.tobytes()
        elif img.ndim == 3 and img.shape[2] == 3:
            msg.encoding = "bgr8"
            msg.step = int(w * 3)
            msg.data = img.tobytes()
        elif img.ndim == 3 and img.shape[2] == 4:
            msg.encoding = "bgra8"
            msg.step = int(w * 4)
            msg.data = img.tobytes()
        pub.publish(msg)

    def publish_perception_images(
        self,
        hud: Optional[np.ndarray] = None,
        bev_mask: Optional[np.ndarray] = None,
        lane_corridor: Optional[np.ndarray] = None,
        drivable_area: Optional[np.ndarray] = None,
        lane_lines: Optional[np.ndarray] = None,
        filtered_edges: Optional[np.ndarray] = None,
        yellow_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Publish all intermediate and composite perception images to ROS 2 for rqt_image_view / ros2 bag."""
        if hud is not None:
            self.publish_image(self._pub_img_hud, hud)
        if bev_mask is not None:
            self.publish_image(self._pub_img_bev, bev_mask)
        if lane_corridor is not None:
            self.publish_image(self._pub_img_corridor, lane_corridor)
        if drivable_area is not None:
            self.publish_image(self._pub_img_da, drivable_area)
        if lane_lines is not None:
            self.publish_image(self._pub_img_ll, lane_lines)
        if filtered_edges is not None:
            self.publish_image(self._pub_img_edges, filtered_edges)
        if yellow_mask is not None:
            self.publish_image(self._pub_img_yellow, yellow_mask)

    def stop(self) -> None:
        if self._node is not None and self._rclpy is not None:
            try:
                if self._connected and self._rclpy.ok():
                    self._publish_str(self._pub_motor_cmd, "x")
                    self._publish_int8(self._pub_servo, 0)
                    self._publish_int8(self._pub_leds, 0)
                    self._publish_bool(self._pub_brake_light, True)
                    self._rclpy.spin_once(self._node, timeout_sec=0.02)
            except Exception:
                pass
            try:
                self._node.destroy_node()
            except Exception:
                pass
            self._node = None
        if self._owns_rclpy and self._rclpy is not None:
            try:
                if self._rclpy.ok():
                    self._rclpy.shutdown()
            except Exception:
                pass
            self._owns_rclpy = False
        self._connected = False
