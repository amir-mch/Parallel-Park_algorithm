"""AVIS Engine Autonomous Racing Package."""

from .config import RacingConfig
from .imx219_noise import ALL_IMX219_MODES, IMX219NoiseSimulator, parse_imx219_modes
from .lane_detector import FastLaneDetector, LaneDetectionResult
from .obstacle_fusion import ObstacleFusionEngine, FusionResult, ConfirmedObstacle
from .behavior_planner import BehaviorPlanner, BehaviorState, BehaviorCommand
from .racing_controller import RacingController, ControlOutput
from .avis_adapter import (
    AvisEngineAdapter,
    MockAvisCar,
    SensorFrame,
    is_port_listening,
    locate_avis_binary,
)
from .visualizer import RacingHUD
from .webots_ros2_adapter import WebotsRos2Adapter
from .stop_sign_gate import (
    RaceStartGate,
    StartGateState,
    StartGateStatus,
    StopSignDetection,
    StopSignDetector,
)

try:
    from .twinlitenet_detector import TwinLiteNetLaneDetector
except ImportError:
    TwinLiteNetLaneDetector = None  # type: ignore[assignment]

try:
    from .dinov3_detector import DinoV3LaneDetector
except ImportError:
    DinoV3LaneDetector = None  # type: ignore[assignment]

__all__ = [
    "RacingConfig",
    "ALL_IMX219_MODES",
    "IMX219NoiseSimulator",
    "parse_imx219_modes",
    "FastLaneDetector",
    "TwinLiteNetLaneDetector",
    "DinoV3LaneDetector",
    "LaneDetectionResult",
    "ObstacleFusionEngine",
    "FusionResult",
    "ConfirmedObstacle",
    "BehaviorPlanner",
    "BehaviorState",
    "BehaviorCommand",
    "RacingController",
    "ControlOutput",
    "AvisEngineAdapter",
    "WebotsRos2Adapter",
    "MockAvisCar",
    "SensorFrame",
    "is_port_listening",
    "locate_avis_binary",
    "RacingHUD",
    "StopSignDetection",
    "StopSignDetector",
    "StartGateState",
    "StartGateStatus",
    "RaceStartGate",
]
