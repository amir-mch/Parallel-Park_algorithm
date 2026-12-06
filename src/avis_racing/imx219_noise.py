"""Realistic Sony IMX219 camera noise and optical artifact simulator."""

from typing import Iterable, Optional, Tuple
import cv2
import numpy as np

ALL_IMX219_MODES: Tuple[str, ...] = (
    "iso",
    "motion_blur",
    "defocus",
    "pink_vig",
    "banding",
    "barrel",
    "glare",
    "ae_pump",
)


def parse_imx219_modes(spec: str) -> Tuple[str, ...]:
    """Parse 'all', 'none'/empty, or comma-separated IMX219 artifact names."""
    s = spec.strip().lower()
    if not s or s == "none":
        return ()
    if s == "all":
        return ALL_IMX219_MODES
    modes = tuple(m.strip() for m in s.split(",") if m.strip())
    unknown = [m for m in modes if m not in ALL_IMX219_MODES]
    if unknown:
        raise ValueError(
            f"Unknown IMX219 noise mode(s): {unknown}. Valid modes: {ALL_IMX219_MODES}"
        )
    return modes


class IMX219NoiseSimulator:
    """Applies calibrated Sony IMX219 sensor, ISP, and lens artifacts to BGR frames."""

    def __init__(
        self,
        modes: Iterable[str] = ALL_IMX219_MODES,
        severity: float = 0.7,
        seed: int = 42,
    ):
        self.modes = tuple(modes)
        self.severity = float(max(0.0, min(1.0, severity)))
        self._rng = np.random.default_rng(seed)
        self._cache_shape: Optional[Tuple[int, int]] = None
        self._pink_map: Optional[np.ndarray] = None
        self._yy_norm: Optional[np.ndarray] = None
        self._glare_map: Optional[np.ndarray] = None
        self._barrel_maps: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def _ensure_cache(self, h: int, w: int) -> None:
        if self._cache_shape == (h, w):
            return
        self._cache_shape = (h, w)
        s = self.severity

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = (xx - 0.5 * w) / max(1.0, 0.5 * w)
        yn = (yy - 0.5 * h) / max(1.0, 0.5 * h)
        r2 = np.clip(xn * xn + yn * yn, 0.0, 2.0)

        # IMX219 corner magenta shading + radial vignetting
        vig = np.clip(1.0 - (0.48 * s) * r2, 0.30, 1.0)
        pink = np.empty((h, w, 3), dtype=np.float32)
        pink[:, :, 0] = vig * (1.0 + (0.35 * s) * r2)
        pink[:, :, 1] = vig * (1.0 - (0.28 * s) * r2)
        pink[:, :, 2] = vig * (1.0 + (0.48 * s) * r2)
        self._pink_map = pink

        self._yy_norm = yy[:, :1]
        gx = (xx - 0.56 * w) / max(1.0, 0.28 * w)
        gy = (yy - 0.52 * h) / max(1.0, 0.22 * h)
        self._glare_map = (95.0 * s) * np.exp(-(gx * gx + gy * gy))

        # Mild residual lens barrel distortion after calibration
        k_mat = np.array(
            [[w * 0.72, 0.0, 0.5 * w], [0.0, w * 0.72, 0.5 * h], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        dist = np.array([0.06 * s, -0.02 * s, 0.0, 0.0], dtype=np.float32)
        map_x, map_y = cv2.initUndistortRectifyMap(
            k_mat, dist, np.eye(3, dtype=np.float32), k_mat, (w, h), cv2.CV_32FC1
        )
        self._barrel_maps = (map_x, map_y)

    def apply(self, bgr: np.ndarray, frame_idx: int = 0) -> np.ndarray:
        """Apply enabled IMX219 artifacts in optical-to-sensor order."""
        if not self.modes or self.severity <= 0.0:
            return bgr

        h, w = bgr.shape[:2]
        self._ensure_cache(h, w)
        s = self.severity
        out = bgr

        if "barrel" in self.modes and self._barrel_maps is not None:
            map_x, map_y = self._barrel_maps
            out = cv2.remap(out, map_x, map_y, interpolation=cv2.INTER_LINEAR)

        if "defocus" in self.modes:
            k_sz = max(3, int(round(3 + 8 * s)) | 1)
            out = cv2.GaussianBlur(out, (k_sz, k_sz), sigmaX=0.6 + 2.4 * s)

        if "motion_blur" in self.modes:
            k_len = max(3, int(round(3 + 12 * s)) | 1)
            k_mb = np.zeros((1, k_len), dtype=np.float32)
            k_mb[0, :] = 1.0 / float(k_len)
            out = cv2.filter2D(out, -1, k_mb)

        img_f = out.astype(np.float32)

        if "glare" in self.modes and self._glare_map is not None:
            img_f += self._glare_map[:, :, None]

        if "pink_vig" in self.modes and self._pink_map is not None:
            img_f *= self._pink_map

        if "banding" in self.modes and self._yy_norm is not None:
            phase = np.float32(0.45 * float(frame_idx))
            amp = np.float32(0.24 * s)
            band = np.float32(1.0 - amp) + amp * np.sin(
                np.float32(2.0 * np.pi / 64.0) * self._yy_norm + phase
            )
            img_f *= band[:, :, None]

        if "ae_pump" in self.modes:
            gain = 1.0 + (0.45 * s) * float(np.sin(0.18 * float(frame_idx)))
            img_f *= gain

        if "iso" in self.modes:
            sigma = np.float32(32.0 * s)
            noise_half = (
                self._rng.standard_normal(size=(max(1, h // 2), max(1, w // 2), 3), dtype=np.float32)
                * sigma
            )
            img_f += cv2.resize(noise_half, (w, h), interpolation=cv2.INTER_NEAREST)

        return np.clip(img_f, 0.0, 255.0).astype(np.uint8)
