"""Drop-in DINOv3-S unified perception backend for autonomous racing and obstacle anomaly detection."""

import os
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import RacingConfig
from .lane_detector import FastLaneDetector, LaneDetectionResult


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_CLAHE_NORM = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))


_LUT_BASE = np.arange(256, dtype=np.float32)


def normalize_illumination_bgr(bgr: np.ndarray) -> np.ndarray:
    """Fast LUT-based road-ROI white balance and local contrast normalization."""
    road_sub = bgr[bgr.shape[0] // 2 :: 4, ::4]
    med_b = float(np.median(road_sub[:, :, 0]))
    med_g = float(np.median(road_sub[:, :, 1]))
    med_r = float(np.median(road_sub[:, :, 2]))
    meds = (med_b, med_g, med_r)
    imbalance = max(meds) - min(meds)

    work = bgr
    if imbalance > 12.0:
        if min(meds) >= 8.0:
            target = sum(meds) / 3.0
            luts = [
                np.clip(_LUT_BASE * (target / m), 0.0, 255.0).astype(np.uint8)
                for m in meds
            ]
            work = cv2.LUT(bgr, np.stack(luts, axis=1).reshape(256, 1, 3))
        else:
            active = [i for i, m in enumerate(meds) if m >= 8.0]
            if active:
                gray = np.mean(bgr[:, :, active].astype(np.float32), axis=2)
            else:
                gray = np.max(bgr.astype(np.float32), axis=2)
            gray_u8 = np.clip(gray, 0.0, 255.0).astype(np.uint8)
            work = cv2.merge((gray_u8, gray_u8, gray_u8))

    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    road_l = l_ch[l_ch.shape[0] // 2 :: 4, ::4]
    p10, p15, med_l, p90, p99 = (
        float(v) for v in np.percentile(road_l, (10.0, 15.0, 50.0, 90.0, 99.0))
    )
    needs_stretch = not (48.0 <= med_l <= 82.0)
    needs_local_eq = (imbalance > 12.0) or ((p90 - p10) > 45.0)
    if not needs_stretch and not needs_local_eq:
        return work

    l_out = l_ch
    if needs_stretch:
        span = p99 - p15
        if span >= 6.0:
            l_lut = np.clip(
                (_LUT_BASE - p15) * (177.0 / span) + 58.0, 0.0, 255.0
            ).astype(np.uint8)
            l_out = cv2.LUT(l_out, l_lut)
        else:
            l_out = _CLAHE_NORM.apply(l_out)
    if needs_local_eq:
        l_out = cv2.GaussianBlur(l_out, (3, 3), 0.7)
        l_out = _CLAHE_NORM.apply(l_out)
    return cv2.cvtColor(cv2.merge((l_out, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


class _DinoV3PerceptionHead(nn.Module):
    """Lightweight multi-task segmentation head with high-res spatial skip on frozen DINOv3-S features."""

    def __init__(self, embed_dim: int = 384, hidden_dim: int = 64):
        super().__init__()
        self.stem_half = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
        )
        self.stem_quarter = nn.Sequential(
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
        )
        self.refine1 = nn.Sequential(
            nn.Conv2d(hidden_dim + 24, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
        )
        self.refine2 = nn.Sequential(
            nn.Conv2d(hidden_dim + 16, hidden_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, hidden_dim // 2),
            nn.GELU(),
        )
        out_ch = hidden_dim // 2
        self.da_head = nn.Conv2d(out_ch, 2, kernel_size=1)
        self.ll_head = nn.Conv2d(out_ch, 2, kernel_size=1)

    def forward(
        self,
        feat_map: torch.Tensor,
        out_size: Tuple[int, int],
        img_tensor: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.proj(feat_map)
        if img_tensor is not None:
            s_half = self.stem_half(img_tensor)
            s_quarter = self.stem_quarter(s_half)
            x = F.interpolate(x, size=s_quarter.shape[2:], mode="bilinear", align_corners=False)
            x = self.refine1(torch.cat([x, s_quarter], dim=1))
            x = F.interpolate(x, size=s_half.shape[2:], mode="bilinear", align_corners=False)
            x = self.refine2(torch.cat([x, s_half], dim=1))
        else:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
            zeros_q = torch.zeros(
                (x.shape[0], 24, x.shape[2], x.shape[3]), dtype=x.dtype, device=x.device
            )
            x = self.refine1(torch.cat([x, zeros_q], dim=1))
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
            zeros_h = torch.zeros(
                (x.shape[0], 16, x.shape[2], x.shape[3]), dtype=x.dtype, device=x.device
            )
            x = self.refine2(torch.cat([x, zeros_h], dim=1))
        x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return self.da_head(x), self.ll_head(x)


class _DinoV3BackboneAdapter(nn.Module):
    """Unified wrapper loading DINOv3-S from an injected module, local .pth, or Hugging Face."""

    def __init__(
        self,
        model_id: str = "facebook/dinov3-vits16-pretrain-lvd1689m",
        backbone_weights_path: Optional[str] = None,
        backbone: Optional[nn.Module] = None,
        patch_size: int = 16,
        embed_dim: int = 384,
        num_register_tokens: int = 4,
    ):
        super().__init__()
        self.model_id = model_id
        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)
        self.num_register_tokens = int(num_register_tokens)
        self.source = "injected"

        if backbone is not None:
            self.backbone = backbone
            self.source = "injected"
        elif backbone_weights_path:
            if not os.path.isfile(backbone_weights_path):
                raise FileNotFoundError(
                    f"DINOv3-S backbone checkpoint not found: {backbone_weights_path}"
                )
            try:
                self.backbone = torch.hub.load(
                    "facebookresearch/dinov3",
                    "dinov3_vits16",
                    weights=backbone_weights_path,
                )
                self.source = "torch_hub_local"
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load local DINOv3-S checkpoint '{backbone_weights_path}' via torch.hub: {exc}"
                ) from exc
        else:
            try:
                from transformers import AutoModel  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "Loading DINOv3-S from Hugging Face requires 'transformers' and 'huggingface_hub'. "
                    "Install them with: pip install transformers huggingface_hub\n"
                    f"Then accept the gated license at https://huggingface.co/{model_id} "
                    "and run `huggingface-cli login`, or pass a local .pth via --dinov3-weights."
                ) from exc

            try:
                self.backbone = AutoModel.from_pretrained(model_id)
                self.source = "huggingface"
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load gated DINOv3-S model '{model_id}' from Hugging Face: {exc}\n"
                    f"Make sure you accepted the license at https://huggingface.co/{model_id} "
                    "and authenticated with `huggingface-cli login`, or pass a local .pth via --dinov3-weights."
                ) from exc

        cfg = getattr(self.backbone, "config", None)
        if cfg is not None:
            self.patch_size = int(getattr(cfg, "patch_size", self.patch_size))
            self.embed_dim = int(getattr(cfg, "hidden_size", self.embed_dim))
            self.num_register_tokens = int(
                getattr(cfg, "num_register_tokens", self.num_register_tokens)
            )

        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

    def _tokens_to_spatial(
        self, out: object, h_in: int, w_in: int
    ) -> torch.Tensor:
        h_p = max(1, h_in // self.patch_size)
        w_p = max(1, w_in // self.patch_size)
        expected_patches = h_p * w_p

        if isinstance(out, dict):
            if "x_norm_patchtokens" in out:
                tokens = out["x_norm_patchtokens"]
            elif "last_hidden_state" in out:
                tokens = out["last_hidden_state"]
            else:
                tokens = next(iter(out.values()))
        elif hasattr(out, "last_hidden_state"):
            tokens = out.last_hidden_state
        elif isinstance(out, (tuple, list)):
            tokens = out[0]
        else:
            tokens = out

        if not isinstance(tokens, torch.Tensor):
            raise TypeError(f"Unsupported DINOv3 backbone output type: {type(tokens)}")

        if tokens.ndim == 4:
            return tokens

        if tokens.ndim != 3:
            raise ValueError(f"Expected 3D token tensor or 4D feature map, got shape {tuple(tokens.shape)}")

        b, n_tok, c = tokens.shape
        if n_tok == expected_patches:
            patch_tokens = tokens
        elif n_tok > expected_patches:
            # Strip leading CLS + register tokens (typically 1 + 4 = 5 for DINOv3)
            patch_tokens = tokens[:, n_tok - expected_patches :, :]
        else:
            raise ValueError(
                f"Backbone returned {n_tok} tokens, fewer than expected {expected_patches} ({h_p}x{w_p})."
            )

        return patch_tokens.transpose(1, 2).contiguous().view(b, c, h_p, w_p)

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_in, w_in = x.shape[2], x.shape[3]
        try:
            out = self.backbone(pixel_values=x)
        except TypeError:
            out = self.backbone(x)
        return self._tokens_to_spatial(out, h_in, w_in)


class DinoV3LaneDetector(FastLaneDetector):
    """Drop-in DINOv3-S perception backend with dense road-anomaly detection and optional trained head."""

    def __init__(
        self,
        config: Optional[RacingConfig] = None,
        model_id: str = "facebook/dinov3-vits16-pretrain-lvd1689m",
        backbone_weights_path: Optional[str] = None,
        head_weights_path: Optional[str] = None,
        device: Optional[str] = None,
        use_fp16: bool = False,
        input_size: Tuple[int, int] = (256, 384),
        backbone: Optional[nn.Module] = None,
        patch_size: int = 16,
        embed_dim: int = 384,
    ):
        super().__init__(config)
        self.model_id = model_id
        self.backbone_weights_path = backbone_weights_path
        self.head_weights_path = head_weights_path

        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        self.backbone_adapter = _DinoV3BackboneAdapter(
            model_id=model_id,
            backbone_weights_path=backbone_weights_path,
            backbone=backbone,
            patch_size=patch_size,
            embed_dim=embed_dim,
        ).to(self.device)
        self.backbone_adapter.eval()

        p_sz = self.backbone_adapter.patch_size
        in_h = max(p_sz, int(round(input_size[0] / p_sz) * p_sz))
        in_w = max(p_sz, int(round(input_size[1] / p_sz) * p_sz))
        self.input_size: Tuple[int, int] = (in_h, in_w)

        self.head: Optional[_DinoV3PerceptionHead] = None
        self.has_trained_head: bool = False
        if head_weights_path and os.path.isfile(head_weights_path):
            ckpt = torch.load(head_weights_path, map_location="cpu", weights_only=True)
            state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            head_embed_dim = (
                int(ckpt.get("embed_dim", self.backbone_adapter.embed_dim))
                if isinstance(ckpt, dict)
                else self.backbone_adapter.embed_dim
            )
            self.head = _DinoV3PerceptionHead(embed_dim=head_embed_dim).to(self.device)
            self.head.load_state_dict(state_dict, strict=True)
            self.head.eval()
            self.has_trained_head = True

        mean_t = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        std_t = torch.tensor(_IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._mean_t = mean_t
        self._std_t = std_t

        # Warm up backbone (+ head if loaded)
        dummy = torch.zeros((1, 3, in_h, in_w), dtype=torch.float32, device=self.device)
        with torch.inference_mode(), torch.amp.autocast(
            "cuda", dtype=torch.float16, enabled=self.use_fp16
        ):
            feat = self.backbone_adapter(dummy)
            if self.head is not None:
                _ = self.head(feat, (in_h, in_w), img_tensor=dummy)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        self._road_proto_ema: Optional[torch.Tensor] = None
        self._ll_prob_iso_ema: Optional[np.ndarray] = None
        self.da_frames: int = 0
        self.tangent_frames: int = 0
        self.lost_frames_total: int = 0
        self.last_submode: str = "INIT"
        self.last_da_mask: Optional[np.ndarray] = None
        self.last_ll_mask: Optional[np.ndarray] = None
        self.last_anomaly_mask: Optional[np.ndarray] = None
        self.last_yellow_mask: Optional[np.ndarray] = None

    def reset(self) -> None:
        super().reset()
        self._road_proto_ema = None
        self._ll_prob_iso_ema = None
        self.last_submode = "INIT"

    def _preprocess(self, bgr_frame: np.ndarray) -> torch.Tensor:
        in_h, in_w = self.input_size
        resized = (
            cv2.resize(bgr_frame, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
            if (bgr_frame.shape[0] != in_h or bgr_frame.shape[1] != in_w)
            else bgr_frame
        )
        norm_bgr = normalize_illumination_bgr(resized)
        rgb = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2RGB)
        chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
        t = torch.from_numpy(chw).unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0
        return (t - self._mean_t) / self._std_t

    def _compute_anomaly_and_road_prob(
        self, feat_map: torch.Tensor, out_size: Tuple[int, int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute zero-shot road-surface cosine anomaly map and drivable-road score."""
        feat_norm = F.normalize(feat_map.float(), p=2, dim=1)  # (1, C, H_p, W_p)
        _, c, hp, wp = feat_norm.shape

        # Sample bottom-center ego-road patches as road prototype
        y0 = max(0, int(round(hp * 0.72)))
        x0 = max(0, int(round(wp * 0.30)))
        x1 = min(wp, max(x0 + 1, int(round(wp * 0.70))))
        ego_patches = feat_norm[0, :, y0:hp, x0:x1].reshape(c, -1)
        proto = F.normalize(ego_patches.mean(dim=1), p=2, dim=0)

        if self._road_proto_ema is None:
            self._road_proto_ema = proto
        else:
            # Blend slowly so transient obstacles entering bottom-center don't corrupt prototype
            self._road_proto_ema = F.normalize(
                0.85 * self._road_proto_ema + 0.15 * proto, p=2, dim=0
            )

        cos_sim = torch.einsum("c,bchw->bhw", self._road_proto_ema, feat_norm).unsqueeze(1)
        cos_up = F.interpolate(cos_sim, size=out_size, mode="bilinear", align_corners=False)
        cos_np = cos_up.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)

        anomaly = np.clip(1.0 - cos_np, 0.0, 1.0)
        anomaly_u8 = (anomaly * 255.0).astype(np.uint8)
        road_prob = np.clip((cos_np - 0.35) / 0.55, 0.0, 1.0).astype(np.float32)
        return anomaly_u8, road_prob

    @torch.inference_mode()
    def _infer_masks_and_ll_prob(
        self, bgr_frame: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run DINOv3-S backbone (+ optional head) and return (da_mask, ll_mask, ll_prob, anomaly_mask)."""
        h0, w0 = bgr_frame.shape[:2]
        inp = self._preprocess(bgr_frame)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16):
            feat_map = self.backbone_adapter(inp)
            if self.head is not None:
                da_logits, ll_logits = self.head(feat_map, (h0, w0), img_tensor=inp)
            else:
                da_logits, ll_logits = None, None

        anomaly_mask, zs_road_prob = self._compute_anomaly_and_road_prob(feat_map, (h0, w0))

        if da_logits is not None and ll_logits is not None:
            da_mask = (
                (da_logits[:, 1] > da_logits[:, 0])
                .squeeze(0)
                .to(torch.uint8)
                .mul_(255)
                .cpu()
                .numpy()
            )
            ll_prob = (
                F.softmax(ll_logits.float(), dim=1)[:, 1]
                .squeeze(0)
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            ll_mask = (ll_prob >= 0.50).astype(np.uint8) * 255
            return da_mask, ll_mask, ll_prob, anomaly_mask

        # Zero-shot hybrid mode: use DINOv3 drivable-road similarity + classical lane markings
        classical_ll, _ = self._extract_lane_and_yellow_masks(bgr_frame)
        da_mask = (zs_road_prob >= 0.45).astype(np.uint8) * 255
        # Dilate road mask slightly so lane boundaries along asphalt edges are preserved
        road_dilated = cv2.dilate(da_mask, np.ones((15, 15), dtype=np.uint8), iterations=1)
        road_gate = np.where(road_dilated > 0, 1.0, 0.35).astype(np.float32)
        ll_prob = np.clip((classical_ll.astype(np.float32) / 255.0) * road_gate, 0.0, 1.0)
        ll_mask = (ll_prob >= 0.50).astype(np.uint8) * 255
        return da_mask, ll_mask, ll_prob, anomaly_mask

    @torch.inference_mode()
    def infer_masks(self, bgr_frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run DINOv3-S inference and return binary DA/LL masks (0/255)."""
        da_mask, ll_mask, _, _ = self._infer_masks_and_ll_prob(bgr_frame)
        return da_mask, ll_mask

    def _compute_iso_road_gray(
        self,
        bgr_frame: np.ndarray,
        M_iso: np.ndarray,
        iso_w: int,
        iso_h: int,
    ) -> Tuple[np.ndarray, float]:
        """Warp road-ROI grayscale into isotropic BEV and measure dark-asphalt fraction."""
        img_h, img_w = bgr_frame.shape[:2]
        hy = max(0, int((self.cfg.ipm_src_norm[0][1] - 0.015) * img_h))
        roi = bgr_frame[hy:, :]
        c_max = cv2.max(cv2.max(roi[:, :, 0], roi[:, :, 1]), roi[:, :, 2])
        c_min = cv2.min(cv2.min(roi[:, :, 0], roi[:, :, 1]), roi[:, :, 2])
        gray_roi = cv2.addWeighted(c_max, 0.5, c_min, 0.5, 0)
        gray_full = np.zeros((img_h, img_w), dtype=np.uint8)
        gray_full[hy:, :] = gray_roi

        iso_gray = cv2.warpPerspective(gray_full, M_iso, (iso_w, iso_h), flags=cv2.INTER_LINEAR)
        valid_iso = iso_gray > 5
        dark_frac = float(np.mean(iso_gray[valid_iso] < 105)) if np.any(valid_iso) else 0.0
        return iso_gray, dark_frac

    def process_frame(
        self,
        bgr_frame: np.ndarray,
        target_lane_offset_m: float = 0.0,
        allow_left_of_yellow: bool = False,
        compute_yellow_mask: bool = True,
        compute_vis: bool = True,
    ) -> LaneDetectionResult:
        """Segment road/lane markings + anomaly heatmap with DINOv3-S and solve right-lane geometry."""
        t0 = time.perf_counter()
        img_h, img_w = bgr_frame.shape[:2]
        self._ensure_ipm_matrices(img_h, img_w)
        self._ensure_corridor_grid(img_h, img_w)

        _fov_u8, _, _, _, iso_w, iso_h, _, _x_m, _y_m, _r_m = self._corridor_cache
        M_iso = self._fast_iso_cache[0]

        da_mask, ll_mask, ll_prob, anomaly_mask = self._infer_masks_and_ll_prob(bgr_frame)
        self.last_da_mask = da_mask
        self.last_ll_mask = ll_mask
        self.last_anomaly_mask = anomaly_mask

        if compute_yellow_mask:
            hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)
            self.last_yellow_mask = cv2.inRange(
                hsv, np.array([14, 70, 70]), np.array([38, 255, 255])
            )
        else:
            self.last_yellow_mask = None
        self.last_raw_mask = ll_mask

        # Temporal EMA + spatial hysteresis on continuous BEV lane probabilities
        ll_prob_iso = cv2.warpPerspective(ll_prob, M_iso, (iso_w, iso_h), flags=cv2.INTER_LINEAR)
        if self._ll_prob_iso_ema is None or self._ll_prob_iso_ema.shape != ll_prob_iso.shape:
            self._ll_prob_iso_ema = ll_prob_iso
        else:
            self._ll_prob_iso_ema = 0.58 * ll_prob_iso + 0.42 * self._ll_prob_iso_ema
        ll_prob_filt = self._ll_prob_iso_ema
        strong = ll_prob_filt >= 0.55
        weak_u8 = (ll_prob_filt >= 0.25).astype(np.uint8)
        n_cc, cc_lbl = cv2.connectedComponents(weak_u8, connectivity=8)
        if n_cc > 1 and np.any(strong):
            keep_lut = np.zeros(n_cc, dtype=bool)
            strong_lbls = np.unique(cc_lbl[strong])
            keep_lut[strong_lbls] = True
            keep_lut[0] = False
            ll_iso = keep_lut[cc_lbl].astype(np.uint8) * 255
        else:
            ll_iso = (ll_prob_filt >= 0.50).astype(np.uint8) * 255

        iso_gray, dark_frac = self._compute_iso_road_gray(bgr_frame, M_iso, iso_w, iso_h)
        da_iso = cv2.warpPerspective(da_mask, M_iso, (iso_w, iso_h), flags=cv2.INTER_NEAREST)
        valid_iso = iso_gray > 5
        has_valid_iso = bool(np.any(valid_iso))
        da_road_frac = float(np.mean(da_iso[valid_iso] > 127)) if has_valid_iso else 0.0
        has_dino_road = (da_road_frac >= 0.03) or (int(np.count_nonzero(ll_iso)) >= 80)
        if has_valid_iso and has_dino_road:
            med_iso = float(np.median(iso_gray[valid_iso]))
            if med_iso > 90.0:
                iso_gray = np.clip(
                    iso_gray.astype(np.float32) * (65.0 / med_iso), 0.0, 255.0
                ).astype(np.uint8)
                dark_frac = float(np.mean(iso_gray[valid_iso] < 105))
        road_frac = max(dark_frac, da_road_frac)
        iso_gray_sem = np.where(
            da_iso > 127, np.minimum(iso_gray, 80), iso_gray
        ).astype(np.uint8)

        res = self._detect_right_lane_2d(
            iso_mask=ll_iso,
            iso_gray=iso_gray_sem,
            dark_frac=road_frac,
            target_lane_offset_m=target_lane_offset_m,
            img_h=img_h,
            img_w=img_w,
            t0=t0,
            compute_vis=compute_vis,
        )
        if res.mode == "LOST":
            self.lost_frames_total += 1
            self.last_submode = "LOST"
        elif res.lane_mask_bev is not None:
            self.da_frames += 1
            self.last_submode = "DINOV3_HEAD_2D" if self.has_trained_head else "DINOV3_ZEROSHOT_2D"
        else:
            self.tangent_frames += 1
            self.last_submode = "DINOV3_TANGENT"
        return res
