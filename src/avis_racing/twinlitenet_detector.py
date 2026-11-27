"""Fine-tuned TwinLiteNet+ Medium lane-detection backend for Webots autonomous racing."""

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


_MEDIUM_CFG = {"p": 3, "q": 5, "chanels": [16, 32, 64, 128, 256]}


def _patch_split(x: torch.Tensor, bin_size: Tuple[int, int]) -> torch.Tensor:
    b, c, h, w = x.size()
    bh, bw = bin_size
    rh, rw = h // bh, w // bw
    out = x.view(b, c, bh, rh, bw, rw)
    out = out.permute(0, 2, 4, 3, 5, 1).contiguous()
    return out.view(b, -1, rh, rw, c)


def _patch_recover(x: torch.Tensor, bin_size: Tuple[int, int]) -> torch.Tensor:
    b, _, rh, rw, c = x.size()
    bh, bw = bin_size
    out = x.view(b, bh, bw, rh, rw, c)
    out = out.permute(0, 5, 1, 3, 2, 4).contiguous()
    return out.view(b, c, rh * bh, rw * bw)


class _GCN(nn.Module):
    def __init__(self, num_node: int, num_channel: int):
        super().__init__()
        self.conv1 = nn.Conv2d(num_node, num_node, kernel_size=1, bias=False)
        self.relu = nn.PReLU(num_node)
        self.conv2 = nn.Linear(num_channel, num_channel, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.relu(out + x)
        return self.conv2(out)


class _CAAM(nn.Module):
    def __init__(self, feat_in: int, num_classes: int, bin_size: Tuple[int, int]):
        super().__init__()
        feat_inner = feat_in // 2
        self.bin_size = bin_size
        self.dropout = nn.Dropout2d(0.1)
        self.conv_cam = nn.Conv2d(feat_in, num_classes, kernel_size=1)
        self.pool_cam = nn.AdaptiveAvgPool2d(bin_size)
        self.sigmoid = nn.Sigmoid()

        bin_num = bin_size[0] * bin_size[1]
        self.gcn = _GCN(bin_num, feat_in)
        self.fuse = nn.Conv2d(bin_num, 1, kernel_size=1)
        self.proj_query = nn.Linear(feat_in, feat_inner)
        self.proj_key = nn.Linear(feat_in, feat_inner)
        self.proj_value = nn.Linear(feat_in, feat_inner)
        self.conv_out = nn.Sequential(
            nn.Conv2d(feat_inner, feat_in, kernel_size=1, bias=False),
            nn.BatchNorm2d(feat_in),
            nn.PReLU(feat_in),
        )
        self.scale = feat_inner ** -0.5
        self.relu = nn.PReLU(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cam = self.conv_cam(x)
        cls_score = self.sigmoid(self.pool_cam(cam))
        residual = x

        cam = _patch_split(cam, self.bin_size)
        x = _patch_split(x, self.bin_size)
        b, _, rh, rw, k = cam.shape
        c = x.shape[-1]
        cam = cam.view(b, -1, rh * rw, k)
        x = x.view(b, -1, rh * rw, c)

        bin_confidence = cls_score.view(b, k, -1).transpose(1, 2).unsqueeze(3)
        pixel_confidence = F.softmax(cam, dim=2)
        local_feats = torch.matmul(pixel_confidence.transpose(2, 3), x) * bin_confidence
        local_feats = self.gcn(local_feats)
        global_feats = self.relu(self.fuse(local_feats)).repeat(1, x.shape[1], 1, 1)

        query = self.proj_query(x)
        key = self.proj_key(local_feats)
        value = self.proj_value(global_feats)
        aff_map = F.softmax(torch.matmul(query, key.transpose(2, 3)), dim=-1)
        out = torch.matmul(aff_map, value).view(b, -1, rh, rw, value.shape[-1])
        out = _patch_recover(out, self.bin_size)
        return residual + self.conv_out(out)


class _ConvBatchnormRelu(nn.Module):
    def __init__(self, n_in: int, n_out: int, k_size: int = 3, stride: int = 1):
        super().__init__()
        padding = (k_size - 1) // 2
        self.conv = nn.Conv2d(n_in, n_out, k_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(n_out)
        self.act = nn.PReLU(n_out)
        self.dropout = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class _DilatedConv(nn.Module):
    def __init__(self, n_in: int, n_out: int, k_size: int, stride: int = 1, d: int = 1):
        super().__init__()
        padding = ((k_size - 1) // 2) * d
        self.conv = nn.Conv2d(n_in, n_out, k_size, stride=stride, padding=padding, bias=False, dilation=d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _BatchnormRelu(nn.Module):
    def __init__(self, n_out: int):
        super().__init__()
        self.nOut = n_out
        self.bn = nn.BatchNorm2d(n_out, eps=1e-03)
        self.act = nn.PReLU(n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(x))


class _DepthwiseSeparableConv(nn.Module):
    def __init__(self, n_in: int, n_out: int, kernel_size: int = 3, stride: int = 1, dilation: int = 1):
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.depthwise = nn.Conv2d(n_in, n_in, kernel_size, stride, padding, dilation, groups=n_in, bias=False)
        self.pointwise = nn.Conv2d(n_in, n_out, 1, 1, 0, 1, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class _StrideESP(nn.Module):
    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        n = int(n_out / 5)
        n1 = n_out - 4 * n
        self.c1 = _DilatedConv(n_in, n, 3, 2)
        self.d1 = _DilatedConv(n, n1, 3, 1, 1)
        self.d2 = _DilatedConv(n, n, 3, 1, 2)
        self.d4 = _DilatedConv(n, n, 3, 1, 4)
        self.d8 = _DilatedConv(n, n, 3, 1, 8)
        self.d16 = _DilatedConv(n, n, 3, 1, 16)
        self.bn = nn.BatchNorm2d(n_out, eps=1e-3)
        self.act = nn.PReLU(n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        o1 = self.c1(x)
        d1 = self.d1(o1)
        a1 = self.d2(o1)
        a2 = a1 + self.d4(o1)
        a3 = a2 + self.d8(o1)
        a4 = a3 + self.d16(o1)
        return self.act(self.bn(torch.cat([d1, a1, a2, a3, a4], 1)))


class _DepthwiseESP(nn.Module):
    def __init__(self, n_in: int, n_out: int, add: bool = True):
        super().__init__()
        n = max(int(n_out / 5), 1)
        n1 = max(n_out - 4 * n, 1)
        self.c1 = _DepthwiseSeparableConv(n_in, n, 1, 1)
        self.d1 = _DepthwiseSeparableConv(n, n1, 3, 1, 1)
        self.d2 = _DepthwiseSeparableConv(n, n, 3, 1, 2)
        self.d4 = _DepthwiseSeparableConv(n, n, 3, 1, 4)
        self.d8 = _DepthwiseSeparableConv(n, n, 3, 1, 8)
        self.d16 = _DepthwiseSeparableConv(n, n, 3, 1, 16)
        self.bn = _BatchnormRelu(n_out)
        self.add = add

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        o1 = self.c1(x)
        d1 = self.d1(o1)
        a1 = self.d2(o1)
        a2 = a1 + self.d4(o1)
        a3 = a2 + self.d8(o1)
        a4 = a3 + self.d16(o1)
        comb = torch.cat([d1, a1, a2, a3, a4], 1)
        if self.add:
            comb = x + comb
        return self.bn(comb)


class _AvgDownsampler(nn.Module):
    def __init__(self, sampling_times: int):
        super().__init__()
        self.pool = nn.ModuleList([nn.AvgPool2d(3, stride=2, padding=1) for _ in range(sampling_times)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for p in self.pool:
            x = p(x)
        return x


class _Encoder(nn.Module):
    def __init__(self, cfg_dict: dict = _MEDIUM_CFG, chanel_img: int = 3):
        super().__init__()
        ch = cfg_dict["chanels"]
        self.level1 = _ConvBatchnormRelu(chanel_img, ch[0], stride=2)
        self.sample1 = _AvgDownsampler(1)
        self.sample2 = _AvgDownsampler(2)
        self.b1 = _ConvBatchnormRelu(ch[0] + chanel_img, ch[1])
        self.level2_0 = _StrideESP(ch[1], ch[2])
        self.level2 = nn.ModuleList([_DepthwiseESP(ch[2], ch[2]) for _ in range(cfg_dict["p"])])
        self.b2 = _ConvBatchnormRelu(ch[3] + chanel_img, ch[3] + chanel_img)
        self.level3_0 = _StrideESP(ch[3] + chanel_img, ch[3])
        self.level3 = nn.ModuleList([_DepthwiseESP(ch[3], ch[3]) for _ in range(cfg_dict["q"])])
        self.b3 = _ConvBatchnormRelu(ch[4], ch[2])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        o0 = self.level1(x)
        inp1 = self.sample1(x)
        inp2 = self.sample2(x)
        o1_0 = self.level2_0(self.b1(torch.cat([o0, inp1], 1)))
        o1 = o1_0
        for layer in self.level2:
            o1 = layer(o1)
        o2_0 = self.level3_0(self.b2(torch.cat([o1, o1_0, inp2], 1)))
        o2 = o2_0
        for layer in self.level3:
            o2 = layer(o2)
        return self.b3(torch.cat([o2_0, o2], 1)), inp1, inp2


class _UpSimpleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2, padding=0, output_padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-03)
        self.act = nn.PReLU(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.deconv(x)))


class _UpConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, sub_dim: int = 3, last: bool = False, kernel_size: int = 3):
        super().__init__()
        self.last = last
        self.up_conv = _UpSimpleBlock(in_channels, out_channels)
        if not last:
            self.conv1 = _ConvBatchnormRelu(out_channels + sub_dim, out_channels, kernel_size)
        self.conv2 = _ConvBatchnormRelu(out_channels, out_channels, kernel_size)

    def forward(self, x: torch.Tensor, ori_img: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.up_conv(x)
        if not self.last:
            x = self.conv1(torch.cat([x, ori_img], dim=1))
        return self.conv2(x)


class _TwinLiteNetPlusMedium(nn.Module):
    """Exact state-dict compatible TwinLiteNetPlus (medium config, 478,876 params)."""

    def __init__(self, cfg_dict: dict = _MEDIUM_CFG):
        super().__init__()
        ch = cfg_dict["chanels"]
        self.encoder = _Encoder(cfg_dict)
        self.caam = _CAAM(feat_in=ch[2], num_classes=ch[2], bin_size=(2, 4))
        self.conv_caam = _ConvBatchnormRelu(ch[2], ch[1])

        self.up_1_da = _UpConvBlock(ch[1], ch[0])
        self.up_2_da = _UpConvBlock(ch[0], 8)
        self.out_da = _UpConvBlock(8, 2, last=True)

        self.up_1_ll = _UpConvBlock(ch[1], ch[0])
        self.up_2_ll = _UpConvBlock(ch[0], 8)
        self.out_ll = _UpConvBlock(8, 2, last=True)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out_enc, inp1, inp2 = self.encoder(x)
        feat = self.conv_caam(self.caam(out_enc))

        out_da = self.out_da(self.up_2_da(self.up_1_da(feat, inp2), inp1))
        out_ll = self.out_ll(self.up_2_ll(self.up_1_ll(feat, inp2), inp1))
        return out_da, out_ll


def _letterbox_for_img(img: np.ndarray, new_shape: int = 640) -> Tuple[np.ndarray, int, int]:
    """Match official TwinLiteNetPlus demoDataset.letterbox_for_img(auto=True) preprocessing."""
    h0, w0 = img.shape[:2]
    r = min(float(new_shape) / h0, float(new_shape) / w0)
    new_unpad = (int(round(w0 * r)), int(round(h0 * r)))
    dw = float(np.mod(new_shape - new_unpad[0], 32)) * 0.5
    dh = float(np.mod(new_shape - new_unpad[1], 32)) * 0.5
    if (w0, h0) != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_AREA)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img_lb = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img_lb, int(dh), int(dw)


class TwinLiteNetLaneDetector(FastLaneDetector):
    """Drop-in neural right-lane & lane-line detector powered by fine-tuned TwinLiteNet+ Medium."""

    def __init__(
        self,
        config: Optional[RacingConfig] = None,
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        use_fp16: bool = False,
    ):
        super().__init__(config)
        if not weights_path:
            repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            weights_path = os.path.join(repo_root, "weights", "twinlitenetplus_medium_webots.pth")
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(f"TwinLiteNet+ weights not found: {weights_path}")

        self.weights_path = weights_path
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        self.model = _TwinLiteNetPlusMedium().to(self.device)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

        # Warm up kernels on dummy input at Webots camera padded size (544x640)
        dummy = torch.zeros((1, 3, 544, 640), dtype=torch.float32, device=self.device)
        with torch.inference_mode(), torch.amp.autocast(
            "cuda", dtype=torch.float16, enabled=self.use_fp16
        ):
            _ = self.model(dummy)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        self.da_frames: int = 0
        self.tangent_frames: int = 0
        self.lost_frames_total: int = 0
        self.last_submode: str = "INIT"
        self.last_da_mask: Optional[np.ndarray] = None
        self.last_ll_mask: Optional[np.ndarray] = None
        self.last_yellow_mask: Optional[np.ndarray] = None

    def reset(self) -> None:
        super().reset()
        self.last_submode = "INIT"

    @torch.inference_mode()
    def _infer_masks_and_ll_prob(
        self, bgr_frame: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run TwinLiteNet+ Medium inference and return (da_mask, ll_mask, ll_prob float32)."""
        h0, w0 = bgr_frame.shape[:2]
        img_lb, pad_h, pad_w = _letterbox_for_img(bgr_frame, new_shape=640)
        h_lb, w_lb = img_lb.shape[:2]

        chw = np.ascontiguousarray(img_lb[:, :, ::-1].transpose(2, 0, 1))
        inp = torch.from_numpy(chw).unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16):
            out_da, out_ll = self.model(inp)

        da_p = out_da[:, :, pad_h : (h_lb - pad_h), pad_w : (w_lb - pad_w)]
        ll_p = out_ll[:, :, pad_h : (h_lb - pad_h), pad_w : (w_lb - pad_w)]
        if da_p.shape[2:] != (h0, w0):
            da_p = F.interpolate(da_p.float(), size=(h0, w0), mode="bilinear", align_corners=False)
            ll_p = F.interpolate(ll_p.float(), size=(h0, w0), mode="bilinear", align_corners=False)

        da_mask = (da_p[:, 1] > da_p[:, 0]).squeeze(0).to(torch.uint8).mul_(255).cpu().numpy()
        ll_prob = F.softmax(ll_p.float(), dim=1)[:, 1].squeeze(0).cpu().numpy().astype(np.float32)
        ll_mask = (ll_prob >= 0.50).astype(np.uint8) * 255
        return da_mask, ll_mask, ll_prob

    @torch.inference_mode()
    def infer_masks(self, bgr_frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run TwinLiteNet+ Medium inference and return binary DA/LL masks (0/255)."""
        da_mask, ll_mask, _ = self._infer_masks_and_ll_prob(bgr_frame)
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
    ) -> LaneDetectionResult:
        """Segment road/lane markings with TwinLiteNet+ Medium and solve right-lane geometry."""
        t0 = time.perf_counter()
        img_h, img_w = bgr_frame.shape[:2]
        self._ensure_ipm_matrices(img_h, img_w)
        self._ensure_corridor_grid(img_h, img_w)

        _fov_u8, _, _, _, iso_w, iso_h, _, _x_m, _y_m, _r_m = self._corridor_cache
        M_iso = self._fast_iso_cache[0]

        _da_mask, ll_mask, ll_prob = self._infer_masks_and_ll_prob(bgr_frame)
        self.last_da_mask = _da_mask
        self.last_ll_mask = ll_mask

        # Compute yellow mask only when requested (e.g. active ROS 2 /avis/yellow_mask subscriber)
        if compute_yellow_mask:
            hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)
            self.last_yellow_mask = cv2.inRange(hsv, np.array([14, 70, 70]), np.array([38, 255, 255]))
        else:
            self.last_yellow_mask = None
        self.last_raw_mask = ll_mask
        # Zero-lag spatial hysteresis on continuous BEV lane probabilities prevents 1-px wall splits
        ll_prob_iso = cv2.warpPerspective(ll_prob, M_iso, (iso_w, iso_h), flags=cv2.INTER_LINEAR)
        strong = ll_prob_iso >= 0.55
        weak_u8 = (ll_prob_iso >= 0.25).astype(np.uint8)
        n_cc, cc_lbl = cv2.connectedComponents(weak_u8, connectivity=8)
        if n_cc > 1 and np.any(strong):
            keep_lut = np.zeros(n_cc, dtype=bool)
            strong_lbls = np.unique(cc_lbl[strong])
            keep_lut[strong_lbls] = True
            keep_lut[0] = False
            ll_iso = keep_lut[cc_lbl].astype(np.uint8) * 255
        else:
            ll_iso = (ll_prob_iso >= 0.50).astype(np.uint8) * 255
        iso_gray, dark_frac = self._compute_iso_road_gray(bgr_frame, M_iso, iso_w, iso_h)

        res = self._detect_right_lane_2d(
            iso_mask=ll_iso,
            iso_gray=iso_gray,
            dark_frac=dark_frac,
            target_lane_offset_m=target_lane_offset_m,
            img_h=img_h,
            img_w=img_w,
            t0=t0,
        )
        if res.mode == "LOST":
            self.lost_frames_total += 1
            self.last_submode = "LOST"
        elif res.lane_mask_bev is not None:
            self.da_frames += 1
            self.last_submode = "TWIN_MED_2D"
        else:
            self.tangent_frames += 1
            self.last_submode = "TWIN_TANGENT"
        return res
