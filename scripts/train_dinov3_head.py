#!/usr/bin/env python3
"""Distill/train the lightweight _DinoV3PerceptionHead on frozen DINOv3-S dense features."""

import argparse
import glob
import os
import sys
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from avis_racing import FastLaneDetector, IMX219NoiseSimulator, RacingConfig, TwinLiteNetLaneDetector
from avis_racing.dinov3_detector import (
    _DinoV3BackboneAdapter,
    _DinoV3PerceptionHead,
    normalize_illumination_bgr,
)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _collect_frame_paths(frames_dirs: List[str]) -> List[str]:
    paths: List[str] = []
    for raw_entry in frames_dirs:
        for d in raw_entry.split(","):
            d = d.strip()
            if not d or not os.path.isdir(d):
                continue
            raw_paths = sorted(glob.glob(os.path.join(d, "raw_*.jpg")))
            if raw_paths:
                paths.extend(raw_paths)
            else:
                all_imgs = sorted(
                    glob.glob(os.path.join(d, "*.jpg"))
                    + glob.glob(os.path.join(d, "*.png"))
                )
                paths.extend(p for p in all_imgs if not os.path.basename(p).startswith("hud_"))
    return paths


def _generate_pseudo_labels(
    frame_paths: List[str],
    cfg: RacingConfig,
    twinlitenet_weights: str,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Generate (bgr_frame, da_target_01, ll_target_01) tuples from TwinLiteNet+ or FastLaneDetector."""
    if TwinLiteNetLaneDetector is not None and os.path.isfile(twinlitenet_weights):
        print(f"[INFO] Generating pseudo-labels with TwinLiteNet+ ({twinlitenet_weights})...")
        teacher = TwinLiteNetLaneDetector(cfg, weights_path=twinlitenet_weights)
        use_twin = True
    else:
        print("[INFO] TwinLiteNet+ weights not found; generating pseudo-labels with FastLaneDetector...")
        teacher = FastLaneDetector(cfg)
        use_twin = False

    samples: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for path in frame_paths:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        if use_twin:
            da_u8, ll_u8 = teacher.infer_masks(bgr)
            da_t = (da_u8 > 127).astype(np.int64)
            ll_t = (ll_u8 > 127).astype(np.int64)
        else:
            ll_u8 = teacher._extract_lane_mask(bgr)
            ll_t = (ll_u8 > 127).astype(np.int64)
            da_t = np.zeros_like(ll_t, dtype=np.int64)
        samples.append((bgr, da_t, ll_t))
    return samples


def _preprocess_bgr(
    bgr: np.ndarray,
    in_size: Tuple[int, int],
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
) -> torch.Tensor:
    in_h, in_w = in_size
    resized = (
        cv2.resize(bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        if (bgr.shape[0] != in_h or bgr.shape[1] != in_w)
        else bgr
    )
    norm_bgr = normalize_illumination_bgr(resized)
    rgb = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2RGB)
    chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    t = torch.from_numpy(chw).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
    return (t - mean_t) / std_t


def _soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Foreground soft-Dice loss for sharp thin lane boundaries."""
    probs = F.softmax(logits, dim=1)[:, 1]
    tgt = target.float()
    inter = (probs * tgt).sum(dim=(1, 2))
    union = probs.sum(dim=(1, 2)) + tgt.sum(dim=(1, 2))
    dice = (2.0 * inter + eps) / (union + eps)
    return (1.0 - dice).mean()


def _augment_lighting(bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply randomized night, glare, shadow, low-contrast, or IMX219 sensor augmentation."""
    mode = int(rng.integers(0, 6))
    h, w = bgr.shape[:2]
    if mode == 0:
        gamma = float(rng.uniform(1.8, 2.6))
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(bgr, lut)
    if mode == 1:
        alpha = float(rng.uniform(1.60, 3.60))
        beta = float(rng.uniform(30.0, 80.0))
        return np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if mode == 2:
        yy, xx = np.mgrid[0:h, 0:w]
        slope = float(rng.uniform(0.5, 1.2)) * (1.0 if rng.random() > 0.5 else -1.0)
        offset = float(rng.uniform(0.4, 0.8)) * w
        mask = (xx + slope * yy) > offset if rng.random() > 0.5 else (xx + slope * yy) < offset
        out = bgr.astype(np.float32)
        out[mask] *= float(rng.uniform(0.30, 0.50))
        return np.clip(out, 0, 255).astype(np.uint8)
    if mode == 3:
        alpha = float(rng.uniform(0.45, 0.65))
        beta = float(rng.uniform(45.0, 80.0))
        return np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    # Modes 4 & 5: Sony IMX219 artifacts + warm/cool RGB ambient color casts
    pool = ("pink_vig", "banding", "iso", "motion_blur", "glare")
    k = int(rng.integers(3, 5))
    chosen = tuple(str(x) for x in rng.choice(pool, size=k, replace=False))
    sim = IMX219NoiseSimulator(
        chosen, severity=float(rng.uniform(0.55, 0.90)), seed=int(rng.integers(0, 10000))
    )
    out = sim.apply(bgr, frame_idx=int(rng.integers(0, 50)))
    if rng.random() > 0.45:
        tint = rng.uniform(0.55, 1.25, size=3).astype(np.float32)
        out = np.clip(out.astype(np.float32) * tint, 0, 255).astype(np.uint8)
    return out


def main() -> None:
    default_dirs = [
        d
        for d in (
            os.path.join(PROJECT_ROOT, "captures", "my_test_run"),
            os.path.join(PROJECT_ROOT, "captures", "validation_run"),
            os.path.join(PROJECT_ROOT, "captures", "validation_hp_fix"),
        )
        if os.path.isdir(d)
    ]
    parser = argparse.ArgumentParser(
        description="Train lightweight _DinoV3PerceptionHead on frozen DINOv3-S features."
    )
    parser.add_argument(
        "--frames-dir",
        type=str,
        nargs="+",
        default=default_dirs or [os.path.join(PROJECT_ROOT, "captures", "my_test_run")],
        help="One or more directories (or comma-separated paths) containing training frames",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(PROJECT_ROOT, "weights", "dinov3s_webots_head.pth"),
        help="Output checkpoint path for trained head",
    )
    parser.add_argument(
        "--dinov3-model",
        type=str,
        default="facebook/dinov3-vits16-pretrain-lvd1689m",
        help="Hugging Face DINOv3-S model ID",
    )
    parser.add_argument(
        "--dinov3-weights",
        type=str,
        default="",
        help="Optional local .pth checkpoint for DINOv3-S backbone",
    )
    parser.add_argument(
        "--twinlitenet-weights",
        type=str,
        default=os.path.join(PROJECT_ROOT, "weights", "twinlitenetplus_medium_webots.pth"),
        help="Teacher TwinLiteNet+ weights for pseudo-label generation",
    )
    parser.add_argument("--epochs", type=int, default=45, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate")
    parser.add_argument("--input-h", type=int, default=256, help="Backbone input height (multiple of patch size)")
    parser.add_argument("--input-w", type=int, default=384, help="Backbone input width (multiple of patch size)")
    args = parser.parse_args()

    frame_paths = _collect_frame_paths(args.frames_dir)
    if not frame_paths:
        raise FileNotFoundError(f"No training images found in: {args.frames_dir}")
    print(f"[INFO] Found {len(frame_paths)} training frames across {len(args.frames_dir)} dir(s)")

    cfg = RacingConfig.for_webots_race(use_yolo=False)
    samples = _generate_pseudo_labels(frame_paths, cfg, args.twinlitenet_weights)
    if not samples:
        raise RuntimeError("No valid training frames could be decoded.")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_fp16 = False  # FP32 is significantly faster than FP16 on GTX 1650 (no Tensor Cores)
    print(f"[INFO] Training on {device} (fp16={use_fp16})")

    backbone = _DinoV3BackboneAdapter(
        model_id=args.dinov3_model,
        backbone_weights_path=args.dinov3_weights or None,
    ).to(device)
    backbone.eval()

    head = _DinoV3PerceptionHead(embed_dim=backbone.embed_dim).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=1e-5
    )

    mean_t = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(_IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    in_size = (args.input_h, args.input_w)

    # Pre-extract frozen DINOv3-S dense features + normalized RGB input (clean, flipped, and lighting-augmented)
    rng = np.random.default_rng(42)
    cached_feats: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for bgr, da_np, ll_np in samples:
            bgr_flip = cv2.flip(bgr, 1)
            da_flip = cv2.flip(da_np.astype(np.uint8), 1)
            ll_flip = cv2.flip(ll_np.astype(np.uint8), 1)

            bgr_aug = _augment_lighting(bgr, rng)
            bgr_aug_flip = _augment_lighting(bgr_flip, rng)

            views = (
                (bgr, da_np, ll_np),
                (bgr_flip, da_flip, ll_flip),
                (bgr_aug, da_np, ll_np),
                (bgr_aug_flip, da_flip, ll_flip),
            )
            for v_bgr, v_da, v_ll in views:
                inp = _preprocess_bgr(v_bgr, in_size, device, mean_t, std_t)
                feat = backbone(inp)
                da_t = torch.from_numpy(
                    cv2.resize(v_da.astype(np.uint8), (in_size[1], in_size[0]), interpolation=cv2.INTER_NEAREST)
                ).long().unsqueeze(0).to(device)
                ll_t = torch.from_numpy(
                    cv2.resize(v_ll.astype(np.uint8), (in_size[1], in_size[0]), interpolation=cv2.INTER_NEAREST)
                ).long().unsqueeze(0).to(device)
                cached_feats.append(
                    (feat.float().detach().clone(), inp.float().detach().clone(), da_t, ll_t)
                )
    print(f"[INFO] Cached {len(cached_feats)} augmented feature samples (4x clean/flip/lighting)")

    ll_weights = torch.tensor([1.0, 2.5], dtype=torch.float32, device=device)

    head.train()
    for epoch in range(1, args.epochs + 1):
        perm = np.random.permutation(len(cached_feats))
        total_loss = 0.0
        for idx in perm:
            feat, inp, da_t, ll_t = cached_feats[int(idx)]
            optimizer.zero_grad(set_to_none=True)
            da_logits, ll_logits = head(feat, in_size, img_tensor=inp)
            loss_da = F.cross_entropy(da_logits, da_t) + _soft_dice_loss(da_logits, da_t)
            loss_ll = F.cross_entropy(ll_logits, ll_t, weight=ll_weights) + _soft_dice_loss(
                ll_logits, ll_t
            )
            loss = loss_da + 1.5 * loss_ll
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        scheduler.step()
        avg_loss = total_loss / max(1, len(cached_feats))
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"[EPOCH {epoch:02d}/{args.epochs:02d}] loss={avg_loss:.4f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save(
        {
            "head_version": 2,
            "embed_dim": int(backbone.embed_dim),
            "patch_size": int(backbone.patch_size),
            "model_id": args.dinov3_model,
            "state_dict": head.state_dict(),
        },
        args.output,
    )
    print(f"[INFO] Saved trained DINOv3-S perception head to: {args.output}")


if __name__ == "__main__":
    main()
