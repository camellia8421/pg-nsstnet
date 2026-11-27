#!/usr/bin/env python3
"""Run a trained direct space-time SpaceTimeUNet on one real VSP input pair.

Inputs (default):
    vx_processed.npy, vz_processed.npy, each shaped (time, depth), normally (512, 64).

The script loads the checkpoint's training-only field statistics, applies the same
input z-score normalization used during training, predicts [div, curl], and
converts predictions back to the original target-field scales.

No FK/NSST/curvelet transform is used. Since no div/curl labels are supplied for
real VSP, this is inference only: R2/RMSE/MAE cannot be calculated.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Default paths
# -----------------------------------------------------------------------------
DEFAULT_CHECKPOINT = Path(
    "/home/litianhao/nsst/fk_net/final/runs/ps_spacetime_unet_base8_trainall_testval/best.pt"
)
DEFAULT_VX_PATH = Path("/home/litianhao/data/real_vsp_processed/vx_processed.npy")
DEFAULT_VZ_PATH = Path("/home/litianhao/data/real_vsp_processed/vz_processed.npy")
DEFAULT_OUTPUT_DIR = Path(
    "/home/litianhao/nsst/fk_net/final/runs/ps_spacetime_unet_base8_trainall_testval/real_vsp_inference"
)


# -----------------------------------------------------------------------------
# Model definition: must match SpaceTimeUNet in the training script
# -----------------------------------------------------------------------------
def group_count(channels: int, max_groups: int = 8) -> int:
    for groups in (max_groups, 4, 2, 1):
        if groups <= channels and channels % groups == 0:
            return groups
    return 1


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(group_count(out_channels), out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(group_count(out_channels), out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, pool_kernel: Tuple[int, int]):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(kernel_size=pool_kernel, stride=pool_kernel),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, decoder_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv = DoubleConv(decoder_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat((skip, x), dim=1))


class SpaceTimeUNet(nn.Module):
    """Single U-Net mapping [vx, vz] directly to [div, curl] in space-time."""

    def __init__(self, in_channels: int = 2, out_channels: int = 2, base_channels: int = 8):
        super().__init__()
        if base_channels < 2:
            raise ValueError("base_channels must be >=2")
        self.pool_schedule = ((2, 2), (2, 2), (2, 1), (2, 1))
        c1, c2, c3, c4, c5 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.inc = DoubleConv(in_channels, c1)
        self.down1 = DownBlock(c1, c2, self.pool_schedule[0])
        self.down2 = DownBlock(c2, c3, self.pool_schedule[1])
        self.down3 = DownBlock(c3, c4, self.pool_schedule[2])
        self.down4 = DownBlock(c4, c5, self.pool_schedule[3])
        self.up1 = UpBlock(c5, c4, c4)
        self.up2 = UpBlock(c4, c3, c3)
        self.up3 = UpBlock(c3, c2, c2)
        self.up4 = UpBlock(c2, c1, c1)
        self.outc = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"Expected input (B,{self.in_channels},H,W), got {tuple(x.shape)}")
        original_size = x.shape[-2:]
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        y = self.up1(x5, x4)
        y = self.up2(y, x3)
        y = self.up3(y, x2)
        y = self.up4(y, x1)
        y = self.outc(y)
        if y.shape[-2:] != original_size:
            raise RuntimeError(
                f"Output shape {tuple(y.shape[-2:])} does not match input {tuple(original_size)}"
            )
        return y

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# -----------------------------------------------------------------------------
# I/O and inference
# -----------------------------------------------------------------------------
def load_real_array(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    arr = np.load(path, allow_pickle=False)
    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        raise ValueError(
            f"Expected a 2D (time, depth) .npy array, got {getattr(arr, 'shape', None)} from {path}"
        )
    if np.iscomplexobj(arr):
        raise ValueError(f"Expected real-valued input, found complex array: {path}")
    arr = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError(f"NaN/Inf values found in: {path}")
    return arr


def load_checkpoint(path: Path, device: torch.device) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch versions without weights_only
        checkpoint = torch.load(path, map_location=device)
    required = ("model_state_dict", "stats")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise KeyError(
            f"Checkpoint is missing {missing}. This script expects a checkpoint "
            "from the direct SpaceTimeUNet training script, not an FK-subband model."
        )
    for field in ("vx", "vz", "div", "curl"):
        if field not in checkpoint["stats"]:
            raise KeyError(f"Checkpoint normalization statistics are missing field {field!r}")
        for stat_name in ("mean", "std"):
            if stat_name not in checkpoint["stats"][field]:
                raise KeyError(f"Missing stats[{field!r}][{stat_name!r}]")
    return checkpoint


def save_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)


def robust_symmetric_limit(arr: np.ndarray, percentile: float = 99.0) -> float:
    value = float(np.percentile(np.abs(arr), percentile))
    if not math.isfinite(value) or value < 1e-12:
        value = float(np.max(np.abs(arr)))
    return max(value, 1e-12)


def save_prediction_figure(
    output_path: Path,
    vx: np.ndarray,
    vz: np.ndarray,
    pred_div: np.ndarray,
    pred_curl: np.ndarray,
    dt: float,
    dz: float,
    percentile: float = 99.0,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Matplotlib is required to save the prediction figure. Install it with: pip install matplotlib"
        ) from exc

    fields = [
        ("Input Vx", vx),
        ("Input Vz", vz),
        ("Predicted div (P-like)", pred_div),
        ("Predicted curl (S-like)", pred_curl),
    ]
    h, w = vx.shape
    extent = [0.0, (w - 1) * dz, (h - 1) * dt, 0.0]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for ax, (title, data) in zip(axes.flat, fields):
        lim = robust_symmetric_limit(data, percentile)
        im = ax.imshow(
            data,
            cmap="seismic",
            vmin=-lim,
            vmax=lim,
            extent=extent,
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_title(title)
        ax.set_xlabel("Depth (m)")
        ax.set_ylabel("Time (s)")
        fig.colorbar(im, ax=ax, shrink=0.88)
    fig.suptitle("Real VSP inference using direct space-time U-Net", fontsize=14)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inference on real VSP vx/vz arrays using a trained direct space-time U-Net"
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--vx-path", type=Path, default=DEFAULT_VX_PATH)
    parser.add_argument("--vz-path", type=Path, default=DEFAULT_VZ_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0")
    parser.add_argument("--dt", type=float, default=0.004, help="Time sampling interval in seconds (plot only)")
    parser.add_argument("--dz", type=float, default=20.0, help="Depth sampling interval in metres (plot only)")
    parser.add_argument("--display-percentile", type=float, default=99.0,
                        help="Symmetric percentile used for plot color limits; does not modify saved arrays")
    parser.add_argument("--no-plot", action="store_true", help="Do not create the PNG visualization")
    args = parser.parse_args()

    if args.dt <= 0 or args.dz <= 0:
        raise ValueError("--dt and --dz must be positive")
    if not 50.0 <= args.display_percentile <= 100.0:
        raise ValueError("--display-percentile must be between 50 and 100")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but CUDA is not available")

    checkpoint_path = args.checkpoint.expanduser().resolve()
    vx_path = args.vx_path.expanduser().resolve()
    vz_path = args.vz_path.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Real Vx: {vx_path}")
    print(f"Real Vz: {vz_path}")

    checkpoint = load_checkpoint(checkpoint_path, device)
    stats = checkpoint["stats"]
    config = checkpoint.get("config", {}) or {}
    base_channels = int(config.get("base_channels", 8))
    expected_h = int(config.get("time_samples", 512))
    expected_w = int(config.get("depth_traces", 64))

    vx = load_real_array(vx_path)
    vz = load_real_array(vz_path)
    if vx.shape != vz.shape:
        raise ValueError(f"Vx/Vz shape mismatch: vx={vx.shape}, vz={vz.shape}")
    if vx.shape != (expected_h, expected_w):
        raise ValueError(
            f"Real input shape is {vx.shape}, but checkpoint training shape is "
            f"({expected_h}, {expected_w}) (time, depth). Apply the same preprocessing/resampling "
            "used for training before inference; this script will not silently resize the data."
        )

    print(f"Input shape (time, depth): {vx.shape}")
    print(f"Model: SpaceTimeUNet | base_channels={base_channels}")

    model = SpaceTimeUNet(in_channels=2, out_channels=2, base_channels=base_channels).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    print(f"Trainable parameters: {model.parameter_count():,}")

    # Match training-time normalization exactly; do not estimate statistics from real data.
    in_mean = torch.tensor(
        [stats["vx"]["mean"], stats["vz"]["mean"]], device=device, dtype=torch.float32
    ).view(1, 2, 1, 1)
    in_std = torch.tensor(
        [stats["vx"]["std"], stats["vz"]["std"]], device=device, dtype=torch.float32
    ).view(1, 2, 1, 1)
    out_mean = torch.tensor(
        [stats["div"]["mean"], stats["curl"]["mean"]], device=device, dtype=torch.float32
    ).view(1, 2, 1, 1)
    out_std = torch.tensor(
        [stats["div"]["std"], stats["curl"]["std"]], device=device, dtype=torch.float32
    ).view(1, 2, 1, 1)

    x_np = np.stack((vx, vz), axis=0).astype(np.float32, copy=False)
    x = torch.from_numpy(x_np).unsqueeze(0).to(device)
    x_norm = (x - in_mean) / in_std

    with torch.inference_mode():
        pred_norm = model(x_norm)
        pred_physical = pred_norm * out_std + out_mean

    pred_div = pred_physical[0, 0].detach().cpu().numpy().astype(np.float32)
    pred_curl = pred_physical[0, 1].detach().cpu().numpy().astype(np.float32)
    if not np.isfinite(pred_div).all() or not np.isfinite(pred_curl).all():
        raise FloatingPointError("Model prediction contains NaN/Inf values")

    div_path = output_dir / "real_vsp_pred_div.npy"
    curl_path = output_dir / "real_vsp_pred_curl.npy"
    npz_path = output_dir / "real_vsp_predictions.npz"
    np.save(div_path, pred_div)
    np.save(curl_path, pred_curl)
    np.savez_compressed(
        npz_path,
        input_vx=vx.astype(np.float32, copy=False),
        input_vz=vz.astype(np.float32, copy=False),
        pred_div=pred_div,
        pred_curl=pred_curl,
    )

    figure_path = output_dir / "real_vsp_prediction.png"
    if not args.no_plot:
        save_prediction_figure(
            figure_path, vx, vz, pred_div, pred_curl,
            dt=args.dt, dz=args.dz, percentile=args.display_percentile,
        )

    def describe(arr: np.ndarray) -> Dict[str, float]:
        return {
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "rms": float(np.sqrt(np.mean(np.square(arr, dtype=np.float64)))),
        }

    summary = {
        "model": "direct_space_time_unet",
        "checkpoint": str(checkpoint_path),
        "input_vx": str(vx_path),
        "input_vz": str(vz_path),
        "input_shape_time_depth": list(vx.shape),
        "base_channels": base_channels,
        "parameter_count": model.parameter_count(),
        "normalization": "training-checkpoint z-score statistics; no real-data refitting",
        "outputs": {
            "pred_div": {"path": str(div_path), **describe(pred_div)},
            "pred_curl": {"path": str(curl_path), **describe(pred_curl)},
            "npz": str(npz_path),
            "figure": str(figure_path) if not args.no_plot else None,
        },
        "metrics": None,
        "note": (
            "Inference only. No div/curl ground-truth labels were supplied for this real VSP input, "
            "so R2, RMSE, MAE, and relative RMSE are not available."
        ),
    }
    summary_path = output_dir / "real_vsp_inference_summary.json"
    save_json(summary_path, summary)

    print("\nInference completed.")
    print(f"Predicted div saved : {div_path}")
    print(f"Predicted curl saved: {curl_path}")
    print(f"Combined NPZ saved  : {npz_path}")
    if not args.no_plot:
        print(f"Figure saved        : {figure_path}")
    print(f"Summary saved       : {summary_path}")
    print("No accuracy metrics were calculated because real div/curl labels were not provided.")
    print("Prediction output order: channel 0 = div (P-like target), channel 1 = curl (S-like target).")


if __name__ == "__main__":
    main()
