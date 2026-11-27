#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the ~536.7K-parameter FCN P/S separator on one real VSP gather.

Inputs (time, receiver):
  vx_processed.npy
  vz_processed.npy

The model and normalization statistics are loaded from the checkpoint created by
train_fcn536k_vsp.py. No NSST transform or C++ inverse transform is involved:
the FCN predicts P and S wavefields directly in the time-depth domain.

Outputs:
  predicted_P_wavefield.npy
  predicted_S_wavefield.npy
  predicted_PS_wavefields.npz
  real_vsp_input_and_predicted_PS.png
  predicted_P_wavefield.png
  predicted_S_wavefield.png
  real_vsp_metrics.json
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


DEFAULT_VX_PATH = Path("/home/litianhao/data/real_vsp_processed/vx_processed.npy")
DEFAULT_VZ_PATH = Path("/home/litianhao/data/real_vsp_processed/vz_processed.npy")
DEFAULT_CHECKPOINT = Path(
    "/home/litianhao/nsst/pg_cpp_nsst/duibi/FCN/runs/fcn_536k_model432/best.pt"
)
DEFAULT_OUT_DIR = Path(
    "/home/litianhao/nsst/pg_cpp_nsst/duibi/FCN/runs/fcn_536k_model432/real_vsp_test"
)

# Geometry from the VSP data convention used in the project.
DEFAULT_DT = 0.004
DEFAULT_DZ = 20.0
DEFAULT_DEPTH_ORIGIN = 1110.94
DEFAULT_TIME_ORIGIN = 0.0


class FCN536K(nn.Module):
    """Must match FCN536K in train_fcn536k_vsp.py exactly."""

    def __init__(self, in_channels: int = 2, out_channels: int = 1):
        super(FCN536K, self).__init__()
        channels = (52, 81, 128, 151, 169)
        layers = []
        previous = in_channels
        for current in channels:
            layers.append(
                nn.Conv2d(
                    previous,
                    current,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=True,
                )
            )
            layers.append(nn.ReLU(inplace=True))
            previous = current
        self.features = nn.Sequential(*layers)
        self.head_p = nn.Conv2d(channels[-1], out_channels, kernel_size=1, bias=True)
        self.head_s = nn.Conv2d(channels[-1], out_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        pred_p = self.head_p(features)
        pred_s = self.head_s(features)
        return torch.cat((pred_p, pred_s), dim=1)


def load_npy_2d(path: Path, name: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError("{} file not found: {}".format(name, path))
    arr = np.load(str(path), allow_pickle=False)
    if isinstance(arr, np.lib.npyio.NpzFile):
        arr.close()
        raise ValueError("Expected a .npy array for {}, got .npz: {}".format(name, path))
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(
            "{} must have shape (time, receiver); got {} from {}".format(
                name, tuple(arr.shape), path
            )
        )
    if not np.isfinite(arr).all():
        raise ValueError("{} contains NaN or Inf: {}".format(name, path))
    return np.ascontiguousarray(arr, dtype=np.float32)


def torch_load_checkpoint(path: Path, device: torch.device) -> dict:
    """Load checkpoints on both older and newer PyTorch versions."""
    try:
        # Explicitly retain compatibility with checkpoints containing optimizer
        # metadata; the FCN checkpoint itself stores only tensors and primitives.
        checkpoint = torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        # PyTorch versions before the weights_only argument.
        checkpoint = torch.load(str(path), map_location=device)
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must contain a dictionary, got {}".format(type(checkpoint)))
    return checkpoint


def load_model_and_stats(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "Checkpoint not found: {}\nTrain FCN536K first or pass --checkpoint.".format(
                checkpoint_path
            )
        )

    checkpoint = torch_load_checkpoint(checkpoint_path, device)
    if "model_state" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain 'model_state'. It may not have been created by "
            "train_fcn536k_vsp.py. Available keys: {}".format(sorted(checkpoint.keys()))
        )
    if "normalization_stats" not in checkpoint:
        raise KeyError("Checkpoint does not contain 'normalization_stats'.")

    config = checkpoint.get("model_config", {})
    channels = tuple(config.get("channels", [52, 81, 128, 151, 169]))
    if channels != (52, 81, 128, 151, 169):
        raise ValueError(
            "This test script expects FCN536K channels (52,81,128,151,169), "
            "but checkpoint records {}.".format(channels)
        )

    stats = checkpoint["normalization_stats"]
    for key in ("x_mean", "x_std", "y_mean", "y_std"):
        if key not in stats or len(stats[key]) != 2:
            raise ValueError("Invalid or missing normalization statistic: {}".format(key))
    if np.any(np.asarray(stats["x_std"]) <= 0) or np.any(np.asarray(stats["y_std"]) <= 0):
        raise ValueError("Checkpoint contains non-positive normalization standard deviation.")

    model = FCN536K().to(device)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if parameter_count != 536700:
        raise RuntimeError(
            "Internal FCN536K parameter-count error: expected 536700, got {}".format(
                parameter_count
            )
        )
    try:
        model.load_state_dict(checkpoint["model_state"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "Checkpoint weights do not match FCN536K (channels 52,81,128,151,169). "
            "Make sure --checkpoint points to the best.pt produced by train_fcn536k_vsp.py.\n{}".format(exc)
        )
    model.eval()
    return model, stats, checkpoint


def pearson_correlation(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        raise ValueError("Pearson inputs must have the same number of elements")
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    if denom <= 1e-30:
        return float("nan")
    return float(np.dot(a, b) / denom)


def robust_symmetric_limit(arr: np.ndarray, percentile: float) -> float:
    finite = np.asarray(arr)[np.isfinite(arr)]
    if finite.size == 0:
        return 1.0
    limit = float(np.percentile(np.abs(finite), percentile))
    return max(limit, 1e-12)


def plot_results(
    vx: np.ndarray,
    vz: np.ndarray,
    pred_p: np.ndarray,
    pred_s: np.ndarray,
    out_dir: Path,
    dt: float,
    dz: float,
    depth_origin: float,
    time_origin: float,
    clip_percentile: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = vx.shape
    depth_end = depth_origin + (w - 1) * dz
    time_end = time_origin + (h - 1) * dt
    extent = [depth_origin, depth_end, time_end, time_origin]

    panels = [
        (vx, "Input Vx", "Input amplitude"),
        (vz, "Input Vz", "Input amplitude"),
        (pred_p, "Predicted P-wavefield", "Predicted amplitude"),
        (pred_s, "Predicted S-wavefield", "Predicted amplitude"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for ax, (arr, title, cbar_label) in zip(axes.flat, panels):
        vmax = robust_symmetric_limit(arr, clip_percentile)
        im = ax.imshow(
            arr,
            cmap="seismic",
            vmin=-vmax,
            vmax=vmax,
            extent=extent,
            origin="upper",
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_title(title)
        ax.set_xlabel("Receiver depth (m)")
        ax.set_ylabel("Time (s)")
        fig.colorbar(im, ax=ax, shrink=0.88, label=cbar_label)
    fig.suptitle("Real VSP: FCN536K P/S separation", fontsize=14)
    fig.savefig(str(out_dir / "real_vsp_input_and_predicted_PS.png"), dpi=200)
    plt.close(fig)

    for arr, title, filename in (
        (pred_p, "Predicted P-wavefield", "predicted_P_wavefield.png"),
        (pred_s, "Predicted S-wavefield", "predicted_S_wavefield.png"),
    ):
        vmax = robust_symmetric_limit(arr, clip_percentile)
        fig, ax = plt.subplots(figsize=(8, 9))
        im = ax.imshow(
            arr,
            cmap="seismic",
            vmin=-vmax,
            vmax=vmax,
            extent=extent,
            origin="upper",
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_title(title)
        ax.set_xlabel("Receiver depth (m)")
        ax.set_ylabel("Time (s)")
        fig.colorbar(im, ax=ax, label="Predicted amplitude")
        fig.tight_layout()
        fig.savefig(str(out_dir / filename), dpi=200, bbox_inches="tight")
        plt.close(fig)


def run_inference(args: argparse.Namespace) -> dict:
    vx_path = args.vx.expanduser().resolve()
    vz_path = args.vz.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    vx = load_npy_2d(vx_path, "Vx")
    vz = load_npy_2d(vz_path, "Vz")
    if vx.shape != vz.shape:
        raise ValueError("Vx/Vz shape mismatch: {} vs {}".format(vx.shape, vz.shape))
    height, width = vx.shape
    print("Real VSP gather shape: H={}, W={}".format(height, width))

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, stats, checkpoint = load_model_and_stats(checkpoint_path, device)

    trained_shape = (int(stats.get("height", height)), int(stats.get("width", width)))
    if trained_shape != vx.shape:
        message = (
            "Input gather shape {} differs from training shape {} saved in checkpoint.".format(
                vx.shape, trained_shape
            )
        )
        if not args.allow_shape_mismatch:
            raise ValueError(
                message + " The FCN is fully convolutional, but this may indicate a "
                "different acquisition geometry. Use --allow-shape-mismatch to proceed "
                "only after confirming that the sampling/receiver geometry is compatible."
            )
        print("WARNING: {} Proceeding because --allow-shape-mismatch was supplied.".format(message))

    x = np.stack((vx, vz), axis=0).astype(np.float32, copy=False)
    x_mean = np.asarray(stats["x_mean"], dtype=np.float32)[:, None, None]
    x_std = np.asarray(stats["x_std"], dtype=np.float32)[:, None, None]
    x_norm = (x - x_mean) / x_std
    x_tensor = torch.from_numpy(x_norm).unsqueeze(0).to(device)

    with torch.no_grad():
        prediction_norm = model(x_tensor).float()
        y_mean = torch.as_tensor(stats["y_mean"], dtype=torch.float32, device=device).view(1, 2, 1, 1)
        y_std = torch.as_tensor(stats["y_std"], dtype=torch.float32, device=device).view(1, 2, 1, 1)
        prediction = prediction_norm * y_std + y_mean
        prediction = prediction.squeeze(0).cpu().numpy().astype(np.float32, copy=False)

    pred_p = np.ascontiguousarray(prediction[0])
    pred_s = np.ascontiguousarray(prediction[1])
    if pred_p.shape != vx.shape or pred_s.shape != vx.shape:
        raise RuntimeError(
            "Unexpected prediction shapes: P={}, S={}, input={}".format(
                pred_p.shape, pred_s.shape, vx.shape
            )
        )
    if not np.isfinite(pred_p).all() or not np.isfinite(pred_s).all():
        raise FloatingPointError("Model prediction contains NaN or Inf")

    corr_ps = pearson_correlation(pred_p, pred_s)
    metrics = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "model": "FCN536K",
        "trainable_parameters": 536700,
        "model_channels": [52, 81, 128, 151, 169],
        "vx_path": str(vx_path),
        "vz_path": str(vz_path),
        "input_shape_time_receiver": [int(height), int(width)],
        "output_order": ["P=predicted div", "S=predicted curl"],
        "predicted_P_mean": float(pred_p.mean(dtype=np.float64)),
        "predicted_P_std": float(pred_p.std(dtype=np.float64)),
        "predicted_S_mean": float(pred_s.mean(dtype=np.float64)),
        "predicted_S_std": float(pred_s.std(dtype=np.float64)),
        "pearson_correlation_predicted_P_vs_predicted_S": corr_ps,
        "correlation_note": (
            "Pearson correlation between all P and S prediction samples in the gather; "
            "this measures output co-variation and is not a separation-accuracy metric."
        ),
        "plot_geometry": {
            "dt_seconds": args.dt,
            "dz_meters": args.dz,
            "depth_origin_meters": args.depth_origin,
            "time_origin_seconds": args.time_origin,
        },
    }

    np.save(str(out_dir / "predicted_P_wavefield.npy"), pred_p)
    np.save(str(out_dir / "predicted_S_wavefield.npy"), pred_s)
    np.savez_compressed(
        str(out_dir / "predicted_PS_wavefields.npz"),
        predicted_P=pred_p,
        predicted_S=pred_s,
        input_Vx=vx,
        input_Vz=vz,
    )
    (out_dir / "real_vsp_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8"
    )

    plot_results(
        vx,
        vz,
        pred_p,
        pred_s,
        out_dir,
        args.dt,
        args.dz,
        args.depth_origin,
        args.time_origin,
        args.clip_percentile,
    )

    print("Device: {}".format(device))
    print("Checkpoint epoch: {}".format(metrics["checkpoint_epoch"]))
    print("Model: FCN536K | trainable parameters: {:,}".format(metrics["trainable_parameters"]))
    print("Predicted P: mean={:.6e}, std={:.6e}".format(metrics["predicted_P_mean"], metrics["predicted_P_std"]))
    print("Predicted S: mean={:.6e}, std={:.6e}".format(metrics["predicted_S_mean"], metrics["predicted_S_std"]))
    print("Pearson corr(predicted P, predicted S) = {:.6f}".format(corr_ps))
    print("Saved outputs to: {}".format(out_dir))
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Test the FCN536K (536,700 parameters) VSP P/S separator on a real two-component gather"
    )
    parser.add_argument("--vx", type=Path, default=DEFAULT_VX_PATH)
    parser.add_argument("--vz", type=Path, default=DEFAULT_VZ_PATH)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", default=None, help="cuda, cuda:0, or cpu; default auto")
    parser.add_argument("--dt", type=float, default=DEFAULT_DT)
    parser.add_argument("--dz", type=float, default=DEFAULT_DZ)
    parser.add_argument("--depth-origin", type=float, default=DEFAULT_DEPTH_ORIGIN)
    parser.add_argument("--time-origin", type=float, default=DEFAULT_TIME_ORIGIN)
    parser.add_argument("--clip-percentile", type=float, default=99.5)
    parser.add_argument(
        "--allow-shape-mismatch",
        action="store_true",
        help="Allow a real gather shape different from the training gather shape",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.dt <= 0 or args.dz <= 0:
        parser.error("--dt and --dz must be positive")
    if not 50.0 <= args.clip_percentile <= 100.0:
        parser.error("--clip-percentile must be between 50 and 100")

    # A shape mismatch is rejected by default; the user can explicitly opt in
    # after checking that the acquisition geometry and sampling are compatible.
    run_inference(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        raise
