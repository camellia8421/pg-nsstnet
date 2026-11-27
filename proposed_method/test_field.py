#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the direction-adaptive NSST model on a real two-component VSP gather.

This script:
  1) loads real Vx/Vz arrays;
  2) computes their 13 NSST subbands with the same C++ NSST executable used in training;
  3) loads the training checkpoint and its normalization statistics;
  4) predicts P/S target subbands and denormalizes them;
  5) writes predicted subbands using the exact file names expected by
     NSST_SparseInverse;
  6) invokes the inverse executable as: H W coefficient_prefix output.raw;
  7) plots Vx, Vz, predicted P and predicted S, and reports Pearson corr(P, S).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# Keep this script in the same directory as polarization_nsst_train.py.
# We reuse the exact network definition and C++ forward-transform bridge from training.
try:
    import polarization_nsst_train as trainlib
except ImportError as exc:
    raise ImportError(
        "Cannot import polarization_nsst_train.py. Put this test script next to "
        "the training script, or change the import at the top of this file to "
        "match your training script filename."
    ) from exc


DEFAULT_VX_PATH = Path("/home/litianhao/data/real_vsp_processed/vx_processed.npy")
DEFAULT_VZ_PATH = Path("/home/litianhao/data/real_vsp_processed/vz_processed.npy")
DEFAULT_NSST_EXE = Path("/home/litianhao/nsst/github_nsst/build/NSST")
DEFAULT_NSST_INVERSE_EXE = Path("/home/litianhao/nsst/github_nsst/build/NSST_SparseInverse")
DEFAULT_CHECKPOINT = Path(
    "/home/litianhao/nsst/pg_cpp_nsst/runs/polar_nsst_direction_adaptive/best.pt"
)
DEFAULT_OUTPUT_DIR = Path(
    "/home/litianhao/nsst/pg_cpp_nsst/runs/polar_nsst_direction_adaptive/real_vsp_test"
)
DEFAULT_DT = 0.004
DEFAULT_DZ = 20.0
DEFAULT_DEPTH_ORIGIN = 1110.94

# Model subband order: lowpass(1), mid(4), high(8).
SCALE_LAYOUT = (
    (0, -1),
    (1, 0), (1, 1), (1, 2), (1, 3),
    (2, 0), (2, 1), (2, 2), (2, 3),
    (2, 4), (2, 5), (2, 6), (2, 7),
)


def load_2d_npy(path: Path, name: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"{name} file not found: {path}")
    arr = np.load(path, allow_pickle=False)
    if isinstance(arr, np.lib.npyio.NpzFile):
        arr.close()
        raise ValueError(f"Expected a .npy 2-D array for {name}, got an .npz file: {path}")
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(f"{name} must have shape (time, receiver); got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or Inf values")
    return np.ascontiguousarray(arr, dtype=np.float32)


# ============================================================
# Compatibility with legacy training checkpoints
# The old checkpoint stores args.func = __main__.train_command
# ============================================================
def train_command(*args, **kwargs):
    """
    Compatibility placeholder.

    This function is only used to deserialize legacy checkpoints.
    It is never called during inference.
    """
    raise RuntimeError(
        "This is a checkpoint compatibility placeholder, "
        "not an executable training command."
    )


def load_model_and_stats(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:  # Older PyTorch versions do not accept weights_only.
        checkpoint = torch.load(checkpoint_path, map_location=device)

    cfg = checkpoint.get("model_config")
    stats = checkpoint.get("normalization_stats")
    state = checkpoint.get("model_state")
    if cfg is None or stats is None or state is None:
        raise KeyError(
            "Checkpoint must contain 'model_config', 'normalization_stats', and 'model_state'."
        )

    model = trainlib.PolarizationGuidedNSSTNet(
        width=int(cfg["width"]),
        dropout=float(cfg["dropout"]),
        window_t=int(cfg["window_t"]),
        window_z=int(cfg["window_z"]),
        tau=cfg["tau"],
    ).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, stats, checkpoint


def normalize_input(x_raw: np.ndarray, stats: dict) -> np.ndarray:
    """x_raw: [2,13,H,W]; normalization matches NSSTCacheDataset exactly."""
    x_mean = np.asarray(stats["x_mean"], dtype=np.float32)[:, :, None, None]
    x_std = np.asarray(stats["x_std"], dtype=np.float32)[:, :, None, None]
    if x_mean.shape[:2] != (2, 13) or x_std.shape[:2] != (2, 13):
        raise ValueError(
            f"Unexpected input normalization shapes: mean={x_mean.shape}, std={x_std.shape}"
        )
    return ((x_raw - x_mean) / np.maximum(x_std, 1e-8)).astype(np.float32, copy=False)


def denormalize_prediction(pred_norm: torch.Tensor, stats: dict) -> np.ndarray:
    """Convert model output [1,2,13,H,W] back to physical NSST coefficients."""
    y_mean = torch.as_tensor(stats["y_mean"], dtype=pred_norm.dtype, device=pred_norm.device)
    y_std = torch.as_tensor(stats["y_std"], dtype=pred_norm.dtype, device=pred_norm.device)
    y_mean = y_mean[None, :, :, None, None]
    y_std = y_std[None, :, :, None, None]
    pred = pred_norm * y_std + y_mean
    out = pred[0].detach().float().cpu().numpy()
    if out.ndim != 4 or out.shape[:2] != (2, 13):
        raise RuntimeError(f"Unexpected predicted coefficient shape: {out.shape}")
    return np.ascontiguousarray(out, dtype=np.float32)


def save_inverse_inputs(
    coeff: np.ndarray,
    component: str,
    output_root: Path,
) -> Tuple[Path, Path, Path]:
    """Write [13,H,W] coefficients with the exact NSST_SparseInverse names.

    The C++ program expects:
      prefix_s0_lowpass.raw
      prefix_s1_d0.raw ... prefix_s1_d3.raw
      prefix_s2_d0.raw ... prefix_s2_d7.raw
    """
    if coeff.ndim != 3 or coeff.shape[0] != 13:
        raise ValueError(f"Expected {component} coefficient array [13,H,W], got {coeff.shape}")

    _, height, width = coeff.shape
    comp_dir = output_root / f"{component}_inverse_input"
    comp_dir.mkdir(parents=True, exist_ok=True)
    prefix = comp_dir / f"pred_{component.lower()}"
    output_raw = output_root / f"predicted_{component.lower()}.raw"

    # Remove stale files for this prefix to avoid the inverse executable
    # accidentally consuming coefficients from an earlier run.
    expected_files = []
    expected_files.append((0, -1, f"{prefix}_s0_lowpass.raw"))
    for direction in range(4):
        expected_files.append((1, direction, f"{prefix}_s1_d{direction}.raw"))
    for direction in range(8):
        expected_files.append((2, direction, f"{prefix}_s2_d{direction}.raw"))

    for i, (_, _, filename) in enumerate(expected_files):
        coeff[i].astype("<f4", copy=False).tofile(filename)

    # Keep a manifest as a human-readable record; NSST_SparseInverse itself
    # uses the prefix-based filenames above and does not read this CSV.
    manifest = comp_dir / f"pred_{component.lower()}_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["scale", "direction", "height", "width", "filename"])
        for _, (scale_id, direction_id, filename) in enumerate(expected_files):
            writer.writerow([scale_id, direction_id, height, width, Path(filename).name])

    return comp_dir, prefix, output_raw


def run_cpp_inverse(
    inverse_exe: Path,
    component: str,
    coeff_prefix: Path,
    output_raw: Path,
    height: int,
    width: int,
) -> np.ndarray:
    """Run NSST_SparseInverse H W coefficient_prefix output.raw."""
    if not inverse_exe.is_file():
        raise FileNotFoundError(f"NSST inverse executable not found: {inverse_exe}")
    if not __import__("os").access(inverse_exe, __import__("os").X_OK):
        raise PermissionError(f"NSST inverse executable is not executable: {inverse_exe}")

    # Avoid accidentally accepting a stale output from a previous run.
    if output_raw.exists():
        output_raw.unlink()

    command = [
        str(inverse_exe.resolve()),
        str(height),
        str(width),
        str(coeff_prefix.resolve()),
        str(output_raw.resolve()),
    ]
    print(f"[{component}] inverse command: {' '.join(command)}")
    proc = subprocess.run(
        command,
        cwd=str(coeff_prefix.parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"C++ inverse failed for {component}, exit code {proc.returncode}.\n"
            f"Command: {' '.join(command)}\nOutput:\n{proc.stdout}"
        )
    if not output_raw.is_file():
        raise FileNotFoundError(
            f"Inverse command returned success but did not create: {output_raw}\n"
            f"Program output:\n{proc.stdout}"
        )

    wave = np.fromfile(output_raw, dtype="<f4")
    expected = height * width
    if wave.size != expected:
        raise RuntimeError(
            f"Inverse output {output_raw} contains {wave.size} float32 values; expected {expected}. "
            "Check whether the C++ inverse writes a header or a different data type."
        )
    wave = wave.reshape(height, width).astype(np.float32, copy=False)
    if not np.isfinite(wave).all():
        raise FloatingPointError(f"Non-finite samples found in reconstructed {component} wavefield")
    return wave


def pearson_corr(p_wave: np.ndarray, s_wave: np.ndarray) -> float:
    p = np.asarray(p_wave, dtype=np.float64).ravel()
    s = np.asarray(s_wave, dtype=np.float64).ravel()
    valid = np.isfinite(p) & np.isfinite(s)
    p, s = p[valid], s[valid]
    if p.size < 2:
        raise ValueError("Not enough finite samples to calculate P/S Pearson correlation")
    p_std = p.std()
    s_std = s.std()
    if p_std <= 1e-20 or s_std <= 1e-20:
        return float("nan")
    return float(np.corrcoef(p, s)[0, 1])


def symmetric_limit(arr: np.ndarray, percentile: float = 99.5) -> float:
    finite = np.abs(arr[np.isfinite(arr)])
    if finite.size == 0:
        return 1.0
    lim = float(np.percentile(finite, percentile))
    return lim if lim > 0 else 1.0


def plot_wavefields(
    vx: np.ndarray,
    vz: np.ndarray,
    p_wave: np.ndarray,
    s_wave: np.ndarray,
    output_path: Path,
    dt: float,
    dz: float,
    depth_origin: float,
    clip_percentile: float = 99.5,
) -> None:
    arrays = [vx, vz, p_wave, s_wave]
    titles = ["Input Vx", "Input Vz", "Predicted P-wave", "Predicted S-wave"]
    h, w = vx.shape
    extent = [depth_origin, depth_origin + (w - 1) * dz, (h - 1) * dt, 0.0]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    for ax, arr, title in zip(axes.ravel(), arrays, titles):
        lim = symmetric_limit(arr, clip_percentile)
        im = ax.imshow(
            arr,
            cmap="seismic",
            vmin=-lim,
            vmax=lim,
            aspect="auto",
            origin="upper",
            extent=extent,
            interpolation="nearest",
        )
        ax.set_title(title)
        ax.set_xlabel("Receiver depth (m)")
        ax.set_ylabel("Time (s)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_coefficient_overview(coeff: np.ndarray, output_path: Path, title: str) -> None:
    """Fallback diagnostic: display all 13 predicted subbands, not reconstructed wavefields."""
    fig, axes = plt.subplots(3, 5, figsize=(17, 10), constrained_layout=True)
    flat_axes = axes.ravel()
    labels = ["Low-0"] + [f"Mid-{i}" for i in range(4)] + [f"High-{i}" for i in range(8)]
    for i, ax in enumerate(flat_axes):
        if i >= 13:
            ax.axis("off")
            continue
        arr = coeff[i]
        lim = symmetric_limit(arr, 99.5)
        im = ax.imshow(arr, cmap="seismic", vmin=-lim, vmax=lim, aspect="auto", origin="upper")
        ax.set_title(labels[i])
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(title)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the polarization-adaptive NSST P/S model to one real VSP gather."
    )
    parser.add_argument("--vx", type=Path, default=DEFAULT_VX_PATH)
    parser.add_argument("--vz", type=Path, default=DEFAULT_VZ_PATH)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--nsst-exe", type=Path, default=DEFAULT_NSST_EXE)
    parser.add_argument("--inverse-exe", type=Path, default=DEFAULT_NSST_INVERSE_EXE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", type=str, default=None, help="cuda, cuda:0, or cpu; default auto")
    parser.add_argument("--clip-percentile", type=float, default=99.5)
    parser.add_argument("--dt", type=float, default=DEFAULT_DT, help="Time sampling interval in seconds")
    parser.add_argument("--dz", type=float, default=DEFAULT_DZ, help="Receiver spacing in meters")
    parser.add_argument("--depth-origin", type=float, default=DEFAULT_DEPTH_ORIGIN, help="Depth of first receiver in meters")
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    vx = load_2d_npy(args.vx.expanduser().resolve(), "Vx")
    vz = load_2d_npy(args.vz.expanduser().resolve(), "Vz")
    if vx.shape != vz.shape:
        raise ValueError(f"Vx/Vz shape mismatch: {vx.shape} vs {vz.shape}")
    height, width = vx.shape
    print(f"Real VSP gather shape: H={height}, W={width}")

    nsst_exe = args.nsst_exe.expanduser().resolve()
    if not nsst_exe.is_file():
        raise FileNotFoundError(f"C++ NSST executable not found: {nsst_exe}")

    # Forward NSST for both input components. The helper reads the exact manifest
    # format and returns bands ordered as low(1), mid(4), high(8).
    transform_dir = out_dir / "forward_nsst_work"
    transform_dir.mkdir(parents=True, exist_ok=True)
    vx_coeff = trainlib.run_cpp_nsst(nsst_exe, vx, transform_dir, "real_vx")
    vz_coeff = trainlib.run_cpp_nsst(nsst_exe, vz, transform_dir, "real_vz")
    x_raw_np = np.stack((vx_coeff, vz_coeff), axis=0).astype(np.float32, copy=False)
    if x_raw_np.shape != (2, 13, height, width):
        raise RuntimeError(f"Unexpected input coefficient tensor shape: {x_raw_np.shape}")

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, stats, checkpoint = load_model_and_stats(args.checkpoint.expanduser().resolve(), device)
    expected_hw = (int(stats.get("height", height)), int(stats.get("width", width)))
    if (height, width) != expected_hw:
        raise ValueError(
            f"Real gather shape {(height, width)} does not match training-cache shape {expected_hw}. "
            "Check whether the field data need the same time/receiver windowing as the training data."
        )
    x_norm_np = normalize_input(x_raw_np, stats)
    x_norm = torch.from_numpy(x_norm_np).unsqueeze(0).to(device)
    x_raw = torch.from_numpy(x_raw_np.copy()).unsqueeze(0).to(device)

    with torch.inference_mode():
        pred_norm = model(x_norm, x_raw)
    pred_coeff = denormalize_prediction(pred_norm, stats)  # [P/S=2,13,H,W]

    np.savez_compressed(
        out_dir / "real_vsp_predicted_coefficients.npz",
        pred_coeff=pred_coeff,
        input_coeff=x_raw_np,
        component_order=np.asarray(["P", "S"]),
        subband_order=np.asarray(
            ["low_0"] + [f"mid_{i}" for i in range(4)] + [f"high_{i}" for i in range(8)]
        ),
    )
    plot_coefficient_overview(pred_coeff[0], out_dir / "predicted_P_subbands.png", "Predicted P subbands")
    plot_coefficient_overview(pred_coeff[1], out_dir / "predicted_S_subbands.png", "Predicted S subbands")

    # Write coefficient files/manifests, then call the user's inverse executable.
    p_dir, p_prefix, p_output = save_inverse_inputs(pred_coeff[0], "P", out_dir)
    s_dir, s_prefix, s_output = save_inverse_inputs(pred_coeff[1], "S", out_dir)
    inverse_exe = args.inverse_exe.expanduser().resolve()

    p_wave = run_cpp_inverse(
        inverse_exe, "P", p_prefix, p_output, height, width
    )
    s_wave = run_cpp_inverse(
        inverse_exe, "S", s_prefix, s_output, height, width
    )

    np.save(out_dir / "predicted_P_wavefield.npy", p_wave)
    np.save(out_dir / "predicted_S_wavefield.npy", s_wave)
    corr = pearson_corr(p_wave, s_wave)
    plot_wavefields(
        vx, vz, p_wave, s_wave,
        out_dir / "real_vsp_input_and_predicted_PS.png",
        dt=args.dt, dz=args.dz, depth_origin=args.depth_origin,
        clip_percentile=args.clip_percentile,
    )

    result = {
        "input_vx": str(args.vx),
        "input_vz": str(args.vz),
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "device": str(device),
        "shape_time_receiver": [height, width],
        "predicted_P_shape": list(p_wave.shape),
        "predicted_S_shape": list(s_wave.shape),
        "P_S_pearson_correlation": corr,
        "correlation_definition": "Pearson correlation of all finite pixels in the reconstructed P and S wavefields",
        "outputs": {
            "wavefield_figure": str(out_dir / "real_vsp_input_and_predicted_PS.png"),
            "P_wavefield": str(out_dir / "predicted_P_wavefield.npy"),
            "S_wavefield": str(out_dir / "predicted_S_wavefield.npy"),
            "predicted_coefficients": str(out_dir / "real_vsp_predicted_coefficients.npz"),
            "P_subband_figure": str(out_dir / "predicted_P_subbands.png"),
            "S_subband_figure": str(out_dir / "predicted_S_subbands.png"),
        },
    }
    (out_dir / "real_vsp_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n===== Real VSP prediction completed =====")
    print(f"Predicted P wavefield: {out_dir / 'predicted_P_wavefield.npy'}")
    print(f"Predicted S wavefield: {out_dir / 'predicted_S_wavefield.npy'}")
    print(f"Pearson corr(P, S) = {corr:.8f}")
    print(f"Figure: {out_dir / 'real_vsp_input_and_predicted_PS.png'}")
    print(f"Metrics: {out_dir / 'real_vsp_metrics.json'}")
    print(
        "Note: corr(P,S) measures linear similarity between the two predicted outputs; "
        "it is not an accuracy metric because real-field P/S ground truth is unavailable."
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted by user.", file=sys.stderr)
        raise
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
