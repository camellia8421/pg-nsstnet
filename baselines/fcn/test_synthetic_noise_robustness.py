#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Noise-robustness evaluation for the 536.7K-parameter VSP FCN baseline.

Independent Gaussian white noise is added to the original time-depth Vx/Vz
arrays BEFORE the training-time z-score normalization. For each component,
noise sigma = noise_ratio * RMS(clean component).

Default noise levels are 0, 0.5, and 1.0. The zero-noise baseline uses one
forward pass per sample; each nonzero noise level uses --repeats independent
noise realizations per sample.

This script is matched to the FCN training checkpoint format:
  checkpoint['model_state']
  checkpoint['normalization_stats'] with x_mean/x_std/y_mean/y_std
  <checkpoint directory>/split.json with test_ids/validation_ids

By default, only the held-out IDs in split.json['test_ids'] are evaluated.
Metrics are computed after inverse z-score conversion, in the original
physical target scale: P=div and S=curl.

Pooled metrics are accumulated over all pixels, selected samples, and noise
realizations at each noise level. Definitions:
  R2       = 1 - SSE / sum((target - mean(target))**2)
  SNR      = 10*log10(sum(target**2) / SSE)
  PSNR     = 20*log10(max(abs(target)) / pooled_RMSE)

No FK/NSST/curvelet transform is used.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Any

import numpy as np
import torch
import torch.nn as nn


# -----------------------------------------------------------------------------
# Defaults: adjust only if your FCN run is stored elsewhere.
# -----------------------------------------------------------------------------
DEFAULT_CHECKPOINT = Path(
    "/home/litianhao/nsst/pg_cpp_nsst/duibi/FCN/runs/fcn_536k_model432/best.pt"
)
DEFAULT_TEST_ROOT = Path("/home/litianhao/data/test_model_432_preprocessed_512x64")
DEFAULT_OUTPUT_DIR = Path(
    "/home/litianhao/nsst/pg_cpp_nsst/duibi/FCN/runs/fcn_536k_model432/noise_robustness"
)
COMPONENTS = ("vx", "vz", "div", "curl")
EXPECTED_CHANNELS = (52, 81, 128, 151, 169)
EXPECTED_PARAMETER_COUNT = 536700


# -----------------------------------------------------------------------------
# FCN definition: must match the supplied FCN training script exactly.
# -----------------------------------------------------------------------------
class FCN536K(nn.Module):
    """Five same-resolution 3x3 conv-ReLU layers and independent P/S heads."""

    def __init__(self, in_channels: int = 2, out_channels: int = 1):
        super().__init__()
        channels = EXPECTED_CHANNELS
        layers: List[nn.Module] = []
        previous = in_channels
        for current in channels:
            layers.append(
                nn.Conv2d(previous, current, kernel_size=3, stride=1, padding=1, bias=True)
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


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# -----------------------------------------------------------------------------
# File pairing: matches sample_id_from_path/collect_samples in the FCN trainer.
# -----------------------------------------------------------------------------
def sample_id_from_path(path: Path, component: str) -> str:
    stem = path.stem
    for prefix in (component + "_", component + "-"):
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return stem


def collect_samples(root: Path) -> List[Tuple[str, Dict[str, Path]]]:
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    maps: Dict[str, Dict[str, Path]] = {}
    for component in COMPONENTS:
        folder = root / component
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing component directory: {folder}")
        files = sorted(folder.glob("*.npy"))
        if not files:
            raise FileNotFoundError(f"No .npy files found in {folder}")
        component_map: Dict[str, Path] = {}
        for path in files:
            sid = sample_id_from_path(path, component)
            if sid in component_map:
                raise RuntimeError(
                    f"Duplicate sample ID {sid!r} in {folder}: "
                    f"{component_map[sid].name} and {path.name}"
                )
            component_map[sid] = path
        maps[component] = component_map

    id_sets = {name: set(maps[name]) for name in COMPONENTS}
    all_ids = set.union(*(id_sets[name] for name in COMPONENTS))
    common_ids = set.intersection(*(id_sets[name] for name in COMPONENTS))
    if common_ids != all_ids:
        details = []
        for name in COMPONENTS:
            missing = sorted(all_ids - id_sets[name])
            if missing:
                details.append(f"{name} missing {len(missing)} IDs, e.g. {missing[:8]}")
        raise RuntimeError(
            f"Mismatched component sample IDs under {root}: {'; '.join(details)}"
        )

    records = [
        (sid, {name: maps[name][sid] for name in COMPONENTS})
        for sid in sorted(common_ids)
    ]
    print(f"Paired {len(records)} samples from {root}.")
    return records


def load_array(path: Path, expected_shape: Tuple[int, int]) -> np.ndarray:
    arr = np.load(path, allow_pickle=False)
    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        raise ValueError(
            f"Expected a 2-D (time,depth) array in {path}; got {getattr(arr, 'shape', None)}"
        )
    if np.iscomplexobj(arr):
        raise ValueError(f"Expected real-valued data in {path}")
    arr = np.asarray(arr, dtype=np.float32)
    if tuple(arr.shape) != tuple(expected_shape):
        raise ValueError(f"Shape mismatch in {path}: got {arr.shape}, expected {expected_shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"NaN/Inf values found in {path}")
    return np.ascontiguousarray(arr)


def safe_sample_id(sample_id: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(sample_id)).strip("._")
    return value or "sample"


# -----------------------------------------------------------------------------
# Checkpoint and split loading: matches the supplied FCN trainer.
# -----------------------------------------------------------------------------
def load_checkpoint(path: Path, device: torch.device) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # Compatibility with older PyTorch versions.
        checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise TypeError("Expected a dictionary checkpoint from the FCN536K training script")
    for key in ("model_state", "normalization_stats"):
        if key not in checkpoint:
            raise KeyError(
                f"Checkpoint is missing {key!r}. This script expects best.pt from the FCN536K trainer."
            )

    stats = checkpoint["normalization_stats"]
    for key in ("x_mean", "x_std", "y_mean", "y_std", "height", "width"):
        if key not in stats:
            raise KeyError(f"Checkpoint normalization_stats is missing {key!r}")
    for key in ("x_mean", "x_std", "y_mean", "y_std"):
        values = np.asarray(stats[key], dtype=np.float64)
        if values.shape != (2,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid normalization_stats[{key!r}]: expected 2 finite values")
    for key in ("x_std", "y_std"):
        values = np.asarray(stats[key], dtype=np.float64)
        if np.any(values <= 0):
            raise ValueError(f"Invalid normalization_stats[{key!r}]: standard deviations must be positive")
    if int(stats["height"]) < 1 or int(stats["width"]) < 1:
        raise ValueError("Invalid height/width in checkpoint normalization_stats")
    return checkpoint


def load_split_ids(split_file: Path, split: str) -> Optional[List[str]]:
    if split == "all":
        return None
    if not split_file.is_file():
        raise FileNotFoundError(
            f"Split metadata not found: {split_file}. The FCN trainer writes split.json beside best.pt. "
            "Pass --split-file explicitly, or use --split all only if you intentionally want all samples."
        )
    payload = json.loads(split_file.read_text(encoding="utf-8"))
    key = "test_ids" if split == "final_test" else "validation_ids"
    ids = payload.get(key)
    if not isinstance(ids, list) or not ids:
        raise KeyError(f"{split_file} must contain a non-empty {key!r} list")
    return [str(x) for x in ids]


def select_samples(
    records: Sequence[Tuple[str, Dict[str, Path]]],
    requested_ids: Optional[Sequence[str]],
    split: str,
) -> List[Tuple[str, Dict[str, Path]]]:
    if requested_ids is None:
        return list(records)
    requested = set(str(x) for x in requested_ids)
    selected = [record for record in records if record[0] in requested]
    found = {record[0] for record in selected}
    missing = requested - found
    if missing:
        warnings.warn(
            f"{len(missing)} sample ID(s) from split={split} were not found in --test-root; "
            f"examples: {sorted(missing)[:8]}"
        )
    if not selected:
        raise RuntimeError(
            f"No --test-root samples matched split={split}. Confirm that --test-root is the same "
            "external root used when training this FCN."
        )
    return selected


def make_normalization_tensors(stats: dict, device: torch.device):
    x_mean = torch.as_tensor(stats["x_mean"], device=device, dtype=torch.float32).view(1, 2, 1, 1)
    x_std = torch.as_tensor(stats["x_std"], device=device, dtype=torch.float32).view(1, 2, 1, 1)
    y_mean = torch.as_tensor(stats["y_mean"], device=device, dtype=torch.float32).view(1, 2, 1, 1)
    y_std = torch.as_tensor(stats["y_std"], device=device, dtype=torch.float32).view(1, 2, 1, 1)
    return x_mean, x_std, y_mean, y_std


# -----------------------------------------------------------------------------
# Pooled metrics (same definitions as the companion U-Net robustness script).
# -----------------------------------------------------------------------------
class MetricAccumulator:
    def __init__(self):
        self.n = 0
        self.sum_pred = 0.0
        self.sum_target = 0.0
        self.sum_pred2 = 0.0
        self.sum_target2 = 0.0
        self.sum_pred_target = 0.0
        self.sum_abs_error = 0.0
        self.sum_error2 = 0.0
        self.peak_abs_target = 0.0

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        p = np.asarray(pred, dtype=np.float64).reshape(-1)
        t = np.asarray(target, dtype=np.float64).reshape(-1)
        if p.shape != t.shape:
            raise ValueError(f"Prediction/target shape mismatch: {p.shape} vs {t.shape}")
        valid = np.isfinite(p) & np.isfinite(t)
        p, t = p[valid], t[valid]
        if p.size == 0:
            return
        error = p - t
        self.n += int(p.size)
        self.sum_pred += float(p.sum())
        self.sum_target += float(t.sum())
        self.sum_pred2 += float(np.dot(p, p))
        self.sum_target2 += float(np.dot(t, t))
        self.sum_pred_target += float(np.dot(p, t))
        self.sum_abs_error += float(np.abs(error).sum())
        self.sum_error2 += float(np.dot(error, error))
        self.peak_abs_target = max(self.peak_abs_target, float(np.max(np.abs(t))))

    def result(self) -> dict:
        if self.n == 0:
            return {"count": 0}
        n = float(self.n)
        mse = max(self.sum_error2 / n, 0.0)
        rmse = math.sqrt(mse)
        target_var_sum = self.sum_target2 - self.sum_target * self.sum_target / n
        pred_var_sum = self.sum_pred2 - self.sum_pred * self.sum_pred / n
        covariance_sum = self.sum_pred_target - self.sum_pred * self.sum_target / n
        r2 = None if target_var_sum <= 1e-20 else 1.0 - self.sum_error2 / target_var_sum
        corr_den = math.sqrt(max(pred_var_sum, 0.0) * max(target_var_sum, 0.0))
        pearson = None if corr_den <= 1e-20 else covariance_sum / corr_den
        snr = (
            None if self.sum_error2 <= 0.0
            else 10.0 * math.log10(max(self.sum_target2, 1e-30) / self.sum_error2)
        )
        psnr = (
            None if rmse <= 0.0 or self.peak_abs_target <= 0.0
            else 20.0 * math.log10(self.peak_abs_target / rmse)
        )
        return {
            "count": int(self.n),
            "MAE": float(self.sum_abs_error / n),
            "RMSE": float(rmse),
            "R2": None if r2 is None else float(r2),
            "Pearson": None if pearson is None else float(pearson),
            "SNR_dB": None if snr is None else float(snr),
            "PSNR_dB": None if psnr is None else float(psnr),
        }


def safe_db(signal_power: float, noise_power: float) -> Optional[float]:
    if noise_power <= 0.0:
        return None
    if signal_power <= 0.0:
        return float("-inf")
    return float(10.0 * math.log10(signal_power / noise_power))


def parse_noise_levels(text: str) -> List[float]:
    try:
        levels = [float(item.strip()) for item in text.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Noise levels must be comma-separated numbers") from exc
    if not levels or any(level < 0 for level in levels):
        raise argparse.ArgumentTypeError("Noise levels must be non-negative")
    if len(set(levels)) != len(levels):
        raise argparse.ArgumentTypeError("Noise levels must not contain duplicates")
    return levels


def noise_level_name(noise_ratio: float) -> str:
    return f"sigma_{noise_ratio:g}".replace(".", "p")


# -----------------------------------------------------------------------------
# Output helpers
# -----------------------------------------------------------------------------
def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_prediction(
    output_dir: Path,
    noise_ratio: float,
    sample_id: str,
    repeat: int,
    noisy_vx: np.ndarray,
    noisy_vz: np.ndarray,
    pred_div: np.ndarray,
    pred_curl: np.ndarray,
) -> None:
    sample_dir = output_dir / "predictions" / noise_level_name(noise_ratio) / safe_sample_id(sample_id)
    sample_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        sample_dir / f"repeat_{repeat:02d}.npz",
        noisy_vx=noisy_vx.astype(np.float32, copy=False),
        noisy_vz=noisy_vz.astype(np.float32, copy=False),
        pred_div=pred_div.astype(np.float32, copy=False),
        pred_curl=pred_curl.astype(np.float32, copy=False),
    )


def write_aggregate_csv(path: Path, aggregate: dict) -> None:
    rows = []
    for item in aggregate.values():
        for component in ("P", "S"):
            row = {
                "noise_ratio": item["noise_ratio"],
                "noise_percent": item["noise_ratio"] * 100.0,
                "component": component,
            }
            row.update(item["time_domain"][component])
            input_component = "Vx" if component == "P" else "Vz"
            row["input_noise_rms_over_input_rms"] = item["input_noise"][input_component][
                "mean_realized_noise_rms_over_input_rms"
            ]
            row["input_noise_snr_dB"] = item["input_noise"][input_component][
                "pooled_realized_input_snr_dB"
            ]
            rows.append(row)
    write_csv(path, rows)


def plot_robustness(output_dir: Path, aggregate: dict) -> None:
    if not aggregate:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        warnings.warn(f"Matplotlib unavailable; skipping robustness plots: {exc}")
        return

    items = list(aggregate.values())
    x_values = [item["noise_ratio"] * 100.0 for item in items]
    panels = (("R2", "R²"), ("SNR_dB", "SNR (dB)"),
              ("PSNR_dB", "PSNR (dB)"), ("RMSE", "RMSE"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (metric, title) in zip(axes.flat, panels):
        for component in ("P", "S"):
            values = [item["time_domain"][component].get(metric) for item in items]
            values = [np.nan if value is None else value for value in values]
            ax.plot(x_values, values, marker="o", linewidth=1.7, label=component)
        ax.set_xlabel("Noise standard deviation / input RMS (%)")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend()
    fig.suptitle("Noise robustness of the 536.7K-parameter direct space-time FCN")
    fig.tight_layout()
    fig.savefig(output_dir / "noise_robustness.png", dpi=250, bbox_inches="tight")
    fig.savefig(output_dir / "noise_robustness.pdf", bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Main evaluation
# -----------------------------------------------------------------------------
def run(args: argparse.Namespace) -> None:
    checkpoint_path = args.checkpoint.expanduser().resolve()
    test_root = args.test_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    split_file = args.split_file.expanduser().resolve() if args.split_file else checkpoint_path.parent / "split.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but CUDA is unavailable")

    checkpoint = load_checkpoint(checkpoint_path, device)
    stats = checkpoint["normalization_stats"]
    expected_shape = (int(stats["height"]), int(stats["width"]))

    model_config = checkpoint.get("model_config", {}) or {}
    saved_channels = tuple(int(x) for x in model_config.get("channels", EXPECTED_CHANNELS))
    if saved_channels != EXPECTED_CHANNELS:
        raise RuntimeError(
            f"Checkpoint channel configuration {saved_channels} does not match this FCN implementation "
            f"{EXPECTED_CHANNELS}"
        )
    model = FCN536K().to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    n_params = count_parameters(model)
    if n_params != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_PARAMETER_COUNT:,} parameters, instantiated {n_params:,}")
    saved_params = model_config.get("parameter_count")
    if saved_params is not None and int(saved_params) != n_params:
        raise RuntimeError(
            f"Checkpoint parameter count ({saved_params}) does not match instantiated model ({n_params})"
        )

    requested_ids = load_split_ids(split_file, args.split)
    records = collect_samples(test_root)
    selected = select_samples(records, requested_ids, args.split)
    if args.sample_id is not None:
        selected = [record for record in selected if record[0] == str(args.sample_id)]
        if not selected:
            raise ValueError(f"Sample ID {args.sample_id!r} was not found in split={args.split}")
    if args.max_samples is not None:
        selected = selected[:args.max_samples]
    if not selected:
        raise RuntimeError("No samples selected for noise evaluation")

    x_mean, x_std, y_mean, y_std = make_normalization_tensors(stats, device)
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Model: FCN536K | parameters={n_params:,} | channels={list(saved_channels)}")
    print(f"Test root: {test_root}")
    print(f"Split file: {split_file}")
    print(f"Selected split: {args.split} | samples={len(selected)}")
    print(f"Array shape (time,depth): {expected_shape}")
    print(f"Noise ratios: {args.noise_levels}")
    print(f"Repeats per nonzero noise level: {args.repeats}")
    print("Noise is added to raw Vx/Vz before training-statistics z-score normalization.")

    rng = np.random.default_rng(args.seed)
    aggregate: Dict[str, dict] = {}
    per_sample_rows: List[dict] = []
    started = time.time()

    for noise_ratio in args.noise_levels:
        repeats = 1 if noise_ratio == 0.0 else args.repeats
        global_acc = {"P": MetricAccumulator(), "S": MetricAccumulator()}
        clean_power_sum = {"Vx": 0.0, "Vz": 0.0}
        noise_power_sum = {"Vx": 0.0, "Vz": 0.0}
        noise_rms_ratio_sum = {"Vx": 0.0, "Vz": 0.0}
        noise_realization_count = 0

        print("\n" + "=" * 76)
        print(f"Noise sigma / input RMS = {noise_ratio * 100:.1f}% | repeats/sample = {repeats}")
        print("=" * 76)

        for sample_index, (sample_id, paths) in enumerate(selected, start=1):
            vx = load_array(paths["vx"], expected_shape)
            vz = load_array(paths["vz"], expected_shape)
            target_div = load_array(paths["div"], expected_shape)
            target_curl = load_array(paths["curl"], expected_shape)

            sample_acc = {"P": MetricAccumulator(), "S": MetricAccumulator()}
            sample_noise_snr = {"Vx": [], "Vz": []}
            sample_noise_ratio_actual = {"Vx": [], "Vz": []}

            for repeat in range(repeats):
                noisy_inputs = []
                for component, clean in (("Vx", vx), ("Vz", vz)):
                    clean64 = clean.astype(np.float64, copy=False)
                    clean_rms = float(np.sqrt(np.mean(clean64 * clean64)))
                    sigma = float(noise_ratio * clean_rms)
                    if sigma > 0.0:
                        noise = rng.normal(0.0, sigma, size=clean.shape).astype(np.float32)
                    else:
                        noise = np.zeros_like(clean, dtype=np.float32)
                    noisy = np.ascontiguousarray(clean + noise, dtype=np.float32)

                    noise64 = noise.astype(np.float64, copy=False)
                    noise_rms = float(np.sqrt(np.mean(noise64 * noise64)))
                    actual_ratio = noise_rms / max(clean_rms, 1e-15)
                    clean_power = float(np.sum(clean64 * clean64))
                    noise_power = float(np.sum(noise64 * noise64))
                    sample_noise_snr[component].append(safe_db(clean_power, noise_power))
                    sample_noise_ratio_actual[component].append(actual_ratio)
                    clean_power_sum[component] += clean_power
                    noise_power_sum[component] += noise_power
                    noise_rms_ratio_sum[component] += actual_ratio
                    noisy_inputs.append(noisy)

                noise_realization_count += 1
                noisy_vx, noisy_vz = noisy_inputs
                x_np = np.stack((noisy_vx, noisy_vz), axis=0).astype(np.float32, copy=False)
                x = torch.from_numpy(x_np).unsqueeze(0).to(device)
                x_norm = (x - x_mean) / x_std

                with torch.inference_mode():
                    pred_norm = model(x_norm)
                    pred_physical = pred_norm * y_std + y_mean

                pred = pred_physical[0].detach().cpu().numpy().astype(np.float32, copy=False)
                if pred.shape != (2, *expected_shape):
                    raise RuntimeError(
                        f"Unexpected FCN output shape {pred.shape}; expected {(2, *expected_shape)}"
                    )
                if not np.isfinite(pred).all():
                    raise FloatingPointError(
                        f"Non-finite FCN prediction at noise={noise_ratio}, sample={sample_id}"
                    )

                pred_div, pred_curl = pred[0], pred[1]
                global_acc["P"].update(pred_div, target_div)
                global_acc["S"].update(pred_curl, target_curl)
                sample_acc["P"].update(pred_div, target_div)
                sample_acc["S"].update(pred_curl, target_curl)

                if args.save_predictions:
                    save_prediction(
                        output_dir, noise_ratio, sample_id, repeat,
                        noisy_vx, noisy_vz, pred_div, pred_curl,
                    )

            row: Dict[str, Any] = {
                "noise_ratio": float(noise_ratio),
                "noise_percent": float(noise_ratio * 100.0),
                "sample_id": str(sample_id),
                "repeats": int(repeats),
            }
            for component in ("P", "S"):
                for metric, value in sample_acc[component].result().items():
                    row[f"{component}_{metric}"] = value
            for component in ("Vx", "Vz"):
                valid_snrs = [value for value in sample_noise_snr[component] if value is not None]
                row[f"input_noise_{component}_SNR_dB"] = (
                    float(np.mean(valid_snrs)) if valid_snrs else None
                )
                row[f"input_noise_{component}_rms_ratio"] = float(
                    np.mean(sample_noise_ratio_actual[component])
                )
            per_sample_rows.append(row)

            if sample_index == 1 or sample_index % args.log_every == 0 or sample_index == len(selected):
                p_r2 = sample_acc["P"].result().get("R2")
                s_r2 = sample_acc["S"].result().get("R2")
                p_text = "NA" if p_r2 is None else f"{p_r2:.4f}"
                s_text = "NA" if s_r2 is None else f"{s_r2:.4f}"
                print(
                    f"[{sample_index}/{len(selected)}] sample={sample_id} "
                    f"| P_R2={p_text} | S_R2={s_text}"
                )

        input_noise = {}
        for component in ("Vx", "Vz"):
            input_noise[component] = {
                "mean_realized_noise_rms_over_input_rms": (
                    noise_rms_ratio_sum[component] / max(noise_realization_count, 1)
                ),
                "pooled_realized_input_snr_dB": safe_db(
                    clean_power_sum[component], noise_power_sum[component]
                ),
            }

        level_result = {
            "noise_ratio": float(noise_ratio),
            "noise_percent": float(noise_ratio * 100.0),
            "num_samples": len(selected),
            "realizations_per_sample": repeats,
            "time_domain": {component: acc.result() for component, acc in global_acc.items()},
            "input_noise": input_noise,
        }
        aggregate[noise_level_name(noise_ratio)] = level_result
        print("\nAggregate result:")
        print(json.dumps(level_result, ensure_ascii=False, indent=2, allow_nan=True))

    payload = {
        "model": "fcn_536k_direct_space_time",
        "description": "Independent Gaussian white noise added to raw Vx and Vz before z-score normalization.",
        "noise_definition": "For each gather and component, sigma = noise_ratio * RMS(clean component).",
        "noise_levels": args.noise_levels,
        "requested_repeats": args.repeats,
        "zero_noise_repeats": 1,
        "metric_aggregation": "Pooled over all pixels, selected samples, and noise realizations at each noise level.",
        "target_mapping": {"P": "div", "S": "curl"},
        "R2_definition": "1 - SSE / sum((target - mean(target))^2), pooled over all selected pixels and repeats.",
        "SNR_definition": "10*log10(sum(target^2) / sum((prediction-target)^2)).",
        "PSNR_definition": "20*log10(max(abs(target))/pooled_RMSE), using the peak absolute target over all samples and repeats at a noise level.",
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch", None),
        "parameter_count": n_params,
        "channels": list(saved_channels),
        "test_root": str(test_root),
        "split_file": str(split_file),
        "split": args.split,
        "num_samples": len(selected),
        "sample_ids": [sample_id for sample_id, _ in selected],
        "array_shape_time_depth": list(expected_shape),
        "seed": args.seed,
        "aggregate": aggregate,
        "elapsed_seconds": time.time() - started,
    }

    metrics_json = output_dir / "noise_robustness_metrics.json"
    metrics_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8"
    )
    write_aggregate_csv(output_dir / "noise_robustness_metrics.csv", aggregate)
    write_csv(output_dir / "noise_robustness_per_sample.csv", per_sample_rows)
    plot_robustness(output_dir, aggregate)

    print("\n" + "=" * 76)
    print("FCN noise-robustness evaluation completed.")
    print("Metrics JSON:", metrics_json)
    print("Aggregate CSV:", output_dir / "noise_robustness_metrics.csv")
    print("Per-sample CSV:", output_dir / "noise_robustness_per_sample.csv")
    if args.save_predictions:
        print("Predictions:", output_dir / "predictions")
    print("Plots:", output_dir / "noise_robustness.png")
    print("Output directory:", output_dir)
    print(f"Elapsed: {(time.time() - started) / 60.0:.1f} min")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Noise-robustness evaluation for the 536.7K-parameter direct space-time FCN"
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--test-root", type=Path, default=DEFAULT_TEST_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--split-file", type=Path, default=None,
        help="Defaults to split.json in the same directory as best.pt",
    )
    parser.add_argument("--split", choices=("final_test", "validation", "all"), default="final_test")
    parser.add_argument("--sample-id", type=str, default=None)
    parser.add_argument(
        "--noise-levels", type=parse_noise_levels, default=parse_noise_levels("0,0.5,1.0"),
        help="Comma-separated noise sigma/RMS levels; default: 0,0.5,1.0",
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional limit for a quick pilot run")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--save-predictions", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be >= 1")
    if args.log_every < 1:
        parser.error("--log-every must be >= 1")
    try:
        run(args)
    except KeyboardInterrupt:
        print("Interrupted by user.")
        raise
    except Exception as exc:
        print(f"ERROR: {exc}")
        raise


if __name__ == "__main__":
    main()
