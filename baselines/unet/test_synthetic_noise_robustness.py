#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Noise-robustness evaluation for a direct space-time VSP U-Net.

Gaussian white noise is added independently to the raw time-depth Vx and Vz
inputs BEFORE the training-time z-score normalization. For each component,
noise sigma = noise_ratio * RMS(clean component).

Default noise levels are 0, 0.5, and 1.0. The zero-noise level uses one
forward pass per sample; each nonzero level uses --repeats independent noise
realizations per sample.

The script loads the model architecture, normalization statistics, and
held-out sample IDs from best.pt produced by train_unet.py. By default it
uses only checkpoint.split['final_test_ids'], so the final held-out test
samples are not mixed with the validation samples used for checkpoint choice.

All prediction metrics are calculated in the original physical target scale:
  P target = div, S target = curl.
R2, RMSE, MAE, Pearson, SNR, and PSNR are pooled over all pixels, samples,
and noise realizations at each noise level. PSNR follows the peak-absolute
amplitude definition used in the companion NSST robustness evaluation:
  PSNR = 20 * log10(max(abs(target)) / pooled_RMSE).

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
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# -----------------------------------------------------------------------------
# Defaults
# -----------------------------------------------------------------------------
DEFAULT_CHECKPOINT = Path(
    "/home/litianhao/nsst/pg_cpp_nsst/duibi/unet/runs/unet_spacetime_model432/best.pt"
)
DEFAULT_TEST_ROOT = Path("/home/litianhao/data/test_model_432_preprocessed_512x64")
DEFAULT_OUTPUT_DIR = Path(
    "/home/litianhao/nsst/pg_cpp_nsst/duibi/unet/runs/unet_spacetime_model432/noise_robustness"
)


# -----------------------------------------------------------------------------
# U-Net definition: must match train_unet.py exactly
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
    """Single U-Net mapping [Vx,Vz] directly to [div,curl] in time-depth."""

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
# File pairing: same matching logic as train_unet.py
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class SamplePaths:
    key: str
    vx: Path
    vz: Path
    div: Path
    curl: Path

    def path_for(self, field: str) -> Path:
        return getattr(self, field)


def _strip_component_prefix(stem: str, component: str, aliases: Sequence[str] = ()) -> str:
    prefixes = sorted({str(x) for x in (component, *aliases) if str(x)}, key=len, reverse=True)
    for prefix in prefixes:
        low, comp = stem.lower(), prefix.lower()
        if low == comp:
            return ""
        if low.startswith(comp) and len(low) > len(comp) and low[len(comp)] in "_-." :
            return stem[len(prefix) + 1 :]
    return stem


def _index_npy(folder: Path, logical_name: str) -> Tuple[Dict[str, Path], Dict[str, Path]]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing component directory: {folder}")
    files = sorted(p for p in folder.glob("*.npy") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .npy files found in: {folder}")
    exact = {p.name: p for p in files}
    canonical: Dict[str, Path] = {}
    duplicates: List[str] = []
    for path in files:
        key = _strip_component_prefix(path.stem, logical_name, aliases=(folder.name,))
        if key in canonical:
            duplicates.append(key)
        canonical[key] = path
    if duplicates:
        raise ValueError(f"Ambiguous sample IDs in {folder}: {sorted(set(duplicates))[:10]}")
    return exact, canonical


def pair_files(
    root: Path, vx_dir: str, vz_dir: str, div_dir: str, curl_dir: str
) -> List[SamplePaths]:
    indexed = {
        "vx": _index_npy(root / vx_dir, "vx"),
        "vz": _index_npy(root / vz_dir, "vz"),
        "div": _index_npy(root / div_dir, "div"),
        "curl": _index_npy(root / curl_dir, "curl"),
    }
    exact_sets = [set(indexed[name][0]) for name in ("vx", "vz", "div", "curl")]
    if all(names == exact_sets[0] for names in exact_sets):
        mode = "exact filenames"
        maps = {name: indexed[name][0] for name in indexed}
    else:
        mode = "component-prefix-normalized sample IDs"
        maps = {name: indexed[name][1] for name in indexed}

    common = set.intersection(*(set(maps[name]) for name in ("vx", "vz", "div", "curl")))
    if not common:
        counts = {name: len(maps[name]) for name in maps}
        examples = {name: list(maps[name].keys())[:4] for name in maps}
        raise RuntimeError(
            "Could not pair samples across vx/vz/div/curl. Filename IDs must match. "
            f"Mode={mode}; counts={counts}; examples={examples}"
        )

    records = [
        SamplePaths(k, maps["vx"][k], maps["vz"][k], maps["div"][k], maps["curl"][k])
        for k in sorted(common)
    ]
    dropped = {name: len(maps[name]) - len(common) for name in maps}
    if any(dropped.values()):
        warnings.warn(f"Some files were not paired and will be ignored: {dropped}")
    print(f"Paired {len(records)} sample(s) using {mode}.")
    return records


def load_array(path: Path, expected_shape: Tuple[int, int]) -> np.ndarray:
    arr = np.load(path, allow_pickle=False)
    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        raise ValueError(
            f"Expected 2D (time,depth) array; got {getattr(arr, 'shape', None)} from {path}"
        )
    if np.iscomplexobj(arr):
        raise ValueError(f"Expected real-valued data, found complex array: {path}")
    arr = np.asarray(arr, dtype=np.float32)
    if tuple(arr.shape) != tuple(expected_shape):
        raise ValueError(f"Shape mismatch in {path}: got {arr.shape}; expected {expected_shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"NaN/Inf values in {path}")
    return np.ascontiguousarray(arr)


def select_records(records: Sequence[SamplePaths], checkpoint: dict, split: str) -> List[SamplePaths]:
    if split == "all":
        return list(records)
    split_info = checkpoint.get("split")
    if not isinstance(split_info, dict):
        raise KeyError(
            "Checkpoint has no split metadata. Use --split all only if you intentionally want "
            "to evaluate every paired sample."
        )
    id_key = "final_test_ids" if split == "final_test" else "validation_ids"
    ids = split_info.get(id_key)
    if not isinstance(ids, list) or not ids:
        raise KeyError(f"Checkpoint split metadata has no non-empty {id_key!r} list")
    requested = {str(x) for x in ids}
    selected = [rec for rec in records if rec.key in requested]
    found = {rec.key for rec in selected}
    missing = requested - found
    if missing:
        warnings.warn(
            f"{len(missing)} checkpoint {split} sample ID(s) were not found in test-root. "
            f"Examples: {sorted(missing)[:8]}"
        )
    if not selected:
        raise RuntimeError(
            f"No samples matched checkpoint {split} IDs. Confirm that --test-root is the same "
            "test root used during training, or use --split all intentionally."
        )
    return selected


# -----------------------------------------------------------------------------
# Checkpoint and normalization
# -----------------------------------------------------------------------------
def load_checkpoint(path: Path, device: torch.device) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise TypeError("Expected a dictionary checkpoint from train_unet.py")
    for key in ("model_state_dict", "stats"):
        if key not in checkpoint:
            raise KeyError(f"Checkpoint is missing {key!r}; use best.pt from the direct space-time U-Net")
    for field in ("vx", "vz", "div", "curl"):
        if field not in checkpoint["stats"]:
            raise KeyError(f"Checkpoint normalization statistics are missing {field!r}")
        mean = float(checkpoint["stats"][field]["mean"])
        std = float(checkpoint["stats"][field]["std"])
        if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
            raise ValueError(f"Invalid normalization statistics for {field}: mean={mean}, std={std}")
    return checkpoint


def make_normalization_tensors(stats: dict, device: torch.device):
    in_mean = torch.tensor(
        [stats[k]["mean"] for k in ("vx", "vz")], device=device, dtype=torch.float32
    ).view(1, 2, 1, 1)
    in_std = torch.tensor(
        [stats[k]["std"] for k in ("vx", "vz")], device=device, dtype=torch.float32
    ).view(1, 2, 1, 1)
    out_mean = torch.tensor(
        [stats[k]["mean"] for k in ("div", "curl")], device=device, dtype=torch.float32
    ).view(1, 2, 1, 1)
    out_std = torch.tensor(
        [stats[k]["std"] for k in ("div", "curl")], device=device, dtype=torch.float32
    ).view(1, 2, 1, 1)
    return in_mean, in_std, out_mean, out_std


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------
class MetricAccumulator:
    """Pooled metrics from sufficient statistics; can accumulate multiple repeats."""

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
        e = p - t
        self.n += int(p.size)
        self.sum_pred += float(p.sum())
        self.sum_target += float(t.sum())
        self.sum_pred2 += float(np.dot(p, p))
        self.sum_target2 += float(np.dot(t, t))
        self.sum_pred_target += float(np.dot(p, t))
        self.sum_abs_error += float(np.abs(e).sum())
        self.sum_error2 += float(np.dot(e, e))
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
        corr_denom = math.sqrt(max(pred_var_sum, 0.0) * max(target_var_sum, 0.0))
        pearson = None if corr_denom <= 1e-20 else covariance_sum / corr_denom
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
            "MAE": self.sum_abs_error / n,
            "RMSE": rmse,
            "R2": r2,
            "Pearson": pearson,
            "SNR_dB": snr,
            "PSNR_dB": psnr,
        }


def safe_db(signal_power: float, noise_power: float) -> Optional[float]:
    if noise_power <= 0.0:
        return None
    if signal_power <= 0.0:
        return float("-inf")
    return float(10.0 * math.log10(signal_power / noise_power))


def parse_noise_levels(text: str) -> List[float]:
    try:
        values = [float(x.strip()) for x in text.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Noise levels must be comma-separated numbers") from exc
    if not values or any(v < 0 for v in values):
        raise argparse.ArgumentTypeError("Noise levels must be non-negative")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("Noise levels must not contain duplicates")
    return values


def noise_level_name(noise_ratio: float) -> str:
    return "sigma_{}".format(f"{noise_ratio:g}").replace(".", "p")


# -----------------------------------------------------------------------------
# Optional output helpers
# -----------------------------------------------------------------------------
def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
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
    sample_dir = output_dir / "predictions" / noise_level_name(noise_ratio) / re.sub(
        r"[^A-Za-z0-9_.-]+", "_", str(sample_id)
    )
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
            row = {"noise_ratio": item["noise_ratio"], "noise_percent": item["noise_ratio"] * 100.0,
                   "component": component}
            row.update(item["time_domain"][component])
            row["input_noise_rms_over_input_rms"] = item["input_noise"]["Vx"][
                "mean_realized_noise_rms_over_input_rms"
            ] if component == "P" else item["input_noise"]["Vz"][
                "mean_realized_noise_rms_over_input_rms"
            ]
            row["input_noise_snr_dB"] = item["input_noise"]["Vx"][
                "pooled_realized_input_snr_dB"
            ] if component == "P" else item["input_noise"]["Vz"][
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
        warnings.warn(f"Matplotlib unavailable; skipping robustness plot: {exc}")
        return

    items = list(aggregate.values())
    xvals = [item["noise_ratio"] * 100.0 for item in items]
    panels = (("R2", "R2"), ("SNR_dB", "SNR (dB)"),
              ("PSNR_dB", "PSNR (dB)"), ("RMSE", "RMSE"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (metric_key, title) in zip(axes.flat, panels):
        for component in ("P", "S"):
            values = [item["time_domain"][component].get(metric_key) for item in items]
            values = [np.nan if v is None else v for v in values]
            ax.plot(xvals, values, marker="o", linewidth=1.7, label=component)
        ax.set_xlabel("Noise standard deviation / input RMS (%)")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend()
    fig.suptitle("Noise robustness of direct space-time U-Net")
    fig.tight_layout()
    fig.savefig(output_dir / "noise_robustness.png", dpi=250, bbox_inches="tight")
    fig.savefig(output_dir / "noise_robustness.pdf", bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------
def run(args: argparse.Namespace) -> None:
    checkpoint_path = args.checkpoint.expanduser().resolve()
    test_root = args.test_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but CUDA is unavailable")
    if not test_root.is_dir():
        raise FileNotFoundError(f"Test root does not exist: {test_root}")

    checkpoint = load_checkpoint(checkpoint_path, device)
    stats = checkpoint["stats"]
    config = checkpoint.get("config", {}) or {}
    base_channels = int(config.get("base_channels", 8))
    height = int(config.get("time_samples", 512))
    width = int(config.get("depth_traces", 64))
    expected_shape = (height, width)

    model = SpaceTimeUNet(in_channels=2, out_channels=2, base_channels=base_channels).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    n_params = model.parameter_count()
    saved_count = checkpoint.get("parameter_count")
    if saved_count is not None and int(saved_count) != n_params:
        raise RuntimeError(
            f"Parameter-count mismatch: checkpoint={saved_count}, instantiated model={n_params}"
        )

    in_mean, in_std, out_mean, out_std = make_normalization_tensors(stats, device)
    records = pair_files(test_root, args.vx_dir, args.vz_dir, args.div_dir, args.curl_dir)
    selected = select_records(records, checkpoint, args.split)
    if args.max_samples is not None:
        selected = selected[:args.max_samples]
    if not selected:
        raise RuntimeError("No samples selected for noise robustness evaluation")

    print("Device:", device)
    print("Checkpoint:", checkpoint_path)
    print("Best epoch:", checkpoint.get("best_epoch", "unknown"))
    print(f"Model: SpaceTimeUNet | base_channels={base_channels} | parameters={n_params:,}")
    print("Test root:", test_root)
    print(f"Evaluation split: {args.split} | selected samples: {len(selected)}")
    print("Expected sample shape (time,depth):", expected_shape)
    print("Noise ratios:", args.noise_levels)
    print("Repeats per nonzero noise level:", args.repeats)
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

        for sample_index, rec in enumerate(selected, start=1):
            vx = load_array(rec.vx, expected_shape)
            vz = load_array(rec.vz, expected_shape)
            target_div = load_array(rec.div, expected_shape)
            target_curl = load_array(rec.curl, expected_shape)
            sample_acc = {"P": MetricAccumulator(), "S": MetricAccumulator()}
            sample_noise_snr = {"Vx": [], "Vz": []}
            sample_noise_ratio_actual = {"Vx": [], "Vz": []}

            for repeat in range(repeats):
                noisy_fields = []
                for component, clean in (("Vx", vx), ("Vz", vz)):
                    clean64 = clean.astype(np.float64, copy=False)
                    clean_rms = float(np.sqrt(np.mean(clean64 * clean64)))
                    sigma = float(noise_ratio * clean_rms)
                    if sigma > 0.0:
                        noise = rng.normal(0.0, sigma, size=clean.shape).astype(np.float32)
                    else:
                        noise = np.zeros_like(clean, dtype=np.float32)
                    noisy = np.ascontiguousarray(clean + noise, dtype=np.float32)
                    noise_rms = float(np.sqrt(np.mean(noise.astype(np.float64) ** 2)))
                    realized_ratio = noise_rms / max(clean_rms, 1e-15)
                    clean_power = float(np.sum(clean64 * clean64))
                    noise_power = float(np.sum(noise.astype(np.float64) ** 2))
                    realized_snr = safe_db(clean_power, noise_power)
                    sample_noise_snr[component].append(realized_snr)
                    sample_noise_ratio_actual[component].append(realized_ratio)
                    clean_power_sum[component] += clean_power
                    noise_power_sum[component] += noise_power
                    noise_rms_ratio_sum[component] += realized_ratio
                    noisy_fields.append(noisy)

                noise_realization_count += 1
                noisy_vx, noisy_vz = noisy_fields

                x_np = np.stack((noisy_vx, noisy_vz), axis=0).astype(np.float32, copy=False)
                x = torch.from_numpy(x_np).unsqueeze(0).to(device)
                x_norm = (x - in_mean) / in_std
                with torch.inference_mode():
                    pred_norm = model(x_norm)
                    pred_physical = pred_norm * out_std + out_mean

                pred = pred_physical[0].detach().cpu().numpy().astype(np.float32, copy=False)
                pred_div = pred[0]
                pred_curl = pred[1]
                if not np.isfinite(pred).all():
                    raise FloatingPointError(
                        f"Non-finite U-Net prediction at noise={noise_ratio}, sample={rec.key}"
                    )

                global_acc["P"].update(pred_div, target_div)
                global_acc["S"].update(pred_curl, target_curl)
                sample_acc["P"].update(pred_div, target_div)
                sample_acc["S"].update(pred_curl, target_curl)

                if args.save_predictions:
                    save_prediction(
                        output_dir, noise_ratio, rec.key, repeat,
                        noisy_vx, noisy_vz, pred_div, pred_curl,
                    )

            row: Dict[str, Any] = {
                "noise_ratio": float(noise_ratio),
                "noise_percent": float(noise_ratio * 100.0),
                "sample_id": str(rec.key),
                "repeats": int(repeats),
            }
            for component in ("P", "S"):
                for metric, value in sample_acc[component].result().items():
                    row[f"{component}_{metric}"] = value
            for component in ("Vx", "Vz"):
                snrs = [v for v in sample_noise_snr[component] if v is not None]
                row[f"input_noise_{component}_SNR_dB"] = float(np.mean(snrs)) if snrs else None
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
                    f"[{sample_index}/{len(selected)}] sample={rec.key} "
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
        "model": "direct_space_time_unet",
        "description": "Independent Gaussian white noise added to raw Vx and Vz before z-score normalization.",
        "noise_definition": "For each gather and component, sigma = noise_ratio * RMS(clean component).",
        "noise_levels": args.noise_levels,
        "requested_repeats": args.repeats,
        "zero_noise_repeats": 1,
        "metric_aggregation": "Pooled over all pixels, selected samples, and noise realizations at each noise level.",
        "target_mapping": {"P": "div", "S": "curl"},
        "SNR_definition": "10*log10(sum(target^2)/sum((prediction-target)^2)).",
        "PSNR_definition": "20*log10(max(abs(target))/pooled_RMSE), using the peak absolute target over all samples and repeats at a noise level.",
        "checkpoint": str(checkpoint_path),
        "best_epoch": checkpoint.get("best_epoch", None),
        "base_channels": base_channels,
        "parameter_count": n_params,
        "test_root": str(test_root),
        "split": args.split,
        "num_samples": len(selected),
        "sample_ids": [rec.key for rec in selected],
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
    print("Noise robustness evaluation completed.")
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
        description="Noise-robustness evaluation for a trained direct space-time U-Net"
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--test-root", type=Path, default=DEFAULT_TEST_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--vx-dir", default="vx")
    parser.add_argument("--vz-dir", default="vz")
    parser.add_argument("--div-dir", default="div")
    parser.add_argument("--curl-dir", default="curl")
    parser.add_argument(
        "--noise-levels", type=parse_noise_levels, default=parse_noise_levels("0,0.5,1.0"),
        help="Comma-separated noise sigma/RMS levels; default: 0,0.5,1.0",
    )
    parser.add_argument(
        "--repeats", type=int, default=5,
        help="Independent noise realizations per sample at each nonzero noise level (default: 5)",
    )
    parser.add_argument("--split", choices=("final_test", "validation", "all"), default="final_test")
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional limit for a quick pilot run")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0")
    parser.add_argument("--save-predictions", action="store_true", help="Save every noisy input and prediction as NPZ")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be >=1")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be >=1")
    if args.log_every < 1:
        parser.error("--log-every must be >=1")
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
