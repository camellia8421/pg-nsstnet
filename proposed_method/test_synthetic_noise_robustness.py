#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Noise-robustness evaluation for PolarizationGuidedNSSTNet.

Noise is added to the original time-depth Vx/Vz gathers BEFORE C++ NSST.
Each component receives independent spatial Gaussian white noise with
sigma = noise_ratio * RMS(clean_component).

For every noise level the script:
  1. loads held-out test samples and the matching coefficient-domain targets;
  2. perturbs raw Vx/Vz, runs the C++ NSST analysis transform;
  3. applies the trained direction-resolved polarization-adaptive network;
  4. evaluates predicted NSST coefficients against cached target coefficients;
  5. optionally runs C++ NSST_SparseInverse and evaluates time-depth P/S fields;
  6. writes JSON/CSV metrics and robustness plots.

The 0.0 noise level is the clean-input baseline. A noise ratio of 1.0 means
that the Gaussian noise standard deviation equals the RMS amplitude of each
input component. Noise realizations are independent for Vx and Vz.

Expected cache format:
  cache_dir/test/<safe_sample_id>.npz with keys x and y, where
  x: [2,13,H,W], y: [2,13,H,W].
Expected split metadata:
  cache_dir/split.json with a list under key "test".

C++ interfaces:
  NSST input.raw HEIGHT WIDTH output_prefix
  NSST_SparseInverse HEIGHT WIDTH coefficient_prefix output.raw

Inverse coefficient names:
  prefix_s0_lowpass.raw
  prefix_s1_d0.raw ... prefix_s1_d3.raw
  prefix_s2_d0.raw ... prefix_s2_d7.raw
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# Defaults and model definition (kept identical to the training script)
# -----------------------------------------------------------------------------
DEFAULT_CACHE_DIR = "/home/litianhao/nsst/pg_cpp_nsst/cache_62"
DEFAULT_TEST_ROOT = "/home/litianhao/data/test_model_62_preprocessed_512x64"
DEFAULT_CHECKPOINT = "/home/litianhao/nsst/pg_cpp_nsst/runs/polar_nsst_direction_adaptive_62/best.pt"
DEFAULT_NSST_EXE = "/home/litianhao/nsst/github_nsst/build/NSST"
DEFAULT_INVERSE_EXE = "/home/litianhao/nsst/github_nsst/build/NSST_SparseInverse"
DEFAULT_OUTPUT_DIR = "/home/litianhao/nsst/pg_cpp_nsst/runs/polar_nsst_direction_adaptive_62/noise_robustness"

SCALE_SLICES = ((0, 1), (1, 5), (5, 13))
SCALE_NAMES = ("low", "mid", "high")
EXPECTED_DIRECTIONS = (1, 4, 8)
EXPECTED_SCALE_DIRS = {0: [-1], 1: [0, 1, 2, 3], 2: list(range(8))}


def train_command(*args, **kwargs):
    """Placeholder needed to deserialize legacy checkpoints storing args.func."""
    raise RuntimeError("Checkpoint compatibility placeholder; it is not used during inference.")


def avg_pool_same(x: torch.Tensor, kernel: Tuple[int, int]) -> torch.Tensor:
    pt, pz = kernel[0] // 2, kernel[1] // 2
    return F.avg_pool2d(
        x, kernel_size=kernel, stride=1, padding=(pt, pz), count_include_pad=False
    )


class ResidualDilatedBlock(nn.Module):
    def __init__(self, channels: int, dilation: Tuple[int, int], dropout: float):
        super().__init__()
        dt, dz = dilation
        groups = math.gcd(channels, 8)
        self.conv1 = nn.Conv2d(
            channels, channels, kernel_size=3,
            padding=(dt, dz), dilation=(dt, dz), bias=False
        )
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(
            channels, channels, kernel_size=3,
            padding=(dt, dz), dilation=(dt, dz), bias=False
        )
        self.norm2 = nn.GroupNorm(groups, channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act(self.norm1(self.conv1(x)))
        out = self.dropout(out)
        out = self.norm2(self.conv2(out))
        return self.act(residual + out)


class ScaleEncoder(nn.Module):
    DILATIONS = (
        (1, 1), (2, 1), (4, 1), (8, 2), (16, 2),
        (8, 2), (4, 1), (2, 1), (1, 1),
    )

    def __init__(self, width: int = 32, dropout: float = 0.05):
        super().__init__()
        groups = math.gcd(width, 8)
        self.stem = nn.Sequential(
            nn.Conv2d(2, width, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, width),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[
            ResidualDilatedBlock(width, d, dropout) for d in self.DILATIONS
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.stem(x))


class PolarizationDirectionGate(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        hidden = max(8, channels // 2)
        self.modulation_net = nn.Sequential(
            nn.Conv2d(5, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.attention_net = nn.Sequential(
            nn.Conv2d(channels + 5, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )
        self.alpha_raw = nn.Parameter(torch.zeros(()))

    def forward(
        self, features: torch.Tensor, pol: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, k, c, h, w = features.shape
        f_flat = features.reshape(b * k, c, h, w)
        p_flat = pol.reshape(b * k, 5, h, w)
        modulation = self.modulation_net(p_flat).reshape(b, k, c, h, w)
        logits = self.attention_net(torch.cat((f_flat, p_flat), dim=1)).reshape(b, k, h, w)
        attention = torch.softmax(logits, dim=1)
        alpha = 0.1 * torch.tanh(self.alpha_raw)
        gain = 1.0 + alpha * float(k) * attention.unsqueeze(2) * modulation
        return features * gain, attention


class PolarizationGuidedNSSTNet(nn.Module):
    def __init__(
        self,
        width: int = 32,
        dropout: float = 0.05,
        window_t: int = 9,
        window_z: int = 3,
        tau: Sequence[float] = (1e-2, 1e-3, 1e-4),
    ):
        super().__init__()
        if len(tau) != 3:
            raise ValueError("tau must contain one value for each scale")
        self.window = (int(window_t), int(window_z))
        self.encoders = nn.ModuleList([ScaleEncoder(width, dropout) for _ in range(3)])
        self.direction_gates = nn.ModuleList([
            PolarizationDirectionGate(width) for _ in range(3)
        ])
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(width, width, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(width, 2, kernel_size=1),
            ) for _ in range(3)
        ])
        self.register_buffer("tau", torch.tensor(tau, dtype=torch.float32))

    def _polarization_attributes(
        self, x_group_raw: torch.Tensor, scale_index: int
    ) -> torch.Tensor:
        b, _, k, h, w = x_group_raw.shape
        vx = x_group_raw[:, 0].reshape(b * k, 1, h, w).float()
        vz = x_group_raw[:, 1].reshape(b * k, 1, h, w).float()
        mx, mz = avg_pool_same(vx, self.window), avg_pool_same(vz, self.window)
        cxx = (avg_pool_same(vx * vx, self.window) - mx * mx).clamp_min(0.0)
        czz = (avg_pool_same(vz * vz, self.window) - mz * mz).clamp_min(0.0)
        cxz = avg_pool_same(vx * vz, self.window) - mx * mz
        energy = cxx + czz
        eps = 1e-8
        delta = torch.sqrt((cxx - czz).square() + 4.0 * cxz.square() + eps * eps)
        linearity = (delta / (energy + eps)).clamp_(0.0, 1.0)
        p1 = (cxx - czz) / (energy + eps)
        p2 = (2.0 * cxz) / (energy + eps)
        energy_gate = energy / (energy + self.tau[scale_index].clamp_min(1e-12))
        energy_bk = energy.reshape(b, k, 1, h, w)
        direction_share = energy_bk / (energy_bk.sum(dim=1, keepdim=True) + eps)
        return torch.cat((
            p1.reshape(b, k, 1, h, w),
            p2.reshape(b, k, 1, h, w),
            linearity.reshape(b, k, 1, h, w),
            energy_gate.reshape(b, k, 1, h, w),
            direction_share,
        ), dim=2)

    def forward(
        self, x_norm: torch.Tensor, x_raw: torch.Tensor,
        return_attention: bool = False
    ):
        if x_norm.ndim != 5 or tuple(x_norm.shape[1:3]) != (2, 13):
            raise ValueError("Expected input [B,2,13,H,W], got {}".format(tuple(x_norm.shape)))
        predictions, attention_maps = [], []
        for scale_index, (start, end) in enumerate(SCALE_SLICES):
            xg = x_norm[:, :, start:end].permute(0, 2, 1, 3, 4).contiguous()
            xg_raw = x_raw[:, :, start:end]
            b, k, _, h, w = xg.shape
            feat = self.encoders[scale_index](xg.reshape(b * k, 2, h, w))
            feat = feat.reshape(b, k, feat.shape[1], h, w)
            pol = self._polarization_attributes(xg_raw, scale_index)
            feat_mod, attention = self.direction_gates[scale_index](feat, pol)
            out = self.heads[scale_index](feat_mod.reshape(b * k, feat.shape[2], h, w))
            out = out.reshape(b, k, 2, h, w).permute(0, 2, 1, 3, 4).contiguous()
            predictions.append(out)
            attention_maps.append(attention)
        pred = torch.cat(predictions, dim=2)
        if return_attention:
            return pred, attention_maps
        return pred


# -----------------------------------------------------------------------------
# File/data utilities
# -----------------------------------------------------------------------------
def safe_sample_id(sample_id: str) -> str:
    out = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(sample_id)).strip("._")
    return out or "sample"


def sample_id_from_path(path: Path, component: str) -> str:
    stem = path.stem
    for prefix in (component + "_", component + "-"):
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return stem


def collect_samples(root: Path) -> Dict[str, Dict[str, Path]]:
    components = ("vx", "vz", "div", "curl")
    maps: Dict[str, Dict[str, Path]] = {}
    for comp in components:
        folder = root / comp
        if not folder.is_dir():
            raise FileNotFoundError("Missing component directory: {}".format(folder))
        comp_map = {}
        for path in sorted(folder.glob("*.npy")):
            sid = sample_id_from_path(path, comp)
            if sid in comp_map:
                raise RuntimeError("Duplicate sample ID {} in {}".format(sid, folder))
            comp_map[sid] = path
        if not comp_map:
            raise FileNotFoundError("No .npy files found in {}".format(folder))
        maps[comp] = comp_map
    union = set().union(*[set(maps[c]) for c in components])
    common = set.intersection(*[set(maps[c]) for c in components])
    if common != union:
        missing = {c: sorted(union - set(maps[c]))[:8] for c in components if union - set(maps[c])}
        raise RuntimeError("Component sample IDs do not match: {}".format(missing))
    return {sid: {c: maps[c][sid] for c in components} for sid in sorted(common)}


def load_gather(path: Path) -> np.ndarray:
    arr = np.load(str(path), allow_pickle=False)
    if isinstance(arr, np.lib.npyio.NpzFile):
        arr.close()
        raise ValueError("Expected .npy gather, got .npz: {}".format(path))
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("Expected 2-D (time, receiver) data in {}, got {}".format(path, arr.shape))
    if not np.isfinite(arr).all():
        raise ValueError("NaN/Inf found in {}".format(path))
    return np.ascontiguousarray(arr)


def load_checkpoint(path: Path, device: torch.device):
    if not path.is_file():
        raise FileNotFoundError("Checkpoint not found: {}".format(path))
    try:
        checkpoint = torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(str(path), map_location=device)
    cfg = checkpoint["model_config"]
    stats = checkpoint["normalization_stats"]
    model = PolarizationGuidedNSSTNet(
        width=int(cfg["width"]),
        dropout=float(cfg["dropout"]),
        window_t=int(cfg["window_t"]),
        window_z=int(cfg["window_z"]),
        tau=cfg["tau"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return model, stats, checkpoint


# -----------------------------------------------------------------------------
# C++ NSST analysis and synthesis interfaces
# -----------------------------------------------------------------------------
def read_manifest_subbands(prefix: Path, height: int, width: int) -> np.ndarray:
    manifest = Path(str(prefix) + "_manifest.csv")
    if not manifest.is_file():
        raise FileNotFoundError("NSST manifest not created: {}".format(manifest))
    with manifest.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise RuntimeError("Empty NSST manifest: {}".format(manifest))
        fields = {name.strip().lower(): name for name in reader.fieldnames}
        needed = ("scale", "direction", "height", "width")
        for key in needed:
            if key not in fields:
                raise RuntimeError("Manifest missing column {}: {}".format(key, reader.fieldnames))
        filename_key = next((fields[k] for k in ("filename", "file", "path") if k in fields), None)
        if filename_key is None:
            raise RuntimeError("Manifest has no filename/file/path column: {}".format(manifest))
        rows = []
        for row in reader:
            rows.append({
                "scale": int(row[fields["scale"]]),
                "direction": int(row[fields["direction"]]),
                "height": int(row[fields["height"]]),
                "width": int(row[fields["width"]]),
                "filename": row[filename_key].strip(),
            })
    rows.sort(key=lambda item: (item["scale"], item["direction"]))
    observed = {}
    coeffs = []
    for row in rows:
        scale, direction = row["scale"], row["direction"]
        if (row["height"], row["width"]) != (height, width):
            raise RuntimeError("Unexpected subband dimensions in {}: {}".format(manifest, row))
        observed.setdefault(scale, []).append(direction)
        p = Path(row["filename"])
        if not p.is_absolute():
            p = manifest.parent / p
        if not p.is_file():
            raise FileNotFoundError("Subband file not found: {}".format(p))
        if p.suffix.lower() == ".npy":
            arr = np.asarray(np.load(str(p), allow_pickle=False), dtype=np.float32)
            if arr.size != height * width:
                raise RuntimeError("Wrong subband size in {}: {}".format(p, arr.shape))
            arr = arr.reshape(height, width)
        else:
            arr = np.fromfile(str(p), dtype="<f4")
            if arr.size != height * width:
                raise RuntimeError("Wrong float count in {}: {}, expected {}".format(
                    p, arr.size, height * width
                ))
            arr = arr.reshape(height, width)
        if not np.isfinite(arr).all():
            raise ValueError("NaN/Inf in NSST subband: {}".format(p))
        coeffs.append(arr.astype(np.float32, copy=False))
    expected = {scale: dirs for scale, dirs in EXPECTED_SCALE_DIRS.items()}
    if observed != expected:
        raise RuntimeError("NSST subband directions mismatch. Expected {}, got {}. Check Config.h.".format(
            expected, observed
        ))
    result = np.stack(coeffs, axis=0)
    if result.shape != (13, height, width):
        raise RuntimeError("Expected [13,H,W] coefficients, got {}".format(result.shape))
    return result


def run_cpp_nsst(
    nsst_exe: Path, gather: np.ndarray, work_dir: Path, tag: str
) -> np.ndarray:
    height, width = gather.shape
    raw_path = work_dir / (tag + "_input.raw")
    prefix = work_dir / (tag + "_nsst")
    np.asarray(gather, dtype="<f4").tofile(str(raw_path))
    cmd = [str(nsst_exe), str(raw_path), str(height), str(width), str(prefix)]
    result = subprocess.run(
        cmd, cwd=str(work_dir), stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError("C++ NSST failed ({})\nCommand: {}\n{}".format(
            result.returncode, " ".join(cmd), result.stdout
        ))
    return read_manifest_subbands(prefix, height, width)


def write_inverse_coefficients(prefix: Path, coeffs: np.ndarray) -> None:
    if coeffs.shape[0] != 13:
        raise ValueError("Expected 13 coefficient maps, got {}".format(coeffs.shape))
    index = 0
    # The inverse implementation expects these exact file names.
    (np.asarray(coeffs[index], dtype="<f4")).tofile(str(prefix) + "_s0_lowpass.raw")
    index += 1
    for direction in range(4):
        np.asarray(coeffs[index], dtype="<f4").tofile(
            str(prefix) + "_s1_d{}.raw".format(direction)
        )
        index += 1
    for direction in range(8):
        np.asarray(coeffs[index], dtype="<f4").tofile(
            str(prefix) + "_s2_d{}.raw".format(direction)
        )
        index += 1


def run_cpp_inverse(
    inverse_exe: Path, coeffs: np.ndarray, work_dir: Path, tag: str
) -> np.ndarray:
    height, width = coeffs.shape[-2:]
    prefix = work_dir / (tag + "_coeff")
    output_path = work_dir / (tag + "_reconstructed.raw")
    write_inverse_coefficients(prefix, coeffs)
    cmd = [str(inverse_exe), str(height), str(width), str(prefix), str(output_path)]
    result = subprocess.run(
        cmd, cwd=str(work_dir), stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError("C++ NSST inverse failed ({})\nCommand: {}\n{}".format(
            result.returncode, " ".join(cmd), result.stdout
        ))
    if not output_path.is_file():
        raise FileNotFoundError("NSST inverse output not found: {}\n{}".format(output_path, result.stdout))
    arr = np.fromfile(str(output_path), dtype="<f4")
    if arr.size != height * width:
        raise RuntimeError("Inverse output has {} values, expected {}: {}".format(
            arr.size, height * width, output_path
        ))
    arr = arr.reshape(height, width).astype(np.float32, copy=False)
    if not np.isfinite(arr).all():
        raise ValueError("NaN/Inf in reconstructed wavefield: {}".format(output_path))
    return arr


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------
class MetricAccumulator:
    def __init__(self):
        self.n = 0
        self.sum_p = 0.0
        self.sum_t = 0.0
        self.sum_p2 = 0.0
        self.sum_t2 = 0.0
        self.sum_pt = 0.0
        self.sum_abs = 0.0
        self.sum_err2 = 0.0
        self.peak_abs_t = 0.0

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        p = np.asarray(pred, dtype=np.float64).reshape(-1)
        t = np.asarray(target, dtype=np.float64).reshape(-1)
        if p.shape != t.shape:
            raise ValueError("Prediction/target shape mismatch: {} vs {}".format(p.shape, t.shape))
        valid = np.isfinite(p) & np.isfinite(t)
        p, t = p[valid], t[valid]
        if p.size == 0:
            return
        e = p - t
        self.n += int(p.size)
        self.sum_p += float(p.sum())
        self.sum_t += float(t.sum())
        self.sum_p2 += float(np.dot(p, p))
        self.sum_t2 += float(np.dot(t, t))
        self.sum_pt += float(np.dot(p, t))
        self.sum_abs += float(np.abs(e).sum())
        self.sum_err2 += float(np.dot(e, e))
        self.peak_abs_t = max(self.peak_abs_t, float(np.max(np.abs(t))))

    def result(self) -> dict:
        if self.n == 0:
            return {"count": 0}
        n = float(self.n)
        mse = self.sum_err2 / n
        rmse = math.sqrt(max(mse, 0.0))
        target_var_sum = self.sum_t2 - self.sum_t * self.sum_t / n
        pred_var_sum = self.sum_p2 - self.sum_p * self.sum_p / n
        covariance_sum = self.sum_pt - self.sum_p * self.sum_t / n
        r2 = None if target_var_sum <= 1e-20 else 1.0 - self.sum_err2 / target_var_sum
        denom = math.sqrt(max(pred_var_sum, 0.0) * max(target_var_sum, 0.0))
        pearson = None if denom <= 1e-20 else covariance_sum / denom
        signal_power = self.sum_t2
        snr = None if self.sum_err2 <= 0 else 10.0 * math.log10(max(signal_power, 1e-30) / self.sum_err2)
        psnr = None if rmse <= 0 or self.peak_abs_t <= 0 else 20.0 * math.log10(self.peak_abs_t / rmse)
        return {
            "count": int(self.n),
            "MAE": self.sum_abs / n,
            "RMSE": rmse,
            "R2": r2,
            "Pearson": pearson,
            "SNR_dB": snr,
            "PSNR_dB": psnr,
        }


def safe_db(signal_power: float, noise_power: float) -> Optional[float]:
    if noise_power <= 0:
        return None
    return 10.0 * math.log10(max(signal_power, 1e-30) / noise_power)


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


def load_split_test_ids(cache_dir: Path, raw_samples: Dict[str, Dict[str, Path]]) -> List[str]:
    split_file = cache_dir / "split.json"
    if split_file.is_file():
        split = json.loads(split_file.read_text(encoding="utf-8"))
        if "test" not in split:
            raise RuntimeError("split.json does not contain a 'test' list")
        ids = [str(x) for x in split["test"]]
    else:
        ids = []
        for path in sorted((cache_dir / "test").glob("*.npz")):
            try:
                with np.load(str(path), allow_pickle=False) as z:
                    if {"x", "y"}.issubset(z.files):
                        ids.append(path.stem)
            except Exception:
                continue
    ids = [sid for sid in ids if sid in raw_samples]
    if not ids:
        raise RuntimeError("No test IDs in cache split could be matched to raw test-root samples")
    return sorted(ids)


def load_cached_target_coeff(cache_dir: Path, sample_id: str) -> np.ndarray:
    path = cache_dir / "test" / (safe_sample_id(sample_id) + ".npz")
    if not path.is_file():
        raise FileNotFoundError("Missing current-format test coefficient cache: {}".format(path))
    with np.load(str(path), allow_pickle=False) as z:
        if not {"x", "y"}.issubset(z.files):
            raise RuntimeError("Cache is not in x/y format: {} (keys={})".format(path, z.files))
        y = np.asarray(z["y"], dtype=np.float32)
    if y.ndim != 4 or y.shape[:2] != (2, 13):
        raise RuntimeError("Expected target coefficients [2,13,H,W] in {}, got {}".format(path, y.shape))
    return y


# -----------------------------------------------------------------------------
# Plotting and result writing
# -----------------------------------------------------------------------------
def write_aggregate_csv(path: Path, aggregate: dict) -> None:
    rows = []
    for level_key, item in aggregate.items():
        for domain in ("coefficient_domain", "time_domain"):
            if domain not in item:
                continue
            for component in ("P", "S"):
                values = item[domain][component]
                row = {"noise_ratio": item["noise_ratio"], "domain": domain, "component": component}
                row.update(values)
                rows.append(row)
    if not rows:
        return
    fields = ["noise_ratio", "domain", "component", "count", "MAE", "RMSE", "R2", "Pearson", "SNR_dB", "PSNR_dB"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_robustness(output_dir: Path, aggregate: dict) -> None:
    levels = [item["noise_ratio"] for item in aggregate.values()]
    if not levels:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [
        ("coefficient_domain", "R2", "Coefficient-domain R2", axes[0, 0]),
        ("coefficient_domain", "SNR_dB", "Coefficient-domain SNR (dB)", axes[0, 1]),
        ("time_domain", "R2", "Time-depth-domain R2", axes[1, 0]),
        ("time_domain", "SNR_dB", "Time-depth-domain SNR (dB)", axes[1, 1]),
    ]
    for domain, metric, title, ax in panels:
        available = [x for x in aggregate.values() if domain in x]
        if not available:
            ax.text(0.5, 0.5, "Time-domain inverse disabled", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            ax.grid(True, linestyle=":", alpha=0.4)
            continue
        xvals = [x["noise_ratio"] * 100.0 for x in available]
        for comp in ("P", "S"):
            vals = [x[domain][comp].get(metric) for x in available]
            ax.plot(xvals, vals, marker="o", linewidth=1.6, label=comp)
        ax.set_xlabel("Noise standard deviation / input RMS (%)")
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend()
    fig.suptitle("Noise robustness of direction-resolved polarization-adaptive NSST network")
    fig.tight_layout()
    fig.savefig(str(output_dir / "noise_robustness.png"), dpi=250, bbox_inches="tight")
    fig.savefig(str(output_dir / "noise_robustness.pdf"), bbox_inches="tight")
    plt.close(fig)


def save_prediction(output_dir: Path, noise_ratio: float, sample_id: str, repeat: int,
                    pred_coeff: np.ndarray, pred_p: Optional[np.ndarray], pred_s: Optional[np.ndarray]) -> None:
    level_name = "sigma_{:g}".format(noise_ratio).replace(".", "p")
    sample_dir = output_dir / "predictions" / level_name / safe_sample_id(sample_id)
    sample_dir.mkdir(parents=True, exist_ok=True)
    payload = {"pred_coeff": pred_coeff.astype(np.float32)}
    if pred_p is not None:
        payload["predicted_P"] = pred_p.astype(np.float32)
    if pred_s is not None:
        payload["predicted_S"] = pred_s.astype(np.float32)
    np.savez_compressed(str(sample_dir / "repeat_{:02d}.npz".format(repeat)), **payload)


# -----------------------------------------------------------------------------
# Main evaluation loop
# -----------------------------------------------------------------------------
def run(args: argparse.Namespace) -> None:
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    test_root = Path(args.test_root).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    nsst_exe = Path(args.nsst_exe).expanduser().resolve()
    inverse_exe = Path(args.inverse_exe).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not nsst_exe.is_file():
        raise FileNotFoundError("C++ NSST executable not found: {}".format(nsst_exe))
    if not inverse_exe.is_file() and not args.skip_inverse:
        raise FileNotFoundError("C++ NSST inverse executable not found: {}".format(inverse_exe))
    if not nsst_exe.is_file() or not nsst_exe.stat().st_mode:
        raise FileNotFoundError(nsst_exe)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, stats, checkpoint = load_checkpoint(checkpoint_path, device)
    x_mean = np.asarray(stats["x_mean"], dtype=np.float32)[:, :, None, None]
    x_std = np.asarray(stats["x_std"], dtype=np.float32)[:, :, None, None]
    y_mean = np.asarray(stats["y_mean"], dtype=np.float32)[None, :, :, None, None]
    y_std = np.asarray(stats["y_std"], dtype=np.float32)[None, :, :, None, None]

    raw_samples = collect_samples(test_root)
    test_ids = load_split_test_ids(cache_dir, raw_samples)
    if args.max_samples is not None:
        test_ids = test_ids[:args.max_samples]
    if not test_ids:
        raise RuntimeError("No samples selected for noise test")

    print("Device:", device)
    print("Checkpoint:", checkpoint_path)
    print("Checkpoint epoch:", checkpoint.get("epoch", "unknown"))
    print("Test root:", test_root)
    print("Selected held-out samples:", len(test_ids))
    print("Noise ratios:", args.noise_levels)
    print("Repeats per nonzero noise level:", args.repeats)
    print("Time-domain inverse:", not args.skip_inverse)
    print("Model parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

    rng = np.random.default_rng(args.seed)
    aggregate: Dict[str, dict] = {}
    per_sample_rows = []
    started = time.time()
    amp_enabled = bool(args.amp and device.type == "cuda")

    for level_index, noise_ratio in enumerate(args.noise_levels):
        n_repeats = 1 if noise_ratio == 0 else args.repeats
        coeff_acc = {"P": MetricAccumulator(), "S": MetricAccumulator()}
        wave_acc = {"P": MetricAccumulator(), "S": MetricAccumulator()}
        # Accumulate clean/noise powers to report a pooled input SNR.
        # For the zero-noise baseline, safe_db returns None (infinite SNR).
        noise_clean_power_sum = {"Vx": 0.0, "Vz": 0.0}
        noise_power_sum = {"Vx": 0.0, "Vz": 0.0}
        noise_rms_ratio_sum = {"Vx": 0.0, "Vz": 0.0}
        noise_count = 0
        level_rows = []

        print("\n" + "=" * 78)
        print("Noise sigma / input RMS = {:.1f}% | realizations per sample = {}".format(
            noise_ratio * 100.0, n_repeats
        ))
        print("=" * 78)

        for sample_index, sample_id in enumerate(test_ids, start=1):
            paths = raw_samples[sample_id]
            vx = load_gather(paths["vx"])
            vz = load_gather(paths["vz"])
            target_p = load_gather(paths["div"])
            target_s = load_gather(paths["curl"])
            shape = vx.shape
            for comp_name, arr in (("vz", vz), ("div", target_p), ("curl", target_s)):
                if arr.shape != shape:
                    raise ValueError("Shape mismatch for sample {}: vx={}, {}={}".format(
                        sample_id, shape, comp_name, arr.shape
                    ))
            target_coeff = load_cached_target_coeff(cache_dir, sample_id)
            if target_coeff.shape[-2:] != shape:
                raise ValueError("Cached coefficient shape {} differs from raw gather {} for {}".format(
                    target_coeff.shape, shape, sample_id
                ))

            sample_coeff_acc = {"P": MetricAccumulator(), "S": MetricAccumulator()}
            sample_wave_acc = {"P": MetricAccumulator(), "S": MetricAccumulator()}
            sample_noise_snr = {"Vx": [], "Vz": []}
            sample_noise_ratio_actual = {"Vx": [], "Vz": []}

            for repeat in range(n_repeats):
                noisy_inputs = []
                clean_inputs = (vx, vz)
                noise_components = []
                for comp_name, clean in zip(("Vx", "Vz"), clean_inputs):
                    clean_rms = float(np.sqrt(np.mean(clean.astype(np.float64) ** 2)))
                    sigma = float(noise_ratio * clean_rms)
                    noise = rng.normal(0.0, sigma, size=clean.shape).astype(np.float32) if sigma > 0 else np.zeros_like(clean)
                    noisy = np.ascontiguousarray(clean + noise, dtype=np.float32)
                    noise_rms = float(np.sqrt(np.mean(noise.astype(np.float64) ** 2)))
                    realized_ratio = noise_rms / max(clean_rms, 1e-15)
                    clean_power = float(np.sum(clean.astype(np.float64) ** 2))
                    noise_power = float(np.sum(noise.astype(np.float64) ** 2))
                    realized_snr = safe_db(clean_power, noise_power)
                    sample_noise_snr[comp_name].append(realized_snr)
                    sample_noise_ratio_actual[comp_name].append(realized_ratio)
                    noise_clean_power_sum[comp_name] += clean_power
                    noise_power_sum[comp_name] += noise_power
                    noise_rms_ratio_sum[comp_name] += realized_ratio
                    noisy_inputs.append(noisy)
                    noise_components.append(noise)
                noise_count += 1

                if args.save_noisy_inputs:
                    noisy_dir = (output_dir / "noisy_inputs" /
                                 ("sigma_{:g}".format(noise_ratio).replace(".", "p")) /
                                 safe_sample_id(sample_id))
                    noisy_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        str(noisy_dir / "repeat_{:02d}.npz".format(repeat)),
                        noisy_vx=noisy_inputs[0], noisy_vz=noisy_inputs[1],
                        noise_vx=noise_components[0], noise_vz=noise_components[1],
                    )

                with tempfile.TemporaryDirectory(prefix="polar_noise_{}_".format(safe_sample_id(sample_id))) as temp:
                    work_dir = Path(temp)
                    coeff_vx = run_cpp_nsst(nsst_exe, noisy_inputs[0], work_dir, "noisy_vx")
                    coeff_vz = run_cpp_nsst(nsst_exe, noisy_inputs[1], work_dir, "noisy_vz")
                    x_raw_np = np.stack((coeff_vx, coeff_vz), axis=0).astype(np.float32, copy=False)
                    x_norm_np = (x_raw_np - x_mean) / np.maximum(x_std, 1e-8)
                    if not np.isfinite(x_norm_np).all():
                        raise FloatingPointError("Non-finite normalized NSST input for sample {}".format(sample_id))
                    x_norm_t = torch.from_numpy(x_norm_np[None]).to(device)
                    x_raw_t = torch.from_numpy(x_raw_np[None]).to(device)
                    with torch.no_grad():
                        if amp_enabled:
                            with torch.cuda.amp.autocast(enabled=True):
                                pred_norm_t = model(x_norm_t, x_raw_t)
                        else:
                            pred_norm_t = model(x_norm_t, x_raw_t)
                    pred_norm = pred_norm_t.detach().float().cpu().numpy()
                    pred_coeff = pred_norm * y_std + y_mean
                    pred_coeff = np.asarray(pred_coeff[0], dtype=np.float32)

                    # Coefficient-domain scores against the clean held-out target coefficients.
                    for component_index, component_name in enumerate(("P", "S")):
                        coeff_acc[component_name].update(pred_coeff[component_index], target_coeff[component_index])
                        sample_coeff_acc[component_name].update(pred_coeff[component_index], target_coeff[component_index])

                    pred_p = None
                    pred_s = None
                    if not args.skip_inverse:
                        pred_p = run_cpp_inverse(inverse_exe, pred_coeff[0], work_dir, "pred_p")
                        pred_s = run_cpp_inverse(inverse_exe, pred_coeff[1], work_dir, "pred_s")
                        wave_acc["P"].update(pred_p, target_p)
                        wave_acc["S"].update(pred_s, target_s)
                        sample_wave_acc["P"].update(pred_p, target_p)
                        sample_wave_acc["S"].update(pred_s, target_s)

                    if args.save_predictions:
                        save_prediction(output_dir, noise_ratio, sample_id, repeat,
                                        pred_coeff, pred_p, pred_s)

            # Per-sample aggregation over repeated noise realizations.
            row = {
                "noise_ratio": float(noise_ratio),
                "sample_id": str(sample_id),
                "repeats": int(n_repeats),
            }
            for domain_name, accumulators in (("coeff", sample_coeff_acc), ("wave", sample_wave_acc)):
                for component_name, acc in accumulators.items():
                    for metric, value in acc.result().items():
                        row["{}_{}_{}".format(domain_name, component_name, metric)] = value
            for comp_name in ("Vx", "Vz"):
                vals = [v for v in sample_noise_snr[comp_name] if v is not None]
                row["input_noise_{}_SNR_dB".format(comp_name)] = float(np.mean(vals)) if vals else None
                row["input_noise_{}_rms_ratio".format(comp_name)] = float(np.mean(sample_noise_ratio_actual[comp_name]))
            level_rows.append(row)
            per_sample_rows.append(row)

            if sample_index == 1 or sample_index % args.log_every == 0 or sample_index == len(test_ids):
                p_r2 = sample_wave_acc["P"].result().get("R2") if not args.skip_inverse else sample_coeff_acc["P"].result().get("R2")
                s_r2 = sample_wave_acc["S"].result().get("R2") if not args.skip_inverse else sample_coeff_acc["S"].result().get("R2")
                print("[{}/{}] sample={} | P_R2={} | S_R2={}".format(
                    sample_index, len(test_ids), sample_id,
                    "{:.4f}".format(p_r2) if p_r2 is not None else "NA",
                    "{:.4f}".format(s_r2) if s_r2 is not None else "NA",
                ))

        result = {
            "noise_ratio": float(noise_ratio),
            "num_samples": len(test_ids),
            "realizations_per_sample": n_repeats,
            "coefficient_domain": {k: v.result() for k, v in coeff_acc.items()},
            "input_noise": {
                comp: {
                    "mean_realized_noise_rms_over_input_rms": noise_rms_ratio_sum[comp] / max(noise_count, 1),
                    "pooled_realized_input_snr_dB": safe_db(
                        noise_clean_power_sum[comp], noise_power_sum[comp]
                    ),
                } for comp in ("Vx", "Vz")
            },
        }
        if not args.skip_inverse:
            result["time_domain"] = {k: v.result() for k, v in wave_acc.items()}
        aggregate["noise_{:g}".format(noise_ratio)] = result

        print("\nAggregate result at {:.1f}% noise:".format(noise_ratio * 100.0))
        print(json.dumps(result, ensure_ascii=False, indent=2))

        with (output_dir / ("per_sample_noise_{:g}.csv".format(noise_ratio).replace(".", "p"))).open(
            "w", newline="", encoding="utf-8"
        ) as f:
            if level_rows:
                fields = list(level_rows[0].keys())
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(level_rows)

    payload = {
        "description": "Independent spatial Gaussian white noise added to raw Vx and Vz before C++ NSST.",
        "noise_definition": "For each gather and component, noise standard deviation = noise_ratio * RMS(clean input component).",
        "input_noise_snr_definition": "Pooled 10*log10(sum(clean^2)/sum(noise^2)) per component; null for zero-noise baseline.",
        "PSNR_definition": "20*log10(max(abs(target))/global_RMSE), using the absolute target peak over all accumulated samples/repeats.",
        "metric_aggregation": "Metrics are pooled over all valid pixels, samples, and noise repeats at each noise level.",
        "noise_levels": args.noise_levels,
        "requested_repeats": args.repeats,
        "zero_noise_repeats": 1,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch", None),
        "cache_dir": str(cache_dir),
        "test_root": str(test_root),
        "num_samples": len(test_ids),
        "sample_ids": test_ids,
        "time_domain_reconstruction": not args.skip_inverse,
        "aggregate": aggregate,
        "elapsed_seconds": time.time() - started,
    }
    (output_dir / "noise_robustness_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_aggregate_csv(output_dir / "noise_robustness_metrics.csv", aggregate)

    per_sample_path = output_dir / "noise_robustness_per_sample.csv"
    if per_sample_rows:
        fields = list(per_sample_rows[0].keys())
        with per_sample_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(per_sample_rows)

    plot_robustness(output_dir, aggregate)
    print("\n" + "=" * 78)
    print("Noise robustness evaluation completed.")
    print("Metrics JSON:", output_dir / "noise_robustness_metrics.json")
    print("Metrics CSV:", output_dir / "noise_robustness_metrics.csv")
    print("Plots:", output_dir / "noise_robustness.png")
    print("Output directory:", output_dir)
    print("Elapsed: {:.1f} min".format((time.time() - started) / 60.0))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Noise-robustness test for the trained polarization-adaptive NSST network"
    )
    parser.add_argument("--cache-dir", type=str, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--test-root", type=str, default=DEFAULT_TEST_ROOT)
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--nsst-exe", type=str, default=DEFAULT_NSST_EXE)
    parser.add_argument("--inverse-exe", type=str, default=DEFAULT_INVERSE_EXE)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--noise-levels", type=parse_noise_levels, default=parse_noise_levels("0,0.1,0.2,0.5,1.0"),
                        help="Comma-separated sigma/RMS levels, e.g. 0,0.1,0.2,0.5,1.0")
    parser.add_argument("--repeats", type=int, default=5,
                        help="Independent noise realizations per sample for each nonzero noise level (default: 5)")
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Optional limit for a quick pilot run")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--amp", action="store_true", help="Use CUDA autocast for network inference")
    parser.add_argument("--skip-inverse", action="store_true",
                        help="Skip C++ synthesis and report coefficient-domain metrics only")
    parser.add_argument("--save-predictions", action="store_true",
                        help="Save predicted coefficients and reconstructed P/S fields for every sample/repeat")
    parser.add_argument("--save-noisy-inputs", action="store_true",
                        help="Save noisy Vx/Vz gathers for every sample/repeat (can use substantial disk space)")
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
        print("Interrupted by user.", file=sys.stderr)
        raise
    except Exception as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
