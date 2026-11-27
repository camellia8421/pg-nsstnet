#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Direction-resolved polarization-adaptive NSST network for two-component VSP P/S separation.

Pipeline
--------
1) prepare: run the user's C++ NSST executable on vx, vz, div (P target), curl (S target),
   and cache the 13 real-valued subbands for every sample.
2) train: train three independent scale branches (1 + 4 + 8 directions). Within each
   scale, all directions share one CNN encoder and one P/S coefficient head. A local
   polarization descriptor drives spatial direction attention and feature modulation.
3) evaluate: evaluate a checkpoint on the held-out test split and optionally save
   denormalized predicted coefficient tensors.

Important methodological note
------------------------------
The C++ NSST executable is an offline, non-differentiable preprocessing operator here.
The network is trained with scale-balanced subband-domain supervision. The C++ inverse
transform is therefore NOT part of autograd and no time-domain reconstruction loss is
used in this script. Use the saved predicted coefficients with the matching C++ inverse
implementation for final time-depth-domain reconstruction and wavefield metrics.

Expected data layout
--------------------
root/
  vx/*.npy
  vz/*.npy
  div/*.npy   # P-wave target
  curl/*.npy  # S-wave target

The four folders must contain matching sample IDs. Files may be named, for example,
"vx_0.npy", "vz_0.npy", "div_0.npy", "curl_0.npy" or simply "0.npy" in each folder.

Expected C++ executable interface
---------------------------------
NSST input.raw HEIGHT WIDTH output_prefix

Expected manifest
-----------------
output_prefix_manifest.csv with columns:
scale,direction,height,width,filename
and 13 files arranged as 1 lowpass + 4 mid-scale directions + 8 high-scale directions.
"filename" entries may be absolute paths or paths relative to the manifest directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# -----------------------------------------------------------------------------
# Project defaults
# -----------------------------------------------------------------------------
DEFAULT_TRAIN_ROOT = "/home/litianhao/data/train_model_432_preprocessed_512x64"
DEFAULT_TEST_ROOT = "/home/litianhao/data/test_model_432_preprocessed_512x64"
DEFAULT_NSST_EXE = "/home/litianhao/nsst/github_nsst/build/NSST"
SCALE_SLICES = ((0, 1), (1, 5), (5, 13))
SCALE_NAMES = ("low", "mid", "high")
EXPECTED_DIRECTIONS = (1, 4, 8)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_sample_id(sample_id: str) -> str:
    """Convert a sample ID into a safe filename while detecting common collisions upstream."""
    out = re.sub(r"[^A-Za-z0-9_.-]+", "_", sample_id).strip("._")
    return out or "sample"


def sample_id_from_path(path: Path, component: str) -> str:
    stem = path.stem
    for prefix in (component + "_", component + "-"):
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return stem


def collect_samples(root: Path) -> List[Tuple[str, Dict[str, Path]]]:
    components = ("vx", "vz", "div", "curl")
    maps: Dict[str, Dict[str, Path]] = {}
    for comp in components:
        folder = root / comp
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing component directory: {folder}")
        files = sorted(folder.glob("*.npy"))
        if not files:
            raise FileNotFoundError(f"No .npy files found in: {folder}")
        comp_map: Dict[str, Path] = {}
        for p in files:
            sid = sample_id_from_path(p, comp)
            if sid in comp_map:
                raise RuntimeError(
                    f"Duplicate sample ID '{sid}' in {folder}: {comp_map[sid].name} and {p.name}"
                )
            comp_map[sid] = p
        maps[comp] = comp_map

    id_sets = {c: set(maps[c]) for c in components}
    common = set.intersection(*(id_sets[c] for c in components))
    if not common:
        raise RuntimeError(f"No matching sample IDs found under {root}")
    for comp in components:
        missing = sorted(set.union(*(id_sets[c] for c in components)) - id_sets[comp])
        if missing:
            preview = ", ".join(missing[:8])
            raise RuntimeError(
                f"Mismatched sample IDs: {comp}/ is missing {len(missing)} IDs, e.g. {preview}"
            )
    result = [(sid, {c: maps[c][sid] for c in components}) for sid in sorted(common)]

    # A sanitized collision would cause cache files to overwrite one another.
    seen: Dict[str, str] = {}
    for sid, _ in result:
        key = safe_sample_id(sid)
        if key in seen and seen[key] != sid:
            raise RuntimeError(f"Sample IDs '{seen[key]}' and '{sid}' map to the same cache key '{key}'")
        seen[key] = sid
    return result


def load_gather(path: Path) -> np.ndarray:
    arr = np.load(path, allow_pickle=False)
    if isinstance(arr, np.lib.npyio.NpzFile):
        arr.close()
        raise ValueError(f"Expected a .npy array, but got an .npz file: {path}")
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D (time, receiver) gather in {path}; got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"NaN or Inf found in {path}")
    return np.ascontiguousarray(arr, dtype=np.float32)


# -----------------------------------------------------------------------------
# C++ NSST bridge
# -----------------------------------------------------------------------------
def _read_manifest_rows(manifest_path: Path) -> List[dict]:
    with manifest_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise RuntimeError(f"Empty NSST manifest: {manifest_path}")
        normalized = {name.strip().lower(): name for name in reader.fieldnames}
        required = ("scale", "direction")
        for name in required:
            if name not in normalized:
                raise RuntimeError(
                    f"Manifest {manifest_path} is missing column '{name}'. "
                    f"Available columns: {reader.fieldnames}"
                )
        filename_col = next((normalized[k] for k in ("filename", "file", "path") if k in normalized), None)
        if filename_col is None:
            raise RuntimeError(f"Manifest {manifest_path} has no filename/file/path column")
        rows = []
        for row in reader:
            rows.append({
                "scale": int(row[normalized["scale"]]),
                "direction": int(row[normalized["direction"]]),
                "filename": row[filename_col].strip(),
            })
    return rows


def _resolve_subband_file(filename: str, manifest_path: Path, prefix: Path) -> Path:
    p = Path(filename)
    candidates = [p] if p.is_absolute() else [p, manifest_path.parent / p, prefix.parent / p]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Cannot locate subband file '{filename}' listed in {manifest_path}. "
        f"Tried: {[str(x) for x in candidates]}"
    )


def _load_subband(path: Path, height: int, width: int) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path, allow_pickle=False)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.size != height * width:
            raise RuntimeError(f"Unexpected array size in {path}: {arr.shape}")
        return arr.reshape(height, width)
    arr = np.fromfile(path, dtype="<f4")
    if arr.size != height * width:
        # Try native float32 as a fallback for files written on the same host.
        arr_native = np.fromfile(path, dtype=np.float32)
        if arr_native.size != height * width:
            raise RuntimeError(
                f"Subband {path} contains {arr.size} float32 values; expected {height * width}. "
                "Check the C++ output format and manifest."
            )
        arr = arr_native
    return arr.reshape(height, width).astype(np.float32, copy=False)


def run_cpp_nsst(nsst_exe: Path, gather: np.ndarray, work_dir: Path, tag: str) -> np.ndarray:
    height, width = gather.shape
    raw_path = work_dir / f"{tag}_input.raw"
    prefix = work_dir / f"{tag}_nsst"
    manifest_path = Path(str(prefix) + "_manifest.csv")
    gather.astype("<f4", copy=False).tofile(raw_path)

    cmd = [str(nsst_exe), str(raw_path), str(height), str(width), str(prefix)]
    completed = subprocess.run(
        cmd,
        cwd=str(work_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"C++ NSST failed for '{tag}' with exit code {completed.returncode}.\n"
            f"Command: {' '.join(cmd)}\nOutput:\n{completed.stdout}"
        )
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"NSST did not create the expected manifest: {manifest_path}\n"
            f"Command output:\n{completed.stdout}"
        )

    rows = _read_manifest_rows(manifest_path)
    by_scale: Dict[int, List[dict]] = {}
    for row in rows:
        by_scale.setdefault(row["scale"], []).append(row)
    scale_ids = sorted(by_scale)
    if len(scale_ids) != 3:
        raise RuntimeError(
            f"Expected exactly 3 scales in {manifest_path}; found scale IDs {scale_ids}"
        )

    ordered_rows: List[dict] = []
    observed_counts = []
    for scale_id in scale_ids:
        group = sorted(by_scale[scale_id], key=lambda r: r["direction"])
        observed_counts.append(len(group))
        ordered_rows.extend(group)
    if tuple(observed_counts) != EXPECTED_DIRECTIONS:
        raise RuntimeError(
            f"Expected 1+4+8=13 subbands in {manifest_path}; got {observed_counts}. "
            "Check Config.h: dcompSize=2, dcomp={2,3}, dsize={32,16}."
        )

    coeffs = []
    for row in ordered_rows:
        p = _resolve_subband_file(row["filename"], manifest_path, prefix)
        coeffs.append(_load_subband(p, height, width))
    coeffs_arr = np.stack(coeffs, axis=0).astype(np.float32, copy=False)
    if coeffs_arr.shape != (13, height, width):
        raise RuntimeError(f"Unexpected NSST coefficient shape: {coeffs_arr.shape}")
    return coeffs_arr


def prepare_one_sample(
    sample_id: str,
    paths: Dict[str, Path],
    nsst_exe: Path,
    output_path: Path,
    overwrite: bool,
) -> None:
    if output_path.exists() and not overwrite:
        return

    gathers = {comp: load_gather(paths[comp]) for comp in ("vx", "vz", "div", "curl")}
    shape = gathers["vx"].shape
    for comp, arr in gathers.items():
        if arr.shape != shape:
            raise ValueError(
                f"Shape mismatch for sample {sample_id}: vx={shape}, {comp}={arr.shape}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"nsst_{safe_sample_id(sample_id)}_") as tmp:
        work_dir = Path(tmp)
        coeff = {
            comp: run_cpp_nsst(nsst_exe, gathers[comp], work_dir, comp)
            for comp in ("vx", "vz", "div", "curl")
        }
    x = np.stack((coeff["vx"], coeff["vz"]), axis=0)       # [2, 13, H, W]
    y = np.stack((coeff["div"], coeff["curl"]), axis=0)    # [P/S=2, 13, H, W]
    np.savez(output_path, x=x.astype(np.float32), y=y.astype(np.float32))


def prepare_command(args: argparse.Namespace) -> None:
    train_root = Path(args.train_root).expanduser().resolve()
    test_root = Path(args.test_root).expanduser().resolve()
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    nsst_exe = Path(args.nsst_exe).expanduser().resolve()

    if not nsst_exe.is_file():
        raise FileNotFoundError(f"C++ NSST executable not found: {nsst_exe}")
    if not os.access(nsst_exe, os.X_OK):
        raise PermissionError(f"C++ NSST executable is not executable: {nsst_exe}")

    train_samples = collect_samples(train_root)
    external_samples = collect_samples(test_root)
    if len(external_samples) < 2:
        raise RuntimeError("The external/test root must contain at least two samples for val/test splitting")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(external_samples))
    n_val = int(round(len(external_samples) * args.val_ratio))
    n_val = min(max(n_val, 1), len(external_samples) - 1)
    val_indices = set(int(i) for i in perm[:n_val])

    split_samples = {
        "train": train_samples,
        "val": [s for i, s in enumerate(external_samples) if i in val_indices],
        "test": [s for i, s in enumerate(external_samples) if i not in val_indices],
    }

    print(f"训练根目录样本数: {len(train_samples)}")
    print(f"外部根目录样本数: {len(external_samples)}")
    print(f"外部数据划分: val={len(split_samples['val'])}, test={len(split_samples['test'])}")
    print(f"NSST executable: {nsst_exe}")
    print(f"Cache directory: {cache_dir}")

    for split, samples in split_samples.items():
        split_dir = cache_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for i, (sid, paths) in enumerate(samples, start=1):
            output_path = split_dir / f"{safe_sample_id(sid)}.npz"
            prepare_one_sample(sid, paths, nsst_exe, output_path, args.overwrite)
            if i == 1 or i % args.log_every == 0 or i == len(samples):
                state = "已缓存/跳过" if output_path.exists() else "处理中"
                print(f"[{split}] {i:4d}/{len(samples):4d}  sample={sid}  {state}")

    split_json = {
        split: [sid for sid, _ in samples]
        for split, samples in split_samples.items()
    }
    (cache_dir / "split.json").write_text(
        json.dumps(split_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    meta = {
        "train_root": str(train_root),
        "test_root": str(test_root),
        "nsst_exe": str(nsst_exe),
        "nsst_exe_mtime": nsst_exe.stat().st_mtime,
        "expected_subbands": 13,
        "scale_direction_counts": list(EXPECTED_DIRECTIONS),
        "array_layout": "[component_or_target, subband, time, receiver]",
        "input_order": ["vx", "vz"],
        "target_order": ["div(P)", "curl(S)"],
        "seed": args.seed,
        "val_ratio": args.val_ratio,
    }
    (cache_dir / "cache_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("NSST 子带缓存完成。")


# -----------------------------------------------------------------------------
# Cache discovery and validation
# -----------------------------------------------------------------------------
def list_xy_cache_files(split_dir: Path, split_name: str) -> List[Path]:
    """
    Return only cache files in the current x/y format.

    Older preprocessing runs may leave files containing
    sample_id, x_raw, x_coeff, y_raw, y_coeff in the same directory. Those
    files are intentionally skipped rather than mixed with the current cache:
    the two formats may represent different split conventions or duplicate
    samples, and silently merging them would corrupt the training split.
    """
    all_files = sorted(split_dir.glob("*.npz"))
    if not all_files:
        raise FileNotFoundError(f"No .npz cache files found in {split_dir}")

    selected: List[Path] = []
    legacy: List[Path] = []
    invalid: List[Tuple[str, str]] = []

    for file in all_files:
        try:
            with np.load(file, allow_pickle=False) as z:
                keys = set(z.files)
                if {"x", "y"}.issubset(keys):
                    x_shape = z["x"].shape
                    y_shape = z["y"].shape
                    if (len(x_shape) != 4 or len(y_shape) != 4
                            or x_shape[:2] != (2, 13) or y_shape[:2] != (2, 13)
                            or x_shape[-2:] != y_shape[-2:]):
                        invalid.append((file.name, f"invalid x/y shapes: x={x_shape}, y={y_shape}"))
                        continue
                    selected.append(file)
                elif {"sample_id", "x_raw", "x_coeff", "y_raw", "y_coeff"}.issubset(keys):
                    legacy.append(file)
                else:
                    invalid.append((file.name, f"unrecognized cache keys: {sorted(keys)}"))
        except Exception as exc:
            invalid.append((file.name, str(exc)))

    if invalid:
        details = "\n".join(f"  {name}: {reason}" for name, reason in invalid[:20])
        suffix = "\n  ..." if len(invalid) > 20 else ""
        raise RuntimeError(
            f"Found {len(invalid)} invalid cache file(s) in {split_dir}:\n"
            f"{details}{suffix}\n"
            "Fix or move these files before training."
        )

    if legacy:
        print(
            f"[cache] {split_name}: selected {len(selected)} current x/y files; "
            f"skipped {len(legacy)} legacy x_raw/x_coeff/y_raw/y_coeff files."
        )
    else:
        print(f"[cache] {split_name}: selected {len(selected)} x/y files.")

    if not selected:
        raise RuntimeError(
            f"No current-format x/y cache files found in {split_dir}. "
            "This training script expects npz keys 'x' and 'y'."
        )
    return selected


# -----------------------------------------------------------------------------
# Normalization and polarization threshold estimation
# -----------------------------------------------------------------------------
def avg_pool_same(x: torch.Tensor, kernel: Tuple[int, int]) -> torch.Tensor:
    pt, pz = kernel[0] // 2, kernel[1] // 2
    return F.avg_pool2d(
        x, kernel_size=kernel, stride=1, padding=(pt, pz), count_include_pad=False
    )


def estimate_tau_for_scale(
    train_files: Sequence[Path],
    start: int,
    end: int,
    window: Tuple[int, int],
    max_samples: int,
    seed: int,
) -> float:
    if not train_files:
        raise RuntimeError("No training cache files available to estimate polarization thresholds")
    rng = np.random.default_rng(seed)
    if len(train_files) > max_samples:
        chosen_idx = np.sort(rng.choice(len(train_files), size=max_samples, replace=False))
        chosen = [train_files[int(i)] for i in chosen_idx]
    else:
        chosen = list(train_files)

    values: List[np.ndarray] = []
    for file in chosen:
        with np.load(file, allow_pickle=False) as z:
            x = z["x"].astype(np.float32, copy=False)
        vx = torch.from_numpy(x[0, start:end]).unsqueeze(1)  # [K,1,H,W]
        vz = torch.from_numpy(x[1, start:end]).unsqueeze(1)
        mx, mz = avg_pool_same(vx, window), avg_pool_same(vz, window)
        cxx = (avg_pool_same(vx * vx, window) - mx * mx).clamp_min_(0.0)
        czz = (avg_pool_same(vz * vz, window) - mz * mz).clamp_min_(0.0)
        energy = (cxx + czz).squeeze(1)
        # Spatial subsampling keeps threshold estimation lightweight while covering the gather.
        sampled = energy[:, ::4, ::2].reshape(-1).numpy()
        sampled = sampled[np.isfinite(sampled) & (sampled > 1e-12)]
        if sampled.size:
            values.append(sampled)

    if not values:
        return 1e-8
    all_values = np.concatenate(values)
    tau = float(np.median(all_values))
    return max(tau, 1e-12)


def compute_normalization_stats(
    cache_dir: Path,
    window: Tuple[int, int],
    tau_samples: int,
    seed: int,
) -> dict:
    train_files = list_xy_cache_files(cache_dir / "train", "train")

    x_sum = np.zeros((2, 13), dtype=np.float64)
    x_sumsq = np.zeros((2, 13), dtype=np.float64)
    y_sum = np.zeros((2, 13), dtype=np.float64)
    y_sumsq = np.zeros((2, 13), dtype=np.float64)
    count = 0
    spatial_size = None
    for file in train_files:
        with np.load(file, allow_pickle=False) as z:
            x = z["x"].astype(np.float64, copy=False)
            y = z["y"].astype(np.float64, copy=False)
        if x.ndim != 4 or x.shape[:2] != (2, 13) or y.shape[:2] != (2, 13):
            raise ValueError(f"Invalid cache tensor shape in {file}: x={x.shape}, y={y.shape}")
        if spatial_size is None:
            spatial_size = x.shape[-2:]
        if x.shape[-2:] != spatial_size or y.shape[-2:] != spatial_size:
            raise ValueError(f"Inconsistent cache dimensions in {file}")
        n = int(x.shape[-2] * x.shape[-1])
        x_sum += x.sum(axis=(-2, -1))
        x_sumsq += np.square(x).sum(axis=(-2, -1))
        y_sum += y.sum(axis=(-2, -1))
        y_sumsq += np.square(y).sum(axis=(-2, -1))
        count += n

    x_mean = x_sum / count
    y_mean = y_sum / count
    x_var = np.maximum(x_sumsq / count - np.square(x_mean), 1e-16)
    y_var = np.maximum(y_sumsq / count - np.square(y_mean), 1e-16)
    x_std = np.maximum(np.sqrt(x_var), 1e-8)
    y_std = np.maximum(np.sqrt(y_var), 1e-8)

    taus = [
        estimate_tau_for_scale(train_files, start, end, window, tau_samples, seed + i)
        for i, (start, end) in enumerate(SCALE_SLICES)
    ]
    stats = {
        "x_mean": x_mean.tolist(),
        "x_std": x_std.tolist(),
        "y_mean": y_mean.tolist(),
        "y_std": y_std.tolist(),
        "tau": taus,
        "window_t": int(window[0]),
        "window_z": int(window[1]),
        "height": int(spatial_size[0]),
        "width": int(spatial_size[1]),
        "num_train_samples": len(train_files),
        "normalization": "per-component-per-direction train-set mean/std",
        "tau_estimation": "median positive local covariance energy, train split only",
    }
    return stats


def load_or_create_stats(args: argparse.Namespace, cache_dir: Path) -> dict:
    stats_path = cache_dir / "normalization_stats.json"
    requested_window = (args.window_t, args.window_z)
    current_train_files = list_xy_cache_files(cache_dir / "train", "train")
    if stats_path.is_file() and not args.recompute_stats:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        old_window = (int(stats["window_t"]), int(stats["window_z"]))
        old_count = int(stats.get("num_train_samples", -1))
        if old_window != requested_window:
            raise ValueError(
                f"Existing normalization_stats.json uses window {old_window}, "
                f"but the current run requests {requested_window}. Re-run with --recompute-stats."
            )
        if old_count == len(current_train_files):
            return stats
        print(
            f"[stats] cached statistics were computed from {old_count} samples, "
            f"but the current x/y cache contains {len(current_train_files)} samples; "
            "recomputing normalization statistics."
        )
    stats = compute_normalization_stats(
        cache_dir, requested_window, args.tau_samples, args.seed
    )
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已计算并保存归一化统计与偏振阈值: {stats_path}")
    print(f"tau (low, mid, high) = {stats['tau']}")
    return stats


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
class NSSTCacheDataset(Dataset):
    def __init__(self, cache_dir: Path, split: str, stats: dict):
        self.files = list_xy_cache_files(cache_dir / split, split)
        self.x_mean = np.asarray(stats["x_mean"], dtype=np.float32)[:, :, None, None]
        self.x_std = np.asarray(stats["x_std"], dtype=np.float32)[:, :, None, None]
        self.y_mean = np.asarray(stats["y_mean"], dtype=np.float32)[:, :, None, None]
        self.y_std = np.asarray(stats["y_std"], dtype=np.float32)[:, :, None, None]

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        path = self.files[index]
        with np.load(path, allow_pickle=False) as z:
            x_raw = z["x"].astype(np.float32, copy=True)
            y_raw = z["y"].astype(np.float32, copy=True)
        x_norm = (x_raw - self.x_mean) / self.x_std
        y_norm = (y_raw - self.y_mean) / self.y_std
        return (
            torch.from_numpy(x_norm),
            torch.from_numpy(x_raw),
            torch.from_numpy(y_norm),
            path.stem,
        )


# -----------------------------------------------------------------------------
# Network
# -----------------------------------------------------------------------------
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
    """One encoder per scale; directions within that scale share its weights."""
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
    """Spatial direction attention and polarization-conditioned feature modulation."""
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
        # Exactly identity at initialization; bounded to keep the residual modulation stable.
        self.alpha_raw = nn.Parameter(torch.zeros(()))

    def forward(self, features: torch.Tensor, pol: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # features, pol: [B, K, C/5, H, W]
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
    """Three independent scale branches with direction-resolved polarization guidance."""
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
            raise ValueError("tau must contain one value for each of low, mid, and high scales")
        self.window = (int(window_t), int(window_z))
        self.encoders = nn.ModuleList([
            ScaleEncoder(width, dropout) for _ in range(3)
        ])
        self.direction_gates = nn.ModuleList([
            PolarizationDirectionGate(width) for _ in range(3)
        ])
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(width, width, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(width, 2, kernel_size=1),  # channel 0=P, channel 1=S
            )
            for _ in range(3)
        ])
        self.register_buffer("tau", torch.tensor(tau, dtype=torch.float32))

    def _polarization_attributes(self, x_group_raw: torch.Tensor, scale_index: int) -> torch.Tensor:
        """
        x_group_raw: [B, 2, K, H, W] in physical coefficient units.
        Returns [B, K, 5, H, W] = [P1, P2, linearity, energy_gate, direction_share].
        """
        b, _, k, h, w = x_group_raw.shape
        vx = x_group_raw[:, 0].reshape(b * k, 1, h, w).float()
        vz = x_group_raw[:, 1].reshape(b * k, 1, h, w).float()
        mx = avg_pool_same(vx, self.window)
        mz = avg_pool_same(vz, self.window)
        cxx = (avg_pool_same(vx * vx, self.window) - mx * mx).clamp_min(0.0)
        czz = (avg_pool_same(vz * vz, self.window) - mz * mz).clamp_min(0.0)
        cxz = avg_pool_same(vx * vz, self.window) - mx * mz

        energy = cxx + czz
        eps = 1e-8
        delta = torch.sqrt((cxx - czz).square() + 4.0 * cxz.square() + eps * eps)
        linearity = (delta / (energy + eps)).clamp_(0.0, 1.0)
        # Equivalent to linearity times the normalized covariance-axis components.
        p1 = (cxx - czz) / (energy + eps)
        p2 = (2.0 * cxz) / (energy + eps)
        energy_gate = energy / (energy + self.tau[scale_index].clamp_min(1e-12))

        energy_bk = energy.reshape(b, k, 1, h, w)
        direction_share = energy_bk / (energy_bk.sum(dim=1, keepdim=True) + eps)

        attrs = torch.cat((
            p1.reshape(b, k, 1, h, w),
            p2.reshape(b, k, 1, h, w),
            linearity.reshape(b, k, 1, h, w),
            energy_gate.reshape(b, k, 1, h, w),
            direction_share,
        ), dim=2)
        return attrs

    def forward(self, x_norm: torch.Tensor, x_raw: torch.Tensor, return_attention: bool = False):
        # x_norm/x_raw: [B, 2(Vx,Vz), 13, H, W]
        if x_norm.ndim != 5 or x_norm.shape[1:3] != (2, 13):
            raise ValueError(f"Expected input [B,2,13,H,W], got {tuple(x_norm.shape)}")
        predictions = []
        attention_maps = []

        for scale_index, (start, end) in enumerate(SCALE_SLICES):
            # Arrange direction as a batch axis so one scale encoder is shared over directions.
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

        pred = torch.cat(predictions, dim=2)  # [B, P/S=2, 13, H, W]
        if return_attention:
            return pred, attention_maps
        return pred


# -----------------------------------------------------------------------------
# Loss, metrics and checkpointing
# -----------------------------------------------------------------------------
def scale_balanced_l1(pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    losses = [F.l1_loss(pred[:, :, start:end], target[:, :, start:end]) for start, end in SCALE_SLICES]
    return torch.stack(losses).mean(), losses


def denormalize_targets(y_norm: torch.Tensor, stats: dict) -> torch.Tensor:
    mean = torch.as_tensor(stats["y_mean"], device=y_norm.device, dtype=y_norm.dtype)[None, :, :, None, None]
    std = torch.as_tensor(stats["y_std"], device=y_norm.device, dtype=y_norm.dtype)[None, :, :, None, None]
    return y_norm * std + mean


@torch.no_grad()
def run_evaluation(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    stats: dict,
    save_dir: Path | None = None,
) -> dict:
    model.eval()
    total_loss = 0.0
    scale_loss_sum = np.zeros(3, dtype=np.float64)
    n_batches = 0
    comp_sse = np.zeros(2, dtype=np.float64)
    comp_sst = np.zeros(2, dtype=np.float64)
    comp_abs = np.zeros(2, dtype=np.float64)
    comp_count = np.zeros(2, dtype=np.int64)
    comp_sum = np.zeros(2, dtype=np.float64)
    comp_sum_sq = np.zeros(2, dtype=np.float64)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    y_mean = torch.as_tensor(stats["y_mean"], device=device, dtype=torch.float32)[None, :, :, None, None]
    y_std = torch.as_tensor(stats["y_std"], device=device, dtype=torch.float32)[None, :, :, None, None]

    for x_norm, x_raw, y_norm, sample_ids in loader:
        x_norm = x_norm.to(device, non_blocking=True)
        x_raw = x_raw.to(device, non_blocking=True)
        y_norm = y_norm.to(device, non_blocking=True)
        pred_norm = model(x_norm, x_raw)
        loss, scale_losses = scale_balanced_l1(pred_norm, y_norm)
        total_loss += float(loss.item())
        scale_loss_sum += np.asarray([float(v.item()) for v in scale_losses])
        n_batches += 1

        pred = (pred_norm * y_std + y_mean).float()
        target = (y_norm * y_std + y_mean).float()
        for comp in range(2):
            p = pred[:, comp].detach().cpu().numpy().astype(np.float64, copy=False)
            t = target[:, comp].detach().cpu().numpy().astype(np.float64, copy=False)
            err = p - t
            comp_sse[comp] += np.square(err).sum()
            comp_abs[comp] += np.abs(err).sum()
            comp_count[comp] += t.size
            comp_sum[comp] += t.sum()
            comp_sum_sq[comp] += np.square(t).sum()

        if save_dir is not None:
            pred_np = pred.detach().cpu().numpy().astype(np.float32)
            target_np = target.detach().cpu().numpy().astype(np.float32)
            for i, sid in enumerate(sample_ids):
                np.savez(
                    save_dir / f"{safe_sample_id(str(sid))}_coefficients.npz",
                    pred_coeff=pred_np[i],
                    target_coeff=target_np[i],
                    component_order=np.asarray(["P=div", "S=curl"]),
                    subband_order=np.asarray(["low_0", "mid_0", "mid_1", "mid_2", "mid_3",
                                              "high_0", "high_1", "high_2", "high_3",
                                              "high_4", "high_5", "high_6", "high_7"]),
                )

    metrics = {
        "normalized_scale_balanced_l1": total_loss / max(n_batches, 1),
        "normalized_l1_by_scale": {
            SCALE_NAMES[i]: float(scale_loss_sum[i] / max(n_batches, 1)) for i in range(3)
        },
        "coefficient_domain": {},
    }
    for comp, name in enumerate(("P", "S")):
        count = max(int(comp_count[comp]), 1)
        sst = comp_sum_sq[comp] - comp_sum[comp] ** 2 / count
        r2 = 1.0 - comp_sse[comp] / max(sst, 1e-20)
        metrics["coefficient_domain"][name] = {
            "MAE": float(comp_abs[comp] / count),
            "RMSE": float(math.sqrt(comp_sse[comp] / count)),
            "R2": float(r2),
        }
    return metrics


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def build_model(args: argparse.Namespace, stats: dict) -> PolarizationGuidedNSSTNet:
    return PolarizationGuidedNSSTNet(
        width=args.width,
        dropout=args.dropout,
        window_t=args.window_t,
        window_z=args.window_z,
        tau=stats["tau"],
    )


def train_command(args: argparse.Namespace) -> None:
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    stats = load_or_create_stats(args, cache_dir)
    train_ds = NSSTCacheDataset(cache_dir, "train", stats)
    val_ds = NSSTCacheDataset(cache_dir, "val", stats)
    test_dir = cache_dir / "test"
    test_ds = NSSTCacheDataset(cache_dir, "test", stats) if test_dir.exists() and list(test_dir.glob("*.npz")) else None

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=args.num_workers > 0,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )
    test_loader = None
    if test_ds is not None:
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=args.num_workers > 0,
        )

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(args, stats).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience,
        min_lr=args.min_lr
    )
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    model_config = {
        "width": args.width,
        "dropout": args.dropout,
        "window_t": args.window_t,
        "window_z": args.window_z,
        "tau": stats["tau"],
        "subbands": 13,
        "scale_direction_counts": list(EXPECTED_DIRECTIONS),
        "dilations": [list(x) for x in ScaleEncoder.DILATIONS],
        "architecture": "three independent scale branches; shared encoder/head over directions within scale",
        "polarization_attributes": ["P1", "P2", "linearity", "energy_gate", "direction_share"],
    }

    best_val = float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history: List[dict] = []
    start_time = time.time()

    print(f"Device: {device}; AMP: {amp_enabled}")
    print(f"Samples: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds) if test_ds else 0}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_scale_sum = np.zeros(3, dtype=np.float64)
        n_batches = 0

        for x_norm, x_raw, y_norm, _sample_ids in train_loader:
            x_norm = x_norm.to(device, non_blocking=True)
            x_raw = x_raw.to(device, non_blocking=True)
            y_norm = y_norm.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=amp_enabled):
                pred = model(x_norm, x_raw)
                loss, scale_losses = scale_balanced_l1(pred, y_norm)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += float(loss.item())
            train_scale_sum += np.asarray([float(v.item()) for v in scale_losses])
            n_batches += 1

        train_loss = train_loss_sum / max(n_batches, 1)
        train_scales = train_scale_sum / max(n_batches, 1)

        val_result = run_evaluation(model, val_loader, device, stats)
        val_loss = float(val_result["normalized_scale_balanced_l1"])
        scheduler.step(val_loss)
        current_lr = float(optimizer.param_groups[0]["lr"])

        # R2 is calculated on denormalized NSST coefficients, separately for P and S,
        # pooling all validation samples and all 13 subbands.
        val_p_r2 = float(val_result["coefficient_domain"]["P"]["R2"])
        val_s_r2 = float(val_result["coefficient_domain"]["S"]["R2"])

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_low": float(train_scales[0]),
            "train_mid": float(train_scales[1]),
            "train_high": float(train_scales[2]),
            "val_loss": val_loss,
            "val_low": val_result["normalized_l1_by_scale"]["low"],
            "val_mid": val_result["normalized_l1_by_scale"]["mid"],
            "val_high": val_result["normalized_l1_by_scale"]["high"],
            "val_p_r2_coeff": val_p_r2,
            "val_s_r2_coeff": val_s_r2,
            "lr": current_lr,
        }
        history.append(row)
        save_json(out_dir / "history.json", {"history": history})

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train={train_loss:.6f} [L/M/H="
            f"{train_scales[0]:.5f}/{train_scales[1]:.5f}/{train_scales[2]:.5f}] | "
            f"val={val_loss:.6f} | "
            f"val_R2_coeff(P/S)={val_p_r2:.4f}/{val_s_r2:.4f} | "
            f"lr={current_lr:.2e}"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "model_config": model_config,
            "normalization_stats": stats,
            "val_metrics": val_result,
            "optimizer_state": optimizer.state_dict(),
            "args": vars(args),
        }
        torch.save(checkpoint, out_dir / "last.pt")

        if val_loss < best_val - args.min_delta:
            best_val = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(checkpoint, out_dir / "best.pt")
            print(f"  -> 保存最佳模型: {out_dir / 'best.pt'}")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print(
                f"Early stopping: validation loss did not improve for {args.patience} epochs. "
                f"Best epoch={best_epoch}, best val={best_val:.6f}"
            )
            break

    elapsed = time.time() - start_time
    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "epochs_completed": len(history),
        "elapsed_seconds": elapsed,
        "model_config": model_config,
        "training_note": "Subband-domain supervised training; C++ NSST synthesis is outside autograd.",
    }
    save_json(out_dir / "training_summary.json", summary)
    print(f"训练结束。Best epoch={best_epoch}, val={best_val:.6f}, time={elapsed / 60:.1f} min")

    # Use the held-out test split exactly once after selecting the best checkpoint.
    if test_loader is not None and (out_dir / "best.pt").is_file():
        best = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best["model_state"])
        test_metrics = run_evaluation(
            model, test_loader, device, stats,
            save_dir=(out_dir / "test_predictions") if args.save_test_coefficients else None,
        )
        save_json(out_dir / "test_metrics_coefficient_domain.json", test_metrics)
        print("Held-out test metrics (coefficient domain; NOT time-domain wavefield metrics):")
        print(json.dumps(test_metrics, ensure_ascii=False, indent=2))


# -----------------------------------------------------------------------------
# Standalone evaluation / inference
# -----------------------------------------------------------------------------
def load_checkpoint_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = checkpoint["model_config"]
    model = PolarizationGuidedNSSTNet(
        width=int(cfg["width"]),
        dropout=float(cfg["dropout"]),
        window_t=int(cfg["window_t"]),
        window_z=int(cfg["window_z"]),
        tau=cfg["tau"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint["normalization_stats"], checkpoint


def evaluate_command(args: argparse.Namespace) -> None:
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, stats, _ = load_checkpoint_model(checkpoint_path, device)
    dataset = NSSTCacheDataset(cache_dir, args.split, stats)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    pred_dir = out_dir / f"{args.split}_predictions" if args.save_coefficients else None
    metrics = run_evaluation(model, loader, device, stats, save_dir=pred_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / f"{args.split}_metrics_coefficient_domain.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if pred_dir is not None:
        print(f"Predicted coefficient tensors saved to: {pred_dir}")


def add_common_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cache-dir", default="/home/litianhao/nsst/pg_cpp_nsst/cache_432")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Direction-resolved polarization-adaptive NSST network for VSP P/S separation"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_prepare = subparsers.add_parser("prepare", help="Run C++ NSST and create coefficient caches")
    p_prepare.add_argument("--train-root", default=DEFAULT_TRAIN_ROOT)
    p_prepare.add_argument("--test-root", default=DEFAULT_TEST_ROOT)
    p_prepare.add_argument("--nsst-exe", default=DEFAULT_NSST_EXE)
    p_prepare.add_argument("--cache-dir", default="/home/litianhao/nsst/pg_cpp_nsst/cache_432")
    p_prepare.add_argument("--val-ratio", type=float, default=0.2)
    p_prepare.add_argument("--seed", type=int, default=42)
    p_prepare.add_argument("--log-every", type=int, default=10)
    p_prepare.add_argument("--overwrite", action="store_true")
    p_prepare.set_defaults(func=prepare_command)

    p_train = subparsers.add_parser("train", help="Train the polarization-guided NSST network")
    add_common_data_args(p_train)
    p_train.add_argument("--out-dir", default="/home/litianhao/nsst/pg_cpp_nsst/runs/polar_nsst_direction_adaptive")
    p_train.add_argument("--epochs", type=int, default=200)
    p_train.add_argument("--batch-size", type=int, default=2)
    p_train.add_argument("--width", type=int, default=32)
    p_train.add_argument("--dropout", type=float, default=0.05)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--weight-decay", type=float, default=1e-5)
    p_train.add_argument("--min-lr", type=float, default=1e-6)
    p_train.add_argument("--lr-patience", type=int, default=8)
    p_train.add_argument("--patience", type=int, default=30)
    p_train.add_argument("--min-delta", type=float, default=1e-5)
    p_train.add_argument("--grad-clip", type=float, default=1.0)
    p_train.add_argument("--window-t", type=int, default=9)
    p_train.add_argument("--window-z", type=int, default=3)
    p_train.add_argument("--tau-samples", type=int, default=64)
    p_train.add_argument("--num-workers", type=int, default=2)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--device", default=None, help="e.g. cuda, cuda:0, cpu; default auto")
    p_train.add_argument("--amp", action="store_true", help="Enable CUDA mixed precision")
    p_train.add_argument("--recompute-stats", action="store_true")
    p_train.add_argument("--save-test-coefficients", action="store_true")
    p_train.set_defaults(func=train_command)

    p_eval = subparsers.add_parser("evaluate", help="Evaluate a trained checkpoint on a cache split")
    add_common_data_args(p_eval)
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--out-dir", default="/home/litianhao/nsst/pg_cpp_nsst/runs/polar_nsst_direction_adaptive/evaluation")
    p_eval.add_argument("--split", choices=("train", "val", "test"), default="test")
    p_eval.add_argument("--batch-size", type=int, default=2)
    p_eval.add_argument("--num-workers", type=int, default=2)
    p_eval.add_argument("--device", default=None)
    p_eval.add_argument("--save-coefficients", action="store_true")
    p_eval.set_defaults(func=evaluate_command)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if hasattr(args, "val_ratio") and not (0.0 < args.val_ratio < 1.0):
        parser.error("--val-ratio must be between 0 and 1")
    if hasattr(args, "window_t") and (args.window_t < 1 or args.window_z < 1):
        parser.error("--window-t and --window-z must be positive")
    if hasattr(args, "batch_size") and args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("用户中断。", file=sys.stderr)
        raise
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
