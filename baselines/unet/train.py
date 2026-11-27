#!/usr/bin/env python3
"""Train a direct space-time U-Net for VSP P/S-like target prediction.

Input : raw space-time fields vx, vz, shape (2, 512, 64)
Target: raw space-time fields div, curl, shape (2, 512, 64)

No FK/NSST/curvelet transforms are used. The only preprocessing is per-field
z-score normalization using statistics calculated from the training root only.
All samples from --data-root are used for gradient updates. --test-root is split
into a validation subset (for checkpoint selection/early stopping) and a final
held-out subset (reported once after training).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# -----------------------------------------------------------------------------
# Reproducibility and sample pairing
# -----------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
        if low.startswith(comp) and len(low) > len(comp) and low[len(comp)] in "_-.":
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


def pair_files(root: Path, vx_dir: str, vz_dir: str, div_dir: str, curl_dir: str, label: str) -> List[SamplePaths]:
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
            f"Could not pair {label} samples across vx/vz/div/curl. Filename IDs must match. "
            f"Mode={mode}; counts={counts}; examples={examples}"
        )
    records = [SamplePaths(k, maps["vx"][k], maps["vz"][k], maps["div"][k], maps["curl"][k]) for k in sorted(common)]
    dropped = {name: len(maps[name]) - len(common) for name in maps}
    if any(dropped.values()):
        warnings.warn(f"Some {label} files were not paired and will be ignored: {dropped}")
    print(f"Paired {len(records)} {label} sample(s) using {mode}.")
    return records


def split_records(records: Sequence[SamplePaths], val_ratio: float, seed: int):
    """Return (final_test, validation); deterministic split on test-root records."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("--val-ratio must be between 0 and 1")
    if len(records) < 2:
        raise ValueError("Need at least two test-root samples to split into validation/final test")
    idx = np.arange(len(records))
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_val = min(max(1, int(round(len(records) * val_ratio))), len(records) - 1)
    val_idx = set(idx[:n_val].tolist())
    final_test = [r for i, r in enumerate(records) if i not in val_idx]
    val = [r for i, r in enumerate(records) if i in val_idx]
    return final_test, val


# -----------------------------------------------------------------------------
# Raw space-time data and train-only normalization
# -----------------------------------------------------------------------------
FIELD_ORDER = ("vx", "vz", "div", "curl")


def load_array(path: Path, expected_shape: Tuple[int, int]) -> np.ndarray:
    arr = np.load(path, allow_pickle=False)
    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        raise ValueError(f"Expected 2D (time,depth) array; got {getattr(arr, 'shape', None)} from {path}")
    if np.iscomplexobj(arr):
        raise ValueError(f"Expected real-valued data, found complex array: {path}")
    if tuple(arr.shape) != tuple(expected_shape):
        raise ValueError(f"Shape mismatch in {path}: got {arr.shape}; expected {expected_shape}")
    arr = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError(f"NaN/Inf values in {path}")
    return arr


def calculate_train_stats(records: Sequence[SamplePaths], shape: Tuple[int, int]) -> Dict[str, Dict[str, float]]:
    sums = {k: 0.0 for k in FIELD_ORDER}
    sums_sq = {k: 0.0 for k in FIELD_ORDER}
    counts = {k: 0 for k in FIELD_ORDER}
    for i, rec in enumerate(records, 1):
        for field in FIELD_ORDER:
            arr = load_array(rec.path_for(field), shape).astype(np.float64, copy=False)
            sums[field] += float(arr.sum(dtype=np.float64))
            sums_sq[field] += float(np.square(arr, dtype=np.float64).sum(dtype=np.float64))
            counts[field] += int(arr.size)
        if i % 50 == 0 or i == len(records):
            print(f"  normalization stats: {i}/{len(records)} training sample(s)")
    stats: Dict[str, Dict[str, float]] = {}
    for field in FIELD_ORDER:
        n = max(counts[field], 1)
        mean = sums[field] / n
        var = max(sums_sq[field] / n - mean * mean, 0.0)
        std = math.sqrt(var)
        if std < 1e-8:
            warnings.warn(f"Field {field} is nearly constant; setting std=1")
            std = 1.0
        stats[field] = {"mean": float(mean), "std": float(std), "count": int(counts[field])}
    return stats


class PairedVSPDataset(Dataset):
    def __init__(self, records: Sequence[SamplePaths], shape: Tuple[int, int]):
        self.records = list(records)
        self.shape = shape

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index: int):
        rec = self.records[index]
        vx = load_array(rec.vx, self.shape)
        vz = load_array(rec.vz, self.shape)
        div = load_array(rec.div, self.shape)
        curl = load_array(rec.curl, self.shape)
        x = torch.from_numpy(np.stack((vx, vz), axis=0).copy())
        y = torch.from_numpy(np.stack((div, curl), axis=0).copy())
        return x, y, rec.key


def norm_tensors(stats: Dict[str, Dict[str, float]], device: torch.device):
    in_mean = torch.tensor([stats[k]["mean"] for k in ("vx", "vz")], device=device, dtype=torch.float32).view(1, 2, 1, 1)
    in_std = torch.tensor([stats[k]["std"] for k in ("vx", "vz")], device=device, dtype=torch.float32).view(1, 2, 1, 1)
    out_mean = torch.tensor([stats[k]["mean"] for k in ("div", "curl")], device=device, dtype=torch.float32).view(1, 2, 1, 1)
    out_std = torch.tensor([stats[k]["std"] for k in ("div", "curl")], device=device, dtype=torch.float32).view(1, 2, 1, 1)
    return in_mean, in_std, out_mean, out_std


def normalize_batch(x: torch.Tensor, y: torch.Tensor, stats, device):
    in_mean, in_std, out_mean, out_std = norm_tensors(stats, device)
    x = (x.to(device, non_blocking=True) - in_mean) / in_std
    y = (y.to(device, non_blocking=True) - out_mean) / out_std
    return x, y


# -----------------------------------------------------------------------------
# Standard four-level U-Net, slightly anisotropic pooling for (time, depth)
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

    def forward(self, x):
        return self.block(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, pool_kernel: Tuple[int, int]):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(kernel_size=pool_kernel, stride=pool_kernel),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, decoder_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv = DoubleConv(decoder_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat((skip, x), dim=1))


class SpaceTimeUNet(nn.Module):
    """Single U-Net mapping two raw input fields directly to two raw target fields."""
    def __init__(self, in_channels: int = 2, out_channels: int = 2, base_channels: int = 8):
        super().__init__()
        if base_channels < 2:
            raise ValueError("base_channels must be >=2")
        # H=time, W=depth. Preserve depth sampling in the two deepest levels.
        self.pool_schedule = ((2, 2), (2, 2), (2, 1), (2, 1))
        c1, c2, c3, c4, c5 = (base_channels, base_channels * 2, base_channels * 4,
                              base_channels * 8, base_channels * 16)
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

    def forward(self, x):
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
            raise RuntimeError(f"Output shape {tuple(y.shape[-2:])} does not match input {tuple(original_size)}")
        return y

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# -----------------------------------------------------------------------------
# Metrics / output helpers
# -----------------------------------------------------------------------------
def save_json(path: Path, payload: dict):
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def write_csv(path: Path, rows: List[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def compute_metrics(sse, sy2, sy, sae, nvals):
    result = {}
    for ch, name in ((0, "p"), (1, "s")):
        n = max(float(nvals[ch]), 1.0)
        sst = sy2[ch] - sy[ch] * sy[ch] / n
        result[f"{name}_r2"] = float(1.0 - sse[ch] / sst) if sst > 1e-20 else float("nan")
        result[f"{name}_rmse"] = float(math.sqrt(sse[ch] / n))
        result[f"{name}_mae"] = float(sae[ch] / n)
        result[f"{name}_relative_rmse"] = float(math.sqrt(sse[ch] / max(sy2[ch], 1e-20)))
    return result


@torch.no_grad()
def evaluate(model, loader, stats, device, save_dir: Optional[Path] = None):
    model.eval()
    in_mean, in_std, out_mean, out_std = norm_tensors(stats, device)
    total_abs = 0.0
    total_values = 0
    sse = np.zeros(2, dtype=np.float64)
    sy2 = np.zeros(2, dtype=np.float64)
    sy = np.zeros(2, dtype=np.float64)
    sae = np.zeros(2, dtype=np.float64)
    nvals = np.zeros(2, dtype=np.float64)
    per_sample_rows: List[dict] = []
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    for inputs, targets, keys in loader:
        x = (inputs.to(device, non_blocking=True) - in_mean) / in_std
        y_norm = (targets.to(device, non_blocking=True) - out_mean) / out_std
        pred_norm = model(x)
        loss = F.l1_loss(pred_norm, y_norm, reduction="sum")
        total_abs += float(loss.item())
        total_values += int(y_norm.numel())
        pred = pred_norm * out_std + out_mean
        target = targets.to(device, non_blocking=True)
        for ch, name in ((0, "p"), (1, "s")):
            p = pred[:, ch].double()
            t = target[:, ch].double()
            err = p - t
            sse[ch] += float(err.square().sum().cpu())
            sy2[ch] += float(t.square().sum().cpu())
            sy[ch] += float(t.sum().cpu())
            sae[ch] += float(err.abs().sum().cpu())
            nvals[ch] += int(t.numel())

        for i, key in enumerate(keys):
            row = {"sample_id": str(key)}
            for ch, name in ((0, "p"), (1, "s")):
                pi = pred[i, ch].double()
                ti = target[i, ch].double()
                err = pi - ti
                sse_i = float(err.square().sum().cpu())
                sy2_i = float(ti.square().sum().cpu())
                sy_i = float(ti.sum().cpu())
                n_i = ti.numel()
                sst_i = sy2_i - sy_i * sy_i / max(n_i, 1)
                row[f"{name}_r2"] = float(1.0 - sse_i / sst_i) if sst_i > 1e-20 else float("nan")
                row[f"{name}_rmse"] = float(math.sqrt(sse_i / n_i))
                row[f"{name}_mae"] = float(err.abs().mean().cpu())
                row[f"{name}_relative_rmse"] = float(math.sqrt(sse_i / max(sy2_i, 1e-20)))
            per_sample_rows.append(row)
            if save_dir is not None:
                np.savez_compressed(
                    save_dir / f"{str(key).replace('/', '_').replace(chr(92), '_')}_prediction.npz",
                    pred_p=pred[i, 0].detach().cpu().float().numpy(),
                    pred_s=pred[i, 1].detach().cpu().float().numpy(),
                    target_p=target[i, 0].detach().cpu().float().numpy(),
                    target_s=target[i, 1].detach().cpu().float().numpy(),
                )

    metrics = {"normalized_l1": total_abs / max(total_values, 1), "sample_count": int(len(loader.dataset))}
    metrics.update(compute_metrics(sse, sy2, sy, sae, nvals))
    return metrics, per_sample_rows


def train_one_epoch(model, loader, optimizer, stats, device, grad_clip: float):
    model.train()
    in_mean, in_std, out_mean, out_std = norm_tensors(stats, device)
    total_abs = 0.0
    total_values = 0
    for inputs, targets, _keys in loader:
        x = (inputs.to(device, non_blocking=True) - in_mean) / in_std
        y = (targets.to(device, non_blocking=True) - out_mean) / out_std
        pred = model(x)
        loss = F.l1_loss(pred, y, reduction="mean")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        count = int(y.numel())
        total_abs += float(loss.detach().item()) * count
        total_values += count
    return total_abs / max(total_values, 1)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Direct space-time U-Net baseline: vx/vz -> div/curl")
    parser.add_argument("--data-root", type=Path, default=Path("/home/litianhao/data/train_model_432_preprocessed_512x64"))
    parser.add_argument("--test-root", type=Path, default=Path("/home/litianhao/data/test_model_432_preprocessed_512x64"))
    parser.add_argument("--output-root", type=Path, default=Path("./runs/ps_spacetime_unet_trainall_testval"))
    parser.add_argument("--vx-dir", default="vx")
    parser.add_argument("--vz-dir", default="vz")
    parser.add_argument("--div-dir", default="div")
    parser.add_argument("--curl-dir", default="curl")
    parser.add_argument("--time-samples", type=int, default=512)
    parser.add_argument("--depth-traces", type=int, default=64)
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Fraction of test-root used for validation; remainder is final test")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=8, help="Base width; 8 gives approximately 0.5M parameters")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=25, help="Early stopping based on test-root validation subset; 0 disables")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-train-samples", type=int, default=0, help="Debug only; 0 uses every train-root sample")
    parser.add_argument("--max-test-samples", type=int, default=0, help="Debug only; limit test-root before split")
    parser.add_argument("--save-test-predictions", action="store_true", help="Save each final-test prediction/target as NPZ")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.base_channels < 2:
        raise ValueError("epochs/batch-size must be >=1 and base-channels >=2")
    if not 0.0 < args.val_ratio < 1.0:
        raise ValueError("--val-ratio must be between 0 and 1")
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = torch.cuda.is_available()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but CUDA is unavailable")

    train_root = args.data_root.expanduser().resolve()
    test_root = args.test_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if not train_root.is_dir():
        raise FileNotFoundError(f"Training root does not exist: {train_root}")
    if not test_root.is_dir():
        raise FileNotFoundError(f"Test root does not exist: {test_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    shape = (args.time_samples, args.depth_traces)

    print(f"Device: {device}")
    print("Mode: direct space-time domain; no FK/NSST/curvelet transform")
    print(f"Training root (all selected samples used): {train_root}")
    print(f"Test root (split into validation/final test): {test_root}")
    print(f"Array shape (time,depth): {shape}; input channels=2 [vx,vz], output channels=2 [div,curl]")

    train_records = pair_files(train_root, args.vx_dir, args.vz_dir, args.div_dir, args.curl_dir, "training-root")
    all_test_records = pair_files(test_root, args.vx_dir, args.vz_dir, args.div_dir, args.curl_dir, "test-root")
    if args.max_train_samples > 0:
        train_records = train_records[:args.max_train_samples]
        print(f"Debug mode: using {len(train_records)} training-root sample(s); all selected samples are used for training")
    if args.max_test_samples > 0:
        all_test_records = all_test_records[:args.max_test_samples]
        print(f"Debug mode: using {len(all_test_records)} test-root sample(s) before split")
    if not train_records or len(all_test_records) < 2:
        raise ValueError("Need at least one paired training sample and two paired test-root samples")

    final_test_records, val_records = split_records(all_test_records, args.val_ratio, args.seed)
    print(f"Sample counts: train={len(train_records)} (all train-root), validation={len(val_records)}, final_test={len(final_test_records)}")
    split_payload = {
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "train_ids": [r.key for r in train_records],
        "validation_ids": [r.key for r in val_records],
        "final_test_ids": [r.key for r in final_test_records],
    }
    save_json(output_root / "data_split.json", split_payload)

    print("Computing z-score statistics from training-root samples only...")
    stats = calculate_train_stats(train_records, shape)
    save_json(output_root / "normalization_stats.json", stats)
    for field in FIELD_ORDER:
        print(f"  {field}: mean={stats[field]['mean']:.7g}, std={stats[field]['std']:.7g}")

    train_ds = PairedVSPDataset(train_records, shape)
    val_ds = PairedVSPDataset(val_records, shape)
    test_ds = PairedVSPDataset(final_test_records, shape)
    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                         pin_memory=(device.type == "cuda"), persistent_workers=(args.num_workers > 0))
    generator = torch.Generator().manual_seed(args.seed + 10000)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, generator=generator, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, drop_last=False, **loader_kwargs)

    model = SpaceTimeUNet(in_channels=2, out_channels=2, base_channels=args.base_channels).to(device)
    n_params = model.parameter_count()
    print(f"Model: SpaceTimeUNet; base_channels={args.base_channels}; trainable parameters={n_params:,}")
    print(f"Pooling schedule (time,depth): {model.pool_schedule}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-6)

    config = vars(args).copy()
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    config.update({"input_fields": ["vx", "vz"], "target_fields": ["div", "curl"],
                   "metric_aliases": {"p": "div target", "s": "curl target"},
                   "input_domain": "space_time", "output_domain": "space_time",
                   "transforms": "none", "loss": "mean_absolute_error_on_train_zscore_targets",
                   "pool_schedule": [list(x) for x in model.pool_schedule], "parameter_count": n_params})

    best_val = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history_rows: List[dict] = []
    start_time = time.time()
    best_path = output_root / "best.pt"

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        train_l1 = train_one_epoch(model, train_loader, optimizer, stats, device, args.grad_clip)
        val_metrics, _ = evaluate(model, val_loader, stats, device)
        val_l1 = val_metrics["normalized_l1"]
        scheduler.step(val_l1)
        lr_now = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "train_normalized_l1": train_l1,
            "val_normalized_l1": val_l1,
            "val_p_r2": val_metrics["p_r2"],
            "val_s_r2": val_metrics["s_r2"],
            "learning_rate": lr_now,
            "epoch_seconds": time.time() - epoch_start,
        }
        history_rows.append(row)
        write_csv(output_root / "training_history.csv", history_rows)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | train L1={train_l1:.6f} | val L1={val_l1:.6f} | "
            f"val R2 P/S={val_metrics['p_r2']:.4f}/{val_metrics['s_r2']:.4f} | "
            f"lr={lr_now:.2e} | {row['epoch_seconds']:.1f}s"
        )

        if val_l1 < best_val - 1e-8:
            best_val = val_l1
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "stats": stats,
                "config": config,
                "best_epoch": best_epoch,
                "best_val_normalized_l1": best_val,
                "parameter_count": n_params,
                "split": split_payload,
            }, best_path)
            print(f"  Saved new best checkpoint: {best_path}")
        else:
            epochs_without_improvement += 1

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(f"Early stopping: no validation improvement for {args.patience} epochs (best epoch {best_epoch}).")
            break

    print(f"Training finished in {(time.time() - start_time) / 60.0:.1f} min; best epoch={best_epoch}, val L1={best_val:.6f}")
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    val_metrics, val_rows = evaluate(model, val_loader, stats, device, save_dir=(output_root / "validation_predictions" if args.save_test_predictions else None))
    test_save_dir = output_root / "final_test_predictions" if args.save_test_predictions else None
    test_metrics, test_rows = evaluate(model, test_loader, stats, device, save_dir=test_save_dir)
    write_csv(output_root / "validation_per_sample_metrics.csv", val_rows)
    write_csv(output_root / "final_test_per_sample_metrics.csv", test_rows)
    results = {
        "model": "direct_space_time_unet",
        "parameter_count": n_params,
        "best_epoch": best_epoch,
        "best_validation_normalized_l1": best_val,
        "training_sample_count": len(train_records),
        "validation_sample_count": len(val_records),
        "final_test_sample_count": len(final_test_records),
        "validation_metrics": val_metrics,
        "final_test_metrics": test_metrics,
        "checkpoint": str(best_path),
        "elapsed_minutes": (time.time() - start_time) / 60.0,
    }
    save_json(output_root / "metrics_summary.json", results)
    print("\nFinal validation metrics:")
    print(json.dumps(val_metrics, ensure_ascii=False, indent=2))
    print("\nHeld-out final-test metrics (best checkpoint selected using validation only):")
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))
    print(f"All outputs saved to: {output_root}")


if __name__ == "__main__":
    main()
