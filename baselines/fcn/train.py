#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""~536.7K-parameter FCN baseline for two-component VSP P/S-wavefield separation.

Input : [Vx, Vz], shape [2, time, receiver]
Target: [div, curl], interpreted as [P, S], shape [2, time, receiver]

The network follows the FCN_simple design principle from Wei et al.: five
same-resolution 3x3 convolutions with ReLU, followed by independent 1x1 P/S
prediction heads. It intentionally contains no pooling, upsampling, skip
connections, or normalization layers.

The model has exactly 536,700 trainable parameters for the default channel
configuration (52, 81, 128, 151, 169).

Dataset layout:
  train_root/{vx,vz,div,curl}/*.npy
  external_root/{vx,vz,div,curl}/*.npy

All four component folders must contain matching sample IDs. All samples in
train_root are used for training. external_root is deterministically split
into validation and held-out test subsets (default 20% / 80%, seed 42).
"""

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


DEFAULT_TRAIN_ROOT = "/home/litianhao/data/train_model_432_preprocessed_512x64"
DEFAULT_TEST_ROOT = "/home/litianhao/data/test_model_432_preprocessed_512x64"
DEFAULT_OUT_DIR = "/home/litianhao/nsst/pg_cpp_nsst/runs/fcn_536k_model432"
COMPONENTS = ("vx", "vz", "div", "curl")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_id_from_path(path: Path, component: str) -> str:
    stem = path.stem
    for prefix in (component + "_", component + "-"):
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return stem


def collect_samples(root: Path) -> List[Tuple[str, Dict[str, Path]]]:
    """Collect samples by matching vx/vz/div/curl sample IDs."""
    if not root.is_dir():
        raise FileNotFoundError("Dataset root does not exist: {}".format(root))

    maps: Dict[str, Dict[str, Path]] = {}
    for component in COMPONENTS:
        folder = root / component
        if not folder.is_dir():
            raise FileNotFoundError("Missing component directory: {}".format(folder))
        files = sorted(folder.glob("*.npy"))
        if not files:
            raise FileNotFoundError("No .npy files found in {}".format(folder))

        component_map: Dict[str, Path] = {}
        for path in files:
            sid = sample_id_from_path(path, component)
            if sid in component_map:
                raise RuntimeError(
                    "Duplicate sample ID '{}' in {}: {} and {}".format(
                        sid, folder, component_map[sid].name, path.name
                    )
                )
            component_map[sid] = path
        maps[component] = component_map

    id_sets = {name: set(maps[name].keys()) for name in COMPONENTS}
    all_ids = set.union(*(id_sets[name] for name in COMPONENTS))
    common_ids = set.intersection(*(id_sets[name] for name in COMPONENTS))
    if common_ids != all_ids:
        details = []
        for name in COMPONENTS:
            missing = sorted(all_ids - id_sets[name])
            if missing:
                details.append("{} missing {} IDs, e.g. {}".format(name, len(missing), missing[:8]))
        raise RuntimeError("Mismatched component sample IDs under {}: {}".format(root, "; ".join(details)))

    return [
        (sid, {name: maps[name][sid] for name in COMPONENTS})
        for sid in sorted(common_ids)
    ]


def load_array(path: Path) -> np.ndarray:
    arr = np.load(str(path), allow_pickle=False)
    if isinstance(arr, np.lib.npyio.NpzFile):
        arr.close()
        raise ValueError("Expected .npy array, but received npz: {}".format(path))
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError("Expected 2-D (time, receiver) array in {}. Got {}".format(path, arr.shape))
    if not np.isfinite(arr).all():
        raise ValueError("NaN or Inf found in {}".format(path))
    return np.ascontiguousarray(arr, dtype=np.float32)


class VSPPairDataset(Dataset):
    def __init__(self, samples: Sequence[Tuple[str, Dict[str, Path]]], stats: Dict[str, list]):
        self.samples = list(samples)
        self.x_mean = np.asarray(stats["x_mean"], dtype=np.float32)[:, None, None]
        self.x_std = np.asarray(stats["x_std"], dtype=np.float32)[:, None, None]
        self.y_mean = np.asarray(stats["y_mean"], dtype=np.float32)[:, None, None]
        self.y_std = np.asarray(stats["y_std"], dtype=np.float32)[:, None, None]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sid, paths = self.samples[index]
        vx = load_array(paths["vx"])
        vz = load_array(paths["vz"])
        p = load_array(paths["div"])
        s = load_array(paths["curl"])

        shape = vx.shape
        for name, arr in (("vz", vz), ("div", p), ("curl", s)):
            if arr.shape != shape:
                raise ValueError(
                    "Shape mismatch for sample {}: vx={}, {}={}".format(sid, shape, name, arr.shape)
                )

        x = np.stack((vx, vz), axis=0).astype(np.float32, copy=False)
        y = np.stack((p, s), axis=0).astype(np.float32, copy=False)
        x_norm = (x - self.x_mean) / self.x_std
        y_norm = (y - self.y_mean) / self.y_std
        return torch.from_numpy(x_norm), torch.from_numpy(y_norm), sid


@torch.no_grad()
def compute_normalization_stats(samples: Sequence[Tuple[str, Dict[str, Path]]]) -> dict:
    """Compute per-component global mean/std from training samples only."""
    if not samples:
        raise RuntimeError("Cannot compute statistics: training split is empty")

    sums_x = np.zeros(2, dtype=np.float64)
    sums_x2 = np.zeros(2, dtype=np.float64)
    sums_y = np.zeros(2, dtype=np.float64)
    sums_y2 = np.zeros(2, dtype=np.float64)
    count = 0
    spatial_shape = None

    for sid, paths in samples:
        arrays = [load_array(paths[name]) for name in COMPONENTS]
        vx, vz, p, s = arrays
        shape = vx.shape
        if any(arr.shape != shape for arr in arrays[1:]):
            raise ValueError("Shape mismatch in sample {}".format(sid))
        if spatial_shape is None:
            spatial_shape = shape
        elif shape != spatial_shape:
            raise ValueError("Inconsistent gather shape: {} has {}, expected {}".format(sid, shape, spatial_shape))

        for i, arr in enumerate((vx, vz)):
            sums_x[i] += arr.sum(dtype=np.float64)
            sums_x2[i] += np.square(arr, dtype=np.float64).sum(dtype=np.float64)
        for i, arr in enumerate((p, s)):
            sums_y[i] += arr.sum(dtype=np.float64)
            sums_y2[i] += np.square(arr, dtype=np.float64).sum(dtype=np.float64)
        count += int(vx.size)

    mean_x = sums_x / count
    mean_y = sums_y / count
    var_x = np.maximum(sums_x2 / count - mean_x ** 2, 1e-16)
    var_y = np.maximum(sums_y2 / count - mean_y ** 2, 1e-16)
    std_x = np.maximum(np.sqrt(var_x), 1e-8)
    std_y = np.maximum(np.sqrt(var_y), 1e-8)

    return {
        "x_mean": mean_x.tolist(),
        "x_std": std_x.tolist(),
        "y_mean": mean_y.tolist(),
        "y_std": std_y.tolist(),
        "height": int(spatial_shape[0]),
        "width": int(spatial_shape[1]),
        "num_train_samples": len(samples),
        "normalization": "global per-component mean/std computed from training split only",
    }


class FCN536K(nn.Module):
    """Five-layer same-resolution FCN_simple variant with exactly 536,700 parameters."""

    def __init__(self, in_channels: int = 2, out_channels: int = 1):
        super(FCN536K, self).__init__()
        channels = (52, 81, 128, 151, 169)
        layers = []
        previous = in_channels
        for current in channels:
            layers.append(nn.Conv2d(previous, current, kernel_size=3, stride=1, padding=1, bias=True))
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
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def balanced_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Equal weighting for normalized P and S targets."""
    loss_p = F.l1_loss(pred[:, 0:1], target[:, 0:1])
    loss_s = F.l1_loss(pred[:, 1:2], target[:, 1:2])
    return 0.5 * (loss_p + loss_s)


def denormalize_y(y_norm: torch.Tensor, stats: dict) -> torch.Tensor:
    mean = torch.as_tensor(stats["y_mean"], device=y_norm.device, dtype=y_norm.dtype).view(1, 2, 1, 1)
    std = torch.as_tensor(stats["y_std"], device=y_norm.device, dtype=y_norm.dtype).view(1, 2, 1, 1)
    return y_norm * std + mean


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, stats: dict) -> dict:
    model.eval()
    total_loss = 0.0
    total_samples = 0

    # Sufficient statistics for global MAE/RMSE/R2/Pearson, separately for P and S.
    n = np.zeros(2, dtype=np.int64)
    abs_sum = np.zeros(2, dtype=np.float64)
    sse = np.zeros(2, dtype=np.float64)
    sum_y = np.zeros(2, dtype=np.float64)
    sum_y2 = np.zeros(2, dtype=np.float64)
    sum_p = np.zeros(2, dtype=np.float64)
    sum_p2 = np.zeros(2, dtype=np.float64)
    sum_py = np.zeros(2, dtype=np.float64)

    for x_norm, y_norm, _sample_ids in loader:
        x_norm = x_norm.to(device, non_blocking=True)
        y_norm = y_norm.to(device, non_blocking=True)
        pred_norm = model(x_norm)
        loss = balanced_l1(pred_norm, y_norm)
        batch_size = int(x_norm.shape[0])
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        pred = denormalize_y(pred_norm.float(), stats).cpu().numpy().astype(np.float64, copy=False)
        target = denormalize_y(y_norm.float(), stats).cpu().numpy().astype(np.float64, copy=False)
        for component in range(2):
            p = pred[:, component].reshape(-1)
            y = target[:, component].reshape(-1)
            err = p - y
            n[component] += y.size
            abs_sum[component] += np.abs(err).sum()
            sse[component] += np.square(err).sum()
            sum_y[component] += y.sum()
            sum_y2[component] += np.square(y).sum()
            sum_p[component] += p.sum()
            sum_p2[component] += np.square(p).sum()
            sum_py[component] += (p * y).sum()

    result = {"normalized_balanced_l1": total_loss / max(total_samples, 1), "wavefield_domain": {}}
    for component, name in enumerate(("P", "S")):
        count = max(int(n[component]), 1)
        sst = sum_y2[component] - sum_y[component] ** 2 / count
        r2 = 1.0 - sse[component] / max(sst, 1e-20)
        cov = sum_py[component] - sum_p[component] * sum_y[component] / count
        var_p = sum_p2[component] - sum_p[component] ** 2 / count
        var_y = sst
        corr_den = math.sqrt(max(var_p, 0.0) * max(var_y, 0.0))
        corr = cov / corr_den if corr_den > 1e-20 else float("nan")
        result["wavefield_domain"][name] = {
            "MAE": float(abs_sum[component] / count),
            "RMSE": float(math.sqrt(sse[component] / count)),
            "R2": float(r2),
            "Pearson": float(corr),
        }
    return result


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def save_training_curves(history: List[dict], out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print("[plot] matplotlib unavailable; skipping curves: {}".format(exc))
        return

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="Validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Normalized balanced L1")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, [row["val_p_r2"] for row in history], label="P R2")
    axes[1].plot(epochs, [row["val_s_r2"] for row in history], label="S R2")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation R2 (wavefield domain)")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=180, bbox_inches="tight")
    plt.close(fig)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    train_root = Path(args.train_root).expanduser().resolve()
    external_root = Path(args.test_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_samples = collect_samples(train_root)
    external_samples = collect_samples(external_root)
    if len(external_samples) < 2:
        raise RuntimeError("External/test root must contain at least two samples")

    # Guard against accidental reuse of the same actual files under both roots.
    train_paths = {p.resolve() for _, mapping in train_samples for p in mapping.values()}
    external_paths = {p.resolve() for _, mapping in external_samples for p in mapping.values()}
    if train_paths.intersection(external_paths):
        raise RuntimeError("The training and external roots contain overlapping file paths")

    rng = np.random.default_rng(args.seed)
    permutation = rng.permutation(len(external_samples))
    n_val = int(round(len(external_samples) * args.val_ratio))
    n_val = min(max(n_val, 1), len(external_samples) - 1)
    val_indices = set(int(i) for i in permutation[:n_val])
    val_samples = [sample for i, sample in enumerate(external_samples) if i in val_indices]
    heldout_samples = [sample for i, sample in enumerate(external_samples) if i not in val_indices]

    print("Dataset samples: train={}, val={}, held-out test={}".format(
        len(train_samples), len(val_samples), len(heldout_samples)
    ))
    print("Training root : {}".format(train_root))
    print("External root : {}".format(external_root))

    stats_path = out_dir / "normalization_stats.json"
    if args.recompute_stats or not stats_path.is_file():
        stats = compute_normalization_stats(train_samples)
        save_json(stats_path, stats)
    else:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        if int(stats.get("num_train_samples", -1)) != len(train_samples):
            raise RuntimeError(
                "Existing normalization stats were computed from a different number of training samples. "
                "Use --recompute-stats."
            )
    print("Normalization stats: {}".format(stats_path))
    print("Input mean/std: {} / {}".format(stats["x_mean"], stats["x_std"]))
    print("Target mean/std: {} / {}".format(stats["y_mean"], stats["y_std"]))

    split_info = {
        "train_ids": [sid for sid, _ in train_samples],
        "validation_ids": [sid for sid, _ in val_samples],
        "test_ids": [sid for sid, _ in heldout_samples],
        "seed": args.seed,
        "val_ratio": args.val_ratio,
    }
    save_json(out_dir / "split.json", split_info)

    train_ds = VSPPairDataset(train_samples, stats)
    val_ds = VSPPairDataset(val_samples, stats)
    test_ds = VSPPairDataset(heldout_samples, stats)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = FCN536K().to(device)
    n_params = count_parameters(model)
    print("Device: {}".format(device))
    print("Model: FCN536K, trainable parameters: {:,}".format(n_params))
    if n_params != 536700:
        raise RuntimeError("Expected exactly 536,700 trainable parameters, got {}".format(n_params))

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience, min_lr=args.min_lr
    )
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    best_val = float("inf")
    best_epoch = -1
    bad_epochs = 0
    history: List[dict] = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        seen_samples = 0

        for x_norm, y_norm, _sample_ids in train_loader:
            x_norm = x_norm.to(device, non_blocking=True)
            y_norm = y_norm.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=amp_enabled):
                pred = model(x_norm)
                loss = balanced_l1(pred, y_norm)

            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss at epoch {}".format(epoch))
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            batch_size = int(x_norm.shape[0])
            train_loss_sum += float(loss.item()) * batch_size
            seen_samples += batch_size

        train_loss = train_loss_sum / max(seen_samples, 1)
        val_metrics = evaluate(model, val_loader, device, stats)
        val_loss = float(val_metrics["normalized_balanced_l1"])
        p_metrics = val_metrics["wavefield_domain"]["P"]
        s_metrics = val_metrics["wavefield_domain"]["S"]
        scheduler.step(val_loss)
        current_lr = float(optimizer.param_groups[0]["lr"])

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_p_r2": p_metrics["R2"],
            "val_s_r2": s_metrics["R2"],
            "val_p_pearson": p_metrics["Pearson"],
            "val_s_pearson": s_metrics["Pearson"],
            "lr": current_lr,
        }
        history.append(row)
        save_json(out_dir / "history.json", {"history": history})

        print(
            "Epoch {:03d}/{:03d} | train={:.6f} | val={:.6f} | "
            "val_R2(P/S)={:.5f}/{:.5f} | val_Pearson(P/S)={:.5f}/{:.5f} | lr={:.2e}".format(
                epoch, args.epochs, train_loss, val_loss,
                p_metrics["R2"], s_metrics["R2"],
                p_metrics["Pearson"], s_metrics["Pearson"], current_lr
            )
        )

        # Store only serializable metadata. Do not save argparse's args.func callable.
        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "model_config": {
                "in_channels": 2,
                "out_channels_per_wavefield": 1,
                "channels": [52, 81, 128, 151, 169],
                "parameter_count": n_params,
                "architecture": "five same-resolution 3x3 conv-ReLU layers; separate 1x1 P/S heads",
            },
            "normalization_stats": stats,
            "val_metrics": val_metrics,
            "optimizer_state": optimizer.state_dict(),
            "epoch_args": {
                key: value for key, value in vars(args).items()
                if key != "func" and isinstance(value, (str, int, float, bool, type(None)))
            },
        }
        torch.save(checkpoint, out_dir / "last.pt")

        if val_loss < best_val - args.min_delta:
            best_val = val_loss
            best_epoch = epoch
            bad_epochs = 0
            torch.save(checkpoint, out_dir / "best.pt")
            print("  -> saved best checkpoint: {}".format(out_dir / "best.pt"))
        else:
            bad_epochs += 1

        if bad_epochs >= args.patience:
            print("Early stopping at epoch {}; best epoch {} (val={:.6f})".format(
                epoch, best_epoch, best_val
            ))
            break

    elapsed = time.time() - start_time
    summary = {
        "best_epoch": best_epoch,
        "best_validation_loss": best_val,
        "epochs_completed": len(history),
        "elapsed_seconds": elapsed,
        "parameter_count": n_params,
        "model_config": checkpoint["model_config"],
        "note": "R2 and Pearson are computed in the denormalized time-depth wavefield domain.",
    }
    save_json(out_dir / "training_summary.json", summary)
    save_training_curves(history, out_dir / "training_curves.png")
    print("Training completed. Best epoch={}, best val={:.6f}, elapsed={:.1f} min".format(
        best_epoch, best_val, elapsed / 60.0
    ))

    # Evaluate the selected checkpoint once on the held-out test split.
    best_checkpoint = torch.load(str(out_dir / "best.pt"), map_location=device)
    model.load_state_dict(best_checkpoint["model_state"])
    test_metrics = evaluate(model, test_loader, device, stats)
    save_json(out_dir / "test_metrics.json", test_metrics)
    print("Held-out test metrics (time-depth wavefield domain):")
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train an exactly 536,700-parameter FCN baseline for VSP P/S-wavefield separation"
    )
    parser.add_argument("--train-root", default=DEFAULT_TRAIN_ROOT)
    parser.add_argument("--test-root", default=DEFAULT_TEST_ROOT)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--lr-patience", type=int, default=8)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--min-delta", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default=None, help="cuda, cuda:0, or cpu; default auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--recompute-stats", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if not 0.0 < args.val_ratio < 1.0:
        parser.error("--val-ratio must be between 0 and 1")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    train(args)


if __name__ == "__main__":
    main()
