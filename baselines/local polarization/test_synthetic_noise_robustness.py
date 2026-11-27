#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Noise-robustness evaluation for the two-output local VSP polarization method.

Noise is added independently to the raw time-depth Vx and Vz gathers BEFORE
local covariance/PCA polarization estimation.  For each input component,
noise sigma = noise_ratio * RMS(clean component).

Default noise levels are 0, 0.5, and 1.0.  The zero-noise baseline is evaluated
once; each nonzero noise level uses --repeats independent realizations per
sample.  By default, sample IDs are read from the same FCN-style split.json
(test_ids) used by the companion FCN robustness evaluation.  The selected
IDs can also be read from U-Net-style final_test_ids or NSST-style test lists.

The polarization algorithm is the same local 2x2 covariance/eigen-axis method
as polarization_ps_two_outputs.py.  It returns scalar P-like and S-like
projection amplitudes.  As explicitly requested, this script scores P-like
against div and S-like against curl. IMPORTANT: these projections have the
units of the input velocity components, whereas true divergence/curl generally
have derivative units.  Thus the requested metrics are numerical diagnostics,
not physically dimensionally consistent P/S accuracy metrics and should not
be presented as directly comparable to supervised models without qualification.

Pooled metrics are calculated over all pixels, selected samples, and noise
realizations at each noise level:
  R2   = 1 - SSE / sum((target - mean(target))**2)
  SNR  = 10*log10(sum(target**2) / SSE)
  PSNR = 20*log10(max(abs(target)) / pooled_RMSE)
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


DEFAULT_TEST_ROOT = Path("/home/litianhao/data/test_model_432_preprocessed_512x64")
DEFAULT_SPLIT_FILE = Path(
    "/home/litianhao/nsst/pg_cpp_nsst/duibi/FCN/runs/fcn_536k_model432/split.json"
)
DEFAULT_OUTPUT_DIR = Path(
    "/home/litianhao/nsst/pg_cpp_nsst/duibi/polarization/runs/polarization_model432/noise_robustness"
)
COMPONENTS = ("vx", "vz", "div", "curl")


# -----------------------------------------------------------------------------
# Data discovery and sample selection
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
        paths = sorted(p for p in folder.glob("*.npy") if p.is_file())
        if not paths:
            raise FileNotFoundError(f"No .npy files found in {folder}")
        component_map: Dict[str, Path] = {}
        for path in paths:
            sid = sample_id_from_path(path, component)
            if sid in component_map:
                raise RuntimeError(
                    f"Duplicate sample ID {sid!r} in {folder}: "
                    f"{component_map[sid].name} and {path.name}"
                )
            component_map[sid] = path
        maps[component] = component_map

    id_sets = {name: set(mapping) for name, mapping in maps.items()}
    all_ids = set.union(*id_sets.values())
    common_ids = set.intersection(*id_sets.values())
    if common_ids != all_ids:
        details = []
        for component in COMPONENTS:
            missing = sorted(all_ids - id_sets[component])
            if missing:
                details.append(f"{component} missing {len(missing)} IDs, e.g. {missing[:8]}")
        raise RuntimeError("Mismatched sample IDs: " + "; ".join(details))

    records = [(sid, {name: maps[name][sid] for name in COMPONENTS}) for sid in sorted(common_ids)]
    print(f"Paired {len(records)} samples from {root}.")
    return records


def read_split_ids(split_file: Path, split: str, split_key: Optional[str] = None) -> Optional[List[str]]:
    if split == "all":
        return None
    if not split_file.is_file():
        raise FileNotFoundError(
            f"Split metadata not found: {split_file}. Use --split-file to point to the split.json "
            "used by the model whose held-out IDs you want to reproduce, or use --split all intentionally."
        )
    payload = json.loads(split_file.read_text(encoding="utf-8"))
    if split_key:
        key = split_key
    elif split == "final_test":
        key = next((k for k in ("test_ids", "final_test_ids", "test") if k in payload), None)
    else:
        key = next((k for k in ("validation_ids", "val_ids", "validation") if k in payload), None)
    if key is None:
        raise KeyError(
            f"Cannot find the requested {split!r} ID list in {split_file}. "
            f"Available keys: {list(payload.keys())}. Set --split-key explicitly."
        )
    ids = payload.get(key)
    if not isinstance(ids, list) or not ids:
        raise ValueError(f"Split file {split_file} must contain a non-empty list under {key!r}")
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
        raise RuntimeError(
            f"{len(missing)} IDs from split={split} are missing under --test-root. "
            f"Examples: {sorted(missing)[:10]}. This would break same-test-set comparison."
        )
    if not selected:
        raise RuntimeError(f"No samples selected for split={split}")
    return selected


def load_array(path: Path, expected_shape: Tuple[int, int]) -> np.ndarray:
    arr = np.load(path, allow_pickle=False)
    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        raise ValueError(f"Expected 2-D (time,depth) array in {path}; got {getattr(arr, 'shape', None)}")
    if np.iscomplexobj(arr):
        raise ValueError(f"Expected real-valued array in {path}")
    arr = np.asarray(arr, dtype=np.float64)
    if tuple(arr.shape) != expected_shape:
        raise ValueError(f"Shape mismatch in {path}: got {arr.shape}, expected {expected_shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"NaN/Inf values found in {path}")
    return np.ascontiguousarray(arr)


def safe_sample_id(sample_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(sample_id)).strip("._") or "sample"


# -----------------------------------------------------------------------------
# The same local polarization algorithm as the single-sample decomposition.
# -----------------------------------------------------------------------------
def box_mean_reflect(a: np.ndarray, window_t: int, window_z: int) -> np.ndarray:
    pt, pz = window_t // 2, window_z // 2
    padded = np.pad(a, ((pt, pt), (pz, pz)), mode="reflect")
    integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant")
    integral = integral.cumsum(axis=0, dtype=np.float64).cumsum(axis=1, dtype=np.float64)
    total = (
        integral[window_t:, window_z:]
        - integral[:-window_t, window_z:]
        - integral[window_t:, :-window_z]
        + integral[:-window_t, :-window_z]
    )
    return total / float(window_t * window_z)


def wrap_axis_difference(angle: np.ndarray, reference: float) -> np.ndarray:
    diff = angle - reference
    return 0.5 * np.arctan2(np.sin(2.0 * diff), np.cos(2.0 * diff))


def polarization_decompose(
    vx: np.ndarray,
    vz: np.ndarray,
    window_t: int,
    window_z: int,
    p_reference_angle_deg: float,
    energy_floor_ratio: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if vx.shape != vz.shape or vx.ndim != 2:
        raise ValueError(f"Vx/Vz must have identical 2-D shapes; got {vx.shape} and {vz.shape}")
    if window_t < 3 or window_z < 3 or window_t % 2 == 0 or window_z % 2 == 0:
        raise ValueError("window-time and window-depth must be odd integers >= 3")
    if window_t > vx.shape[0] or window_z > vx.shape[1]:
        raise ValueError(f"Window {(window_t, window_z)} is larger than gather shape {vx.shape}")
    if not 0.0 <= energy_floor_ratio < 1.0:
        raise ValueError("energy-floor-ratio must be in [0, 1)")

    mx = box_mean_reflect(vx, window_t, window_z)
    mz = box_mean_reflect(vz, window_t, window_z)
    ex2 = box_mean_reflect(vx * vx, window_t, window_z)
    ez2 = box_mean_reflect(vz * vz, window_t, window_z)
    exz = box_mean_reflect(vx * vz, window_t, window_z)

    cxx = np.maximum(ex2 - mx * mx, 0.0)
    czz = np.maximum(ez2 - mz * mz, 0.0)
    cxz = exz - mx * mz
    trace = cxx + czz
    disc = np.sqrt(np.maximum((cxx - czz) ** 2 + 4.0 * cxz ** 2, 0.0))
    lam1 = np.maximum(0.5 * (trace + disc), 0.0)
    lam2 = np.maximum(0.5 * (trace - disc), 0.0)
    eps = max(float(np.max(trace)) * 1e-12, 1e-30)
    linearity = np.clip((lam1 - lam2) / (lam1 + lam2 + eps), 0.0, 1.0)

    phi1 = 0.5 * np.arctan2(2.0 * cxz, cxx - czz)
    phi2 = phi1 + 0.5 * np.pi
    incidence = math.radians(p_reference_angle_deg)
    theta_ref = 0.5 * np.pi - incidence
    d1 = wrap_axis_difference(phi1, theta_ref)
    d2 = wrap_axis_difference(phi2, theta_ref)
    delta = np.where(np.abs(d2) < np.abs(d1), d2, d1)

    positive_energy = trace[trace > 0.0]
    typical_energy = float(np.median(positive_energy)) if positive_energy.size else 0.0
    energy_floor = max(typical_energy * energy_floor_ratio, eps)
    energy_confidence = trace / (trace + energy_floor + eps)
    orientation_weight = np.clip(linearity * energy_confidence, 0.0, 1.0)
    theta_p = theta_ref + orientation_weight * delta

    epx, epz = np.cos(theta_p), np.sin(theta_p)
    esx, esz = np.sin(theta_p), -np.cos(theta_p)
    p_output = vx * epx + vz * epz
    s_output = vx * esx + vz * esz
    if not np.isfinite(p_output).all() or not np.isfinite(s_output).all():
        raise FloatingPointError("Polarization decomposition produced NaN/Inf")
    return p_output, s_output


# -----------------------------------------------------------------------------
# Pooled metrics: identical definitions to the companion FCN script.
# -----------------------------------------------------------------------------
class MetricAccumulator:
    def __init__(self) -> None:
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
        snr = None if self.sum_error2 <= 0.0 else 10.0 * math.log10(max(self.sum_target2, 1e-30) / self.sum_error2)
        psnr = None if rmse <= 0.0 or self.peak_abs_target <= 0.0 else 20.0 * math.log10(self.peak_abs_target / rmse)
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
        levels = [float(x.strip()) for x in text.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Noise levels must be comma-separated numbers") from exc
    if not levels or any(x < 0.0 for x in levels):
        raise argparse.ArgumentTypeError("Noise levels must be non-negative")
    if len(set(levels)) != len(levels):
        raise argparse.ArgumentTypeError("Noise levels must not contain duplicates")
    return levels


def noise_level_name(noise_ratio: float) -> str:
    return f"sigma_{noise_ratio:g}".replace(".", "p")


# -----------------------------------------------------------------------------
# Results, prediction saving, and plots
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
    output_dir: Path, noise_ratio: float, sample_id: str, repeat: int,
    noisy_vx: np.ndarray, noisy_vz: np.ndarray,
    pred_p: np.ndarray, pred_s: np.ndarray,
    target_div: np.ndarray, target_curl: np.ndarray,
) -> None:
    folder = output_dir / "predictions" / noise_level_name(noise_ratio) / safe_sample_id(sample_id)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / f"repeat_{repeat:02d}.npz",
        noisy_vx=noisy_vx.astype(np.float32), noisy_vz=noisy_vz.astype(np.float32),
        pred_p_like=pred_p.astype(np.float32), pred_s_like=pred_s.astype(np.float32),
        target_div=target_div.astype(np.float32), target_curl=target_curl.astype(np.float32),
    )


def plot_robustness(output_dir: Path, aggregate: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        warnings.warn(f"Matplotlib unavailable; skipping plots: {exc}")
        return
    items = list(aggregate.values())
    x_values = [item["noise_percent"] for item in items]
    panels = (("R2", "R²"), ("SNR_dB", "SNR (dB)"),
              ("PSNR_dB", "PSNR (dB)"), ("RMSE", "RMSE"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (metric, title) in zip(axes.flat, panels):
        for component in ("P", "S"):
            vals = [item["time_domain"][component].get(metric) for item in items]
            vals = [np.nan if v is None else v for v in vals]
            ax.plot(x_values, vals, marker="o", linewidth=1.7, label=component)
        ax.set_xlabel("Noise standard deviation / input RMS (%)")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend()
    fig.suptitle("Noise robustness of two-output local polarization decomposition")
    fig.tight_layout()
    fig.savefig(output_dir / "noise_robustness.png", dpi=250, bbox_inches="tight")
    fig.savefig(output_dir / "noise_robustness.pdf", bbox_inches="tight")
    plt.close(fig)


def write_aggregate_csv(path: Path, aggregate: dict) -> None:
    rows: List[dict] = []
    for item in aggregate.values():
        for component in ("P", "S"):
            row = {
                "noise_ratio": item["noise_ratio"],
                "noise_percent": item["noise_percent"],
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


# -----------------------------------------------------------------------------
# Main evaluation
# -----------------------------------------------------------------------------
def run(args: argparse.Namespace) -> None:
    test_root = args.test_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_shape = (args.time_samples, args.depth_traces)

    if args.device.lower() not in ("auto", "cpu", "cuda") and not args.device.startswith("cuda:"):
        raise ValueError("--device must be auto, cpu, cuda, or cuda:N")
    # Kept for command-line consistency with the companion model scripts.
    if args.device == "auto":
        try:
            import torch
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device_name = "cpu"
    else:
        device_name = args.device

    split_file = args.split_file.expanduser().resolve() if args.split_file else DEFAULT_SPLIT_FILE
    requested_ids = read_split_ids(split_file, args.split, args.split_key)
    records = collect_samples(test_root)
    selected = select_samples(records, requested_ids, args.split)
    if args.sample_id is not None:
        selected = [record for record in selected if record[0] == str(args.sample_id)]
        if not selected:
            raise ValueError(f"Sample ID {args.sample_id!r} was not found in selected split={args.split}")
    if args.max_samples is not None:
        selected = selected[:args.max_samples]
    if not selected:
        raise RuntimeError("No samples selected")

    # Validate algorithm configuration early.
    if args.window_time < 3 or args.window_time % 2 == 0:
        raise ValueError("--window-time must be an odd integer >=3")
    if args.window_depth < 3 or args.window_depth % 2 == 0:
        raise ValueError("--window-depth must be an odd integer >=3")
    if args.window_time > expected_shape[0] or args.window_depth > expected_shape[1]:
        raise ValueError("Polarization window cannot exceed gather dimensions")
    if not 0.0 <= args.energy_floor_ratio < 1.0:
        raise ValueError("--energy-floor-ratio must be in [0,1)")

    print(f"Device option (NumPy implementation; no GPU computation): {device_name}")
    print(f"Test root: {test_root}")
    print(f"Split file: {split_file if args.split != 'all' else '(not used; split=all)'}")
    print(f"Split: {args.split} | selected samples: {len(selected)}")
    print(f"Shape: {expected_shape} | local window: {args.window_time} x {args.window_depth}")
    print(f"P reference angle: {args.p_reference_angle_deg:.3f} deg | energy floor ratio: {args.energy_floor_ratio:g}")
    print(f"Noise levels: {args.noise_levels} | repeats for nonzero levels: {args.repeats}")
    print("Target mapping requested: P-like -> div; S-like -> curl")
    print("WARNING: P/S projection amplitudes have input-velocity units, while true div/curl have derivative units.")

    rng = np.random.default_rng(args.seed)
    aggregate: Dict[str, dict] = {}
    per_sample_rows: List[dict] = []
    started = time.time()

    for noise_ratio in args.noise_levels:
        repeats = 1 if noise_ratio == 0.0 else args.repeats
        global_acc = {"P": MetricAccumulator(), "S": MetricAccumulator()}
        clean_power_sum = {"Vx": 0.0, "Vz": 0.0}
        noise_power_sum = {"Vx": 0.0, "Vz": 0.0}
        noise_ratio_sum = {"Vx": 0.0, "Vz": 0.0}
        realization_count = 0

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
            sample_noise_ratio = {"Vx": [], "Vz": []}

            for repeat in range(repeats):
                noisy_components = []
                for name, clean in (("Vx", vx), ("Vz", vz)):
                    clean64 = clean.astype(np.float64, copy=False)
                    clean_rms = float(np.sqrt(np.mean(clean64 * clean64)))
                    sigma = float(noise_ratio * clean_rms)
                    noise = (
                        rng.normal(0.0, sigma, size=clean.shape).astype(np.float64)
                        if sigma > 0.0 else np.zeros_like(clean)
                    )
                    noisy = np.ascontiguousarray(clean + noise, dtype=np.float64)
                    noise_rms = float(np.sqrt(np.mean(noise * noise)))
                    actual_ratio = noise_rms / max(clean_rms, 1e-15)
                    clean_power = float(np.sum(clean64 * clean64))
                    noise_power = float(np.sum(noise * noise))
                    sample_noise_snr[name].append(safe_db(clean_power, noise_power))
                    sample_noise_ratio[name].append(actual_ratio)
                    clean_power_sum[name] += clean_power
                    noise_power_sum[name] += noise_power
                    noise_ratio_sum[name] += actual_ratio
                    noisy_components.append(noisy)

                realization_count += 1
                noisy_vx, noisy_vz = noisy_components
                pred_p, pred_s = polarization_decompose(
                    noisy_vx, noisy_vz,
                    window_t=args.window_time,
                    window_z=args.window_depth,
                    p_reference_angle_deg=args.p_reference_angle_deg,
                    energy_floor_ratio=args.energy_floor_ratio,
                )

                # As requested: compare scalar polarization projections against
                # the true div/curl labels. See the unit/physical-meaning warning above.
                global_acc["P"].update(pred_p, target_div)
                global_acc["S"].update(pred_s, target_curl)
                sample_acc["P"].update(pred_p, target_div)
                sample_acc["S"].update(pred_s, target_curl)

                if args.save_predictions:
                    folder = output_dir / "predictions" / noise_level_name(noise_ratio) / safe_sample_id(sample_id)
                    folder.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        folder / f"repeat_{repeat:02d}.npz",
                        noisy_vx=noisy_vx.astype(np.float32),
                        noisy_vz=noisy_vz.astype(np.float32),
                        pred_p_like=pred_p.astype(np.float32),
                        pred_s_like=pred_s.astype(np.float32),
                        target_div=target_div.astype(np.float32),
                        target_curl=target_curl.astype(np.float32),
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
                row[f"input_noise_{component}_SNR_dB"] = float(np.mean(valid_snrs)) if valid_snrs else None
                row[f"input_noise_{component}_rms_ratio"] = float(np.mean(sample_noise_ratio[component]))
            per_sample_rows.append(row)

            if sample_index == 1 or sample_index % args.log_every == 0 or sample_index == len(selected):
                p_r2 = sample_acc["P"].result().get("R2")
                s_r2 = sample_acc["S"].result().get("R2")
                print(
                    f"[{sample_index}/{len(selected)}] sample={sample_id} "
                    f"| P_R2={'NA' if p_r2 is None else f'{p_r2:.4f}'} "
                    f"| S_R2={'NA' if s_r2 is None else f'{s_r2:.4f}'}"
                )

        input_noise = {
            component: {
                "mean_realized_noise_rms_over_input_rms": noise_ratio_sum[component] / max(realization_count, 1),
                "pooled_realized_input_snr_dB": safe_db(clean_power_sum[component], noise_power_sum[component]),
            }
            for component in ("Vx", "Vz")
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
        "model": "two_output_local_polarization_decomposition",
        "description": "Local covariance PCA polarization projections from raw Vx/Vz; independent Gaussian noise added before decomposition.",
        "noise_definition": "For each gather and input component, sigma = noise_ratio * RMS(clean component).",
        "noise_levels": args.noise_levels,
        "requested_repeats": args.repeats,
        "zero_noise_repeats": 1,
        "metric_aggregation": "Pooled over all pixels, selected samples, and noise realizations at each noise level.",
        "requested_target_mapping": {"P_like": "div", "S_like": "curl"},
        "metric_warning": (
            "P-like/S-like outputs are velocity-component projection amplitudes, while true div/curl labels "
            "have spatial-derivative units. The requested numerical comparisons are not dimensionally "
            "consistent and should not be interpreted as physically valid P/S reconstruction accuracy."
        ),
        "R2_definition": "1 - SSE / sum((target - mean(target))^2), pooled over all selected pixels and repeats.",
        "SNR_definition": "10*log10(sum(target^2) / sum((prediction-target)^2)).",
        "PSNR_definition": "20*log10(max(abs(target))/pooled_RMSE), using the peak absolute target over all samples and repeats at a noise level.",
        "test_root": str(test_root),
        "split_file": str(split_file) if args.split != "all" else None,
        "split_key": args.split_key,
        "split": args.split,
        "num_samples": len(selected),
        "sample_ids": [sid for sid, _ in selected],
        "array_shape_time_depth": list(expected_shape),
        "polarization_parameters": {
            "window_time": args.window_time,
            "window_depth": args.window_depth,
            "p_reference_angle_deg": args.p_reference_angle_deg,
            "energy_floor_ratio": args.energy_floor_ratio,
        },
        "seed": args.seed,
        "aggregate": aggregate,
        "elapsed_seconds": time.time() - started,
    }

    metrics_json = output_dir / "noise_robustness_metrics.json"
    metrics_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")
    write_aggregate_csv(output_dir / "noise_robustness_metrics.csv", aggregate)
    write_csv(output_dir / "noise_robustness_per_sample.csv", per_sample_rows)
    plot_robustness(output_dir, aggregate)

    print("\n" + "=" * 76)
    print("Local polarization noise-robustness evaluation completed.")
    print("Metrics JSON:", metrics_json)
    print("Aggregate CSV:", output_dir / "noise_robustness_metrics.csv")
    print("Per-sample CSV:", output_dir / "noise_robustness_per_sample.csv")
    if args.save_predictions:
        print("Predictions:", output_dir / "predictions")
    print("Plots:", output_dir / "noise_robustness.png")
    print(f"Elapsed: {(time.time() - started) / 60.0:.1f} min")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Noise robustness test for local VSP polarization decomposition")
    parser.add_argument("--test-root", type=Path, default=DEFAULT_TEST_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--split-file", type=Path, default=None,
                        help="Defaults to the Model-432 FCN split.json. Override for Model 62 or another shared split.")
    parser.add_argument("--split-key", type=str, default=None,
                        help="Optional explicit ID-list key, e.g. test_ids, final_test_ids, or test.")
    parser.add_argument("--split", choices=("final_test", "validation", "all"), default="final_test")
    parser.add_argument("--sample-id", type=str, default=None)
    parser.add_argument("--time-samples", type=int, default=512)
    parser.add_argument("--depth-traces", type=int, default=64)
    parser.add_argument("--window-time", type=int, default=21)
    parser.add_argument("--window-depth", type=int, default=5)
    parser.add_argument("--p-reference-angle-deg", type=float, default=0.0)
    parser.add_argument("--energy-floor-ratio", type=float, default=0.01)
    parser.add_argument("--noise-levels", type=parse_noise_levels, default=parse_noise_levels("0,0.5,1.0"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--device", default="auto", help="Accepted for command-line consistency; calculation uses NumPy/CPU.")
    parser.add_argument("--save-predictions", action="store_true")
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
    if args.time_samples < 1 or args.depth_traces < 1:
        parser.error("time-samples and depth-traces must be positive")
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
