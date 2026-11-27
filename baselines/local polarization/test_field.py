#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Apply the two-output local polarization method to preprocessed real VSP data.

The implementation follows polarization_ps_two_outputs.py: local 2x2
hodogram covariance -> principal polarization axes -> P-reference-guided axis
assignment -> scalar P-like/S-like projections.

Default inputs are the preprocessed real-field Vx/Vz arrays used by the previous
real-VSP comparison workflow. Inputs are expected to be 2-D (time, depth) NPY
arrays. No transposition, cropping, resampling, amplitude normalization, or
label-based evaluation is performed.

The outputs are approximate scalar polarization projections. They are NOT
true divergence/curl fields and are not a full 2-D/3-D Helmholtz decomposition.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


DEFAULT_VX_PATH = Path("/home/litianhao/data/real_vsp_processed/vx_processed.npy")
DEFAULT_VZ_PATH = Path("/home/litianhao/data/real_vsp_processed/vz_processed.npy")
DEFAULT_OUTPUT_DIR = Path("./real_vsp_polarization")


def load_gather(path: Path, name: str) -> np.ndarray:
    """Load a real-valued 2-D (time, depth) NPY gather without modifying axes."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{name} file does not exist: {path}")

    raw = np.load(path, allow_pickle=False)
    if not isinstance(raw, np.ndarray):
        raise ValueError(f"{name} must be a .npy array: {path}")
    raw = np.squeeze(raw)
    if raw.ndim != 2:
        raise ValueError(
            f"{name} must be 2-D after squeeze, interpreted as (time, depth); "
            f"got shape {raw.shape} from {path}"
        )
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real-valued: {path}")

    arr = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or Inf: {path}")
    if not np.any(np.abs(arr) > 0):
        raise ValueError(f"{name} is identically zero: {path}")
    return np.ascontiguousarray(arr)


def box_mean_reflect(a: np.ndarray, window_t: int, window_z: int) -> np.ndarray:
    """2-D box mean via integral image, with reflect boundary extension."""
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
    """Difference between unoriented axes modulo pi, in [-pi/2, pi/2]."""
    diff = angle - reference
    return 0.5 * np.arctan2(np.sin(2.0 * diff), np.cos(2.0 * diff))


def polarization_decompose(
    vx: np.ndarray,
    vz: np.ndarray,
    window_t: int = 21,
    window_z: int = 5,
    p_reference_angle_deg: float = 0.0,
    energy_floor_ratio: float = 0.01,
) -> dict:
    """Return P-like/S-like scalar projections and local polarization attributes.

    p_reference_angle_deg is measured from vertical toward +Vx. A value of
    zero therefore represents a near-vertical P-polarization prior.
    """
    if vx.shape != vz.shape or vx.ndim != 2:
        raise ValueError(f"Vx/Vz must have identical 2-D shapes; got {vx.shape} and {vz.shape}")
    if window_t < 3 or window_z < 3 or window_t % 2 == 0 or window_z % 2 == 0:
        raise ValueError("window-time and window-depth must be odd integers >= 3")
    if window_t > vx.shape[0] or window_z > vx.shape[1]:
        raise ValueError(f"Window {(window_t, window_z)} is larger than gather shape {vx.shape}")
    if not 0.0 <= energy_floor_ratio < 1.0:
        raise ValueError("energy-floor-ratio must be in [0, 1)")

    # Local covariance of the two-component particle-motion vector.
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

    # Principal covariance axis: angle from +Vx toward +Vz.
    phi1 = 0.5 * np.arctan2(2.0 * cxz, cxx - czz)
    phi2 = phi1 + 0.5 * np.pi

    # P reference angle is measured from vertical toward +Vx.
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

    # Local orthonormal P/S axes.
    epx, epz = np.cos(theta_p), np.sin(theta_p)
    esx, esz = np.sin(theta_p), -np.cos(theta_p)

    # Exactly two scalar outputs, as in polarization_ps_two_outputs.py.
    p_output = vx * epx + vz * epz
    s_output = vx * esx + vz * esz

    # Numerical consistency check: the orthogonal projections reconstruct [Vx,Vz].
    rec_vx = p_output * epx + s_output * esx
    rec_vz = p_output * epz + s_output * esz
    input_energy = float(np.sum(vx * vx + vz * vz))
    error_energy = float(np.sum((rec_vx - vx) ** 2 + (rec_vz - vz) ** 2))
    reconstruction_error = math.sqrt(error_energy / max(input_energy, 1e-30))
    total_energy = max(input_energy, 1e-30)

    p_angle = (np.rad2deg(0.5 * np.pi - theta_p) + 90.0) % 180.0 - 90.0
    return {
        "P": p_output,
        "S": s_output,
        "p_angle_from_vertical_deg": p_angle,
        "linearity": linearity,
        "local_energy": trace,
        "mean_linearity": float(np.mean(linearity)),
        "median_linearity": float(np.median(linearity)),
        "mean_orientation_weight": float(np.mean(orientation_weight)),
        "P_energy_fraction": float(np.sum(p_output ** 2) / total_energy),
        "S_energy_fraction": float(np.sum(s_output ** 2) / total_energy),
        "reconstruction_relative_error": reconstruction_error,
    }


def save_input_output_figure(
    output_path: Path,
    vx: np.ndarray,
    vz: np.ndarray,
    p_output: np.ndarray,
    s_output: np.ndarray,
    dt: float,
    dz: float,
    depth_origin: float,
    display_percentile: float,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arrays = (vx, vz, p_output, s_output)
    titles = ("Input Vx", "Input Vz", "P-like projection", "S-like projection")
    all_abs = np.concatenate([np.abs(a).ravel() for a in arrays])
    limit = float(np.percentile(all_abs, display_percentile))
    if not np.isfinite(limit) or limit < 1e-20:
        limit = max(float(np.max(all_abs)), 1e-20)

    nt, nz = vx.shape
    extent = [depth_origin, depth_origin + (nz - 1) * dz, (nt - 1) * dt, 0.0]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for ax, title, data in zip(axes.flat, titles, arrays):
        im = ax.imshow(
            data, cmap="seismic", vmin=-limit, vmax=limit,
            extent=extent, aspect="auto", interpolation="nearest",
        )
        ax.set_title(title)
        ax.set_xlabel("Depth (m)")
        ax.set_ylabel("Time (s)")
        fig.colorbar(im, ax=ax, shrink=0.88, label="Amplitude")
    fig.suptitle("Real VSP: local polarization decomposition")
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_diagnostic_figure(
    output_path: Path,
    result: dict,
    dt: float,
    dz: float,
    depth_origin: float,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    angle = np.asarray(result["p_angle_from_vertical_deg"])
    linearity = np.asarray(result["linearity"])
    local_energy = np.asarray(result["local_energy"])
    nt, nz = angle.shape
    extent = [depth_origin, depth_origin + (nz - 1) * dz, (nt - 1) * dt, 0.0]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    im0 = axes[0].imshow(angle, cmap="twilight", vmin=-90, vmax=90,
                         extent=extent, aspect="auto", interpolation="nearest")
    axes[0].set_title("Estimated P-axis angle from vertical (deg)")
    fig.colorbar(im0, ax=axes[0], shrink=0.85)

    im1 = axes[1].imshow(linearity, cmap="viridis", vmin=0, vmax=1,
                         extent=extent, aspect="auto", interpolation="nearest")
    axes[1].set_title("Local polarization linearity")
    fig.colorbar(im1, ax=axes[1], shrink=0.85)

    im2 = axes[2].imshow(np.log10(np.maximum(local_energy, 1e-30)), cmap="magma",
                         extent=extent, aspect="auto", interpolation="nearest")
    axes[2].set_title("log10(local vector energy)")
    fig.colorbar(im2, ax=axes[2], shrink=0.85)

    for ax in axes:
        ax.set_xlabel("Depth (m)")
        ax.set_ylabel("Time (s)")
    fig.suptitle("Real VSP polarization diagnostics")
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Separate preprocessed real VSP Vx/Vz into P-like and S-like polarization projections."
    )
    parser.add_argument("--vx-path", type=Path, default=DEFAULT_VX_PATH,
                        help="Preprocessed real Vx .npy file.")
    parser.add_argument("--vz-path", type=Path, default=DEFAULT_VZ_PATH,
                        help="Preprocessed real Vz .npy file.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--window-time", type=int, default=21)
    parser.add_argument("--window-depth", type=int, default=5)
    parser.add_argument("--p-reference-angle-deg", type=float, default=0.0,
                        help="P reference angle from vertical toward +Vx; 0 means vertical incidence prior.")
    parser.add_argument("--energy-floor-ratio", type=float, default=0.01)
    parser.add_argument("--expected-time-samples", type=int, default=0,
                        help="Optional shape check; 0 disables it (default).")
    parser.add_argument("--expected-depth-traces", type=int, default=0,
                        help="Optional shape check; 0 disables it (default).")
    parser.add_argument("--dt", type=float, default=0.004)
    parser.add_argument("--dz", type=float, default=20.0)
    parser.add_argument("--depth-origin", type=float, default=1110.94)
    parser.add_argument("--display-percentile", type=float, default=99.0)
    parser.add_argument("--no-figures", action="store_true",
                        help="Skip PNG figures; arrays and JSON diagnostics are still saved.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.expected_time_samples < 0 or args.expected_depth_traces < 0:
        parser.error("Expected dimensions must be zero (disabled) or positive.")
    if (args.expected_time_samples == 0) != (args.expected_depth_traces == 0):
        parser.error("Set both expected dimensions, or leave both at zero.")
    if args.dt <= 0 or args.dz <= 0:
        parser.error("dt and dz must be positive.")
    if not 50.0 <= args.display_percentile <= 100.0:
        parser.error("display-percentile must be between 50 and 100.")

    vx_path = args.vx_path.expanduser().resolve()
    vz_path = args.vz_path.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    vx = load_gather(vx_path, "Real Vx")
    vz = load_gather(vz_path, "Real Vz")
    if vx.shape != vz.shape:
        raise ValueError(f"Vx/Vz shape mismatch: Vx={vx.shape}, Vz={vz.shape}")

    if args.expected_time_samples:
        expected = (args.expected_time_samples, args.expected_depth_traces)
        if tuple(vx.shape) != expected:
            raise ValueError(f"Input shape is {vx.shape}, but requested expected shape is {expected}")

    result = polarization_decompose(
        vx, vz,
        window_t=args.window_time,
        window_z=args.window_depth,
        p_reference_angle_deg=args.p_reference_angle_deg,
        energy_floor_ratio=args.energy_floor_ratio,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    p_path = output_dir / "real_vsp_polarization_P_like.npy"
    s_path = output_dir / "real_vsp_polarization_S_like.npy"
    np.save(p_path, np.asarray(result["P"], dtype=np.float32))
    np.save(s_path, np.asarray(result["S"], dtype=np.float32))

    npz_path = output_dir / "real_vsp_polarization_bundle.npz"
    np.savez_compressed(
        npz_path,
        input_vx=np.asarray(vx, dtype=np.float32),
        input_vz=np.asarray(vz, dtype=np.float32),
        P_like=np.asarray(result["P"], dtype=np.float32),
        S_like=np.asarray(result["S"], dtype=np.float32),
        p_angle_from_vertical_deg=np.asarray(result["p_angle_from_vertical_deg"], dtype=np.float32),
        linearity=np.asarray(result["linearity"], dtype=np.float32),
        local_energy=np.asarray(result["local_energy"], dtype=np.float32),
    )

    summary = {
        "method": "local 2-component hodogram covariance / PCA polarization projection",
        "input_vx_path": str(vx_path),
        "input_vz_path": str(vz_path),
        "input_shape_time_depth": list(vx.shape),
        "window_time": int(args.window_time),
        "window_depth": int(args.window_depth),
        "p_reference_angle_deg_from_vertical_toward_positive_vx": float(args.p_reference_angle_deg),
        "energy_floor_ratio": float(args.energy_floor_ratio),
        "dt_s_for_figure": float(args.dt),
        "dz_m_for_figure": float(args.dz),
        "depth_origin_m_for_figure": float(args.depth_origin),
        "mean_linearity": result["mean_linearity"],
        "median_linearity": result["median_linearity"],
        "mean_orientation_weight": result["mean_orientation_weight"],
        "P_energy_fraction": result["P_energy_fraction"],
        "S_energy_fraction": result["S_energy_fraction"],
        "vector_reconstruction_relative_error": result["reconstruction_relative_error"],
        "outputs": {
            "P_like_npy": str(p_path),
            "S_like_npy": str(s_path),
            "bundle_npz": str(npz_path),
        },
        "interpretation_and_limitations": [
            "P-like and S-like are scalar local polarization projections, not true divergence/curl fields.",
            "The method is an approximate two-component P-SV separator, not a full 2-D/3-D Helmholtz decomposition.",
            "The P/S assignment depends on the specified reference-angle prior; default 0 degrees assumes near-vertical incidence.",
            "Vx should represent the source-receiver radial horizontal component and Vz the vertical component.",
            "Field reference P/S labels are unavailable; no ground-truth accuracy metrics are calculated.",
            "The vector reconstruction error checks only orthogonal-projection consistency, not physical P/S separation accuracy.",
        ],
    }
    summary_path = output_dir / "real_vsp_polarization_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.no_figures:
        save_input_output_figure(
            output_dir / "real_vsp_polarization_2x2.png",
            vx, vz, result["P"], result["S"],
            args.dt, args.dz, args.depth_origin, args.display_percentile,
        )
        save_diagnostic_figure(
            output_dir / "real_vsp_polarization_diagnostics.png",
            result, args.dt, args.dz, args.depth_origin,
        )

    print("=" * 76)
    print("Real VSP local polarization decomposition completed")
    print("=" * 76)
    print(f"Vx: {vx_path}")
    print(f"Vz: {vz_path}")
    print(f"Input shape (time, depth): {vx.shape}")
    print(f"Window: {args.window_time} x {args.window_depth}")
    print(f"P reference angle from vertical toward +Vx: {args.p_reference_angle_deg:.2f} deg")
    print(f"P-like energy fraction: {result['P_energy_fraction']:.6f}")
    print(f"S-like energy fraction: {result['S_energy_fraction']:.6f}")
    print(f"Mean local linearity: {result['mean_linearity']:.6f}")
    print(f"Mean orientation weight: {result['mean_orientation_weight']:.6f}")
    print(f"Vector reconstruction relative error: {result['reconstruction_relative_error']:.3e}")
    print(f"P-like array: {p_path}")
    print(f"S-like array: {s_path}")
    print(f"NPZ bundle: {npz_path}")
    print(f"Summary JSON: {summary_path}")
    if not args.no_figures:
        print(f"2x2 figure: {output_dir / 'real_vsp_polarization_2x2.png'}")
        print(f"Diagnostics: {output_dir / 'real_vsp_polarization_diagnostics.png'}")
    print("Note: P-like/S-like outputs are not div/curl and are not field-label accuracy estimates.")


if __name__ == "__main__":
    main()
