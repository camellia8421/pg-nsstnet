
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt


# ============================================================
# Configuration
# ============================================================

N_TIME = 512
N_DEPTH = 64

DT = 0.004
LOWPASS_CUTOFF = 120

# Spherical divergence compensation
APPLY_SPHERICAL = True
T0 = 0.02
SPHERE_POW = 0.75
MAX_TIME_GAIN = 8.0

# Slanted first-arrival truncation
CUT_T_SHALLOW = 130
CUT_T_DEEP = 190
TAPER_LENGTH = 20

# Input data paths
VZ_NPY_PATH = Path("./vz_shifted_512x64.npy")
VX_NPY_PATH = Path("./vx_shifted_512x64.npy")

# Output directory
OUTPUT_DIR = Path("./data/real_vsp_processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Preprocessing Functions
# ============================================================

def normalize_global(arr):
    """Normalize an array to [-1, 1] for visualization only."""
    amp = np.max(np.abs(arr))

    if amp < 1e-9:
        return arr

    return arr / amp


def spherical_amplitude_correct(
    data,
    dt,
    t0=0.02,
    gain_pow=1.0,
    max_gain=8.0
):
    """
    Apply spherical divergence compensation with gain clipping.

    Parameters
    ----------
    data : ndarray
        Input time-depth gather.
    dt : float
        Temporal sampling interval in seconds.
    t0 : float
        Minimum effective time for gain calculation.
    gain_pow : float
        Exponent controlling the time-dependent gain.
    max_gain : float
        Maximum allowable gain.

    Returns
    -------
    ndarray
        Amplitude-compensated gather.
    """
    nt, nd = data.shape

    t_vec = np.arange(nt) * dt
    t_safe = np.maximum(t_vec, t0)

    gain = t_safe ** gain_pow
    gain = np.clip(gain, None, max_gain)
    gain = gain[:, np.newaxis]

    return data * gain


def trace_balance(arr):
    """Normalize each receiver trace independently by its peak amplitude."""
    nt, nd = arr.shape

    out = np.zeros_like(arr, dtype=np.float32)

    for ich in range(nd):
        trace = arr[:, ich]
        max_amp = np.max(np.abs(trace))

        if max_amp > 1e-9:
            out[:, ich] = trace / max_amp
        else:
            out[:, ich] = trace

    return out


def time_lowpass(arr, dt, cutoff):
    """Apply a fourth-order low-pass Butterworth filter along the time axis."""
    fs = 1.0 / dt

    b, a = butter(
        4,
        cutoff,
        fs=fs,
        btype="lowpass"
    )

    return filtfilt(b, a, arr, axis=0)


def apply_slanted_cut(vz, vx):
    """
    Apply slanted first-arrival truncation with cosine tapering.

    The cutoff time varies linearly from the shallowest to the
    deepest receiver trace.
    """
    nt, nd = vz.shape

    cut_times = np.linspace(
        CUT_T_SHALLOW,
        CUT_T_DEEP,
        num=nd,
        dtype=int
    )

    for ich in range(nd):
        t_cut = cut_times[ich]

        taper = np.ones(nt, dtype=np.float32)

        # Zero out samples before the cutoff time
        taper[:t_cut] = 0.0

        # Apply a cosine taper after the cutoff time
        ramp_end = min(t_cut + TAPER_LENGTH, nt)
        n_ramp = ramp_end - t_cut

        if n_ramp > 0:
            taper[t_cut:ramp_end] = (
                np.cos(np.linspace(np.pi, 0, n_ramp)) * 0.5 + 0.5
            )

        vz[:, ich] *= taper
        vx[:, ich] *= taper

    return vz, vx, cut_times


# ============================================================
# Main Preprocessing Pipeline
# ============================================================

def main():

    # --------------------------------------------------------
    # Load input data
    # --------------------------------------------------------
    if not VZ_NPY_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {VZ_NPY_PATH}")

    if not VX_NPY_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {VX_NPY_PATH}")

    vz = np.load(VZ_NPY_PATH)
    vx = np.load(VX_NPY_PATH)

    print(f"Input VZ shape: {vz.shape}")
    print(f"Input VX shape: {vx.shape}")

    assert vz.shape == (N_TIME, N_DEPTH), (
        f"Unexpected VZ shape: {vz.shape}"
    )

    assert vx.shape == (N_TIME, N_DEPTH), (
        f"Unexpected VX shape: {vx.shape}"
    )

    # --------------------------------------------------------
    # Step 1: Spherical divergence compensation
    # --------------------------------------------------------
    if APPLY_SPHERICAL:

        vz_gain = spherical_amplitude_correct(
            vz,
            dt=DT,
            t0=T0,
            gain_pow=SPHERE_POW,
            max_gain=MAX_TIME_GAIN
        )

        vx_gain = spherical_amplitude_correct(
            vx,
            dt=DT,
            t0=T0,
            gain_pow=SPHERE_POW,
            max_gain=MAX_TIME_GAIN
        )

        print(
            f"Spherical compensation enabled: "
            f"power={SPHERE_POW}, max_gain={MAX_TIME_GAIN}"
        )

    else:
        vz_gain = vz.copy()
        vx_gain = vx.copy()

        print("Spherical compensation disabled.")

    # --------------------------------------------------------
    # Step 2: Temporal low-pass filtering
    # --------------------------------------------------------
    vz_lp = time_lowpass(
        vz_gain,
        dt=DT,
        cutoff=LOWPASS_CUTOFF
    )

    vx_lp = time_lowpass(
        vx_gain,
        dt=DT,
        cutoff=LOWPASS_CUTOFF
    )

    print(
        f"Low-pass filtering completed: "
        f"cutoff={LOWPASS_CUTOFF} Hz"
    )

    # --------------------------------------------------------
    # Step 3: Trace-wise amplitude normalization
    # --------------------------------------------------------
    vz_processed = trace_balance(vz_lp)
    vx_processed = trace_balance(vx_lp)

    print("Trace-wise amplitude normalization completed.")

    # --------------------------------------------------------
    # Step 4: Slanted first-arrival truncation
    # --------------------------------------------------------
    vz_processed, vx_processed, cut_times = apply_slanted_cut(
        vz_processed,
        vx_processed
    )

    print("Slanted first-arrival truncation completed.")
    print(
        f"Cutoff time indices: "
        f"{cut_times.min()} - {cut_times.max()}"
    )
    print(
        f"Shallow trace cutoff: {CUT_T_SHALLOW}, "
        f"deep trace cutoff: {CUT_T_DEEP}"
    )
    print(f"Cosine taper length: {TAPER_LENGTH} samples")

    # --------------------------------------------------------
    # Step 5: Save final preprocessed data
    # --------------------------------------------------------
    vz_output = OUTPUT_DIR / "vz_processed.npy"
    vx_output = OUTPUT_DIR / "vx_processed.npy"

    np.save(vz_output, vz_processed)
    np.save(vx_output, vx_processed)

    print("\nFinal preprocessed data saved:")
    print(f"VZ: {vz_output}")
    print(f"VX: {vx_output}")

    # --------------------------------------------------------
    # Step 6: Visualize preprocessing results
    # --------------------------------------------------------
    vz_norm = normalize_global(vz_processed)
    vx_norm = normalize_global(vx_processed)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    im0 = axes[0].imshow(
        vz_norm,
        cmap="seismic",
        vmin=-1,
        vmax=1,
        aspect="auto",
        origin="upper"
    )

    axes[0].set_title("Processed VZ")
    axes[0].set_xlabel("Receiver index")
    axes[0].set_ylabel("Time index")

    axes[0].plot(
        np.arange(N_DEPTH),
        cut_times,
        "r-",
        linewidth=1.5
    )

    fig.colorbar(im0, ax=axes[0], shrink=0.8)

    im1 = axes[1].imshow(
        vx_norm,
        cmap="seismic",
        vmin=-1,
        vmax=1,
        aspect="auto",
        origin="upper"
    )

    axes[1].set_title("Processed VX")
    axes[1].set_xlabel("Receiver index")
    axes[1].set_ylabel("Time index")

    axes[1].plot(
        np.arange(N_DEPTH),
        cut_times,
        "r-",
        linewidth=1.5
    )

    fig.colorbar(im1, ax=axes[1], shrink=0.8)

    fig.tight_layout()

    figure_path = OUTPUT_DIR / "preprocessed_vz_vx.png"

    fig.savefig(
        figure_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    print(f"Preprocessing figure saved: {figure_path}")

    # --------------------------------------------------------
    # Step 7: Verify saved outputs
    # --------------------------------------------------------
    test_vz = np.load(vz_output)
    test_vx = np.load(vx_output)

    assert test_vz.shape == (N_TIME, N_DEPTH)
    assert test_vx.shape == (N_TIME, N_DEPTH)

    assert np.all(np.isfinite(test_vz))
    assert np.all(np.isfinite(test_vx))

    print("\n========== Output Verification ==========")
    print(f"VZ shape: {test_vz.shape}")
    print(f"VX shape: {test_vx.shape}")
    print(f"VZ dtype: {test_vz.dtype}")
    print(f"VX dtype: {test_vx.dtype}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("Preprocessing completed successfully.")


if __name__ == "__main__":
    main()
