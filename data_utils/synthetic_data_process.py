
import os
import numpy as np
import cv2
from tqdm import tqdm

# ============================================================
# Global alignment parameters
# ============================================================
TARGET_SHAPE = (512, 64)    # (Number of time samples, number of depth traces)
TARGET_DT = 0.004           # Target time sampling interval: 4 ms
DEPTH_START = 1110.94       # Target starting depth: casing-noise boundary
DEPTH_END = 2370.94         # Target ending depth: 1110.94 + (64-1)*20 = 2370.94 m

# Fixed parameters of the original synthetic data
RAW_DT = 0.002              # Original time sampling interval: 2 ms
RAW_DEPTH_START = 50        # Original starting depth: 50 m
RAW_DEPTH_INTERVAL = 20     # Original depth interval: 20 m
RAW_DEPTH_NUM = 126         # Number of original depth traces
RAW_TIME_NUM = 2048         # Number of original time samples


def preprocess_vsp(raw_data_root, output_root):
    """
    Align the original synthetic VSP data in time and depth,
    and save the preprocessed time-depth domain data.
    """

    components = ["vx", "vz", "div", "curl"]
    success_count = 0

    # Precompute depth coordinates to avoid repeated calculations inside the loop
    target_depth_coords = np.linspace(DEPTH_START, DEPTH_END, TARGET_SHAPE[1])
    raw_depth_coords = RAW_DEPTH_START + np.arange(RAW_DEPTH_NUM) * RAW_DEPTH_INTERVAL

    for comp in components:
        comp_out_dir = os.path.join(output_root, comp)
        os.makedirs(comp_out_dir, exist_ok=True)

        comp_raw_dir = os.path.join(raw_data_root, comp)

        if not os.path.isdir(comp_raw_dir):
            print(f"Warning: Missing input directory {comp_raw_dir}. Skipping.")
            continue

        raw_files = [f for f in os.listdir(comp_raw_dir) if f.endswith(".npy")]

        if not raw_files:
            print(f"Warning: No .npy files found in {comp_raw_dir}. Skipping.")
            continue

        print(f"\n===== Processing {comp}: {len(raw_files)} files =====")

        for file in tqdm(raw_files, desc=f"Processing {comp}"):
            try:
                raw_path = os.path.join(comp_raw_dir, file)
                data = np.load(raw_path)

                # Validate the original data dimensions (2048 × 126)
                if data.shape != (RAW_TIME_NUM, RAW_DEPTH_NUM):
                    print(
                        f"Skipping {file}: unexpected input shape {data.shape}; "
                        f"expected {(RAW_TIME_NUM, RAW_DEPTH_NUM)}"
                    )
                    continue

                # --------------------------
                # 1. Time alignment: 2 ms → 4 ms
                # --------------------------
                target_total_time = TARGET_SHAPE[0] * TARGET_DT
                needed_raw_samples = int(np.round(target_total_time / RAW_DT))

                # Extract the first 1024 original time samples (corresponding to 2.048 s)
                if data.shape[0] >= needed_raw_samples:
                    data_time_cut = data[:needed_raw_samples, :].astype(np.float32)
                else:
                    data_time_cut = np.zeros(
                        (needed_raw_samples, data.shape[1]),
                        dtype=np.float32
                    )
                    data_time_cut[:data.shape[0], :] = data.astype(np.float32)

                # Downsample by a factor of 2: 2 ms → 4 ms
                downsample_factor = int(np.round(TARGET_DT / RAW_DT))
                data_time_down = data_time_cut[::downsample_factor, :]

                # Crop or pad to exactly 512 time samples
                if data_time_down.shape[0] > TARGET_SHAPE[0]:
                    data_time_down = data_time_down[:TARGET_SHAPE[0], :]
                elif data_time_down.shape[0] < TARGET_SHAPE[0]:
                    pad = np.zeros(
                        (TARGET_SHAPE[0] - data_time_down.shape[0],
                         data_time_down.shape[1]),
                        dtype=np.float32
                    )
                    data_time_down = np.vstack([data_time_down, pad])

                # --------------------------
                # 2. Depth alignment: interpolate to 64 traces
                # --------------------------
                data_depth_aligned = np.zeros(
                    TARGET_SHAPE,
                    dtype=np.float32
                )

                for t_idx in range(TARGET_SHAPE[0]):
                    data_depth_aligned[t_idx, :] = np.interp(
                        target_depth_coords,
                        raw_depth_coords,
                        data_time_down[t_idx, :],
                        left=0,
                        right=0
                    )

                # Apply bilinear interpolation to ensure the exact target dimensions
                data_used = cv2.resize(
                    data_depth_aligned,
                    (TARGET_SHAPE[1], TARGET_SHAPE[0]),
                    interpolation=cv2.INTER_LINEAR
                )

                if data_used.shape != TARGET_SHAPE:
                    print(
                        f"Skipping {file}: unexpected output shape "
                        f"{data_used.shape}; expected {TARGET_SHAPE}"
                    )
                    continue

                # --------------------------
                # 3. Save the preprocessed time-depth domain data
                # --------------------------
                output_path = os.path.join(comp_out_dir, file)
                np.save(output_path, data_used.astype(np.float32))

                success_count += 1

            except Exception as e:
                print(f"Failed to process {file}: {str(e)}")
                continue

    print("\n===== Preprocessing completed =====")
    print(f"Total successfully processed files: {success_count}")
    print(f"Output shape: {TARGET_SHAPE}")
    print(
        f"Time interval: {TARGET_DT * 1000:.0f} ms; "
        f"time window: 0–{TARGET_SHAPE[0] * TARGET_DT:.3f} s"
    )
    print(
        f"Depth range: {DEPTH_START:.2f}–{DEPTH_END:.2f} m; "
        f"depth interval: 20 m"
    )
    print(f"Preprocessed data saved to: {output_root}")


if __name__ == "__main__":
    RAW_DATA_DIR = "./data/train_model_62"
    OUTPUT_DIR = "./data/train_model_preprocessed_512x64"

    # Run VSP preprocessing
    preprocess_vsp(RAW_DATA_DIR, OUTPUT_DIR)

    # Verify the saved data format using the curl component as an example
    comp = "curl"
    comp_out_dir = os.path.join(OUTPUT_DIR, comp)

    if os.path.isdir(comp_out_dir):
        raw_files = [
            f for f in os.listdir(comp_out_dir)
            if f.endswith(".npy")
        ]

        if raw_files:
            test_path = os.path.join(comp_out_dir, raw_files[0])
            spatial_data = np.load(test_path)

            print("\n===== Preprocessed data format verification =====")
            print(f"Sample file: {raw_files[0]}")
            print("Data shape:", spatial_data.shape)
            print("Data dtype:", spatial_data.dtype)
            print("Value range:", spatial_data.min(), "~", spatial_data.max())
            print("Contains NaN:", np.isnan(spatial_data).any())
            print("Contains Inf:", np.isinf(spatial_data).any())
        else:
            print(f"Warning: No .npy files found in {comp_out_dir}.")
    else:
        print(f"Warning: Output directory {comp_out_dir} does not exist.")
