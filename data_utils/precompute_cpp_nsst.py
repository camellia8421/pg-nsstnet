#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline preprocessing with the repository's compiled C++ NSST.

For every matched VSP sample, decompose vx, vz, div, and curl into
13 float32 subbands (1 lowpass + 4 mid directions + 8 high directions).

Cache layout per sample:
    x_raw:   [2, H, W]       (vx, vz)
    y_raw:   [2, H, W]       (div/P, curl/S)
    x_coeff: [26, H, W]      (vx[0:13], vz[0:13])
    y_coeff: [2, 13, H, W]   (div/P, curl/S)

The C++ executable must be built with Config.h configured as:
    dcompSize = 2, dcomp = {2, 3}, dsize = {32, 16}
"""

import argparse
import csv
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np


H_DEFAULT = 512
W_DEFAULT = 64
EXPECTED_SUBBANDS = 13


def natural_key(value):
    return [int(x) if x.isdigit() else x.lower()
            for x in re.split(r"(\d+)", str(value))]


def index_files(folder: Path, prefix: str):
    result = {}
    for path in folder.glob(f"{prefix}_*.npy"):
        sample_id = path.stem[len(prefix) + 1:]
        result[sample_id] = path
    return result


def load_array(path: Path, shape):
    arr = np.asarray(np.load(path), dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.shape != tuple(shape):
        raise ValueError(
            f"{path} has shape {arr.shape}; expected {tuple(shape)}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"NaN/Inf found in {path}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def read_coefficients(manifest_path: Path, expected_shape):
    with manifest_path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))

    rows.sort(key=lambda r: (int(r["scale"]), int(r["direction"])))
    if len(rows) != EXPECTED_SUBBANDS:
        raise RuntimeError(
            f"Expected {EXPECTED_SUBBANDS} subbands in {manifest_path}, "
            f"found {len(rows)}. Check Config.h / rebuild NSST."
        )

    coeffs = []
    for row in rows:
        h = int(row["height"])
        w = int(row["width"])
        if (h, w) != tuple(expected_shape):
            raise RuntimeError(
                f"Unexpected subband shape {(h, w)} in {row['filename']}; "
                f"expected {tuple(expected_shape)}"
            )

        path = Path(row["filename"])
        if not path.is_absolute():
            path = manifest_path.parent / path
        data = np.fromfile(path, dtype=np.float32)
        if data.size != h * w:
            raise RuntimeError(
                f"Incorrect coefficient file size: {path}; "
                f"got {data.size}, expected {h*w}"
            )
        coeffs.append(data.reshape(h, w))

    return np.stack(coeffs, axis=0).astype(np.float32, copy=False)


def transform_one(nsst_exe: Path, arr: np.ndarray, work_dir: Path,
                  name: str, shape, quiet=True):
    raw_path = work_dir / f"{name}_input.raw"
    prefix = work_dir / name
    arr.tofile(raw_path)

    cmd = [
        str(nsst_exe), str(raw_path), str(shape[0]), str(shape[1]), str(prefix)
    ]
    completed = subprocess.run(
        cmd,
        check=False,
        text=True,
        stdout=subprocess.DEVNULL if quiet else None,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"C++ NSST failed for {name}.\nCommand: {' '.join(cmd)}\n"
            f"stderr:\n{completed.stderr}"
        )

    manifest = Path(str(prefix) + "_manifest.csv")
    if not manifest.is_file():
        raise FileNotFoundError(
            f"NSST did not create manifest: {manifest}. "
            "Check that the current main.cpp exports subbands."
        )

    return read_coefficients(manifest, shape)


def main():
    parser = argparse.ArgumentParser(
        description="Precompute 13-band C++ NSST caches for VSP P/S training."
    )
    parser.add_argument("--root", required=True,
                        help="Dataset root containing vx/vz/div/curl folders")
    parser.add_argument("--cache-dir", required=True,
                        help="Output folder for cached .npz samples")
    parser.add_argument("--nsst-exe", required=True,
                        help="Path to compiled build/NSST executable")
    parser.add_argument("--height", type=int, default=H_DEFAULT)
    parser.add_argument("--width", type=int, default=W_DEFAULT)
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Optional limit for a quick test; 0 means all")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose-cpp", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    nsst_exe = Path(args.nsst_exe).expanduser().resolve()
    shape = (args.height, args.width)

    if not nsst_exe.is_file():
        raise FileNotFoundError(f"NSST executable not found: {nsst_exe}")
    if not os.access(nsst_exe, os.X_OK):
        raise PermissionError(f"NSST executable is not executable: {nsst_exe}")

    folders = {key: root / key for key in ("vx", "vz", "div", "curl")}
    for key, folder in folders.items():
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing {key} folder: {folder}")

    maps = {
        "vx": index_files(folders["vx"], "vx"),
        "vz": index_files(folders["vz"], "vz"),
        "div": index_files(folders["div"], "div"),
        "curl": index_files(folders["curl"], "curl"),
    }
    common_ids = sorted(set.intersection(*(set(m.keys()) for m in maps.values())),
                        key=natural_key)
    if args.max_samples > 0:
        common_ids = common_ids[:args.max_samples]
    if not common_ids:
        raise RuntimeError(f"No matched vx/vz/div/curl samples under {root}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Root] {root}")
    print(f"[Cache] {cache_dir}")
    print(f"[NSST] {nsst_exe}")
    print(f"[Samples] {len(common_ids)}; shape={shape}; subbands={EXPECTED_SUBBANDS}")

    for i, sample_id in enumerate(common_ids, 1):
        cache_path = cache_dir / f"sample_{sample_id}.npz"
        if cache_path.exists() and not args.overwrite:
            print(f"[{i}/{len(common_ids)}] skip existing {cache_path.name}")
            continue

        vx = load_array(maps["vx"][sample_id], shape)
        vz = load_array(maps["vz"][sample_id], shape)
        p = load_array(maps["div"][sample_id], shape)
        s = load_array(maps["curl"][sample_id], shape)

        # One temporary workspace per sample; no intermediate raw files remain.
        with tempfile.TemporaryDirectory(prefix=f"cpp_nsst_{sample_id}_") as tmp:
            work_dir = Path(tmp)
            vx_c = transform_one(nsst_exe, vx, work_dir, "vx", shape,
                                 quiet=not args.verbose_cpp)
            vz_c = transform_one(nsst_exe, vz, work_dir, "vz", shape,
                                 quiet=not args.verbose_cpp)
            p_c = transform_one(nsst_exe, p, work_dir, "div", shape,
                                quiet=not args.verbose_cpp)
            s_c = transform_one(nsst_exe, s, work_dir, "curl", shape,
                                quiet=not args.verbose_cpp)

        x_coeff = np.concatenate([vx_c, vz_c], axis=0)  # [26,H,W]
        y_coeff = np.stack([p_c, s_c], axis=0)          # [2,13,H,W]
        x_raw = np.stack([vx, vz], axis=0)              # [2,H,W]
        y_raw = np.stack([p, s], axis=0)                # [2,H,W]

        np.savez_compressed(
            cache_path,
            sample_id=np.asarray(str(sample_id)),
            x_raw=x_raw,
            x_coeff=x_coeff,
            y_raw=y_raw,
            y_coeff=y_coeff,
        )
        print(
            f"[{i}/{len(common_ids)}] cached {cache_path.name} "
            f"x_coeff={x_coeff.shape}, y_coeff={y_coeff.shape}"
        )

    meta = {
        "source_root": str(root),
        "shape": list(shape),
        "subbands": EXPECTED_SUBBANDS,
        "group_sizes": [1, 4, 8],
        "directions_per_scale": [4, 8],
        "sample_ids": common_ids,
    }
    import json
    with (cache_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("\nPreprocessing completed.")
    print(f"Cache directory: {cache_dir}")


if __name__ == "__main__":
    main()
