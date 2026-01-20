#!/usr/bin/env python3
"""
Utility to inspect .npy files in a dataset folder.

Features:
- Lists all .npy files in a directory (optionally recursive).
- Loads each file with numpy and prints shape, dtype, and simple stats.
- Heuristically pairs '*_input*.npy' with corresponding '*_label*.npy' and reports pair info.

Usage (examples):
  python read_npy_dataset.py --path "C:\\Users\\aymen\\Desktop\\rppg\\dataset\\UBFC-rPPG_SizeW72_SizeH72_ClipLength180_DataTypeRaw_DataAugNone_LabelTypeRaw_Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse_unsupervised"
  python read_npy_dataset.py --path <dir> --no-stats --recursive
"""
import argparse
import os
import sys
from typing import Dict, List, Tuple

import numpy as np


def find_npy_files(root: str, recursive: bool = False) -> List[str]:
    if not recursive:
        return [os.path.join(root, f) for f in os.listdir(root) if f.lower().endswith(".npy")]
    matches: List[str] = []
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            if f.lower().endswith(".npy"):
                matches.append(os.path.join(dirpath, f))
    return sorted(matches)


def safe_load_npy(path: str):
    try:
        return np.load(path, allow_pickle=False)
    except Exception:
        # Some npy may require pickle; try as a fallback
        try:
            return np.load(path, allow_pickle=True)
        except Exception as e:
            raise RuntimeError(f"Failed to load {path}: {e}")


def file_stats(arr: np.ndarray) -> Dict[str, str]:
    try:
        # Use nan-aware stats to be robust
        return {
            "min": f"{np.nanmin(arr):.6g}",
            "max": f"{np.nanmax(arr):.6g}",
            "mean": f"{np.nanmean(arr):.6g}",
            "std": f"{np.nanstd(arr):.6g}",
        }
    except Exception:
        return {"min": "-", "max": "-", "mean": "-", "std": "-"}


def infer_pair_key(filename: str) -> Tuple[str, str]:
    """
    Returns a tuple (key, kind) where kind is 'input' | 'label' | 'other'.
    The key is used to pair input/label (filename with the input/label token removed).
    """
    base = os.path.basename(filename)
    name, _ = os.path.splitext(base)
    if "_input" in name:
        return (name.replace("_input", ""), "input")
    if "_label" in name:
        return (name.replace("_label", ""), "label")
    return (name, "other")


def main():
    parser = argparse.ArgumentParser(description="Inspect .npy dataset files")
    parser.add_argument("--path", required=True, help="Directory containing .npy files")
    parser.add_argument("--recursive", action="store_true", help="Search subdirectories recursively")
    parser.add_argument("--no-stats", dest="stats", action="store_false", help="Skip computing min/max/mean/std")
    parser.set_defaults(stats=True)

    args = parser.parse_args()
    root = os.path.abspath(args.path)

    if not os.path.isdir(root):
        print(f"ERROR: Path is not a directory: {root}", file=sys.stderr)
        sys.exit(1)

    npy_files = find_npy_files(root, recursive=args.recursive)
    if not npy_files:
        print(f"No .npy files found in {root} (recursive={args.recursive})")
        sys.exit(0)

    print(f"Found {len(npy_files)} .npy files in {root}\n")

    # Pairing logic
    pairs: Dict[str, Dict[str, str]] = {}
    for f in npy_files:
        key, kind = infer_pair_key(f)
        if kind in ("input", "label"):
            pairs.setdefault(key, {})[kind] = f

    # Report per file
    for f in npy_files:
        try:
            arr = safe_load_npy(f)
            size_mb = os.path.getsize(f) / (1024 * 1024)
            line = f"- {os.path.basename(f)} | shape={arr.shape} dtype={arr.dtype} size={size_mb:.2f}MB"
            if args.stats and arr.size > 0 and np.issubdtype(arr.dtype, np.number):
                st = file_stats(arr)
                line += f" | min={st['min']} max={st['max']} mean={st['mean']} std={st['std']}"
            print(line)
        except Exception as e:
            print(f"- {os.path.basename(f)} | ERROR loading file: {e}")

    # Report pairs summary
    if pairs:
        print("\nDetected input/label pairs:")
        for key, mapping in sorted(pairs.items()):
            input_f = mapping.get("input")
            label_f = mapping.get("label")
            status = []
            status.append("input:OK" if input_f else "input:MISSING")
            status.append("label:OK" if label_f else "label:MISSING")
            print(f"* {key} -> {', '.join(status)}")
            # Optional: quick consistency check shapes if both present
            if input_f and label_f:
                try:
                    x = safe_load_npy(input_f)
                    y = safe_load_npy(label_f)
                    print(f"    shapes: input={x.shape}, label={y.shape}")
                except Exception as e:
                    print(f"    ERROR loading pair: {e}")


if __name__ == "__main__":
    main()
