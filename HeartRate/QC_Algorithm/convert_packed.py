# -*- coding: utf-8 -*-
"""Convert direct-pull .dat/.bin files to standard intermediate CSV.

Output CSV columns:
    time       epoch milliseconds
    time_s     seconds relative to the first sample
    green      raw PPG
    accX/Y/Z   raw ACC
    source_format  dat / bin / csv

The output can be fed directly to run_qc.py --root <csv_dir>.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qc_core import _parse_bin_file, _parse_dat_file  # noqa: E402

RAW_SUFFIXES = (".txt.dat", ".txt.bin", ".dat", ".bin")


def raw_key(path: Path) -> str:
    name = path.name
    low = name.lower()
    for suffix in RAW_SUFFIXES:
        if low.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def safe_name(name: str) -> str:
    text = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", str(name))
    text = re.sub(r"\s+", "_", text.strip())
    return text.strip("._")[:160] or "record"


def choose_pairs(directory: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for p in sorted(directory.iterdir(), key=lambda x: x.name):
        if not p.is_file():
            continue
        low = p.name.lower()
        if not low.endswith(RAW_SUFFIXES):
            continue
        if p.name.startswith("心率结果_"):
            continue
        groups.setdefault(raw_key(p), []).append(p)
    return groups


def convert_one(path: Path) -> tuple[pd.DataFrame, str]:
    suffix = path.suffix.lower()
    if suffix == ".dat":
        df = _parse_dat_file(str(path))
        fmt = "dat"
    elif suffix == ".bin":
        df = _parse_bin_file(str(path))
        fmt = "bin"
    else:
        raise ValueError(f"Unsupported input: {path}")
    t = pd.to_numeric(df["time"], errors="coerce").to_numpy(dtype="float64")
    df = df.copy()
    df["time"] = t.astype("int64")
    df["time_s"] = (t - t[0]) / 1000.0
    df["source_format"] = fmt
    cols = ["time", "time_s", "green", "accX", "accY", "accZ", "source_format"]
    return df[cols], fmt


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert .dat/.bin to intermediate CSV")
    ap.add_argument("--root", type=Path, required=True,
                    help="包含 .dat/.bin 的目录，或单个 .dat/.bin 文件")
    ap.add_argument("--out", type=Path, default=None,
                    help="输出目录；默认 <root>_csv")
    ap.add_argument("--overwrite", action="store_true",
                    help="覆盖已存在的 CSV")
    args = ap.parse_args()

    root = args.root
    if not root.exists():
        raise SystemExit(f"Input not found: {root}")
    out_root = args.out or root.with_name(root.name + "_csv")
    out_root.mkdir(parents=True, exist_ok=True)

    converted = 0
    if root.is_file():
        df, fmt = convert_one(root)
        dst = out_root / (safe_name(raw_key(root)) + ".csv")
        if dst.exists() and not args.overwrite:
            raise SystemExit(f"Output exists (use --overwrite): {dst}")
        df.to_csv(dst, index=False, encoding="utf-8-sig")
        print(f"{root.name} -> {dst}  rows={len(df)} format={fmt}")
        return 0

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        d = Path(dirpath)
        groups = choose_pairs(d)
        if not groups:
            continue
        rel = d.relative_to(root)
        target_dir = out_root / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for key in sorted(groups, key=lambda x: x.lower()):
            paths = groups[key]
            chosen = next((p for p in paths if p.suffix.lower() == ".dat"), None)
            if chosen is None:
                chosen = next((p for p in paths if p.suffix.lower() == ".bin"), None)
            if chosen is None:
                continue
            dst = target_dir / (safe_name(key) + ".csv")
            if dst.exists() and not args.overwrite:
                print(f"[SKIP] exists: {dst}")
                continue
            df, fmt = convert_one(chosen)
            df.to_csv(dst, index=False, encoding="utf-8-sig")
            converted += 1
            print(f"{chosen.name} -> {dst}  rows={len(df)} format={fmt}")

    print(f"\nConverted {converted} file(s) to {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
