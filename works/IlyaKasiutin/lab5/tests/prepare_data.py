#!/usr/bin/env python3
"""Режет официальный train.bin CIFAR-100 на fit/val и пишет маленькую подвыборку."""

import argparse
from pathlib import Path

import numpy as np

RECORD = 3074


def read_records(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size == 0 or raw.size % RECORD != 0:
        raise SystemExit(f"плохой CIFAR файл: {path}")
    return raw.reshape(-1, RECORD)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--val", type=int, default=5000)
    parser.add_argument("--overfit", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    records = read_records(Path(args.train))
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(records.shape[0])
    val_n = args.val
    if val_n < 1 or val_n >= records.shape[0]:
        raise SystemExit("неверный размер validation")
    val = records[order[:val_n]]
    fit = records[order[val_n:]]
    overfit = fit[: args.overfit]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fit.tofile(out / "fit.bin")
    val.tofile(out / "val.bin")
    overfit.tofile(out / "overfit.bin")
    print(f"fit {fit.shape[0]} val {val.shape[0]} overfit {overfit.shape[0]}")


if __name__ == "__main__":
    main()
