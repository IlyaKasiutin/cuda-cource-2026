#!/usr/bin/env python3
"""Синтетический CIFAR-100: у каждого класса свой цвет и яркая полоса."""

import argparse
from pathlib import Path

import numpy as np


def write_set(path: Path, n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    labels = np.arange(n, dtype=np.int32) % 100
    rng.shuffle(labels)
    records = np.zeros((n, 3074), dtype=np.uint8)
    records[:, 1] = labels.astype(np.uint8)
    records[:, 0] = (labels // 5).astype(np.uint8)
    for i, label in enumerate(labels):
        image = rng.integers(0, 25, size=(3, 32, 32), dtype=np.uint8)
        channel = int(label) % 3
        image[channel] = np.uint8(140 + (int(label) % 80))
        row = int(label) % 32
        image[:, row, :] = 255
        records[i, 2:] = image.reshape(-1)
    path.write_bytes(records.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--train", type=int, default=400)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_set(out / "synth_train.bin", args.train, args.seed)
    write_set(out / "synth_test.bin", args.test, args.seed + 1)


if __name__ == "__main__":
    main()
