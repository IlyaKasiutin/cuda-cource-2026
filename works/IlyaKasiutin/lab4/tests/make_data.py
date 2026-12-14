#!/usr/bin/env python3
"""Точки sin(x) на [-pi, pi]: train, val, test и маленький набор для переобучения."""

import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEED = 42
N_TRAIN = 4096
N_VAL = 512
N_TEST = 512
N_OVERFIT = 16


def write_pairs(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    lines = [f"{float(a):.9g} {float(b):.9g}" for a, b in zip(x, y)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_values(path: Path, values: np.ndarray) -> None:
    lines = [f"{float(value):.9g}" for value in values]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    count = N_TRAIN + N_VAL + N_TEST
    x = rng.uniform(-math.pi, math.pi, count)
    y = np.sin(x)
    order = rng.permutation(count)
    x = x[order]
    y = y[order]
    splits = {
        "train.txt": (0, N_TRAIN),
        "val.txt": (N_TRAIN, N_TRAIN + N_VAL),
        "test.txt": (N_TRAIN + N_VAL, count),
    }
    for name, (begin, end) in splits.items():
        write_pairs(DATA / name, x[begin:end], y[begin:end])
    over_x = np.linspace(-math.pi, math.pi, N_OVERFIT)
    write_pairs(DATA / "overfit.txt", over_x, np.sin(over_x))
    write_values(DATA / "test_x.txt", x[N_TRAIN + N_VAL : count])
    print(f"train {N_TRAIN} val {N_VAL} test {N_TEST} overfit {N_OVERFIT}")


if __name__ == "__main__":
    main()
