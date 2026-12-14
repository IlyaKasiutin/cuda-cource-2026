#!/usr/bin/env python3
"""MSE прогноза и константы (среднее y обучающего файла)."""

import sys
from pathlib import Path


def read_column(path: Path, column: int) -> list[float]:
    values = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        values.append(float(parts[column]))
    return values


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def mse(pred: list[float], target: list[float]) -> float:
    if len(pred) != len(target):
        raise SystemExit(f"разная длина: {len(pred)} и {len(target)}")
    err = [(a - b) ** 2 for a, b in zip(pred, target)]
    return sum(err) / len(err)


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit("usage: mse.py <train-pairs> <target-pairs> <predictions>")
    train_y = read_column(Path(sys.argv[1]), 1)
    target_y = read_column(Path(sys.argv[2]), 1)
    pred = read_column(Path(sys.argv[3]), 0)
    constant = mean(train_y)
    const_pred = [constant] * len(target_y)
    model = mse(pred, target_y)
    base = mse(const_pred, target_y)
    ratio = model / base if base else float("inf")
    print(f"mse {model:.8g}")
    print(f"constant {constant:.8g}")
    print(f"constant_mse {base:.8g}")
    print(f"ratio {ratio:.8g}")


if __name__ == "__main__":
    main()
