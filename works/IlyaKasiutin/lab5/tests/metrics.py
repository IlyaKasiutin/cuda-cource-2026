#!/usr/bin/env python3
"""Top-1 accuracy и ошибка константного прогноза по CIFAR-100 и predictions.txt."""

import sys
from pathlib import Path

import numpy as np

RECORD = 3074


def labels_of(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8).reshape(-1, RECORD)
    return raw[:, 1].astype(np.int32)


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit("usage: metrics.py <train.bin> <eval.bin> <pred.txt>")
    train_y = labels_of(Path(sys.argv[1]))
    eval_y = labels_of(Path(sys.argv[2]))
    pred = np.loadtxt(sys.argv[3], dtype=np.int32)
    if pred.shape[0] != eval_y.shape[0]:
        raise SystemExit("число предсказаний не совпало с числом примеров")
    acc = float((pred == eval_y).mean())
    values, counts = np.unique(train_y, return_counts=True)
    majority = int(values[np.argmax(counts)])
    const_acc = float((eval_y == majority).mean())
    err = 1.0 - acc
    const_err = 1.0 - const_acc
    ratio = err / const_err if const_err > 0 else 0.0
    print(f"accuracy {acc:.6f}")
    print(f"constant_class {majority} constant_accuracy {const_acc:.6f}")
    print(f"error_ratio {ratio:.6f}")


if __name__ == "__main__":
    main()
