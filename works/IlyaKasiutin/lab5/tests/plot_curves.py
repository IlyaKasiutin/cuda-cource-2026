#!/usr/bin/env python3
"""Рисует train loss из лога обучения и кривую переобучения."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt


def read_losses(path: Path) -> tuple[list[int], list[float]]:
    epochs: list[int] = []
    losses: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[0] == "epoch" and parts[4] == "train_loss":
            epochs.append(int(parts[1]))
            losses.append(float(parts[5]))
    return epochs, losses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-log", required=True)
    parser.add_argument("--overfit-log", required=True)
    parser.add_argument("--out-dir", default="images")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    epochs, losses = read_losses(Path(args.train_log))
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, losses, marker="o", linewidth=1)
    plt.xlabel("эпоха")
    plt.ylabel("train loss")
    plt.title("CIFAR-100, train loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "learning_curves.png", dpi=120)
    plt.close()

    epochs, losses = read_losses(Path(args.overfit_log))
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, losses, marker="o", linewidth=1)
    plt.xlabel("эпоха")
    plt.ylabel("train loss")
    plt.title("Переобучение 64 изображений")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "overfit_curve.png", dpi=120)
    plt.close()


if __name__ == "__main__":
    main()
