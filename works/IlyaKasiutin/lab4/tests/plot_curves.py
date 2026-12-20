#!/usr/bin/env python3
"""Кривые обучения: MSE замороженных весов и аппроксимация sin(x)."""

from __future__ import annotations

import csv
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
IMAGES = ROOT / "images"
BINARY = ROOT / "build" / "submission"
EPOCHS = sorted({0, 1, 2, 3, 4, 5, 8, *range(10, 1001, 10)})


def read_pairs(path: Path) -> tuple[list[float], list[float]]:
    xs: list[float] = []
    ys: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        x_text, y_text = line.split()
        xs.append(float(x_text))
        ys.append(float(y_text))
    return xs, ys


def write_values(path: Path, values: list[float]) -> None:
    path.write_text("".join(f"{value:.9g}\n" for value in values), encoding="utf-8")


def read_values(path: Path) -> list[float]:
    values: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            values.append(float(line))
    return values


def mse(pred: list[float], target: list[float]) -> float:
    if len(pred) != len(target):
        raise SystemExit(f"разная длина: {len(pred)} и {len(target)}")
    return sum((a - b) ** 2 for a, b in zip(pred, target)) / len(target)


def run(args: list[str]) -> None:
    subprocess.run([str(BINARY), *args], check=True, stdout=subprocess.DEVNULL)


def train(pairs: Path, checkpoint: Path, epochs: int) -> None:
    run(
        [
            "--mode",
            "train",
            "--input",
            str(pairs),
            "--output",
            str(checkpoint),
            "--epochs",
            str(epochs),
        ]
    )


def predict(x_path: Path, checkpoint: Path, pred_path: Path) -> list[float]:
    beside = x_path.parent / "model.ckpt"
    shutil.copyfile(checkpoint, beside)
    run(["--mode", "eval", "--input", str(x_path), "--output", str(pred_path)])
    return read_values(pred_path)


def frozen_mse(
    pairs: Path, x_path: Path, checkpoint: Path, pred_path: Path
) -> float:
    _, target = read_pairs(pairs)
    pred = predict(x_path, checkpoint, pred_path)
    return mse(pred, target)


def collect(work: Path) -> list[dict[str, float]]:
    splits = {
        "train": DATA / "train.txt",
        "val": DATA / "val.txt",
        "test": DATA / "test.txt",
        "overfit": DATA / "overfit.txt",
    }
    x_paths: dict[str, Path] = {}
    for name, pairs in splits.items():
        xs, _ = read_pairs(pairs)
        x_path = work / f"{name}_x.txt"
        write_values(x_path, xs)
        x_paths[name] = x_path

    rows: list[dict[str, float]] = []
    main_ckpt = work / "main.ckpt"
    over_ckpt = work / "over.ckpt"
    for epoch in EPOCHS:
        train(splits["train"], main_ckpt, epoch)
        train(splits["overfit"], over_ckpt, epoch)
        row = {"epoch": float(epoch)}
        for name in ("train", "val", "test"):
            row[name] = frozen_mse(
                splits[name],
                x_paths[name],
                main_ckpt,
                work / f"{name}_pred.txt",
            )
        row["overfit"] = frozen_mse(
            splits["overfit"],
            x_paths["overfit"],
            over_ckpt,
            work / "overfit_pred.txt",
        )
        rows.append(row)
        print(
            f"epoch {epoch} train {row['train']:.6g} val {row['val']:.6g} "
            f"test {row['test']:.6g} overfit {row['overfit']:.6g}",
            flush=True,
        )
    return rows


def save_csv(rows: list[dict[str, float]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(
            out, fieldnames=["epoch", "train", "val", "test", "overfit"]
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_learning(rows: list[dict[str, float]], constant_mse: float) -> None:
    epochs = [row["epoch"] for row in rows]
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=140)
    ax.plot(epochs, [row["train"] for row in rows], label="train", linewidth=1.6)
    ax.plot(epochs, [row["val"] for row in rows], label="val", linewidth=1.6)
    ax.plot(epochs, [row["test"] for row in rows], label="test", linewidth=1.3)
    ax.axhline(
        constant_mse,
        color="0.35",
        linestyle="--",
        linewidth=1.2,
        label=f"константа на test, {constant_mse:.3f}",
    )
    ax.set_yscale("log")
    ax.set_xlabel("эпоха")
    ax.set_ylabel("MSE")
    ax.set_title("Обучение sin(x): train, val и test")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMAGES / "learning_curves.png")
    plt.close(fig)


def plot_overfit(rows: list[dict[str, float]], constant_mse: float) -> None:
    epochs = [row["epoch"] for row in rows]
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=140)
    ax.plot(
        epochs,
        [row["overfit"] for row in rows],
        color="#b45309",
        linewidth=1.6,
        label="16 точек",
    )
    ax.axhline(
        constant_mse,
        color="0.35",
        linestyle="--",
        linewidth=1.2,
        label=f"константа, {constant_mse:.3f}",
    )
    ax.set_yscale("log")
    ax.set_xlabel("эпоха")
    ax.set_ylabel("MSE")
    ax.set_title("Переобучение на 16 точках sin(x)")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMAGES / "overfit_curve.png")
    plt.close(fig)


def plot_fit(work: Path) -> None:
    xs, ys = read_pairs(DATA / "test.txt")
    train_ckpt = work / "main.ckpt"
    init_ckpt = work / "init.ckpt"
    train(DATA / "train.txt", init_ckpt, 0)
    x_path = work / "test_x.txt"
    write_values(x_path, xs)
    trained = predict(x_path, train_ckpt, work / "test_trained.txt")
    initial = predict(x_path, init_ckpt, work / "test_init.txt")
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    x_sorted = [xs[i] for i in order]
    y_sorted = [ys[i] for i in order]
    trained_sorted = [trained[i] for i in order]
    initial_sorted = [initial[i] for i in order]
    grid = [-math.pi + 2 * math.pi * i / 400 for i in range(401)]
    sine = [math.sin(value) for value in grid]

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=140)
    ax.plot(grid, sine, color="0.15", linewidth=1.6, label="sin(x)")
    ax.plot(
        x_sorted,
        trained_sorted,
        color="#1d4ed8",
        linewidth=1.4,
        label="после 1000 эпох",
    )
    ax.plot(
        x_sorted,
        initial_sorted,
        color="#b45309",
        linewidth=1.2,
        label="до обучения",
    )
    ax.set_xlabel("x")
    ax.set_ylabel("значение")
    ax.set_title("Прогноз на test")
    ax.grid(True, linestyle=":", linewidth=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMAGES / "fit.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=140)
    ax.plot(
        x_sorted,
        [abs(pred - target) for pred, target in zip(trained_sorted, y_sorted)],
        color="#1d4ed8",
        linewidth=1.3,
    )
    ax.set_xlabel("x")
    ax.set_ylabel("|прогноз − sin(x)|")
    ax.set_title("Ошибка обученной сети на test")
    ax.grid(True, linestyle=":", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(IMAGES / "test_error.png")
    plt.close(fig)


def main() -> None:
    if not BINARY.is_file():
        raise SystemExit(f"нет программы {BINARY}")
    IMAGES.mkdir(parents=True, exist_ok=True)
    _, train_y = read_pairs(DATA / "train.txt")
    _, test_y = read_pairs(DATA / "test.txt")
    _, over_y = read_pairs(DATA / "overfit.txt")
    constant = sum(train_y) / len(train_y)
    test_const = sum((constant - value) ** 2 for value in test_y) / len(test_y)
    over_const = sum(value * value for value in over_y) / len(over_y)
    with tempfile.TemporaryDirectory(prefix="lab4-curves-") as tmp:
        work = Path(tmp)
        rows = collect(work)
        save_csv(rows, IMAGES / "learning_curves.csv")
        plot_learning(rows, test_const)
        plot_overfit(rows, over_const)
        plot_fit(work)
    print(f"wrote {IMAGES}")


if __name__ == "__main__":
    main()
