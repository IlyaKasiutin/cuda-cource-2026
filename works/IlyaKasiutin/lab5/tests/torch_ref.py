#!/usr/bin/env python3
"""Эталон той же архитектуры на PyTorch: обучение и test accuracy."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

RECORD = 3074


class AlexStyle(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(3, 64, 3, padding=1)
        self.c2 = nn.Conv2d(64, 192, 5, padding=2)
        self.c3 = nn.Conv2d(192, 384, 3, padding=1)
        self.c4 = nn.Conv2d(384, 256, 3, padding=1)
        self.c5 = nn.Conv2d(256, 256, 3, padding=1)
        self.f1 = nn.Linear(4096, 512)
        self.ln = nn.LayerNorm(512, eps=1e-5)
        self.f2 = nn.Linear(512, 256)
        self.f3 = nn.Linear(256, 100)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = F.relu(self.c3(x))
        x = F.relu(self.c4(x))
        x = F.max_pool2d(F.relu(self.c5(x)), 2)
        x = x.reshape(x.size(0), 4096)
        x = F.relu(self.ln(self.f1(x)))
        x = F.relu(self.f2(x))
        return self.f3(x)


def load_cifar(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = np.fromfile(path, dtype=np.uint8).reshape(-1, RECORD)
    labels = raw[:, 1].astype(np.int64)
    images = raw[:, 2:].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    return images, labels


def norm_stats(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = images.mean(axis=(0, 2, 3))
    std = images.std(axis=(0, 2, 3), ddof=0)
    std = np.maximum(std, 1e-6)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_norm(images: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (images - mean[None, :, None, None]) / std[None, :, None, None]


def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            pred = model(xb.to(device)).argmax(dim=1).cpu()
            correct += int((pred == yb).sum())
            total += int(yb.numel())
    return correct / total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fit_x, fit_y = load_cifar(Path(args.fit))
    val_x, val_y = load_cifar(Path(args.val))
    test_x, test_y = load_cifar(Path(args.test))
    mean, std = norm_stats(fit_x)
    fit_x = apply_norm(fit_x, mean, std)
    val_x = apply_norm(val_x, mean, std)
    test_x = apply_norm(test_x, mean, std)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(fit_x), torch.from_numpy(fit_y)),
        batch_size=args.batch,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y)),
        batch_size=args.batch,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(test_x), torch.from_numpy(test_y)),
        batch_size=args.batch,
    )

    model = AlexStyle().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr)
    for epoch in range(1, args.epochs + 1):
        if epoch > (args.epochs * 3) // 4:
            lr = args.lr * 0.01
        elif epoch > args.epochs // 2:
            lr = args.lr * 0.1
        else:
            lr = args.lr
        for group in opt.param_groups:
            group["lr"] = lr
        model.train()
        total_loss = 0.0
        seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * int(yb.numel())
            seen += int(yb.numel())
        print(
            f"epoch {epoch} lr {lr} train_loss {total_loss / seen:.6f} "
            f"val_acc {accuracy(model, val_loader, device):.6f}"
        )
    print(f"fit_acc {accuracy(model, train_loader, device):.6f}")
    print(f"val_acc {accuracy(model, val_loader, device):.6f}")
    print(f"test_acc {accuracy(model, test_loader, device):.6f}")


if __name__ == "__main__":
    main()
