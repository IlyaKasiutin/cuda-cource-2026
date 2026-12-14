#!/usr/bin/env python3
"""Один шаг SGD: сравнение дампа submission с PyTorch."""

import math
import sys
from pathlib import Path

import torch


def load_dump(path: Path) -> dict[str, list[float]]:
    data: dict[str, list[float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts or not parts[0].startswith("step_"):
            continue
        data[parts[0]] = [float(item) for item in parts[1:]]
    return data


def as_tensor(values: list[float], shape: tuple[int, ...]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32).reshape(shape)


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: step_check.py <check-report>")
    dump = load_dump(Path(sys.argv[1]))
    n = int(dump["step_n"][0])
    lr = dump["step_lr"][0]
    x = as_tensor(dump["step_x"], (n, 1)) / torch.tensor(math.pi, dtype=torch.float32)
    y = as_tensor(dump["step_y"], (n, 1))
    weight = dump["step_w"]
    w1 = as_tensor(weight[0:16], (1, 16)).requires_grad_(True)
    b1 = as_tensor(weight[16:32], (16,)).requires_grad_(True)
    w2 = as_tensor(weight[32:48], (16, 1)).requires_grad_(True)
    b2 = as_tensor(weight[48:49], (1,)).requires_grad_(True)
    hidden = torch.tanh(x @ w1 + b1)
    pred = hidden @ w2 + b2
    loss = torch.mean((pred - y) ** 2)
    loss.backward()
    atol = 1e-4
    rtol = 1e-4
    pairs = {
        "pred": (pred.detach().reshape(-1), as_tensor(dump["step_pred"], (n,))),
        "loss": (loss.detach().reshape(1), as_tensor(dump["step_loss"], (1,))),
        "grad_w1": (w1.grad.reshape(-1), as_tensor(dump["step_grad"][0:16], (16,))),
        "grad_b1": (b1.grad.reshape(-1), as_tensor(dump["step_grad"][16:32], (16,))),
        "grad_w2": (w2.grad.reshape(-1), as_tensor(dump["step_grad"][32:48], (16,))),
        "grad_b2": (b2.grad.reshape(-1), as_tensor(dump["step_grad"][48:49], (1,))),
    }
    failed = False
    for name, (got, ref) in pairs.items():
        # got is pytorch, ref is our dump. Compare pytorch against the program.
        err = max_abs(got, ref)
        ok = torch.allclose(got, ref, atol=atol, rtol=rtol)
        print(f"{name} max_abs={err:.3e} {'ok' if ok else 'FAIL'}")
        failed = failed or not ok
    hidden_grad = float(w1.grad.abs().max())
    if hidden_grad <= 1e-6:
        print(f"hidden grad {hidden_grad:.3e} FAIL")
        failed = True
    else:
        print(f"hidden grad {hidden_grad:.3e} ok")
    with torch.no_grad():
        w1 -= lr * w1.grad
        b1 -= lr * b1.grad
        w2 -= lr * w2.grad
        b2 -= lr * b2.grad
        after = torch.cat((w1.reshape(-1), b1.reshape(-1), w2.reshape(-1), b2.reshape(-1)))
    err = max_abs(after, as_tensor(dump["step_w_after"], (49,)))
    ok = torch.allclose(after, as_tensor(dump["step_w_after"], (49,)), atol=atol, rtol=rtol)
    print(f"weights max_abs={err:.3e} {'ok' if ok else 'FAIL'}")
    if failed or not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
