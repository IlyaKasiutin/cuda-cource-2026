#!/usr/bin/env python3
"""Один шаг: сравнение дампа submission с той же сетью в PyTorch."""

import struct
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


K_PARAMS_PARTS = [
    ("c1w", 64 * 3 * 3 * 3),
    ("c1b", 64),
    ("c2w", 192 * 64 * 5 * 5),
    ("c2b", 192),
    ("c3w", 384 * 192 * 3 * 3),
    ("c3b", 384),
    ("c4w", 256 * 384 * 3 * 3),
    ("c4b", 256),
    ("c5w", 256 * 256 * 3 * 3),
    ("c5b", 256),
    ("f1w", 512 * 4096),
    ("f1b", 512),
    ("gamma", 512),
    ("beta", 512),
    ("f2w", 256 * 512),
    ("f2b", 256),
    ("f3w", 100 * 256),
    ("f3b", 100),
]


def read_f32(buf: bytes, offset: int, count: int) -> tuple[torch.Tensor, int]:
    nbytes = count * 4
    values = struct.unpack_from("<" + "f" * count, buf, offset)
    return torch.tensor(values, dtype=torch.float32), offset + nbytes


def load_dump(path: Path) -> dict:
    buf = path.read_bytes()
    offset = 0
    (n,) = struct.unpack_from("<i", buf, offset)
    offset += 4
    mean, offset = read_f32(buf, offset, 3)
    stdev, offset = read_f32(buf, offset, 3)
    labels = torch.tensor(struct.unpack_from("<" + "i" * n, buf, offset), dtype=torch.int64)
    offset += 4 * n
    inp, offset = read_f32(buf, offset, n * 3 * 32 * 32)
    n_params = sum(count for _, count in K_PARAMS_PARTS)
    weights, offset = read_f32(buf, offset, n_params)
    fc1, offset = read_f32(buf, offset, n * 512)
    ln, offset = read_f32(buf, offset, n * 512)
    logits, offset = read_f32(buf, offset, n * 100)
    (loss,) = struct.unpack_from("<f", buf, offset)
    offset += 4
    grads, offset = read_f32(buf, offset, n_params)
    if offset != len(buf):
        raise SystemExit("лишние байты в дампе шага")
    parts = {}
    cursor = 0
    for name, count in K_PARAMS_PARTS:
        parts[name] = weights[cursor : cursor + count]
        parts["g_" + name] = grads[cursor : cursor + count]
        cursor += count
    return {
        "n": n,
        "mean": mean,
        "stdev": stdev,
        "labels": labels,
        "input": inp.reshape(n, 3, 32, 32),
        "fc1": fc1.reshape(n, 512),
        "ln": ln.reshape(n, 512),
        "logits": logits.reshape(n, 100),
        "loss": torch.tensor([loss]),
        "parts": parts,
    }


def conv(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, pad: int):
    return F.conv2d(x, weight, bias, stride=1, padding=pad)


def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
    return x @ weight + bias


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: net_check.py <check.txt.step>")
    dump = load_dump(Path(sys.argv[1]))
    p = dump["parts"]
    n = dump["n"]
    device = torch.device("cpu")
    x = dump["input"].to(device).requires_grad_(False)

    def p4(name: str, shape: tuple[int, ...]) -> torch.Tensor:
        return p[name].reshape(shape).clone().detach().requires_grad_(True)

    c1w = p4("c1w", (64, 3, 3, 3))
    c1b = p4("c1b", (64,))
    c2w = p4("c2w", (192, 64, 5, 5))
    c2b = p4("c2b", (192,))
    c3w = p4("c3w", (384, 192, 3, 3))
    c3b = p4("c3b", (384,))
    c4w = p4("c4w", (256, 384, 3, 3))
    c4b = p4("c4b", (256,))
    c5w = p4("c5w", (256, 256, 3, 3))
    c5b = p4("c5b", (256,))
    f1w = p4("f1w", (4096, 512))
    f1b = p4("f1b", (512,))
    gamma = p4("gamma", (512,))
    beta = p4("beta", (512,))
    f2w = p4("f2w", (512, 256))
    f2b = p4("f2b", (256,))
    f3w = p4("f3w", (256, 100))
    f3b = p4("f3b", (100,))

    h = F.relu(conv(x, c1w, c1b, 1))
    h = F.max_pool2d(h, 2, 2)
    h = F.relu(conv(h, c2w, c2b, 2))
    h = F.max_pool2d(h, 2, 2)
    h = F.relu(conv(h, c3w, c3b, 1))
    h = F.relu(conv(h, c4w, c4b, 1))
    h = F.relu(conv(h, c5w, c5b, 1))
    h = F.max_pool2d(h, 2, 2)
    flat = h.reshape(n, 4096)
    fc1 = linear(flat, f1w, f1b)
    ln = F.layer_norm(fc1, (512,), gamma, beta, 1e-5)
    h = F.relu(ln)
    h = F.relu(linear(h, f2w, f2b))
    logits = linear(h, f3w, f3b)
    loss = F.cross_entropy(logits, dump["labels"])
    loss.backward()

    atol = 1e-4
    rtol = 1e-4
    pairs = {
        "fc1": (fc1.detach(), dump["fc1"]),
        "ln": (ln.detach(), dump["ln"]),
        "logits": (logits.detach(), dump["logits"]),
        "loss": (loss.detach().reshape(1), dump["loss"]),
        "g_gamma": (gamma.grad.reshape(-1), p["g_gamma"]),
        "g_beta": (beta.grad.reshape(-1), p["g_beta"]),
        "g_f3w": (f3w.grad.reshape(-1), p["g_f3w"]),
        "g_f1w": (f1w.grad.reshape(-1), p["g_f1w"]),
        "g_c1w": (c1w.grad.reshape(-1), p["g_c1w"]),
        "g_c5w": (c5w.grad.reshape(-1), p["g_c5w"]),
    }
    failed = False
    for name, (got, ref) in pairs.items():
        err = max_abs(got, ref)
        ok = torch.allclose(got, ref, atol=atol, rtol=rtol)
        print(f"{name} max_abs={err:.6g} {'ok' if ok else 'FAIL'}")
        failed = failed or not ok
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
