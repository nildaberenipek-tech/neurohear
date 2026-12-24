"""Train the same network for the ear or for the nerve.

    python -m scripts.train prepare
    python -m scripts.train nerve
    python -m scripts.train ear

Everything but the loss is identical: data, order, starting weights, steps.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from neurohear.audio import rms, speech_shaped_noise
from neurohear.data import read_clips
from neurohear.enhance import EarLoss, Enhancer, NerveLoss

FILES = ["data/train.clean.100_0000.parquet", "data/train.clean.100_0007.parquet"]
CACHE = Path("data/speakers")
LENGTH = 32000  # 2 s


def prepare():
    """Write one 16-bit file per speaker, so training can read it without loading it all."""
    CACHE.mkdir(parents=True, exist_ok=True)
    for old in CACHE.glob("*.raw"):
        old.unlink()
    for path in FILES:
        for x, _, who in read_clips(path):
            x = np.clip(x / rms(x) * 0.05, -1, 1) * 32767
            with open(CACHE / f"{who}.raw", "ab") as f:
                f.write(x.astype(np.int16).tobytes())


def load_speakers():
    return [np.memmap(p, dtype=np.int16, mode="r") for p in sorted(CACHE.glob("*.raw"))]


def cut(speaker, rng):
    start = rng.integers(len(speaker) - LENGTH)
    return speaker[start:start + LENGTH].astype(np.float32) / 32767


def make_batch(speakers, rng, size):
    clean, noisy = [], []
    for _ in range(size):
        target = rng.integers(len(speakers))
        s = cut(speakers[target], rng)
        if rng.random() < 0.7:  # classroom babble: 3 to 8 other people
            others = [i for i in range(len(speakers)) if i != target]
            n = sum(cut(speakers[i], rng)
                    for i in rng.choice(others, min(rng.integers(3, 9), len(others)), replace=False))
        else:
            n = speech_shaped_noise(cut(speakers[rng.integers(len(speakers))], rng), rng)
        n = n * (rms(s) + 1e-4) / (rms(n) + 1e-9) * 10 ** (-rng.uniform(-5, 12) / 20)
        level = rms(s + n) + 1e-9
        clean.append(s / level)
        noisy.append((s + n) / level)
    return (torch.tensor(np.array(clean), dtype=torch.float32),
            torch.tensor(np.array(noisy), dtype=torch.float32))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("target", choices=["prepare", "ear", "nerve"])
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if args.target == "prepare":
        return prepare()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    speakers = load_speakers()
    held_out = speakers[::8]
    speakers = [s for i, s in enumerate(speakers) if i % 8]
    check = make_batch(held_out, np.random.default_rng(1), 64)

    net = Enhancer()
    losses = {"ear": EarLoss(), "nerve": NerveLoss()}
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=2e-5)
    began = time.time()
    for step in range(args.steps + 1):
        if step % 250 == 0:
            net.eval()
            with torch.no_grad():
                S, Y, X = net.spectrum(check[0]), net(check[1]), net.spectrum(check[1])
                report = "  ".join(f"{k} {f(Y, S) / f(X, S):.3f}" for k, f in losses.items())
            print(f"step {step:5d}  {time.time() - began:5.0f}s  error left: {report}", flush=True)
            torch.save(net.state_dict(), f"models/{args.target}.pt")
            net.train()
        if step == args.steps:
            break
        clean, noisy = make_batch(speakers, rng, args.batch)
        loss = losses[args.target](net(noisy), net.spectrum(clean))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()


if __name__ == "__main__":
    main()
