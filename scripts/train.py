"""Train the same network for the ear, the nerve, or a nerve with the blur cancelled.

    python -m scripts.train prepare
    python -m scripts.train nerve
    python -m scripts.train ear
    python -m scripts.train ear --big      (second round: larger network, more noise)
    python -m scripts.train sharp --big

Everything but the loss is identical: data, order, starting weights, steps.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from neurohear.audio import rms, speech_shaped_noise
from neurohear.data import read_clips
from neurohear.enhance import EarLoss, Enhancer, NerveLoss, SharpLoss, save_enhancer

FILES = ["data/train.clean.100_0000.parquet", "data/train.clean.100_0007.parquet",
         "data/train.clean.100_0003.parquet", "data/train.clean.100_0010.parquet"]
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


def make_batch(speakers, rng, size, snr=(-5, 12)):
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
        n = n * (rms(s) + 1e-4) / (rms(n) + 1e-9) * 10 ** (-rng.uniform(*snr) / 20)
        level = rms(s + n) + 1e-9
        clean.append(s / level)
        noisy.append((s + n) / level)
    return (torch.tensor(np.array(clean), dtype=torch.float32),
            torch.tensor(np.array(noisy), dtype=torch.float32))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("target", choices=["prepare", "ear", "nerve", "sharp"])
    p.add_argument("--big", action="store_true")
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

    # Gains above 1 let the network lift weak details that spread would bury.
    net = Enhancer(384, max_gain=3.0) if args.big else Enhancer()
    snr = (-6, 10) if args.big else (-5, 12)
    name = args.target + ("_big" if args.big else "")
    losses = {"ear": EarLoss(), "nerve": NerveLoss(), "sharp": SharpLoss()}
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
            save_enhancer(net, f"data/{name}.pt")
            net.train()
        if step == args.steps:
            break
        clean, noisy = make_batch(speakers, rng, args.batch, snr)
        loss = losses[args.target](net(noisy), net.spectrum(clean))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
    save_enhancer(net, f"models/{name}.pt")


if __name__ == "__main__":
    main()
