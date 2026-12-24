"""Compare no cleaning, the classical filter and both networks on unseen speakers.

    python -m scripts.evaluate --clips 40
    python -m scripts.evaluate --clips 80 --skip 40 --models ear_big sharp_big
"""
import argparse
import csv
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from neurohear.audio import add_noise, rms, speech_shaped_noise
from neurohear.data import read_clips
from neurohear.vocoder import CIVocoder

CHANNELS = 16


def pick_clips(n, skip=0):
    """One clip per speaker in turn (skip the first `skip`), plus babble made of six other test speakers."""
    by_speaker = defaultdict(list)
    for x, text, who in read_clips("data/test.clean_0000.parquet"):
        if 3 < len(x) / 16000 < 8 and len(by_speaker[who]) < 3:
            by_speaker[who].append((x / rms(x) * 0.05, text))
    speakers = sorted(by_speaker)
    rng = np.random.default_rng(0)
    clips = []
    for i in range(skip, skip + n):
        who = speakers[i % len(speakers)]
        x, text = by_speaker[who][i // len(speakers)]
        if i % 2:
            noise = speech_shaped_noise(x, rng)
        else:
            others = rng.choice([s for s in speakers if s != who], 6, replace=False)
            noise = sum(np.resize(by_speaker[s][0][0], len(x)) for s in others)
        clips.append((i, x, text, noise, "steady" if i % 2 else "babble"))
    return clips


def start(use_asr, spread_db_per_mm, models):
    global nets, listener, wiener, spread
    spread = spread_db_per_mm
    import torch
    torch.set_num_threads(1)
    from neurohear.enhance import load_enhancer, wiener
    nets = {k: load_enhancer(f"models/{k}.pt") for k in models}
    listener = None
    if use_asr:
        from neurohear.asr import Listener
        listener = Listener()


def score(job):
    from pystoi import stoi
    (i, x, text, noise, kind), snr = job
    noisy = add_noise(x, noise, snr)
    voc = CIVocoder(CHANNELS, spread)
    target = voc.neural_envelopes(x) ** 0.3
    rows = []
    for method in ["clean", "noisy", "wiener", *nets]:
        y = {"clean": lambda: x, "noisy": lambda: noisy, "wiener": lambda: wiener(noisy)}.get(
            method, lambda: nets[method].enhance(noisy))()
        env = voc.neural_envelopes(y) ** 0.3
        heard = voc(y)
        wrong, total = listener.errors(heard, text) if listener else (0, 1)
        rows.append(dict(clip=i, noise=kind, snr=snr, method=method,
                         envelope=np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(target, env)]),
                         stoi=stoi(x, heard, 16000), wrong=wrong, words=total))
    return rows


def bootstrap_wer(rows, rng):
    """WER with a 95% interval, resampling whole clips."""
    w = np.array([[r["wrong"], r["words"]] for r in rows])
    draws = w[rng.integers(len(w), size=(2000, len(w)))].sum(axis=1)
    return w[:, 0].sum() / w[:, 1].sum(), *np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", type=int, default=40)
    p.add_argument("--snr", type=float, nargs="+", default=[0, 5, 10])
    p.add_argument("--skip", type=int, default=0, help="leave out clips used before")
    p.add_argument("--models", nargs="+", default=["ear", "nerve"])
    p.add_argument("--spread", type=float, default=4.0,
                   help="dB/mm: 4 is a hard case, 8 a clearer implant")
    p.add_argument("--no-asr", action="store_true", help="skip the slow word error rate")
    p.add_argument("--out", type=Path, default=Path("results/scores.csv"))
    args = p.parse_args()

    jobs = [(c, snr) for c in pick_clips(args.clips, args.skip) for snr in args.snr]
    with get_context("spawn").Pool(4, start, (not args.no_asr, args.spread, args.models)) as pool:
        rows = [r for part in pool.imap(score, jobs) for r in part]
    args.out.parent.mkdir(exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)

    rng = np.random.default_rng(0)
    print(" SNR  method     envelope   STOI   WER [95% interval]")
    for snr in args.snr:
        for m in ["clean", "noisy", "wiener", *args.models]:
            r = [q for q in rows if q["snr"] == snr and q["method"] == m]
            wer, lo, hi = bootstrap_wer(r, rng)
            print(f"{snr:4.0f}  {m:9s} {np.mean([q['envelope'] for q in r]):9.3f} "
                  f"{np.mean([q['stoi'] for q in r]):6.3f}   {wer:.2f} [{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    main()
