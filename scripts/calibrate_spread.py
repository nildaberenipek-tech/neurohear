"""Pick a current spread: recogniser errors in quiet and in noise, per slope.

Uses training speakers only, so the test set stays untouched.
"""
import argparse
from itertools import islice
from multiprocessing import Pool

import numpy as np

from neurohear import CIVocoder, add_noise, speech_shaped_noise
from neurohear.asr import Listener
from neurohear.data import read_clips

SLOPES = [None, 8.0, 6.0, 5.0, 4.0, 3.0, 2.0]


def start():
    global listener
    listener = Listener()


def score(clip):
    i, x, text = clip
    noisy = add_noise(x, speech_shaped_noise(x, np.random.default_rng(i)), 5)
    return [[listener.errors(CIVocoder(16, s)(y), text) for y in (x, noisy)] for s in SLOPES]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--clips", type=int, default=24)
    args = p.parse_args()
    short = ((x, t) for x, t, _ in read_clips("data/train.clean.100_0007.parquet")
             if 3 < len(x) / 16000 < 8)
    clips = [(i, x, t) for i, (x, t) in enumerate(islice(short, args.clips))]
    with Pool(4, start) as pool:
        r = np.array(pool.map(score, clips, chunksize=1)).sum(axis=0)
    print("dB/mm   WER quiet   WER 5 dB noise")
    for s, (quiet, noisy) in zip(SLOPES, r):
        print(f"{s or 'none':>5} {quiet[0] / quiet[1]:11.2f} {noisy[0] / noisy[1]:16.2f}")
