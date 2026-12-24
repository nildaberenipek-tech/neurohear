"""Paired comparison of two methods on the same clips, with 95% intervals.

    python -m scripts.compare results/scores_spread4.csv
"""
import csv
import sys

import numpy as np

PAIRS = [("noisy", "wiener"), ("noisy", "ear"), ("noisy", "nerve"),
         ("wiener", "nerve"), ("ear", "nerve")]


def main(path):
    rows = {}
    for r in csv.DictReader(open(path)):
        rows[r["method"], int(r["clip"]), float(r["snr"])] = r
    clips = sorted({c for _, c, _ in rows})
    snrs = sorted({s for _, _, s in rows})
    # Resample clips, not rows: one clip at three noise levels is not three clips.
    draws = np.random.default_rng(0).integers(len(clips), size=(5000, len(clips)))

    def per_clip(method, column):
        return np.array([sum(float(rows[method, c, s][column]) for s in snrs) for c in clips])

    print(f"{path}: change over {len(clips)} clips x {len(snrs)} noise levels [95% interval]")
    for a, b in PAIRS:
        line = f"{a:>6} -> {b:6}"
        for name, top, bottom in (("envelope", "envelope", None), ("STOI", "stoi", None),
                                  ("WER", "wrong", "words")):
            diff = per_clip(b, top) - per_clip(a, top)
            size = per_clip(a, bottom) if bottom else np.full(len(clips), len(snrs))
            boot = diff[draws].sum(axis=1) / size[draws].sum(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            line += f"   {name} {diff.sum() / size.sum():+.3f} [{lo:+.3f}, {hi:+.3f}]"
        print(line)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        main(path)
