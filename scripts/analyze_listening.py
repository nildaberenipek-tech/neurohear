"""Combine listening test files and compare conditions within each person.

    python -m scripts.analyze_listening listening_results/*.csv
"""
import csv
import sys
from collections import defaultdict

import numpy as np


def main(paths):
    people = defaultdict(dict)
    for path in paths:
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r["example"] == "true":
                    print(f"skipping {path}: made with the example sounds")
                    break
                people[r["code"]][r["sentence"]] = r  # the same file twice counts once
    if not people:
        raise SystemExit("no results to analyse")

    def score(rows, **match):
        rows = [r for r in rows if all(r[k] == v for k, v in match.items())]
        return sum(int(r["correct"]) for r in rows) / sum(int(r["total"]) for r in rows)

    def paired(name, a, b):
        change = np.array([score(p.values(), **b) - score(p.values(), **a) for p in people.values()])
        rng = np.random.default_rng(0)
        boot = rng.choice(change, (10000, len(change))).mean(axis=1)
        signs = rng.choice([-1, 1], (10000, len(change)))
        p = (np.sum(np.abs((signs * change).mean(axis=1)) >= abs(change.mean()) - 1e-12) + 1) / 10001
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"{name:34s} {change.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]  p = {p:.3f}")

    print(f"{len(people)} listeners. Share of words understood:")
    for t in ("meaningful", "nonsense"):
        for c in ("noisy", "ai"):
            each = [score(p.values(), type=t, condition=c) for p in people.values()]
            print(f"  {t:10s} {c:5s} {np.mean(each):.2f}")
    blocks = sorted({r["block"] for p in people.values() for r in p.values()}, key=int)
    print("Learning, by block: " + "  ".join(
        f"{np.mean([score(p.values(), block=b) for p in people.values()]):.2f}" for b in blocks))
    print("\nChange within each person [95% interval], sign-flip test:")
    paired("AI cleaning vs noisy (main result)", dict(condition="noisy"), dict(condition="ai"))
    paired("meaningful vs nonsense", dict(type="nonsense"), dict(type="meaningful"))
    paired("last block vs first block", dict(block=blocks[0]), dict(block=blocks[-1]))
    if len(people) < 6:
        print("\nWith fewer than 6 listeners this test cannot reach p < 0.05.")


if __name__ == "__main__":
    main(sys.argv[1:])
