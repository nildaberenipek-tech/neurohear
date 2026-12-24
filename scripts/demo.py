"""Make demo sounds, a figure and STOI scores from one speech file.

    python -m scripts.demo examples/jfk.flac --snr 5
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from pystoi import stoi

from neurohear import (CIVocoder, add_noise, effective_channels, load_audio,
                       save_audio, speech_shaped_noise)

FS = 16000
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#257de0", "#0a2747"])


def plot_electrodes(clean, noisy, path, seconds=4):
    """Activity along the cochlea for the same words in three situations."""
    sharp, blurred = CIVocoder(16, None), CIVocoder(16)
    panels = [("Clean speech, no current spread", sharp, clean),
              ("Clean speech, with current spread", blurred, clean),
              ("Noisy speech, with current spread", blurred, noisy)]
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True, layout="constrained")
    for ax, (title, voc, x) in zip(axes, panels):
        env = voc.neural_envelopes(x)[:, : seconds * FS : 80]
        db = 20 * np.log10(env / env.max() + 1e-6)
        image = ax.imshow(db, origin="lower", aspect="auto", cmap=BLUES, vmin=-40, vmax=0,
                          extent=(0, seconds, 0.5, 16.5), interpolation="nearest")
        ticks = [1, 6, 11, 16]
        ax.set_yticks(ticks, [f"{t}  ({voc.centers_hz[t - 1]:.0f} Hz)" for t in ticks])
        ax.set_title(title, loc="left", fontsize=11, color="#191919")
        ax.tick_params(colors="#666666", length=0)
        ax.spines[:].set_visible(False)
    axes[1].set_ylabel("Electrode (apex at the bottom)", color="#666666")
    axes[-1].set_xlabel("Time (s)", color="#666666")
    bar = fig.colorbar(image, ax=axes, shrink=0.5, label="Level (dB below peak)")
    bar.outline.set_visible(False)
    fig.savefig(path, dpi=200)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("speech")
    p.add_argument("--snr", type=float, default=5, help="speech-to-noise ratio in dB")
    p.add_argument("--out", type=Path, default=Path("outputs"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    clean = load_audio(args.speech)
    noise = speech_shaped_noise(clean, np.random.default_rng(0))
    noisy = add_noise(clean, noise, args.snr)
    save_audio(args.out / "clean.wav", clean)
    save_audio(args.out / "noisy.wav", noisy)

    print(f"{'channels':>8} {'spread':>7} {'effective':>9} {'STOI clean':>10} {'STOI noisy':>10}")
    for spread in (None, 4.0):
        for n in (4, 8, 16):
            voc = CIVocoder(n, spread)
            scores = []
            for name, x in (("clean", clean), ("noisy", noisy)):
                y = voc(x)
                scores.append(stoi(clean, y, FS))
                save_audio(args.out / f"{name}_{n}ch_{'spread' if spread else 'nospread'}.wav", y)
            print(f"{n:8d} {'yes' if spread else 'no':>7} {effective_channels(voc.spread):9.1f} "
                  f"{scores[0]:10.2f} {scores[1]:10.2f}")
    plot_electrodes(clean, noisy, args.out / "electrodes.png")
    print(f"Files saved in {args.out}/")


if __name__ == "__main__":
    main()
