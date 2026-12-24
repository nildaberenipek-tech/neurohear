"""Turn recordings into the listening test in docs/listen/.

    python -m scripts.make_listening_test            uses recordings/sentences.csv
    python -m scripts.make_listening_test --example  uses LibriSpeech placeholders

sentences.csv has three columns: file, type, text.
type is "meaningful", "nonsense" or "practice". Phone recordings (m4a, mp3, wav) all work.
Every sentence is made twice: noisy, and noisy then cleaned by the blur-cancelling network.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from faster_whisper import decode_audio

from neurohear.audio import add_noise, rms, save_audio, speech_shaped_noise
from neurohear.enhance import load_enhancer
from neurohear.vocoder import CIVocoder

OUT = Path("docs/listen")


def from_recordings(folder):
    with open(folder / "sentences.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            yield decode_audio(str(folder / row["file"].strip())), row["type"].strip(), row["text"].strip()


def examples():
    """22 short test clips. The types are only labels here, to try the page."""
    from neurohear.data import read_clips
    seen, kinds = set(), ["practice"] * 2 + ["meaningful", "nonsense"] * 10
    for x, text, who in read_clips("data/test.clean_0000.parquet"):
        if 4 <= len(text.split()) <= 7 and who not in seen and len(seen) < len(kinds):
            yield x, kinds[len(seen)], text.capitalize()
            seen.add(who)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--example", action="store_true")
    p.add_argument("--recordings", type=Path, default=Path("recordings"))
    p.add_argument("--snr", type=float, default=10)
    p.add_argument("--spread", type=float, default=4.0)
    args = p.parse_args()

    sentences = list(examples() if args.example else from_recordings(args.recordings))
    counts = {k: sum(kind == k for _, kind, _ in sentences)
              for k in ("meaningful", "nonsense", "practice")}
    if sum(counts.values()) != len(sentences):
        raise SystemExit('type must be "meaningful", "nonsense" or "practice"')
    if counts["meaningful"] != counts["nonsense"] or counts["meaningful"] % 2 or not counts["meaningful"]:
        raise SystemExit(f"need equal, even numbers of meaningful and nonsense sentences, got {counts}")

    voc, net = CIVocoder(16, args.spread), load_enhancer("models/sharp_big.pt")
    rng = np.random.default_rng(0)
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    for old in (OUT / "audio").glob("*.wav"):
        old.unlink()
    items = []
    for i, (x, kind, text) in enumerate(sentences, 1):
        x = np.asarray(x, dtype=float)
        loud = np.flatnonzero(np.abs(x) > 0.05 * np.abs(x).max())  # trim silent ends
        x = x[max(0, loud[0] - 3200): loud[-1] + 3200]
        x = x / rms(x) * 0.05
        noisy = add_noise(x, speech_shaped_noise(x, rng), args.snr)
        files = {}
        for letter, condition, y in (("a", "noisy", noisy), ("b", "ai", net.enhance(noisy))):
            files[condition] = f"audio/{i:02d}{letter}.wav"
            heard = voc(y)
            save_audio(OUT / files[condition], heard / rms(heard) * 0.08)
        items.append({"id": i, "type": kind, "text": text, "files": files})
    save_audio(OUT / "audio/volume.wav", sentences[0][0] / rms(sentences[0][0]) * 0.08)
    info = {"example": args.example, "snr": args.snr, "spread": args.spread, "items": items}
    (OUT / "stimuli.js").write_text(
        "const STIMULI = " + json.dumps(info, ensure_ascii=False, indent=1) + ";\n", encoding="utf-8")
    print(f"{len(items)} sentences ready in {OUT}: {counts}")


if __name__ == "__main__":
    main()
