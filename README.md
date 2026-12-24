# NeuroHear

**Does cleaning speech for the auditory nerve work better than cleaning it for the ear?**

A cochlear implant replaces thousands of hair cells with 12 to 22 electrodes, and the
current from each electrode spreads to its neighbours. Many users follow speech well in a
quiet room and lose it in a noisy classroom. NeuroHear simulates what an implant delivers,
then asks how much AI noise removal can help.

This is a simulation for research and education. It is not a medical device and makes no
clinical claims.

![Electrode activity for clean speech, clean speech with current spread, and noisy speech](docs/electrodes.png)

*The same sentence on 16 electrodes. Current spread blurs the pattern across electrodes, and
noise then fills the gaps between words.*

## Status

- [x] Cochlear implant simulation (vocoder)
- [x] AI noise removal, compared with a classical method
- [x] Evaluation, first round: STOI, word error rate, envelope correlation
- [ ] Listening test with volunteers
- [ ] Web demo

## Try it

```bash
pip install -r requirements.txt
python -m scripts.demo examples/jfk.flac --snr 5
python -m pytest
```

The demo saves sounds and a figure in `outputs/`.

## How the simulation works

1. **Tonotopy.** Speech is split into 4, 8 or 16 bands of equal width in millimetres along
   the cochlea, using the Greenwood function.
2. **Envelopes.** Only the slow loudness changes of each band are kept (below 160 Hz). Fine
   timing is lost, as in most implants.
3. **Current spread.** Each electrode also reaches its neighbours, fading by 4 dB per mm.
   We chose this value by calibration (below), and it is adjustable.
4. **Resynthesis.** The envelopes modulate noise bands, so people with typical hearing can
   listen to the result.

## What this simulation is not

It is not what implant users hear. It shows people with typical hearing how much sound detail
the implant passes on. Users have described their early hearing as electronic, becoming more
natural as the brain learns, and experiences differ a lot from person to person. Someone
hearing these clips for the first time has had none of that learning. For this reason we test
a clearer setting (8 dB/mm of spread) as well as a hard one (4 dB/mm).

## First result

One sentence, with speech-shaped noise at 5 dB SNR. STOI estimates intelligibility from 0 to
1. This is a single clip, so treat it as a check of the simulation and not as evidence.

| Channels | Current spread | STOI, clean | STOI, noisy |
|---:|:---:|---:|---:|
| 4 | no | 0.57 | 0.40 |
| 8 | no | 0.63 | 0.44 |
| 16 | no | 0.68 | 0.46 |
| 4 | yes | 0.57 | 0.40 |
| 8 | yes | 0.61 | 0.43 |
| 16 | yes | 0.62 | 0.44 |

Without spread, more electrodes help. With spread, going from 8 to 16 adds very
little.

## AI noise removal: first round

We trained the same small causal network twice on the same data. Only the target differs:
**ear** matches the clean sound spectrum, **nerve** matches the clean pattern after the
implant's bands and current spread. The classical baseline is a Wiener filter.

Test: 40 sentences from 40 speakers not used in training, 16 channels, six-voice babble or
speech-shaped noise, at 0, 5 and 10 dB SNR. Values are word error rates of Whisper small.en
after the implant simulation. Lower is better.

| | Hard, 0 dB | Hard, 5 dB | Hard, 10 dB | Clearer, 0 dB | Clearer, 5 dB | Clearer, 10 dB |
|---|---:|---:|---:|---:|---:|---:|
| No cleaning | 0.94 | 0.75 | 0.53 | 0.91 | 0.60 | 0.29 |
| Wiener | 0.92 | 0.79 | 0.56 | 0.86 | 0.65 | 0.32 |
| Ear network | 0.88 | 0.72 | 0.47 | 0.83 | 0.51 | 0.22 |
| Nerve network | 0.90 | 0.72 | 0.45 | 0.83 | 0.58 | 0.23 |
| *No noise at all* | *0.16* | *0.16* | *0.16* | *0.08* | *0.08* | *0.08* |

*Hard is 4 dB/mm of current spread, clearer is 8 dB/mm.*

- **Both networks help.** Over all noise levels they remove 5 to 8 percentage points of word
  errors, and the 95% intervals exclude zero. The Wiener filter shows no clear gain.
- **The nerve target has not improved word recognition over the ear target.** It matches the
  nerve pattern slightly better (envelope correlation +0.006 hard, +0.003 clearer), but the
  word error difference is +0.001 [-0.026, +0.030] hard and +0.027 [-0.001, +0.059] clearer.
- **Most of the loss from noise remains,** especially at 0 dB.

These two networks were trained on the first two of the four training files now listed in
`scripts/train.py`.

Reproduce with `sh scripts/get_data.sh`, `scripts.train`, `scripts.evaluate` and
`scripts.compare`. Per-sentence scores are in `results/`.

## Choosing the current spread

We ran 24 training-set sentences through the 16-channel simulation and measured the word error
rate (WER) of a speech recogniser, Whisper small.en (`python -m scripts.calibrate_spread`).

| Spread (dB/mm) | WER, quiet | WER, noise at 5 dB SNR |
|---:|---:|---:|
| none | 0.11 | 0.40 |
| 8 | 0.12 | 0.42 |
| 6 | 0.14 | 0.50 |
| 5 | 0.17 | 0.63 |
| **4** | **0.25** | **0.74** |
| 3 | 0.39 | 0.87 |
| 2 | 0.69 | 0.99 |

At 4 dB/mm speech is mostly recognisable in quiet and collapses in noise, which is the
problem we want to study. Real users vary widely, and a recogniser is not a human listener.

## Credits

**Science**
- Greenwood (1990), *A cochlear frequency-position function for several species: 29 years
  later*, J. Acoust. Soc. Am. 87.
- Shannon et al. (1995), *Speech recognition with primarily temporal cues*, Science 270.
- Friesen et al. (2001), *Speech recognition in noise as a function of the number of spectral
  channels*, J. Acoust. Soc. Am. 110.
- Bingabr et al. (2008), *Simulating the effect of spread of excitation in cochlear
  implants*, Hearing Research 241.
- Oxenham & Kreft (2014), *Speech perception in tones and noise via cochlear implants reveals
  influence of spectral resolution on temporal processing*, Trends in Hearing.
- Taal et al. (2011), *An algorithm for intelligibility prediction of time-frequency weighted
  noisy speech*, IEEE Trans. Audio, Speech, Lang. Process. 19 (STOI).

**Audio:** `examples/jfk.flac` is from John F. Kennedy's 1961 inaugural address, taken from the
[openai/whisper](https://github.com/openai/whisper) test files and converted to 16 kHz mono.

**Speech for training and testing:** LibriSpeech (Panayotov et al., 2015), CC BY 4.0, from
[openslr/librispeech_asr](https://huggingface.co/datasets/openslr/librispeech_asr).

**Speech recogniser:** Whisper small.en (Radford et al., 2022), run with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper).

**Software:** NumPy, SciPy, Matplotlib, SoundFile, PyTorch, PyArrow,
jiwer, [pystoi](https://github.com/mpariente/pystoi),
pytest.

**AI tools:** Claude Code (Anthropic) was used to help plan the project and to write code and
documentation.
