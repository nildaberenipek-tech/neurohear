# NeuroHear

**Most speech cleaners are tuned for the ear. We tune ours for the auditory nerve.**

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
- [ ] AI noise removal, compared with a classical method
- [ ] Evaluation: STOI, word error rate, envelope correlation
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
