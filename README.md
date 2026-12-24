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
3. **Current spread.** Each electrode also reaches its neighbours, fading by 2 dB per mm.
   The rate is adjustable.
4. **Resynthesis.** The envelopes modulate noise bands, so people with typical hearing can
   listen to the result.

## First result

One sentence, with speech-shaped noise at 5 dB SNR. STOI estimates intelligibility from 0 to
1. This is a single clip, so treat it as a check of the simulation and not as evidence.

| Channels | Current spread | STOI, clean | STOI, noisy |
|---:|:---:|---:|---:|
| 4 | no | 0.57 | 0.40 |
| 8 | no | 0.63 | 0.44 |
| 16 | no | 0.68 | 0.46 |
| 4 | yes | 0.55 | 0.40 |
| 8 | yes | 0.56 | 0.41 |
| 16 | yes | 0.56 | 0.41 |

Without spread, more electrodes help. With spread, going from 8 to 16 adds almost nothing.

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

**Software:** NumPy, SciPy, Matplotlib, SoundFile, [pystoi](https://github.com/mpariente/pystoi),
pytest.

**AI tools:** Claude Code (Anthropic) was used to help plan the project and to write code and
documentation.
