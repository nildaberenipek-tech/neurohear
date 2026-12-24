"""Loading, saving and mixing audio."""
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

FS = 16000


def load_audio(path, fs=FS):
    """Read a file as mono float audio at `fs` Hz."""
    x, file_fs = sf.read(path, always_2d=True)
    x = x.mean(axis=1)
    if file_fs != fs:
        g = gcd(fs, file_fs)
        x = resample_poly(x, fs // g, file_fs // g)
    return x


def load_recording(path, fs=FS):
    """Read a phone recording (m4a, mp3, ogg, wav, ...) as mono float audio at `fs` Hz."""
    import av
    resampler = av.AudioResampler(format="flt", layout="mono", rate=fs)
    with av.open(str(path)) as container:
        frames = [out for frame in container.decode(audio=0) for out in resampler.resample(frame)]
    frames += resampler.resample(None)
    return np.concatenate([f.to_ndarray().ravel() for f in frames]).astype(float)


def save_audio(path, x, fs=FS):
    """Write a wav, scaling down only if it would clip."""
    peak = np.max(np.abs(x), initial=0.0)
    sf.write(path, x * (0.99 / peak) if peak > 0.99 else x, fs)


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def speech_shaped_noise(speech, rng):
    """Steady noise with the same long-term spectrum as `speech`."""
    spectrum = np.abs(np.fft.rfft(speech))
    # Smooth over about 100 Hz so the noise keeps the shape but not the words.
    width = max(1, round(len(spectrum) * 100 / (FS / 2)))
    spectrum = np.sqrt(np.convolve(spectrum**2, np.ones(width) / width, mode="same"))
    phase = rng.uniform(0, 2 * np.pi, len(spectrum))
    noise = np.fft.irfft(spectrum * np.exp(1j * phase), n=len(speech))
    return noise * rms(speech) / rms(noise)


def add_noise(speech, noise, snr_db):
    """Mix so that speech is `snr_db` dB above the noise (RMS over the whole clip)."""
    if len(noise) < len(speech):
        noise = np.tile(noise, len(speech) // len(noise) + 1)
    noise = noise[: len(speech)]
    if rms(noise) == 0:
        raise ValueError("noise is silent")
    return speech + noise * rms(speech) / rms(noise) * 10 ** (-snr_db / 20)
