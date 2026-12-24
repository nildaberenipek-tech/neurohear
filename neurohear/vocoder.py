"""Cochlear implant simulation (channel vocoder).

audio -> band-pass filters -> envelopes -> current spread -> modulated carriers -> audio

This simulates the information an implant delivers. It is not a clinical model.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

# Greenwood (1990) constants for the human cochlea.
A, ALPHA, K = 165.4, 0.06, 0.88  # ALPHA is per mm, for a 35 mm cochlea


def greenwood_freq(place_mm):
    """Characteristic frequency (Hz) at a distance from the apex (mm)."""
    return A * (10 ** (ALPHA * np.asarray(place_mm, dtype=float)) - K)


def greenwood_place(freq_hz):
    """Distance from the apex (mm) of a characteristic frequency (Hz)."""
    return np.log10(np.asarray(freq_hz, dtype=float) / A + K) / ALPHA


def effective_channels(spread):
    """How many independent channels a spread matrix leaves.

    Participation ratio of the squared singular values: n for perfectly separate
    channels, 1 when every channel carries the same signal. It is a mathematical
    summary, not a measured number of perceptual channels.
    """
    power = np.linalg.svd(spread, compute_uv=False) ** 2
    return power.sum() ** 2 / np.square(power).sum()


class CIVocoder:
    """
    n_channels       number of electrodes, each with one analysis band
    spread_db_per_mm how fast the current fades along the cochlea.
                     Lower is blurrier. None means no spread.
                     The default, 4 dB/mm, was chosen with
                     scripts/calibrate_spread.py: speech stays mostly recognisable
                     in quiet and collapses in noise. It is not a measured value.
    carrier          "noise" or "tone"
    """

    def __init__(self, n_channels=8, spread_db_per_mm=4.0, carrier="noise",
                 f_low=200.0, f_high=7000.0, env_cutoff=160.0, fs=16000, seed=0):
        if n_channels < 1:
            raise ValueError("n_channels must be at least 1")
        if not 0 < f_low < f_high < fs / 2:
            raise ValueError("need 0 < f_low < f_high < fs / 2")
        if spread_db_per_mm is not None and spread_db_per_mm <= 0:
            raise ValueError("spread_db_per_mm must be positive, or None for no spread")
        if carrier not in ("noise", "tone"):
            raise ValueError("carrier must be 'noise' or 'tone'")
        self.n_channels, self.carrier, self.fs, self.seed = n_channels, carrier, fs, seed

        # Bands of equal width in mm on the cochlea, not in Hz (tonotopy).
        edges_mm = np.linspace(greenwood_place(f_low), greenwood_place(f_high), n_channels + 1)
        self.edges_hz = greenwood_freq(edges_mm)
        self.places_mm = (edges_mm[:-1] + edges_mm[1:]) / 2
        self.centers_hz = greenwood_freq(self.places_mm)

        # Filters run forwards and backwards: no delay, and twice the stated order.
        self._bands = [butter(3, (lo, hi), "bandpass", fs=fs, output="sos")
                       for lo, hi in zip(self.edges_hz[:-1], self.edges_hz[1:])]
        self._lowpass = butter(2, env_cutoff, fs=fs, output="sos")

        # spread[i, j]: amplitude reaching the nerve at electrode i from electrode j.
        distance = np.abs(self.places_mm[:, None] - self.places_mm[None, :])
        self.spread = (np.eye(n_channels) if spread_db_per_mm is None
                       else 10 ** (-spread_db_per_mm * distance / 20))

    def envelopes(self, x):
        """What the processor extracts: (n_channels, samples) slow amplitude envelopes."""
        x = np.asarray(x, dtype=float)
        if x.ndim != 1:
            raise ValueError("expected mono audio (1-D array)")
        rectified = np.abs([sosfiltfilt(band, x) for band in self._bands])
        return np.maximum(sosfiltfilt(self._lowpass, rectified, axis=-1), 0.0)

    def neural_envelopes(self, x):
        """What reaches the nerve: envelopes after current spread (powers add)."""
        return np.sqrt(self.spread**2 @ self.envelopes(x) ** 2)

    def _carriers(self, n):
        if self.carrier == "tone":
            t = np.arange(n) / self.fs
            return np.sin(2 * np.pi * self.centers_hz[:, None] * t)
        noise = np.random.default_rng(self.seed).standard_normal((self.n_channels, n))
        bands = np.array([sosfiltfilt(b, row) for b, row in zip(self._bands, noise)])
        return bands / np.sqrt(np.mean(bands**2, axis=1, keepdims=True))

    def __call__(self, x):
        """Simulated implant sound, at the same RMS level as the input."""
        env = self.neural_envelopes(x)
        modulated = env * self._carriers(env.shape[1])
        # Filter again so modulation sidebands stay inside each band.
        y = sum(sosfiltfilt(b, row) for b, row in zip(self._bands, modulated))
        level = np.sqrt(np.mean(y**2))
        return y * np.sqrt(np.mean(np.square(x))) / level if level > 0 else y
