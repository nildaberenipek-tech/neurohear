"""Noise removal before the implant: a small neural network and a classical method."""
import numpy as np
import torch
from scipy.signal import istft, sosfreqz, stft
from torch import nn

from .vocoder import CIVocoder

FS, N_FFT, HOP = 16000, 512, 128


class Enhancer(nn.Module):
    """Causal recurrent network that predicts how much of each frequency to keep."""

    def __init__(self, hidden=256, max_gain=1.0):
        super().__init__()
        self.config = dict(hidden=hidden, max_gain=max_gain)
        bins = N_FFT // 2 + 1
        self.inp = nn.Sequential(nn.Linear(bins, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.rnn = nn.GRU(hidden, hidden, num_layers=2, batch_first=True)
        self.out = nn.Linear(hidden, bins)
        self.register_buffer("window", torch.hann_window(N_FFT).sqrt(), persistent=False)

    def spectrum(self, x):
        """(batch, samples) -> complex (batch, bins, frames)"""
        return torch.stft(x, N_FFT, HOP, window=self.window, return_complex=True)

    def forward(self, x):
        """Noisy audio -> enhanced spectrum."""
        X = self.spectrum(x)
        features = torch.log(X.abs() + 1e-3).transpose(1, 2)
        mask = self.config["max_gain"] * torch.sigmoid(self.out(self.rnn(self.inp(features))[0]))
        return X * mask.transpose(1, 2)

    @torch.no_grad()
    def enhance(self, x):
        """1-D numpy audio in, enhanced audio of the same length and scale out."""
        x = np.asarray(x)
        level = np.sqrt(np.mean(x**2)) + 1e-9
        Y = self(torch.tensor(x / level, dtype=torch.float32)[None])
        y = torch.istft(Y, N_FFT, HOP, window=self.window, length=len(x))
        return y[0].numpy() * level


def save_enhancer(net, path):
    torch.save({"config": net.config, "weights": net.state_dict()}, path)


def load_enhancer(path):
    saved = torch.load(path, weights_only=True)
    net = Enhancer(**saved["config"])
    net.load_state_dict(saved["weights"])
    return net.eval()


class EarLoss(nn.Module):
    """Usual target: match the clean spectrum at every frequency."""

    def forward(self, Y, S):
        return ((Y.abs() + 1e-3) ** 0.3 - (S.abs() + 1e-3) ** 0.3).square().mean()


class NerveLoss(nn.Module):
    """Our target: match the clean pattern that reaches the auditory nerve.

    Applies the vocoder's own band filters and current spread to the spectrum, so
    errors that the implant would blur away cost nothing and errors that survive do.
    """

    def __init__(self, n_channels=16, **vocoder_settings):
        super().__init__()
        voc = CIVocoder(n_channels, **vocoder_settings)
        freqs = np.fft.rfftfreq(N_FFT, 1 / FS)
        # Forward-backward filtering squares the magnitude response; power squares it again.
        bands = np.array([np.abs(sosfreqz(b, freqs, fs=FS)[1]) ** 4 for b in voc._bands])
        self.register_buffer("to_nerve", torch.tensor(voc.spread**2 @ bands, dtype=torch.float32))

    def pattern(self, S):
        power = S.real**2 + S.imag**2
        return (self.to_nerve @ power + 1e-6) ** 0.15  # same compression as EarLoss

    def forward(self, Y, S):
        return (self.pattern(Y) - self.pattern(S)).square().mean()


class SharpLoss(nn.Module):
    """Cancel the blur in advance: after current spread, the nerve should receive the
    clean pattern as it was before spread. Current can only add, so this is never fully
    reachable; the network learns to turn down electrodes that mostly hear neighbours.
    """

    def __init__(self, n_channels=16, **vocoder_settings):
        super().__init__()
        voc = CIVocoder(n_channels, **vocoder_settings)
        self.after = NerveLoss(n_channels, **vocoder_settings)
        self.before = NerveLoss(n_channels, **{**vocoder_settings, "spread_db_per_mm": None})
        # Spread raises the level of each electrode; aim for the same overall level.
        with torch.no_grad():
            self.before.to_nerve *= torch.tensor((voc.spread**2).sum(axis=1, keepdims=True),
                                                 dtype=torch.float32)

    def forward(self, Y, S):
        return (self.after.pattern(Y) - self.before.pattern(S)).square().mean()


def wiener(x):
    """Classical baseline: Wiener filter with decision-directed SNR (Ephraim & Malah,
    1984) and speech-presence noise tracking (Gerkmann & Hendriks, 2012)."""
    _, _, X = stft(x, FS, nperseg=N_FFT, noverlap=N_FFT - HOP)
    power = np.abs(X) ** 2 + 1e-12
    noise = power[:, :8].mean(axis=1)
    xi_h1, floor = 10**1.5, 10 ** (-15 / 10)
    presence_avg = np.full(len(noise), 0.5)
    previous = np.zeros(len(noise))
    gain = np.empty_like(power)
    for t in range(power.shape[1]):
        p = power[:, t]
        ratio = np.minimum(p / noise, 200)
        presence = 1 / (1 + (1 + xi_h1) * np.exp(-ratio * xi_h1 / (1 + xi_h1)))
        presence_avg = 0.9 * presence_avg + 0.1 * presence
        presence = np.where(presence_avg > 0.99, np.minimum(presence, 0.99), presence)
        noise = 0.8 * noise + 0.2 * (presence * noise + (1 - presence) * p)
        xi = 0.98 * previous / noise + 0.02 * np.maximum(p / noise - 1, 0)
        xi = np.maximum(xi, floor)
        gain[:, t] = xi / (1 + xi)
        previous = gain[:, t] ** 2 * p
    _, y = istft(X * gain, FS, nperseg=N_FFT, noverlap=N_FFT - HOP)
    return y[: len(x)]
