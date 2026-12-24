import numpy as np
import pytest

from neurohear import (CIVocoder, add_noise, effective_channels, greenwood_freq,
                       greenwood_place)

FS = 16000
T = np.arange(FS) / FS


def test_greenwood_known_values_and_inverse():
    # The human map runs from about 20 Hz (apex) to about 20 kHz (base, 35 mm).
    assert greenwood_freq(0) == pytest.approx(19.8, abs=0.1)
    assert greenwood_freq(35) == pytest.approx(20677, rel=0.01)
    f = np.array([200, 1000, 7000])
    assert greenwood_freq(greenwood_place(f)) == pytest.approx(f)


@pytest.mark.parametrize("n", [4, 8, 16])
def test_bands_equal_in_mm(n):
    v = CIVocoder(n)
    assert v.edges_hz[[0, -1]] == pytest.approx([200, 7000])
    assert np.ptp(np.diff(greenwood_place(v.edges_hz))) < 1e-9


@pytest.mark.parametrize("n", [4, 8, 16])
def test_tone_lands_in_its_own_channel(n):
    v = CIVocoder(n)
    for i, f in enumerate(v.centers_hz):
        level = v.envelopes(np.sin(2 * np.pi * f * T)).mean(axis=1)
        assert level.argmax() == i


def test_spread_leaks_at_the_requested_slope():
    slope = 2.0
    v = CIVocoder(8, spread_db_per_mm=slope)
    drop_db = -20 * np.log10(v.spread[3, 4])
    assert drop_db == pytest.approx(slope * (v.places_mm[4] - v.places_mm[3]))


def test_more_spread_means_fewer_effective_channels():
    n = [effective_channels(CIVocoder(16, s).spread) for s in (None, 4, 2, 1)]
    assert n[0] == pytest.approx(16)
    assert n == sorted(n, reverse=True)


@pytest.mark.parametrize("carrier", ["noise", "tone"])
def test_output_keeps_length_level_and_envelope(carrier):
    x = np.sin(2 * np.pi * 1000 * T) * (1 + np.sin(2 * np.pi * 4 * T)) * 0.1
    v = CIVocoder(8, carrier=carrier)
    y = v(x)
    assert y.shape == x.shape
    assert np.sqrt(np.mean(y**2)) == pytest.approx(np.sqrt(np.mean(x**2)))
    ch = v.envelopes(x).mean(axis=1).argmax()
    assert np.corrcoef(v.envelopes(x)[ch], v.envelopes(y)[ch])[0, 1] > 0.8


def test_silence_stays_silent():
    assert not CIVocoder(8)(np.zeros(FS)).any()


def test_same_seed_same_output():
    x = np.random.default_rng(1).standard_normal(FS)
    assert np.array_equal(CIVocoder(8)(x), CIVocoder(8)(x))


def test_add_noise_hits_requested_snr():
    rng = np.random.default_rng(0)
    s, n = rng.standard_normal(FS), rng.standard_normal(FS // 3)
    added = add_noise(s, n, 5) - s
    assert 10 * np.log10(np.mean(s**2) / np.mean(added**2)) == pytest.approx(5)


@pytest.mark.parametrize("bad", [dict(n_channels=0), dict(spread_db_per_mm=0),
                                 dict(f_high=9000), dict(carrier="x")])
def test_bad_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        CIVocoder(**bad)


def test_reads_phone_recordings(tmp_path):
    av = pytest.importorskip("av")
    from neurohear.audio import load_recording
    t = np.arange(48000) / 48000
    with av.open(str(tmp_path / "x.m4a"), "w") as f:
        stream = f.add_stream("aac", rate=48000, layout="mono")
        frame = av.AudioFrame.from_ndarray(
            np.sin(2 * np.pi * 440 * t).astype(np.float32)[None], format="fltp", layout="mono")
        frame.sample_rate = 48000
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            f.mux(packet)
    x = load_recording(tmp_path / "x.m4a")
    assert len(x) == pytest.approx(16000, abs=1500)
    assert np.abs(np.fft.rfft(x)).argmax() * 16000 / len(x) == pytest.approx(440, abs=3)
