"""Low-pass filter of the data and frequency-domain error measures (in-band relative error, third-octave levels).

Both use the DFT along time of the response zero-padded to `4n` points (`rfft`). `model_or_response`
is a discrete-time |LTIModel| (its impulse response over `n = len(data)` samples is used) or an
array of the same shape `(n, p, m)` as `data`.
"""

import numpy as np

from miracle_bench.error import impulse_response


def _spectra(model_or_response, data, fs):
    hhat = model_or_response if isinstance(model_or_response, np.ndarray) else impulse_response(model_or_response,
                                                                                                 len(data))
    assert hhat.shape == data.shape
    n_fft = 4 * len(data)
    return (np.fft.rfft(hhat, n=n_fft, axis=0), np.fft.rfft(data, n=n_fft, axis=0),
            np.fft.rfftfreq(n_fft, 1 / fs))


def band_error(model_or_response, data, fs, band):
    r"""Relative error :math:`\sqrt{\sum |H - \hat{H}|^2 / \sum |H|^2}` over the DFT bins with
    `band[0] <= f <= band[1]`, all microphones and sources."""
    Hhat, H, f = _spectra(model_or_response, data, fs)
    sel = (f >= band[0]) & (f <= band[1])
    return float(np.sqrt(np.sum(np.abs(H[sel] - Hhat[sel])**2) / np.sum(np.abs(H[sel])**2)))


def third_octave_bands(fs, f_from, f_top=16000.):
    """Third-octave bands `(lo, centre, hi)`, centres `1000 * 2^(k/3)`, edges `centre * 2^(+-1/6)`.

    Only bands with lower edge `>= f_from` and centre `<= f_top`; the upper edge is clipped at `fs/2`.
    """
    k = np.arange(np.floor(3 * np.log2(f_from / 1000)), np.ceil(3 * np.log2(f_top / 1000)) + 1)
    fc = 1000 * 2**(k / 3)
    lo, hi = fc * 2**(-1 / 6), np.minimum(fc * 2**(1 / 6), fs / 2)
    keep = (lo >= f_from * (1 - 1e-12)) & (fc <= f_top * (1 + 1e-12))
    return np.stack([lo[keep], fc[keep], hi[keep]], axis=1)


def third_octave_difference(model_or_response, data, fs, f_from):
    r"""Third-octave level differences :math:`10\log_{10}(E_\mathrm{model} / E_\mathrm{data})` in dB.

    Band energy is the sum of :math:`|H|^2` over the DFT bins with `lo <= f < hi` (`f <= hi` for a
    band clipped at `fs/2`), bands from :func:`third_octave_bands`.

    Returns
    -------
    dict with
        `pair_rms_db`: per (microphone, source) pair, RMS over bands, shape `(p, m)`;
        `median_pair_rms_db`: its median over pairs;
        `array_rms_db`, `array_max_db`: energies summed over all pairs first, then RMS and max of the
        absolute difference over bands;
        `bands`: the `(lo, centre, hi)` rows used.
    """
    Hhat, H, f = _spectra(model_or_response, data, fs)
    bands = third_octave_bands(fs, f_from)
    E_model, E_data = (np.stack([np.sum(np.abs(X[(f >= lo) & ((f <= hi) if hi >= fs / 2 else (f < hi))])**2, axis=0)
                                 for lo, _, hi in bands]) for X in (Hhat, H))  # (bands, p, m)
    pair_rms = np.sqrt(np.mean((10 * np.log10(E_model / E_data))**2, axis=0))
    array_diff = 10 * np.log10(E_model.sum(axis=(1, 2)) / E_data.sum(axis=(1, 2)))
    return {'pair_rms_db': pair_rms, 'median_pair_rms_db': float(np.median(pair_rms)),
            'array_rms_db': float(np.sqrt(np.mean(array_diff**2))), 'array_max_db': float(np.max(np.abs(array_diff))),
            'bands': bands}


def lowpass(data, fs, edge_hz, transition_hz=200.):
    """Zero-phase low-pass of `data` (shape `(n, p, m)`) along time.

    The DFT of the data zero-padded to `4n` points is multiplied by a mask that is 1 up to `edge_hz`
    and falls to 0 by a raised cosine over `transition_hz`; the first `n` samples of the inverse are kept.
    """
    n = len(data)
    f = np.fft.rfftfreq(4 * n, 1 / fs)
    x = np.clip((f - edge_hz) / transition_hz, 0, 1)
    mask = 0.5 + 0.5 * np.cos(np.pi * x)
    return np.fft.irfft(np.fft.rfft(data, n=4 * n, axis=0) * mask[:, None, None], n=4 * n, axis=0)[:n]