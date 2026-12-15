"""Read-only access to the MIRACLE ``.h5`` files and the named subsets used here."""

import h5py
import numpy as np


def load_miracle(path, mics, sources, samples=(69, 640)):
    """Load impulse responses in pyMOR's Markov-parameter layout.

    Parameters
    ----------
    path
        MIRACLE ``.h5`` file; ``/data/impulse_response`` has shape (source, mic, time).
    mics, sources
        1-based microphone and source indices, strictly ascending.
    samples
        1-based, inclusive sample range ``(first, last)``.

    Returns
    -------
    data
        float64 array of shape ``(n_samples, n_mics, n_sources)``;
        ``data[k, i, j]`` is sample ``k`` at microphone ``i`` for source ``j``.
    fs
        Sampling rate in Hz (``/metadata/sampling_rate``).
    """
    mics = np.asarray(mics, dtype=int)
    sources = np.asarray(sources, dtype=int)
    if not (np.all(np.diff(mics) > 0) and np.all(np.diff(sources) > 0)):
        raise ValueError('mics and sources must be strictly ascending')
    first, last = samples
    with h5py.File(path, 'r') as f:
        fs = float(f['metadata/sampling_rate'][()])
        ir = f['data/impulse_response'][list(sources - 1), :, first - 1:last]  # (source, mic, time)
    ir = ir[:, mics - 1, :]
    return np.ascontiguousarray(ir.transpose(2, 1, 0), dtype=np.float64), fs


def centre_block(path, n_side):
    """1-based indices of the ``n_side`` x ``n_side`` block of source-grid points around the centre.

    The block is defined by counting grid lines: source coordinates (``/data/location/source``) are
    rounded to 0.1 mm, the sorted unique x values are taken and the ``n_side`` consecutive ones
    starting at (0-based) index ``len(xs) // 2 - n_side // 2`` are selected; likewise for y. All
    sources whose (x, y) lie on the selected lines are returned in ascending order.
    """
    with h5py.File(path, 'r') as f:
        xy = np.round(f['data/location/source'][:, :2].astype(np.float64) * 1e4) / 1e4
    on_lines = np.ones(len(xy), dtype=bool)
    for axis in (0, 1):
        lines = np.unique(xy[:, axis])
        start = len(lines) // 2 - n_side // 2
        on_lines &= np.isin(xy[:, axis], lines[start:start + n_side])
    idx = np.flatnonzero(on_lines) + 1
    assert len(idx) == n_side**2, f'expected {n_side**2} sources, found {len(idx)}'
    return idx


SUBSETS = {
    'small': {'mics': [1, 22, 43, 64], 'n_side': 4, 'samples': (69, 640)},
    '8x121': {'mics': np.round(np.linspace(1, 64, 8)).astype(int).tolist(), 'n_side': 11,
              'samples': (69, 640)},
    '16x529': {'mics': [1, 5, 9, 14, 18, 22, 26, 30, 35, 39, 43, 47, 51, 56, 60, 64], 'n_side': 23,
               'samples': (69, 640)},
}


def load_subset(path, name):
    """Load a named subset; returns ``(data, fs, mics, sources)`` with 1-based ``mics``, ``sources``."""
    s = SUBSETS[name]
    mics = np.asarray(s['mics'], dtype=int)
    sources = centre_block(path, s['n_side'])
    data, fs = load_miracle(path, mics, sources, s['samples'])
    return data, fs, mics, sources
