"""Synthetic checks of the conventions (no MIRACLE data needed)."""

import h5py
import numpy as np
from pymor.models.iosys import LTIModel
from pymor.reductors.era import ERAReductor

from miracle_bench import centre_block, impulse_response, load_miracle, relative_error, to_db


def random_stable(n=6, p=2, m=3, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    A *= 0.9 / np.abs(np.linalg.eigvals(A)).max()
    return A, rng.standard_normal((n, m)), rng.standard_normal((p, n))


def test_impulse_response_and_error():
    A, B, C = random_stable()
    fom = LTIModel.from_matrices(A, B, C, sampling_time=1.0)
    h = impulse_response(fom, 20)
    assert h.shape == (20, 2, 3)
    np.testing.assert_allclose(h[0], C @ B)
    np.testing.assert_allclose(h[3], C @ np.linalg.matrix_power(A, 3) @ B)
    assert relative_error(fom, h) < 1e-14
    # Frobenius norm over all samples, outputs and inputs
    pert = h.copy()
    pert[5, 1, 2] += 0.1 * np.linalg.norm(h)
    np.testing.assert_allclose(relative_error(fom, pert), 0.1 / np.linalg.norm(pert) * np.linalg.norm(h))
    np.testing.assert_allclose(to_db(0.1), -20.0)


def test_descriptor_e_is_eliminated():
    A, B, C = random_stable()
    E = np.eye(6) + 0.1 * np.random.default_rng(1).standard_normal((6, 6))
    h = impulse_response(LTIModel.from_matrices(E @ A, E @ B, C, E=E, sampling_time=1.0), 10)
    np.testing.assert_allclose(h, impulse_response(LTIModel.from_matrices(A, B, C, sampling_time=1.0), 10))


def test_era_recovers_exact_order():
    A, B, C = random_stable()
    h = impulse_response(LTIModel.from_matrices(A, B, C, sampling_time=1.0), 40)
    # data[0] = C B is the layout pyMOR's ERA expects: exact recovery without forced stability
    assert relative_error(ERAReductor(h, sampling_time=1.0, force_stability=False).reduce(6), h) < 1e-8
    # force_stability=True (as in scripts/run_era.py) gives a stable model with a small error
    rom = ERAReductor(h, sampling_time=1.0, force_stability=True).reduce(6)
    assert np.abs(np.linalg.eigvals(rom.to_matrices(format='dense')[0])).max() < 1
    assert relative_error(rom, h) < 1e-2


def test_loading_and_centre_block(tmp_path):
    n_grid, n_mics, n_t = 8, 5, 30
    g = np.arange(n_grid) * 0.01 - 0.035
    x, y = np.meshgrid(g, g, indexing='ij')
    loc = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 0.5)])
    ir = np.random.default_rng(2).standard_normal((x.size, n_mics, n_t)).astype(np.float32)
    path = tmp_path / 'synthetic.h5'
    with h5py.File(path, 'w') as f:
        f['data/impulse_response'] = ir
        f['data/location/source'] = loc
        f['metadata/sampling_rate'] = 32000
    idx = centre_block(path, 2)  # lines 3 and 4 (0-based) in x and y
    np.testing.assert_array_equal(idx, [28, 29, 36, 37])
    assert len(centre_block(path, 3)) == 9
    data, fs = load_miracle(path, [1, 5], idx, samples=(3, 12))
    assert fs == 32000 and data.shape == (10, 2, 4) and data.dtype == np.float64
    np.testing.assert_array_equal(data[0, 1, 2], ir[idx[2] - 1, 4, 2])
