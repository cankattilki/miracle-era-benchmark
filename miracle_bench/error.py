"""Impulse response of a discrete-time model and the relative error of the MIRACLE paper (Eq. 30)."""

import numpy as np


def impulse_response(model, n):
    """Return ``h[k] = C A^k B`` for ``k = 0, ..., n-1``, shape ``(n, p, m)``; the first sample is ``C B``.

    ``model`` is a discrete-time pyMOR ``LTIModel`` without feedthrough. A non-identity ``E`` is
    eliminated as ``(E^{-1} A, E^{-1} B, C)``.
    """
    A, B, C, D, E = model.to_matrices(format='dense')
    if not model.sampling_time > 0:
        raise ValueError('model must be discrete-time')
    if D is not None and np.any(D):
        raise ValueError('model must not have a feedthrough term')
    if E is not None:
        A, B = np.linalg.solve(E, A), np.linalg.solve(E, B)
    h = np.empty((n, C.shape[0], B.shape[1]))
    x = B
    for k in range(n):
        h[k] = C @ x
        x = A @ x
    return h


def relative_error(model, data):
    """Relative Frobenius error ``||h - h_model||_F / ||h||_F`` over all samples, microphones, sources."""
    return np.linalg.norm(data - impulse_response(model, len(data))) / np.linalg.norm(data)


def to_db(err):
    """Relative error in dB, ``20 log10(err)``."""
    return 20 * np.log10(err)
