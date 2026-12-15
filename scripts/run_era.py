"""Run pyMOR's ERAReductor (unmodified, force_stability=True) on a MIRACLE subset; one csv row per order.

With ``--lowpass-hz`` the reductor gets low-pass filtered data; every model is scored against the
original data: full-band relative error, relative error in ``--band`` and third-octave level
differences above the band.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from pymor.reductors.era import ERAReductor, RandomizedERAReductor  # noqa: E402

from miracle_bench import (SUBSETS, band_error, impulse_response, load_subset, lowpass,  # noqa: E402
                           third_octave_difference, to_db)


def peak_rss_mb():
    """Peak resident memory of this process in MB (Linux/macOS only; ``''`` elsewhere)."""
    try:
        import resource
    except ImportError:
        return ''
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return f'{kb / 1024 / (1024 if sys.platform == "darwin" else 1):.0f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', default='data', help='folder containing <scenario>.h5')
    ap.add_argument('--scenario', default='R2', choices=['A1', 'A2', 'D1', 'R2'])
    ap.add_argument('--subset', default='small', choices=sorted(SUBSETS))
    ap.add_argument('--orders', type=int, nargs='+', required=True)
    ap.add_argument('--out', required=True, help='output csv file')
    ap.add_argument('--randomized', action='store_true',
                    help='use pyMOR''s RandomizedERAReductor (default settings) instead of ERAReductor')
    ap.add_argument('--num-left', type=int, metavar='N',
                    help='tangential projection of the outputs onto N directions (pyMOR''s num_left)')
    ap.add_argument('--num-right', type=int, metavar='N',
                    help='tangential projection of the inputs onto N directions (pyMOR''s num_right); the model '
                         'keeps all inputs, its B has rank at most N')
    ap.add_argument('--lowpass-hz', type=float, help='identify from data low-pass filtered at this frequency')
    ap.add_argument('--lowpass-transition-hz', type=float, default=200.,
                    help='width of the raised-cosine roll-off of the low-pass above its cut-off')
    ap.add_argument('--band', type=float, nargs=2, default=[100., 1000.], metavar=('LO', 'HI'),
                    help='band of the in-band error in Hz; third-octave levels are compared above HI')
    ap.add_argument('--save-model', nargs=2, metavar=('R', 'PATH'),
                    help='store A, B, C of the order-R model as .npz')
    args = ap.parse_args()

    data, fs, mics, sources = load_subset(Path(args.data_dir) / f'{args.scenario}.h5', args.subset)
    print(f'{args.scenario}/{args.subset}: data {data.shape} (samples, mics, sources), fs {fs:g} Hz, '
          f'sources {sources[0]}..{sources[-1]}', flush=True)

    t0 = time.perf_counter()
    fit_data = lowpass(data, fs, args.lowpass_hz, args.lowpass_transition_hz) if args.lowpass_hz else data
    reductor = RandomizedERAReductor if args.randomized else ERAReductor
    # RandomizedERAReductor takes the tangential directions in the constructor, ERAReductor in reduce()
    tangential = {k: v for k, v in [('num_left', args.num_left), ('num_right', args.num_right)] if v is not None}
    if args.randomized:
        era = reductor(fit_data, sampling_time=1 / fs, force_stability=True, **tangential)
    else:
        era = reductor(fit_data, sampling_time=1 / fs, force_stability=True)
    print(f'{reductor.__name__} set up in {time.perf_counter() - t0:.1f} s', flush=True)

    save_r = int(args.save_model[0]) if args.save_model else None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['scenario', 'subset', 'reductor', 'lowpass_hz', 'num_left', 'num_right', 'order', 'err_pct', 'err_db', 'band_err_pct',
                    'third_octave_median_db', 'third_octave_array_db', 'spectral_radius', 'seconds', 'peak_rss_mb'])
        for r in sorted(set(args.orders) | ({save_r} if save_r else set())):
            t0 = time.perf_counter()
            rom = era.reduce(r) if args.randomized else era.reduce(r, **tangential)
            h = impulse_response(rom, len(data))
            err = np.linalg.norm(data - h) / np.linalg.norm(data)
            band = band_error(h, data, fs, args.band)
            to = third_octave_difference(h, data, fs, args.band[1])
            A, B, C, _, _ = rom.to_matrices(format='dense')
            rho = np.abs(np.linalg.eigvals(A)).max()
            sec = time.perf_counter() - t0
            if r == save_r:
                np.savez(args.save_model[1], A=A, B=B, C=C, sampling_time=1 / fs, mics=mics,
                         sources=sources)
                print(f'saved order-{r} model to {args.save_model[1]}', flush=True)
            if r not in args.orders:
                continue
            mem = peak_rss_mb()
            w.writerow([args.scenario, args.subset, reductor.__name__, args.lowpass_hz or '',
                        args.num_left or '', args.num_right or '', r, f'{100 * err:.6f}', f'{to_db(err):.3f}',
                        f'{100 * band:.6f}', f'{to["median_pair_rms_db"]:.4f}', f'{to["array_rms_db"]:.4f}',
                        f'{rho:.6f}', f'{sec:.1f}', mem])
            f.flush()
            print(f'r={r}: {100 * err:.6f} % ({to_db(err):.2f} dB), band {100 * band:.4f} %, '
                  f'third-octave {to["median_pair_rms_db"]:.3f} dB, spectral radius {rho:.6f}, '
                  f'{sec:.1f} s, peak RSS {mem or "n/a"} MB', flush=True)


if __name__ == '__main__':
    main()
