"""Run pyMOR's ERAReductor (unmodified, force_stability=True) on a MIRACLE subset; one csv row per order."""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from pymor.reductors.era import ERAReductor  # noqa: E402

from miracle_bench import SUBSETS, load_subset, relative_error, to_db  # noqa: E402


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
    ap.add_argument('--save-model', nargs=2, metavar=('R', 'PATH'),
                    help='store A, B, C of the order-R model as .npz')
    args = ap.parse_args()

    data, fs, mics, sources = load_subset(Path(args.data_dir) / f'{args.scenario}.h5', args.subset)
    print(f'{args.scenario}/{args.subset}: data {data.shape} (samples, mics, sources), fs {fs:g} Hz, '
          f'sources {sources[0]}..{sources[-1]}', flush=True)

    t0 = time.perf_counter()
    era = ERAReductor(data, sampling_time=1 / fs, force_stability=True)
    print(f'ERAReductor set up in {time.perf_counter() - t0:.1f} s', flush=True)

    save_r = int(args.save_model[0]) if args.save_model else None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['scenario', 'subset', 'order', 'err_pct', 'err_db', 'spectral_radius', 'seconds',
                    'peak_rss_mb'])
        for r in sorted(set(args.orders) | ({save_r} if save_r else set())):
            t0 = time.perf_counter()
            rom = era.reduce(r)
            err = relative_error(rom, data)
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
            w.writerow([args.scenario, args.subset, r, f'{100 * err:.6f}', f'{to_db(err):.3f}',
                        f'{rho:.6f}', f'{sec:.1f}', mem])
            f.flush()
            print(f'r={r}: {100 * err:.6f} % ({to_db(err):.2f} dB), spectral radius {rho:.6f}, '
                  f'{sec:.1f} s, peak RSS {mem or "n/a"} MB', flush=True)


if __name__ == '__main__':
    main()
