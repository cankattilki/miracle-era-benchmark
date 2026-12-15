# miracle-era-benchmark

Runs pyMOR's eigensystem realization algorithm (`pymor.reductors.era.ERAReductor`, unmodified,
`force_stability=True`) on subsets of the MIRACLE dataset of measured impulse responses and writes
one csv row per reduced order. The runs can be done locally or on GitHub Actions' free runners.

Dataset: S. Kujawski, A. J. R. Pelling, E. Sarradj, *MIRACLE - a microphone array impulse response
dataset for acoustic learning*, EURASIP J. Audio Speech Music Process. 2024:32,
[doi:10.1186/s13636-024-00352-8](https://doi.org/10.1186/s13636-024-00352-8).

## Install

Python 3.11, pyMOR 2026.1.1:

```
pip install -e .
```

## Data

The data are on TU Berlin's DepositOnce, current version 5 (2026-10-29):
[doi:10.14279/depositonce-26877](https://doi.org/10.14279/depositonce-26877), licence
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The `.h5` files are the same
(same MD5) as in version 4, doi:10.14279/depositonce-20837. They are not part of this repository.

```
python scripts/download_data.py R2 --data-dir data
```

downloads `data/R2.h5` (scenarios A1, A2, R2: 1.07 GB each; D1: 0.30 GB) and checks size and MD5.
`--resolve` looks up the file URL from the DOI through the DepositOnce API first; `--url` takes
any other location.

## Run locally

```
python scripts/run_era.py --data-dir data --scenario R2 --subset small --orders 100 400 800 --out results/era-R2-small.csv
```

Columns: `order, err_pct, err_db, spectral_radius, seconds, peak_rss_mb` (plus scenario and subset).
`seconds` of the first order includes the SVD of the Hankel matrix; `peak_rss_mb` is only filled in
on Linux/macOS. `--save-model R PATH` additionally stores `A, B, C` of the order-`R` model as `.npz`.

## GitHub Actions

The workflow `.github/workflows/era.yml` is started by hand: *Actions* tab -> *era* -> *Run workflow*,
choosing scenario, subset, orders and (optionally) one order whose model is saved. It runs on
`ubuntu-latest` (4 CPUs, 16 GB RAM, 6 h job limit for public repositories), caches the data file,
and uploads the csv (and model file) as the workflow artifact `era-<scenario>-<subset>-<run id>`,
downloadable from the run's summary page for the repository's artifact retention period.

## Subsets

Indices are 1-based. Samples 69 to 640 (572 samples) of every impulse response are used.

| name    | microphones                                       | sources                    |
|---------|---------------------------------------------------|----------------------------|
| `small` | 1, 22, 43, 64                                     | 4 x 4 centre block (16)    |
| `8x121` | round(linspace(1, 64, 8)) = 1, 10, 19, 28, 37, 46, 55, 64 | 11 x 11 centre block (121) |

The `n x n` centre block is found by counting grid lines: source x coordinates
(`/data/location/source`, rounded to 0.1 mm) are sorted and made unique, and the `n` consecutive
values starting at 0-based index `len(xs)//2 - n//2` are taken; likewise for y. The block consists of
all sources on these lines, in ascending index order (for R2, `n = 4` gives sources 1951 to 2146).

## Error measure

The relative error of Eq. (30) of the dataset paper, over all samples `k`, microphones `i` and
sources `j` of the subset:

    e = ||h - h_r||_F / ||h||_F,   reported as 100 e (%) and 20 log10(e) (dB),

where `h[k, i, j]` is the measured impulse response and `h_r[k] = C A^k B` (`k = 0, 1, ...`) that of
the reduced discrete-time model with sampling time `1/fs`, i.e. its first sample is `C B` and is
compared with sample 69.

## Tests

```
pip install -e .[test]
pytest
```

## Licence

Code: BSD 2-Clause (see `LICENSE`). Data: CC BY-NC-SA 4.0 (see the DepositOnce record).

## Low-pass variant and band measures

`scripts/run_era.py --lowpass-hz 1000` identifies the model from low-pass filtered data. Every model is scored
against the original data: full-band relative error, relative error in `--band` (default 100 Hz to 1 kHz) and
third-octave level differences above the band.

`--num-left N` / `--num-right N` use pyMOR's tangential projection of the outputs / inputs onto `N` directions
(constructor arguments of `RandomizedERAReductor` with `--randomized`, arguments of `ERAReductor.reduce` otherwise);
the model keeps all outputs and inputs.
