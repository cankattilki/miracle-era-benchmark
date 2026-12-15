"""Download one MIRACLE scenario file (<scenario>.h5) into a folder unless it is already there.

Source: MIRACLE - Microphone Array Impulse Response Dataset for Acoustic Learning, TU Berlin
DepositOnce, version 5 (2026-10-29), doi:10.14279/depositonce-26877, licence CC BY-NC-SA 4.0.
The .h5 files of this version are byte-identical (same MD5) to those of version 4,
doi:10.14279/depositonce-20837. URLs, sizes and MD5 sums below are those published by the
repository's DSpace REST API. ``--resolve`` looks them up again from the DOI (useful if a newer
version moves the files); ``--url`` downloads from any other location.
"""

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

API = 'https://api-depositonce.tu-berlin.de/server/api'
DOI = '10.14279/depositonce-26877'
FILES = {  # name: (url, size in bytes, md5)
    'A1': (f'{API}/core/bitstreams/23a33897-1fcd-427e-a827-936e57a7384c/content',
           1074810584, 'ace944dd6b194af9e6d19dc69bc6f122'),
    'A2': (f'{API}/core/bitstreams/0eae4670-e7db-46ae-8f4a-e0760692bc99/content',
           1074810584, '565a0bfe7a8800cdd869f473311d9e94'),
    'D1': (f'{API}/core/bitstreams/c0084631-ea7f-4555-a659-91728023d88e/content',
           302303864, '5644ff475812c495cb3b6623f80e2bce'),
    'R2': (f'{API}/core/bitstreams/ba462434-9be3-4093-8808-178dcb17a14f/content',
           1074810584, '04eee99a1c2ac2f38a6455c54c55789e'),
}
HEADERS = {'User-Agent': 'miracle-bench-downloader'}


def _get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS)) as r:
        return json.load(r)


def resolve(doi, name):
    """Look up (url, size, md5) of file ``name`` in the record ``doi`` via the DSpace REST API."""
    item = _get_json(f'{API}/pid/find?id=doi:{doi}')
    bundles = _get_json(item['_links']['bundles']['href'])['_embedded']['bundles']
    original = next(b for b in bundles if b['name'] == 'ORIGINAL')
    bitstreams = _get_json(original['_links']['bitstreams']['href'] + '?size=100')
    for bs in bitstreams['_embedded']['bitstreams']:
        if bs['name'] == name:
            assert bs['checkSum']['checkSumAlgorithm'] == 'MD5'
            return bs['_links']['content']['href'], bs['sizeBytes'], bs['checkSum']['value']
    raise FileNotFoundError(f'{name} not found in doi:{doi}')


def md5sum(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scenario', choices=sorted(FILES))
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--resolve', action='store_true', help=f'look up URL and MD5 from doi:{DOI} first')
    ap.add_argument('--doi', default=DOI, help='record to use with --resolve')
    ap.add_argument('--url', help='download from this URL instead (MD5 check skipped unless --md5)')
    ap.add_argument('--md5', help='expected MD5 when --url is given')
    args = ap.parse_args()

    name = f'{args.scenario}.h5'
    if args.url:
        url, size, md5 = args.url, None, args.md5
    elif args.resolve:
        url, size, md5 = resolve(args.doi, name)
    else:
        url, size, md5 = FILES[args.scenario]

    target = Path(args.data_dir) / name
    if target.exists():
        print(f'{target} exists ({target.stat().st_size} bytes); nothing to do')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix('.h5.part')
    print(f'downloading {name} from {url}', flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS)) as r, open(part, 'wb') as f:
        shutil.copyfileobj(r, f, length=1 << 22)
    got = part.stat().st_size
    if size is not None and got != size:
        sys.exit(f'size mismatch: got {got} bytes, expected {size}')
    if md5:
        digest = md5sum(part)
        if digest != md5:
            sys.exit(f'MD5 mismatch: got {digest}, expected {md5}')
        print(f'MD5 ok ({digest})')
    part.replace(target)
    print(f'saved {target} ({got} bytes)')


if __name__ == '__main__':
    main()
