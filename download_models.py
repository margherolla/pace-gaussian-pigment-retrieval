#!/usr/bin/env python3
"""Download the versioned PACE Random Forest models from Zenodo.

Usage: python download_models.py
Requires Python 3.10+; no additional packages required.
"""
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import hashlib
import json
import shutil
import sys
import zipfile

RECORD_ID = '24898556'
DOI = '10.5281/zenodo.24898556'
ARCHIVE = 'PACE_RF_models_v1.0.zip'
MODELS_DIR = Path(__file__).resolve().parent / 'models'
EXPECTED = tuple(
    f'agaus_{wl}_newpeaks_400_to_588nm_wl_std__DERIV_raw_d1_FINAL_RF.joblib'
    for wl in (434, 496, 524, 676)
)


def request(url):
    return urlopen(Request(url, headers={'User-Agent': 'PACE-pigment-retrieval/1.0'}), timeout=120)


def download_models():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    missing = [name for name in EXPECTED if not (MODELS_DIR / name).is_file()]
    if not missing:
        print('All four model files already exist. Nothing downloaded or overwritten.')
        return
    print(f'Fetching Zenodo record {RECORD_ID} ...', flush=True)
    with request(f'https://zenodo.org/api/records/{RECORD_ID}') as response:
        record = json.load(response)
    if record.get('doi') != DOI:
        raise ValueError('Zenodo record DOI does not match the expected version.')
    matches = [f for f in record['files'] if f['key'] == ARCHIVE]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one archive named {ARCHIVE}.')
    entry = matches[0]
    checksum = entry['checksum']
    algorithm, expected_digest = checksum.split(':', 1)
    digest = hashlib.new(algorithm)
    with TemporaryDirectory(prefix='.pace_models_', dir=MODELS_DIR) as tmp:
        temp = Path(tmp)
        archive = temp / ARCHIVE
        print(f'Downloading {ARCHIVE} ...', flush=True)
        with request(entry['links']['self']) as response, archive.open('wb') as out:
            total = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                total += len(chunk)
        if total != entry['size'] or digest.hexdigest().lower() != expected_digest.lower():
            raise ValueError('Archive size or checksum mismatch; no models installed.')
        print('Archive checksum verified. Extracting models ...', flush=True)
        with zipfile.ZipFile(archive) as z:
            members = {}
            for info in z.infolist():
                if info.is_dir():
                    continue
                name = PurePosixPath(info.filename.replace('\\', '/')).name
                if name in EXPECTED:
                    if name in members:
                        raise ValueError(f'Duplicate model in ZIP: {name}')
                    members[name] = info
            if set(members) != set(EXPECTED):
                raise ValueError(f'Missing expected files in archive: {sorted(set(EXPECTED) - set(members))}')
            for name in missing:
                with z.open(members[name]) as src, (temp / name).open('wb') as dst:
                    shutil.copyfileobj(src, dst)
                if (temp / name).stat().st_size == 0:
                    raise ValueError(f'Empty model file: {name}')
        for name in missing:
            destination = MODELS_DIR / name
            if destination.exists():
                print(f'Preserving existing file: {name}')
                continue
            (temp / name).rename(destination)
            print(f'Installed: {name}')
    print(f'All four models are available in {MODELS_DIR}')


if __name__ == '__main__':
    try:
        download_models()
    except HTTPError as exc:
        print(f'Download failed: HTTP {exc.code}. The Zenodo record may still be unpublished or inaccessible.\nhttps://doi.org/{DOI}', file=sys.stderr)
        sys.exit(1)
    except (URLError, OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        print(f'Model download failed: {exc}', file=sys.stderr)
        sys.exit(1)
