"""Fetch the pinned numeric Pearl installation. Python standard library only."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request

NAME = 'Pearl88.piano.npz'
URL = 'https://github.com/SherimaX/Music/releases/download/pearl-88-20261219/' + NAME
SHA256 = '8197ea4def8e03e69de349547a6c1acf10c216d65eb3fa211cb9f119496e02a9'
LENGTH = 302050640
BLOCK = 1024 * 1024


def check(path):
    if path.stat().st_size != LENGTH:
        raise ValueError(f'Unexpected size for {path.name}. Expected {LENGTH} bytes.')
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != SHA256:
            raise ValueError(f'SHA-256 mismatch for {path.name}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-file', type=Path, help='install an already downloaded asset')
    parser.add_argument('--check', action='store_true', help='verify an installed copy offline')
    args = parser.parse_args()
    default = Path(__file__).resolve().parent / 'instruments' / NAME
    dest = Path(os.environ.get('PEARL_MODEL', default)).expanduser().resolve()
    if dest.exists() or args.check:
        check(dest)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f'Installing {NAME} ({LENGTH:,} bytes)', flush=True)
        source = args.from_file.open('rb') if args.from_file else urllib.request.urlopen(URL, timeout=120)
        tmp = None
        try:
            with source, tempfile.NamedTemporaryFile(dir=dest.parent, suffix='.part', delete=False) as f:
                tmp = Path(f.name)
                while chunk := source.read(BLOCK):
                    if f.tell() + len(chunk) > LENGTH:
                        raise ValueError('Oversized installation file')
                    f.write(chunk)
            check(tmp)
            if dest.exists():
                check(dest)
            else:
                tmp.replace(dest)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    print(f'Verified {dest}\nSHA-256 {SHA256}')


if __name__ == '__main__':
    main()
