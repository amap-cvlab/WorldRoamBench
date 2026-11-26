#!/usr/bin/env python3
"""Fetch checksum-pinned assets from a release manifest; extract regular files only."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile


def safe_path(root, name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name:
        raise ValueError('Unsafe archive or destination path')
    target = (root / str(p)).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError('Path escapes destination')
    return target


def extract(archive, target, kind):
    if kind == 'tar':
        with tarfile.open(archive) as src:
            for item in src.getmembers():
                dest = safe_path(target, item.name)
                if item.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                elif item.isfile():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with src.extractfile(item) as inp, dest.open('wb') as out:
                        shutil.copyfileobj(inp, out)
                else:
                    raise ValueError('Archive links and special files are unsupported')
    elif kind == 'zip':
        with zipfile.ZipFile(archive) as src:
            for item in src.infolist():
                if (item.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError('Archive links are unsupported')
                dest = safe_path(target, item.filename)
                if item.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with src.open(item) as inp, dest.open('wb') as out:
                        shutil.copyfileobj(inp, out)
    else:
        raise ValueError('extract must be tar or zip')


def fetch(manifest, output):
    spec = json.loads(manifest.read_text())
    if spec.get('schema_version') != 1:
        raise ValueError('Unsupported manifest schema')
    output.mkdir(parents=True, exist_ok=True)
    for item in spec['assets']:
        digest = item['sha256'].lower()
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Every asset requires a SHA-256 digest')
        dest = safe_path(output, item['destination'])
        if dest.exists():
            raise FileExistsError('Use a fresh asset destination: ' + str(dest))
        with tempfile.TemporaryDirectory(dir=output, prefix='.download-') as temporary:
            temporary = Path(temporary)
            archive = temporary / 'asset'
            location = item['source']
            if urllib.parse.urlparse(location).scheme in ('https', 'http'):
                with urllib.request.urlopen(location, timeout=120) as inp, archive.open('wb') as out:
                    shutil.copyfileobj(inp, out)
            else:
                source = Path(location)
                shutil.copyfile(source if source.is_absolute() else manifest.parent/source, archive)
            sha = hashlib.sha256()
            with archive.open('rb') as inp:
                for block in iter(lambda: inp.read(1024*1024), b''):
                    sha.update(block)
            if sha.hexdigest() != digest:
                raise ValueError('Asset checksum mismatch: ' + item['destination'])
            payload = archive
            if item.get('extract'):
                payload = temporary / 'extracted'
                payload.mkdir()
                extract(archive, payload, item['extract'])
            dest.parent.mkdir(parents=True, exist_ok=True)
            payload.rename(dest)
        print('Ready:', dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    fetch(args.manifest.resolve(), args.output_dir.resolve())
