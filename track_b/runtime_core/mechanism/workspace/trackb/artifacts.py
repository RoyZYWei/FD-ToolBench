"""Filesystem protection for immutable experiment artifacts, including symlinks."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

SEALS = ('ARTIFACTS.sha256.json', 'SEALED.json')


def assert_writable(path):
    target = Path(path).resolve()
    for parent in (target, *target.parents):
        if parent.is_dir() and any((parent / marker).is_file() for marker in SEALS):
            raise PermissionError(f'Experiment is sealed: {parent}; create a new analysis directory')
    return target


def new_directory(path):
    target = assert_writable(path)
    target.mkdir(parents=True, exist_ok=False)
    return target


def write_json(path, value):
    target = assert_writable(path)
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    # A temporary sibling plus replace avoids half-written evidence on interruption.
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=target.parent,
                                     prefix='.' + target.name + '.', delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        assert_writable(target)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def seal(directory):
    root = assert_writable(directory)
    records = [{'path': str(p.relative_to(root)), 'sha256': sha256(p), 'bytes': p.stat().st_size}
               for p in sorted(root.rglob('*')) if p.is_file() and p.name not in SEALS]
    write_json(root / 'ARTIFACTS.sha256.json', {'schema': 'trackb-artifacts-1', 'files': records})
    return records


def verify(directory):
    root = Path(directory).resolve()
    manifest = json.loads((root / 'ARTIFACTS.sha256.json').read_text())
    errors = []
    for item in manifest['files']:
        path = root / item['path']
        if not path.resolve().is_relative_to(root) or not path.is_file() or sha256(path) != item['sha256']:
            errors.append(item['path'])
    expected = {x['path'] for x in manifest['files']}
    actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.name not in SEALS}
    unexpected = sorted(actual - expected)
    errors.extend('unmanifested:' + p for p in unexpected)
    return {'checked': len(manifest['files']), 'errors': errors, 'unmanifested_files': unexpected}
