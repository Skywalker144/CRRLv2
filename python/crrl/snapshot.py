"""Content-addressed source evidence, independent of the run/checkpoint identity."""
import argparse
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile

import numpy as np
import scipy
import torch

from sim.crsim_vecenv_v2 import DEFAULT_LIB_V2_PATH
from .env.schema import ROOT, TABLES
from .training.checkpoint import atomic, canonical, digest

SOURCES = ('python', 'sim/src', 'sim/include', 'sim/crsim_vecenv_v2.py', 'sim/web_snapshot.cpp',
           'sim/abi.txt', 'sim/__init__.py', 'sim/NOTICE', 'sim/LICENSE-APACHE-2.0',
           'scripts', 'configs', 'tests', 'web', 'README.md', 'RULES.md', 'AGENTS.md',
           'pytest.ini', 'LICENSE-MIT.upstream', 'THIRD_PARTY_NOTICES.md')
EXCLUDE = {'data', '.git', '__pycache__', '.pytest_cache'}


def _sources():
    files = {}
    for item in SOURCES:
        root = ROOT/item
        for path in root.rglob('*') if root.is_dir() else [root]:
            rel = path.relative_to(ROOT)
            if EXCLUDE.intersection(rel.parts) or path.suffix == '.pyc' or path.is_dir():
                continue
            if path.is_symlink():
                raise ValueError(f'Source symlink not supported: {rel}')
            files[rel.as_posix()] = path.read_bytes()
    return dict(sorted(files.items()))


def _manifest(files):
    rows = [dict(path=k, size=len(v), sha256=sha256(v).hexdigest()) for k,v in files.items()]
    return dict(files=rows, source_sha256=sha256(canonical(rows)).hexdigest())


def source_digest():
    return _manifest(_sources())['source_sha256']


def _query(*cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return ''


def _environment():
    # The coordinator must remain free to set CUDA_VISIBLE_DEVICES for later evaluation.
    gpu = _query('nvidia-smi', '--query-gpu=uuid,name,memory.total,driver_version',
                 '--format=csv,noheader').splitlines()
    prefix = Path(sys.prefix)/'bin'
    gcc = ''
    for candidate in (prefix/'x86_64-conda-linux-gnu-g++', prefix/'g++', os.getenv('CXX','g++'), 'g++-15'):
        version = _query(str(candidate), '-dumpfullversion', '-dumpversion')
        if version and version.split('.')[0].isdigit() and int(version.split('.')[0]) >= 15:
            gcc = version
            break
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                gcc=gcc or _query('gcc', '-dumpfullversion', '-dumpversion'), gpu=gpu,
                cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                libcrsim_v2_sha256=digest(DEFAULT_LIB_V2_PATH) if DEFAULT_LIB_V2_PATH.exists() else None,
                tables_sha256=digest(TABLES) if TABLES.exists() else None)


def _archive(files):
    data = BytesIO()
    with gzip.GzipFile(fileobj=data, mode='wb', mtime=0) as gz, tarfile.open(fileobj=gz, mode='w') as tar:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.mode = 0o755 if name.endswith('.sh') else 0o644
            info.size = len(content)
            tar.addfile(info, BytesIO(content))
    return data.getvalue()


def capture_source(dest_dir, *, config_dict=None, invocation=None):
    dest = Path(dest_dir).resolve()
    folder = dest/'provenance'
    files = _sources()
    manifest = _manifest(files)
    archive = _archive(files)
    manifest['archive_sha256'] = sha256(archive).hexdigest()
    target = folder/'source.tar.gz'
    folder.mkdir(parents=True, exist_ok=True)
    shared = dest.parent.parent/'provenance'/target.name
    if dest.parent.name == 'runs' and shared.is_file() and digest(shared) == manifest['archive_sha256']:
        try:
            os.link(shared, target)
        except OSError:
            atomic(target, archive)
    else:
        atomic(target, archive)
    if invocation is None:
        invocation = dict(argv=sys.argv, cwd=str(Path.cwd()))
    for name, obj in [('effective_config', config_dict or {}), ('invocation', invocation),
                      ('environment', _environment()), ('source_manifest', manifest)]:
        atomic(folder/(name+'.json'), canonical(obj))
    return manifest


def record_resume(dest_dir):
    folder = Path(dest_dir)/'provenance'
    path = folder/'source_manifest.json'
    if not path.exists():
        return
    previous = json.loads(path.read_bytes())['source_sha256']
    current = source_digest()
    if previous != current:
        logging.warning('Source changed since initialization: %s -> %s', previous, current)
    row = dict(utc=datetime.now(timezone.utc).isoformat(), original_sha256=previous,
               source_sha256=current, match=previous == current, argv=sys.argv)
    with (folder/'resume_history.jsonl').open('ab') as stream:
        stream.write(canonical(row)+b'\n')


def verify_source(directory):
    folder = Path(directory)
    if (folder/'provenance').is_dir():
        folder /= 'provenance'
    expected = json.loads((folder/'source_manifest.json').read_bytes())
    path = folder/'source.tar.gz'
    if digest(path) != expected['archive_sha256']:
        raise ValueError('Source archive checksum mismatch')
    files = _sources()
    if expected != dict(_manifest(files), archive_sha256=expected['archive_sha256']):
        raise ValueError('Current source differs from source_manifest.json')
    with tarfile.open(path, 'r:gz') as tar:
        if tar.getnames() != list(files):
            raise ValueError('Source archive file list mismatch')
        for member in tar:
            if not member.isfile() or tar.extractfile(member).read() != files[member.name]:
                raise ValueError(f'Source archive mismatch at {member.name}')
    return expected['source_sha256']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-dir', type=Path)
    args = parser.parse_args()
    try:
        print(verify_source(args.verify_dir) if args.verify_dir else source_digest())
    except (ValueError, KeyError, OSError, tarfile.TarError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
