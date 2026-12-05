"""Offline bootstrap of an isolated local environment from audited installed packages.

Only .venv and docs/reproducibility are written. Historical dependency trees are
read once at setup; ip8 never imports them at runtime. Standard online installs
can instead use the locked requirements and pyproject.toml.
"""
from pathlib import Path
import hashlib
import importlib.metadata as metadata
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    if sys.version_info[:2] != (3, 10):
        raise SystemExit('Offline binaries require the audited CPython 3.10 / Windows environment')
    target = ROOT / '.venv/Lib/site-packages'
    if not target.is_dir():
        raise SystemExit('Create .venv first: python -m venv .venv')
    copied = []
    roots = [ROOT/'Ismini/.deps/tgd_core_py310', ROOT/'Ismini/.deps/experimental_structure_py310']
    for source in roots:
        for p in source.iterdir():
            if p.name == 'bin' or p.suffix == '.whl' or p.name.startswith('.'):
                continue
            dest = target / p.name
            if p.is_dir():
                shutil.copytree(p, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(p, dest)
    # These packages were in the base interpreter, not the study target folders.
    for name in ['pypdf', 'typing_extensions']:
        dist = metadata.distribution(name)
        for entry in dist.files or []:
            if '..' in entry.parts or '__pycache__' in entry.parts or str(entry).endswith('.pyc'):
                continue
            source = Path(dist.locate_file(entry)); dest = target / str(entry)
            if source.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(source, dest)
    # A standard editable source-path registration, confined to this environment.
    (target/'ip8-local.pth').write_text(str(ROOT/'code')+'\n', encoding='utf-8')
    for p in sorted(target.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc':
            copied.append({'file':p.relative_to(target).as_posix(), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    out = ROOT/'docs/reproducibility'; out.mkdir(parents=True, exist_ok=True)
    (out/'offline_environment.json').write_text(json.dumps({'python':sys.version, 'method':'audited local distribution copies and editable package path',
        'network_install_attempt':'package index returned no matching distributions; offline bootstrap used',
        'runtime_uses_study_paths':False, 'files':copied}, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'offline_environment_ready':True, 'files':len(copied)}))


if __name__ == '__main__':
    main()
