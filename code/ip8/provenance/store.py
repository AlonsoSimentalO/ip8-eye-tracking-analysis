from pathlib import Path
import datetime
import hashlib
import uuid
from ip8.io.tables import load_json, write_json


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2), b''): h.update(block)
    return h.hexdigest()


def fingerprint(path):
    p = Path(path); s = p.stat()
    return {'size':s.st_size, 'mtime_ns':s.st_mtime_ns, 'sha256':sha256(p)}


def code_digest():
    root = Path(__file__).resolve().parents[1]; h = hashlib.sha256()
    for p in sorted(root.rglob('*.py')):
        h.update(p.relative_to(root).as_posix().encode()); h.update(p.read_bytes())
    return h.hexdigest()


def new_run(root, study, command, output=None):
    root = Path(root).resolve(); base = root/'runs'
    path = Path(output).resolve() if output else base/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+study+'_'+command+'_'+uuid.uuid4().hex[:8])
    if not path.is_relative_to(base.resolve()):
        raise ValueError('New outputs must be under IP8/runs; historical study trees are protected')
    path.mkdir(parents=True, exist_ok=False)
    write_json(path/'run.json', {'study':study, 'command':command, 'status':'running', 'package_sha256':code_digest(),
        'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    return path


def finish_run(path, result, status='complete'):
    current = load_json(path/'run.json'); current.update(status=status, result=result,
        completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    current['outputs'] = {p.relative_to(path).as_posix():sha256(p) for p in sorted(path.rglob('*')) if p.is_file() and p.name!='run.json'}
    write_json(path/'run.json', current)


def sealed_file(folder, name):
    """Return a verified file and its digest from a completed analytical run."""
    folder = Path(folder).resolve()
    path = (folder / name).resolve()
    if not path.is_relative_to(folder):
        raise ValueError(f'Frozen input is outside its release: {name}')
    manifest = load_json(folder / 'run.json')
    digest = sha256(path)
    if manifest['status'] != 'complete' or manifest['outputs'].get(name) != digest:
        raise ValueError(f'Frozen input failed verification: {path}')
    return path, digest


def verify_baseline(root, path, full=False):
    root = Path(root).resolve(); baseline = load_json(path); changed = []
    expected = baseline['files']
    actual = {p.relative_to(root).as_posix() for name in ['Ismini','Tobias','Rebecca','Research&Management'] for p in (root/name).rglob('*') if p.is_file()}
    for name, old in expected.items():
        p = root/name
        if not p.exists(): changed.append({'file':name,'issue':'missing'}); continue
        s = p.stat()
        if s.st_size != old['size'] or s.st_mtime_ns != old['mtime_ns'] or (full and sha256(p)!=old['sha256']):
            changed.append({'file':name,'issue':'modified'})
    return {'passed':not changed and actual==set(expected), 'files':len(expected), 'full_sha256':full,
        'changed':changed, 'added':sorted(actual-set(expected))}
