"""Safe selective source copying with immutable archive-member provenance."""
from pathlib import Path, PurePosixPath
import hashlib
import shutil
from ip8.provenance.store import sha256


def member_path(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or '\\' in name or ':' in name or '..' in path.parts:
        raise ValueError('Unsafe archive member path')
    return path


def choose_members(archive, prefixes):
    """Keep labeled CSVs, definitions and individual PDFs with status metadata.

    Expanded exports and workbook/aggregate representations remain individually
    inventoried in the original archive. They are not asserted byte-equivalent.
    """
    result = []
    for info in archive.infolist():
        if info.is_dir() or not any(info.filename.startswith(p) for p in prefixes):
            continue
        path = member_path(info.filename)
        folder = path.parts[2]
        response = '/responses_data/' in info.filename
        keep = False
        if response and path.suffix.lower() == '.csv' and 'condensed' in path.name:
            purpose = 'canonical labeled individual responses'; keep = True
        elif path.name.endswith('_design.pdf'):
            purpose = 'questionnaire definition, instructions and visual stimuli'; keep = True
        elif '/individual_responses/' in info.filename and path.suffix.lower() == '.pdf':
            purpose = 'individual response report; additional completion/status evidence'; keep = True
        elif response:
            purpose = 'alternative response encoding/format; retained in original ZIP'
        else:
            purpose = 'aggregate/alternative material; retained in original ZIP, not a verified scoring key'
        result.append({'zip_member': info.filename, 'survey_folder': folder,
                       'bytes': info.file_size, 'zip_crc32': f'{info.CRC:08x}',
                       'retain': keep, 'purpose': purpose})
    retained = [r['zip_member'] for r in result if r['retain']]
    if len(retained) != len(set(retained)):
        raise ValueError('Duplicate selected archive names')
    return result


def copy_member(archive, row, destination):
    """Copy once; identical existing sources may be reused, never overwritten."""
    name = member_path(row['zip_member'])
    relative = Path(*name.parts[2:])
    target = Path(destination)/relative
    if not target.resolve().is_relative_to(Path(destination).resolve()):
        raise ValueError('Source destination escaped the selected raw release')
    digest = hashlib.sha256()
    if target.exists():
        with archive.open(row['zip_member']) as stream:
            for block in iter(lambda: stream.read(1024**2), b''): digest.update(block)
        if target.stat().st_size != row['bytes'] or sha256(target) != digest.hexdigest():
            raise ValueError('Existing raw source differs; refusing overwrite')
        return target, digest.hexdigest(), 'verified_existing'
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name+'.partial')
    with archive.open(row['zip_member']) as stream, partial.open('xb') as output:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block); output.write(block)
    if partial.stat().st_size != row['bytes'] or sha256(partial) != digest.hexdigest():
        raise ValueError('Raw copy failed integrity verification')
    # Exclusive publication: a concurrently created destination is not replaced.
    with partial.open('rb') as stream, target.open('xb') as output:
        shutil.copyfileobj(stream, output, length=1024**2)
    if target.stat().st_size != row['bytes'] or sha256(target) != digest.hexdigest():
        raise ValueError('Published raw source failed SHA-256 verification')
    partial.unlink()
    return target, digest.hexdigest(), 'copied'


def file_guard(root):
    """Snapshot pre-existing protected files; new sources are recorded separately."""
    root = Path(root)
    return {p.relative_to(root).as_posix(): {'size':p.stat().st_size, 'mtime_ns':p.stat().st_mtime_ns}
            for folder in ['Ismini', 'Tobias', 'Rebecca', 'Research&Management']
            for p in (root/folder).rglob('*') if p.is_file()}


def verify_guard(root, before):
    changed = []
    for name, expected in before.items():
        p = Path(root)/name
        if not p.exists(): changed.append({'path':name, 'issue':'missing'}); continue
        stat = p.stat()
        if {'size':stat.st_size, 'mtime_ns':stat.st_mtime_ns} != expected:
            changed.append({'path':name, 'issue':'changed'})
    return {'passed':not changed, 'preexisting_files':len(before), 'changed':changed,
            'method':'All pre-existing paths checked by size and mtime; consumed inputs and archive also SHA-256 checked. Not a full rehash of every gaze file.'}
