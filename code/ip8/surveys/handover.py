"""Preserve selected supplied-score sources without parsing or joining answers."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
from ip8.io.tables import load_json, write_json, write_csv
from ip8.provenance.store import fingerprint, sha256
from ip8.surveys.sources import member_path, file_guard, verify_guard


def integrate(root, out, config_path):
    root = Path(root).resolve(); out = Path(out)
    config = load_json(config_path)
    source = root/config['source_directory']; target = root/config['destination']
    if not target.resolve().is_relative_to((root/'Ismini/survey_data/raw').resolve()):
        raise ValueError('Source collection must be inside the Ismini raw-source tree')
    guard = file_guard(root)
    write_json(out/'preservation_before.json', guard)
    originals = {p.name: fingerprint(p) for p in source.iterdir() if p.is_file()}
    inspected = load_json(root/config['inspection_run']/'source_manifest.json')
    if originals != inspected:
        raise ValueError('Handover sources changed since the reviewed inspection')
    write_json(out/'original_sources.json', originals)
    write_json(out/'configuration.json', config)
    entries = []; published = set()

    def copy(stream, relative, expected_size, expected_sha):
        relative = member_path(relative); path = target/Path(*relative.parts)
        if not path.resolve().is_relative_to(target.resolve()):
            raise ValueError('Source path escaped destination')
        if relative.as_posix() in published:
            raise ValueError('Duplicate destination filename')
        published.add(relative.as_posix())
        if path.exists():
            if path.stat().st_size != expected_size or sha256(path) != expected_sha:
                raise ValueError('Refusing to overwrite conflicting source: '+str(path))
            return path, 'verified_existing'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as output:
            for block in iter(lambda: stream.read(1024**2), b''): output.write(block)
        if path.stat().st_size != expected_size or sha256(path) != expected_sha:
            raise ValueError('Copied source failed integrity check')
        return path, 'copied'

    def purpose(name):
        if name.startswith('Data/'):
            return 'Supplied historical individual scores or participant information; not independently rescored'
        if name.startswith('StandardizedTests/'):
            return 'Answer-key or instrument-version reference; scoring/version gaps remain documented'
        if name.startswith('Examples/'):
            return 'Supporting annotated sketch example; not complete rubric or participant drawing collection'
        if name.startswith('References/'):
            return 'Historical analysis, prior findings or handover/remote-resource reference; not a new analysis result'
        return 'Source protocol, naming, task dictionary and partial key/order documentation'

    inventory = load_json(root/config['inspection_run']/'file_inventory.json')
    inspected_members = {r['source'].split('::', 1)[1]: r for r in inventory if '::' in r['source']}
    with ZipFile(source/config['archive']) as archive:
        for info in archive.infolist():
            if info.is_dir(): continue
            member_path(info.filename)
            if not info.filename.startswith(config['archive_root']):
                raise ValueError('Unexpected archive root')
            relative = info.filename[len(config['archive_root']):]
            selected = relative in config['retain_archive_files'] or any(relative.startswith(p) for p in config['retain_archive_prefixes'])
            expected = inspected_members[info.filename]
            with archive.open(info) as stream:
                if selected:
                    path, action = copy(stream, relative, info.file_size, expected['sha256'])
                    destination = path.relative_to(root).as_posix()
                else:
                    digest = hashlib.sha256()
                    for block in iter(lambda: stream.read(1024**2), b''): digest.update(block)
                    if digest.hexdigest() != expected['sha256']:
                        raise ValueError('Archive member changed since inspection')
                    destination = ''; action = 'retained_in_original_archive'
            entries.append({'source_file': (source/config['archive']).relative_to(root).as_posix(),
                            'zip_member': info.filename, 'destination': destination,
                            'bytes': info.file_size, 'sha256': expected['sha256'], 'action': action,
                            'purpose': purpose(relative) if selected else
                            'Additional questionnaire snapshot; existing definitions remain active. Snapshot retained in ZIP; no byte-equivalence claim.'})
    for name, relative in config['loose_files'].items():
        with (source/name).open('rb') as stream:
            path, action = copy(stream, relative, originals[name]['size'], originals[name]['sha256'])
        entries.append({'source_file': (source/name).relative_to(root).as_posix(), 'zip_member': '',
                        'destination': path.relative_to(root).as_posix(), 'bytes': originals[name]['size'],
                        'sha256': originals[name]['sha256'], 'action': action, 'purpose': purpose(relative)})
    write_csv(out/'source_manifest.csv', entries)
    preservation = verify_guard(root, guard)
    unchanged = all(fingerprint(source/name) == old for name, old in originals.items())
    copied = [r for r in entries if r['destination']]
    result = {'copied_or_verified_source_files': len(copied), 'copied_source_bytes': sum(r['bytes'] for r in copied),
              'source_tables': sum('/Data/' in r['destination'] for r in copied),
              'archive_members_retained_without_copy': sum(not r['destination'] for r in entries),
              'all_copied_hashes_match': all(sha256(root/r['destination']) == r['sha256'] for r in copied),
              'original_sources_unchanged': unchanged, 'preexisting_files': preservation,
              'scores_calculated': False, 'analytical_tables_created': False, 'gaze_samples_read': False}
    if not preservation['passed'] or not unchanged or not result['all_copied_hashes_match']:
        raise ValueError('Source-integration preservation check failed')
    write_json(out/'summary.json', result)
    return result
