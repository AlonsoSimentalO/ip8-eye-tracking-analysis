"""Strict reader for vendor-style AOI/keyframe text, preserving source semantics."""
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
import math


def timestamp_us(value):
    match = re.fullmatch(r'(\d+):(\d{2}):(\d{2}(?:\.\d+)?)', value)
    if not match: raise ValueError('Unsupported AOI timestamp format')
    h, m, seconds = match.groups(); sec = Decimal(seconds)
    if not 0 <= int(m) < 60 or not 0 <= sec < 60:
        raise ValueError('AOI timestamp component outside clock bounds')
    result = (int(h)*3600+int(m)*60+sec)*1000000
    if result != result.to_integral_value(): raise ValueError('AOI timestamp exceeds microsecond precision')
    return int(result)


def read_studio_aois(path):
    """Read all named polygons and exact times; no interpolation or hit assignment."""
    objects, obj, frame = [], None, None
    for ordinal, raw in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        line = raw.strip()
        if not line: continue
        if line.startswith('AOI name: '):
            obj = {'name': line.removeprefix('AOI name: '), 'keyframes': []}
            if any(o['name'] == obj['name'] for o in objects): raise ValueError('Duplicate AOI name')
            objects.append(obj); frame = None
        elif obj is None: raise ValueError('AOI content before object header')
        elif line.startswith('Number of Keyframes: '): obj['declared_keyframes'] = int(line.split(':', 1)[1])
        elif line.startswith('Number of Vertices: '): obj['declared_vertices'] = int(line.split(':', 1)[1])
        elif line.startswith('Keyframe timestamp = '):
            frame = {'time_us': timestamp_us(line.split(' = ', 1)[1]), 'vertices': []}
            obj['keyframes'].append(frame)
        elif line.startswith('Active: '):
            if frame is None or line[8:] not in ['True', 'False']: raise ValueError('Invalid AOI active state')
            frame['active'] = line[8:] == 'True'
        elif line == 'X\tY':
            if frame is None: raise ValueError('AOI coordinates before timestamp')
        else:
            if frame is None: raise ValueError('Unexpected AOI text at line '+str(ordinal))
            cells = line.split('\t')
            if len(cells) != 2: raise ValueError('AOI coordinate pair requires two tab-separated values')
            try: xy = [float(Decimal(v.replace(',', '.'))) for v in cells]
            except InvalidOperation as exc: raise ValueError('Invalid AOI coordinate') from exc
            if not all(math.isfinite(v) for v in xy): raise ValueError('Nonfinite AOI coordinate')
            frame['vertices'].append(xy)
    if not objects: raise ValueError('Empty AOI definition source')
    for obj in objects:
        frames = obj['keyframes']
        if len(frames) != obj.get('declared_keyframes') or not frames:
            raise ValueError('AOI keyframe count disagrees with header')
        if obj.get('declared_vertices', 0) < 3 or any(len(f['vertices']) != obj['declared_vertices'] for f in frames):
            raise ValueError('AOI vertex count disagrees with header')
        if any('active' not in f for f in frames): raise ValueError('AOI keyframe lacks an explicit active state')
        if any(b['time_us'] <= a['time_us'] for a, b in zip(frames, frames[1:])):
            raise ValueError('Duplicate or nonmonotonic AOI timestamps')
    return objects
