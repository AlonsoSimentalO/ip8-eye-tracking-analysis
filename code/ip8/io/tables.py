from pathlib import Path
from decimal import Decimal
from contextlib import contextmanager
import csv
import json
import sqlite3
import posixpath
import xml.etree.ElementTree as ET
from zipfile import ZipFile


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader(); writer.writerows(rows)


def integer(text):
    """Parse clocks/indices without a floating-point intermediate."""
    if '.' not in text and 'e' not in text.lower(): return int(text)
    value = Decimal(text)
    if not value.is_finite() or value != value.to_integral_value():
        raise ValueError('Expected a finite integral timestamp/index')
    return int(value)


@contextmanager
def sqlite_readonly(path):
    path = Path(path).resolve()
    for suffix in ['-journal', '-wal']:
        side = Path(str(path) + suffix)
        if side.exists() and side.stat().st_size:
            raise ValueError('Nonempty SQLite sidecar requires review')
    db = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
    try:
        db.row_factory = sqlite3.Row; db.execute('PRAGMA query_only=ON')
        yield db
    finally:
        db.close()


def export_rows(path):
    """Stream TSV/CSV or worksheet XML; bounded rows, bounded shared-string table.

    Shared strings are capped at 64MiB rather than silently consuming arbitrary
    memory. The actual Ismini references use inline strings. No rows are logged.
    """
    path = Path(path)
    if path.suffix.lower() != '.xlsx':
        with path.open(encoding='utf-8-sig', newline='') as stream:
            yield from csv.DictReader(stream, delimiter='\t' if path.suffix.lower() == '.tsv' else ',')
        return
    tag = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    with ZipFile(path) as archive:
        strings = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            if archive.getinfo('xl/sharedStrings.xml').file_size > 64*1024**2:
                raise ValueError('Shared-string table exceeds declared memory bound')
            with archive.open('xl/sharedStrings.xml') as stream:
                for _, item in ET.iterparse(stream, events=['end']):
                    if item.tag == tag+'si':
                        strings.append(''.join(t.text or '' for t in item.iter(tag+'t'))); item.clear()
        workbook=ET.fromstring(archive.read('xl/workbook.xml'))
        first=next(workbook.iter(tag+'sheet'))
        rid=first.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
        relations=ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
        target=next(x.get('Target') for x in relations if x.get('Id')==rid)
        sheet_path=target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join('xl',target))
        if not sheet_path.startswith('xl/worksheets/'):raise ValueError('Worksheet relationship outside expected archive path')
        header = None
        with archive.open(sheet_path) as stream:
            for event, item in ET.iterparse(stream, events=['start','end']):
                if event == 'start' and item.tag == tag+'sheetData':
                    sheet = item
                if event != 'end' or item.tag != tag+'row':
                    continue
                cells = {}
                for ordinal,cell in enumerate(item):
                    reference = cell.get('r', ''); column = 0 if reference else ordinal+1
                    for char in reference:
                        if not char.isalpha(): break
                        column = column*26 + ord(char.upper())-64
                    v = cell.find(tag+'v'); value = v.text or '' if v is not None else ''.join(t.text or '' for t in cell.iter(tag+'t'))
                    if cell.get('t') == 's': value = strings[int(value)]
                    cells[column-1] = value
                if header is None:
                    header = [cells.get(i,'') for i in range(max(cells)+1)]
                else:
                    yield {name:cells.get(i,'') for i,name in enumerate(header)}
                item.clear(); sheet.clear()
