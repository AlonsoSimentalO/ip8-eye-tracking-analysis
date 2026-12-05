"""Strict supplied-score import and descriptive support utilities."""
from decimal import Decimal
from pathlib import Path
import csv
import re
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from ip8.io.tables import write_csv


def source_identity(text):
    match = re.fullmatch(r'([yYoO])(\d{1,2})\.(\d{1,2})\.([ABab])', text.strip())
    if not match:
        raise ValueError('Unsupported supplied participant-code format')
    group, number, order, visit = match.groups()
    if not 1 <= int(order) <= 6:
        raise ValueError('Unknown source presentation-order code')
    return group.upper()+f'{int(number):02d}', int(order), visit.upper()


def supplied_table(path):
    """Retain original strings; label only a validated unheaded source index."""
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        rows = [r for r in csv.reader(stream, delimiter='\t') if any(c.strip() for c in r)]
    if len(rows) < 2 or len(set(rows[0])) != len(rows[0]):
        raise ValueError('Empty table or duplicate headers')
    headers, values = rows[0], rows[1:]
    extra = all(len(r) == len(headers)+1 for r in values)
    if extra:
        if not all(re.fullmatch(r'\d+', r[0]) for r in values):
            raise ValueError('Extra column is not a source row index')
        headers = ['_source_row_index']+headers
    if any(len(r) != len(headers) for r in values):
        raise ValueError('Supplied table row width mismatch')
    result = []
    seen = set()
    for ordinal, cells in enumerate(values, 2):
        row = dict(zip(headers, cells))
        code, order, visit = source_identity(row['Participants'])
        if code in seen:
            raise ValueError('Ambiguous duplicate candidate code in supplied score view')
        seen.add(code)
        result.append({**row, 'source_csv_record_ordinal': ordinal,
                       'candidate_code': code, 'source_order_group': order, 'source_visit_label': visit})
    return result, extra


def supplied_number(text, minimum, maximum):
    value = Decimal(text)
    if not value.is_finite() or not Decimal(str(minimum)) <= value <= Decimal(str(maximum)):
        raise ValueError('Supplied score missing, nonfinite or outside documented bounds')
    return float(value)


def descriptive(values):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Descriptive summary requires finite observations')
    return {'n': int(len(values)), 'minimum': float(values.min()), 'q25': float(np.quantile(values, .25)),
            'median': float(np.median(values)), 'q75': float(np.quantile(values, .75)),
            'maximum': float(values.max()), 'mean': float(values.mean()),
            'sample_sd': float(values.std(ddof=1)) if len(values) > 1 else None}


def range_overlap(groups):
    """Observed marginal bounds, not a matching rule or density-overlap estimate."""
    lower = max(min(v) for v in groups.values()); upper = min(max(v) for v in groups.values())
    return {'lower': lower, 'upper': upper, 'nonempty': lower <= upper,
            'counts_in_common_range': {g: sum(lower <= x <= upper for x in v) for g, v in groups.items()},
            'interpretation': 'Observed marginal range intersection only; no equivalence, adequate local density or causal identification established.'}


def write_table(path, rows):
    """CSV for review and typed Parquet for reproducible downstream access."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = Path(str(path)+'.csv'); parquet_path = Path(str(path)+'.parquet')
    write_csv(csv_path, rows)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    table = pa.Table.from_pylist([{k: r.get(k) for k in keys} for r in rows])
    pq.write_table(table, parquet_path, compression='zstd')
    if pq.read_table(parquet_path).to_pylist() != table.to_pylist():
        raise ValueError('Prepared Parquet roundtrip failed')
    return table.num_rows
