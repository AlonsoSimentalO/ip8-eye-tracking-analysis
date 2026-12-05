"""Restore the losslessly compressed Rebecca validation export."""

import gzip
import hashlib
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    delivery = root / "data_delivery"
    name = "Meier_R_2017_Experiment_Data_Export.tsv"
    target = root / "Rebecca" / name
    expected = (delivery / "rebecca_reference.sha256").read_text().strip()
    temporary = target.with_suffix(".tsv.partial")
    if target.exists():
        raise FileExistsError(target)
    digest = hashlib.sha256()
    with gzip.open(delivery / (name + ".gz"), "rb") as source, temporary.open("xb") as sink:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
            sink.write(block)
    if digest.hexdigest() != expected:
        raise ValueError("The restored TSV does not match the source digest")
    temporary.rename(target)
    print(target)


if __name__ == "__main__":
    main()
