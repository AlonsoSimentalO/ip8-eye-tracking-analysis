"""Verify recorded run outputs without replaying scientific computations."""

import argparse
from pathlib import Path

from ip8.io.tables import load_json
from ip8.provenance.store import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", nargs="*", type=Path,
                        help="Run directories. With no arguments, check top-level runs.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    releases = [root / path / "run.json" for path in args.release] or sorted(
        (root / "runs").glob("*/run.json")
    )
    if not releases:
        parser.exit(1, "No run manifests found. Restore the named local releases.\n")
    output_count = 0
    failures = 0
    for manifest in releases:
        if not manifest.is_file():
            print(f"Missing manifest: {manifest.parent.name}")
            failures += 1
            continue
        for name, digest in load_json(manifest).get("outputs", {}).items():
            folder = manifest.parent.resolve()
            path = (folder / name).resolve()
            output_count += 1
            if not path.is_relative_to(folder) or not path.is_file() or sha256(path) != digest:
                print(f"Output failed integrity check in {folder.name}")
                failures += 1
    print(f"{len(releases)} manifests, {output_count} declared outputs, {failures} failures")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
