"""Cross-check a portable CSV index against the recorded MuJoCo tasks.

The default pass only needs Python. Use --clearance from the complete project
with prepared maps to also recompute the footprint columns.
"""
import argparse
from collections import Counter
import csv
import hashlib
import math
from pathlib import Path

if __package__:
    from .verify_navigation import read_trial
else:
    from verify_navigation import read_trial


def same_value(value, saved):
    if isinstance(value, float):
        # verify_navigation rounds exported measurements to eight decimals.
        return math.isclose(value, float(saved), abs_tol=1e-8, rel_tol=1e-10)
    return ("" if value is None else str(value)) == saved


def review(index, *, complete=False, clearance=False):
    root = index.resolve().parent
    seen = set()
    groups = {}
    with index.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), start=2):
            try:
                rel = Path(row["trace"])
                path = (root / rel).resolve()
                if rel.is_absolute() or not path.is_relative_to(root) or path.suffix != ".jsonl":
                    raise ValueError("expected a relative JSONL path within the index folder")
                if path in seen:
                    raise ValueError("duplicate trace")
                seen.add(path)
                if "sha256" in row and hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError("file contents changed")
                actual = read_trial(path, clearance=clearance)
                for key, value in actual.items():
                    if not same_value(value, row[key]):
                        raise ValueError(f"{key}: measured {value}, CSV has {row[key]!r}")
                count = groups.setdefault(row.get("experiment", "trials"), Counter())
                count[actual["status"]] += 1
                count["contact"] += int(actual["contact"])
                count["fallen"] += int(actual["fallen"])
                count["ticks"] += actual["ticks"]
            except (OSError, ValueError, TypeError, KeyError, IndexError, ZeroDivisionError) as exc:
                raise ValueError(f"row {line}, {row.get('trace', '?')}: {exc}") from exc
    if not seen:
        raise ValueError("empty index")
    if complete:
        extra = {p.resolve() for p in root.rglob("*.jsonl")} - seen
        if extra:
            raise ValueError(f"{len(extra)} unlisted traces, including {min(extra)}")
    return groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path, help="trials.csv alongside the extracted recordings")
    parser.add_argument("--complete", action="store_true", help="reject unlisted traces under this folder")
    parser.add_argument("--clearance", action="store_true", help="also check the sampled footprint with maps")
    args = parser.parse_args(argv)
    try:
        groups = review(args.index, complete=args.complete, clearance=args.clearance)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    for name, counts in groups.items():
        print(f"{name}: {counts['reached']} reached, {counts['failed']} failed, "
              f"{counts['contact']} contacts, {counts['fallen']} falls")
    total = sum(groups.values(), Counter())
    print(f"Verified {total['reached'] + total['failed']} recordings and {total['ticks']} ticks. "
          "This checks agreement with the logs, including unsuccessful trials.")
    if not args.clearance:
        print("Footprint geometry needs the prepared scene maps and --clearance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
