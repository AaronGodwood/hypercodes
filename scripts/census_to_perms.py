"""Cache permutations for every census entry (offline; restartable).

    python scripts/census_to_perms.py [--jobs 8] [--only R3.1 ...]    # -> data/perms/

Reflexible entries: action of R and S on the right cosets of <T> (index 2E), which is the
right-regular action of the rotation group. Chiral entries: regular action (index 2E).
Each result is checked (relators act trivially, <T> fixes coset 0, index is 2E, and
census_map's type/edge/genus checks) before it is written. Failures go to failures.tsv.
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from hypercodes.census.conder import CensusEntry, parse_census
from hypercodes.census.coset_enum import check_action, enumerate_cosets
from hypercodes.maps import Map
from hypercodes.sources.census import census_map, perm_path, write_perms

CENSUS_FILES = ("RegularOrientableMaps301.txt", "ChiralMaps301.txt")


def load_entries(census_dir: Path) -> list[CensusEntry]:
    return [e for f in CENSUS_FILES for e in parse_census(census_dir / f)]


def subgroup(entry: CensusEntry):
    return [[("T", 1)]] if entry.kind == "R" else []


def compute(args: tuple[CensusEntry, Path]) -> tuple[str, str | None, float]:
    entry, out = args
    t = time.perf_counter()
    try:
        images = enumerate_cosets(entry.generators, entry.relators, subgroup(entry))
        check_action(images, entry.relators, subgroup(entry))
        if len(images["R"]) != entry.num_darts:
            raise ValueError(f"index {len(images['R'])}, expected {entry.num_darts}")
        Map(images["R"], images["S"])
        write_perms(perm_path(out, entry.id), images["R"], images["S"])
        census_map(entry, out)
        return entry.id, None, time.perf_counter() - t
    except Exception as exc:  # recorded, not fatal: one bad entry must not stop the run
        perm_path(out, entry.id).unlink(missing_ok=True)
        return entry.id, f"{type(exc).__name__}: {exc}", time.perf_counter() - t


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--census-dir", type=Path, default=Path("data/census"))
    ap.add_argument("--out", type=Path, default=Path("data/perms"))
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--only", nargs="*", help="restrict to these census ids")
    a = ap.parse_args()

    entries = load_entries(a.census_dir)
    if a.only:
        wanted = set(a.only)
        entries = [e for e in entries if e.id in wanted]

    a.out.mkdir(parents=True, exist_ok=True)
    failures_path = a.out / "failures.tsv"
    old_failures = {}
    if failures_path.exists():
        for line in failures_path.read_text().splitlines():
            k, _, reason = line.partition("\t")
            old_failures[k] = reason
    todo = [e for e in entries if not perm_path(a.out, e.id).exists()]
    # Largest first so the long tail does not leave workers idle at the end.
    todo.sort(key=lambda e: -e.num_darts)
    print(f"{len(entries) - len(todo)} cached, {len(todo)} to compute")

    done = 0
    with Pool(a.jobs) as pool:
        for eid, err, secs in pool.imap_unordered(compute, [(e, a.out) for e in todo]):
            done += 1
            if err:
                old_failures[eid] = err
                print(f"FAIL {eid}: {err}", file=sys.stderr)
            else:
                old_failures.pop(eid, None)
            if done % 500 == 0:
                print(f"{done}/{len(todo)}")
    failures_path.write_text("".join(f"{k}\t{v}\n" for k, v in sorted(old_failures.items())))
    print(f"{len(old_failures)} failures (see {failures_path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
