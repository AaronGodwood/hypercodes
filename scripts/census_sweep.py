"""Parameter sweep over every census map -> results/census_codes.csv (restartable).

    python scripts/census_sweep.py [--perm-dir data/perms] [--jobs 8]

Census maps are listed up to duality with p <= q. Each map gives two rows from one computation:
the map itself and, unless it is self-dual, its dual ("<id>-dual"), which is the same code
with X and Z (and p/q, V/F, mV/mF, the two ranks) swapped. Every row carries the R1-R3 evidence
from :func:`hypercodes.verify.check_code`.

On restart, good rows are kept and rows with an error are dropped so they are retried. Failures,
including entries with no cached perm file, are written as rows with ``error`` set.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Sequence

from hypercodes import SurfaceCode
from hypercodes.census.conder import CensusEntry, parse_census
from hypercodes.sources.census import census_map, perm_path
from hypercodes.verify import check_code

CENSUS_FILES = ("RegularOrientableMaps301.txt", "ChiralMaps301.txt")
COLUMNS = ["id", "kind", "genus", "p", "q", "n", "k", "dX", "dZ", "d", "rate", "mV", "mF", "self_dual",
           "V", "E", "F", "rank_hx", "rank_hz", "r1_ok", "r2_ok", "r3_check", "seconds", "error"]


def legacy_r3_check(info: dict) -> None:
    """Map check_code's distance_method onto this table's r3_check column."""
    method = info.pop("distance_method")
    info["r3_check"] = "single_root" if method.startswith("single_root") else method


DUAL_SWAPS = (("p", "q"), ("dX", "dZ"), ("mV", "mF"), ("V", "F"), ("rank_hx", "rank_hz"))


def sweep_one(args: tuple[CensusEntry, Path]) -> list[dict]:
    e, perm_dir = args
    t = time.perf_counter()
    base = {"id": e.id, "kind": e.kind, "genus": e.genus, "p": e.p, "q": e.q,
            "mV": e.mV, "mF": e.mF, "self_dual": int(e.self_dual)}
    if not perm_path(perm_dir, e.id).exists():
        return [{**base, "seconds": 0, "error": "no cached perms"}]
    try:
        code = SurfaceCode(census_map(e, perm_dir))
        info = check_code(code)
        legacy_r3_check(info)
        del info["rank_method"]  # census codes are all below the dense-rank cutoff
    except Exception as exc:  # logged to the table so the sweep keeps going
        return [{**base, "seconds": round(time.perf_counter() - t, 3),
                 "error": f"{type(exc).__name__}: {exc}"}]
    n, k = code.n, code.k
    row = {**base, **info, "n": n, "k": k, "d": min(info["dX"], info["dZ"]),
           "rate": round(k / n, 6), "seconds": round(time.perf_counter() - t, 3), "error": ""}
    if e.self_dual:
        return [row]
    dual = {**row, "id": f"{e.id}-dual"}
    for a, b in DUAL_SWAPS:
        dual[a], dual[b] = row[b], row[a]
    return [row, dual]


def load_good_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise SystemExit(f"{path} has different columns; move it aside to regenerate")
        return [r for r in reader if not r["error"]]


def rewrite(path: Path, rows: Sequence[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def run(entries: Sequence[CensusEntry], perm_dir: Path, out: Path, jobs: int | None = None,
        progress: bool = False) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = load_good_rows(out)
    rewrite(out, kept)
    done = {r["id"] for r in kept}
    todo = [e for e in entries if e.id not in done]
    if progress:
        print(f"{len(kept)} good rows kept, {len(todo)} maps to run")
    tasks = [(e, perm_dir) for e in todo]
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        pool = Pool(jobs) if jobs != 1 else None
        try:
            results = pool.imap_unordered(sweep_one, tasks) if pool else map(sweep_one, tasks)
            for i, rows in enumerate(results, 1):
                w.writerows(rows)
                f.flush()
                if rows[0]["error"] and progress:
                    print(f"FAIL {rows[0]['id']}: {rows[0]['error']}", file=sys.stderr)
                if progress and i % 1000 == 0:
                    print(f"{i}/{len(todo)}")
        finally:
            if pool:
                pool.close()
                pool.join()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--census-dir", type=Path, default=Path("data/census"))
    ap.add_argument("--perm-dir", type=Path, default=Path("data/perms"))
    ap.add_argument("--out", type=Path, default=Path("results/census_codes.csv"))
    ap.add_argument("--jobs", type=int, default=None)
    a = ap.parse_args()
    entries = [e for f in CENSUS_FILES for e in parse_census(a.census_dir / f)]
    t = time.perf_counter()
    run(entries, a.perm_dir, a.out, a.jobs, progress=True)
    print(f"wall time {time.perf_counter() - t:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
