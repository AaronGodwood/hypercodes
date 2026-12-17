import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from hypercodes import SurfaceCode, torus_map
from hypercodes.census.conder import parse_census
from hypercodes.sources.census import census_map
from hypercodes.verify import check_code

DATA = Path(__file__).parent / "data"
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import census_sweep  # noqa: E402


@pytest.fixture(scope="module")
def sample():
    return {e.id: e for e in parse_census(DATA / "conder_sample.txt")}


def test_check_code_r3_1(sample):
    info = check_code(SurfaceCode(census_map(sample["R3.1"], DATA / "perms")))
    assert info == {"V": 24, "E": 84, "F": 56, "rank_hx": 23, "rank_hz": 55, "rank_method": "dense", "r1_ok": 1, "r2_ok": 1,
                    "dX": 8, "dZ": 4, "distance_method": "exhaustive"}


def test_check_code_torus():
    code = SurfaceCode(torus_map((3, 0), (0, 3)))
    info = check_code(code)
    assert (code.n, code.k) == (18, 2)
    assert info["r1_ok"] == info["r2_ok"] == 1
    assert (info["dX"], info["dZ"], info["distance_method"]) == (3, 3, "exhaustive")


def test_check_code_thresholds(sample):
    code = SurfaceCode(census_map(sample["R3.1"], DATA / "perms"))
    assert check_code(code, exhaustive_max_n=0)["distance_method"] == "all_roots"
    assert check_code(code, exhaustive_max_n=0, all_roots_max_n=0)["distance_method"] == "single_root_exact"


def test_broken_code_reports_instead_of_raising():
    code = SurfaceCode(torus_map((3, 0), (0, 3)))
    code.lx = sp.vstack([sp.csr_matrix((1, code.n), dtype=np.uint8), code.lx[1:]]).tocsr()
    info = check_code(code)
    assert info["r2_ok"] == 0 and info["r1_ok"] == 1
    with pytest.raises(AssertionError):
        code.verify()


def test_sweep_retries_errors_and_records_missing_perms(sample, tmp_path):
    out = tmp_path / "codes.csv"
    census_sweep.rewrite(out, [{"id": "R3.1", "error": "RuntimeError: earlier failure"}])
    census_sweep.run([sample["R3.1"], sample["R2.4"]], DATA / "perms", out, jobs=1)
    with out.open(newline="") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    assert set(rows) == {"R3.1", "R3.1-dual", "R2.4"}
    good, dual = rows["R3.1"], rows["R3.1-dual"]
    assert good["error"] == "" and (good["dX"], good["dZ"], good["r3_check"]) == ("8", "4", "exhaustive")
    assert (dual["p"], dual["q"], dual["V"], dual["F"], dual["rank_hx"], dual["dX"]) == ("7", "3", "56", "24", "55", "4")
    assert rows["R2.4"]["error"] == "no cached perms"

    census_sweep.run([sample["R3.1"], sample["R2.4"]], DATA / "perms", out, jobs=1)
    with out.open(newline="") as f:
        ids = [r["id"] for r in csv.DictReader(f)]
    assert sorted(ids) == ["R2.4", "R3.1", "R3.1-dual"]
