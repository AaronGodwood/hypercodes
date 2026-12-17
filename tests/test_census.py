from dataclasses import replace
from pathlib import Path

import pytest

from hypercodes import SurfaceCode, klein_quartic, psl2_map
from hypercodes.census.conder import parse_census, parse_relators
from hypercodes.census.coset_enum import check_action, enumerate_cosets
from hypercodes.maps import Map, isomorphic
from hypercodes.sources.census import census_map

DATA = Path(__file__).parent / "data"
PERMS = DATA / "perms"
CENSUS_DIR = Path(__file__).parent.parent / "data" / "census"


@pytest.fixture(scope="module")
def sample():
    return {e.id: e for e in parse_census(DATA / "conder_sample.txt")}


def enumerate_map(e) -> Map:
    sub = [[("T", 1)]] if e.kind == "R" else []
    images = enumerate_cosets(e.generators, e.relators, sub)
    check_action(images, e.relators, sub)
    return Map(images["R"], images["S"], vertex_transitive=True, face_transitive=True)


# --- parser ---------------------------------------------------------------------------

def test_sample_ids(sample):
    assert list(sample) == ["R2.1", "R2.4", "R2.6", "R3.1", "R3.10",
                            "R14.1", "R14.2", "R14.3", "C7.2"]


def test_header_fields(sample):
    e = sample["R3.1"]
    assert (e.kind, e.genus, e.index, e.p, e.q, e.petrie, e.order) == ("R", 3, 1, 3, 7, 8, 336)
    assert (e.mV, e.mF, e.self_dual) == (1, 1, False)
    assert sample["R2.6"].self_dual and sample["R3.10"].self_dual
    c = sample["C7.2"]
    assert (c.kind, c.genus, c.p, c.q, c.petrie, c.order) == ("C", 7, 7, 7, 4, 56)
    assert c.generators == ("R", "S")


def test_derived_counts(sample):
    assert (sample["R3.1"].num_vertices, sample["R3.1"].num_edges, sample["R3.1"].num_faces) == (24, 84, 56)
    assert (sample["C7.2"].num_vertices, sample["C7.2"].num_edges, sample["C7.2"].num_faces) == (8, 28, 8)
    for e in sample.values():
        assert e.num_vertices - e.num_edges + e.num_faces == 2 - 2 * e.genus


def test_multiline_relators(sample):
    assert sample["R3.10"].relators == [
        [("T", 2)],
        [("S", -1), ("R", 2), ("S", -1)],
        [("R", 1), ("S", 1), ("R", 1), ("S", 1)],
        [("R", -1), ("T", 1), ("R", -1), ("T", 1)],
        [("S", -1), ("T", 1), ("S", -1), ("T", 1)],
    ]


def test_commutator_uses_magma_convention(sample):
    assert sample["R2.4"].relators[2] == [("R", -1), ("S", -1), ("R", 1), ("S", 1)]
    assert parse_relators("[ (R * S, T^2)^2 ]") == [
        [("S", -1), ("R", -1), ("T", -2), ("R", 1), ("S", 1), ("T", 2)] * 2]


def test_powers_of_groups_and_merging():
    assert parse_relators("[ (R * S^-2)^2, S^2 * S^-3 ]") == [
        [("R", 1), ("S", -2), ("R", 1), ("S", -2)], [("S", -1)]]
    assert parse_relators("[ (R * S)^-1 ]") == [[("S", -1), ("R", -1)]]


def test_presentation_is_not_completed(sample):
    rels = sample["R2.6"].relators
    assert len(rels) == 4
    assert [("R", 1), ("S", 1), ("R", 1), ("S", 1)] not in rels


@pytest.mark.parametrize("name,count", [("RegularOrientableMaps301.txt", 15824),
                                        ("ChiralMaps301.txt", 3870)])
def test_full_census_parses(name, count):
    path = CENSUS_DIR / name
    if not path.exists():
        pytest.skip(f"{path} not downloaded")
    entries = parse_census(path)
    assert len(entries) == count
    for e in entries:
        assert e.num_vertices - e.num_edges + e.num_faces == 2 - 2 * e.genus


# --- maps from cached permutations ----------------------------------------------------

def test_r3_1_is_dual_klein_quartic(sample):
    m = census_map(sample["R3.1"], PERMS)
    assert m.name == "R3.1" and m.meta["order"] == 336
    assert m.type == (3, 7)
    assert (m.num_vertices, m.num_edges, m.num_faces, m.genus) == (24, 84, 56, 3)
    assert isomorphic(m, klein_quartic().dual())
    code = SurfaceCode(m)
    code.verify()
    assert (code.n, code.k, code.distance_x(), code.distance_z()) == (84, 6, 8, 4)
    assert code.distance_x() == code.distance_x_exhaustive(8)
    assert code.distance_z() == code.distance_z_exhaustive(4)


def test_r2_1(sample):
    m = census_map(sample["R2.1"], PERMS)
    assert m.type == (3, 8) and m.genus == 2 and m.num_edges == 24
    SurfaceCode(m).verify()


def test_census_map_rejects_mismatched_header(sample, tmp_path):
    e = sample["R3.1"]
    for bad in (replace(e, p=4), replace(e, genus=4), replace(e, order=4 * 85)):
        (tmp_path / f"{bad.id}.txt").write_text((PERMS / "R3.1.txt").read_text())
        with pytest.raises(ValueError):
            census_map(bad, tmp_path)


# --- coset enumeration ----------------------------------------------------------------

@pytest.mark.parametrize("eid", ["R2.1", "R3.1"])
def test_enumeration_matches_fixture(sample, eid):
    assert isomorphic(enumerate_map(sample[eid]), census_map(sample[eid], PERMS))


@pytest.mark.parametrize("eid", ["R2.1", "R2.4", "R2.6", "R3.10", "C7.2"])
def test_enumeration_gives_census_map(sample, eid):
    e = sample[eid]
    m = enumerate_map(e)
    assert (m.num_darts, m.type, m.genus) == (e.num_darts, (e.p, e.q), e.genus)
    SurfaceCode(m).verify()


def test_isomorphic_rejects_different_maps(sample):
    m = census_map(sample["R3.1"], PERMS)
    assert isomorphic(m, m)
    assert not isomorphic(m, m.dual())
    assert not isomorphic(m, census_map(sample["R2.1"], PERMS))


def test_hurwitz_genus_14_matches_psl2_13(sample):
    maps = {i: enumerate_map(sample[f"R14.{i}"]) for i in (1, 2, 3)}
    dists = {}
    for i, m in maps.items():
        assert m.type == (3, 7) and m.num_edges == 546 and m.genus == 14
        code = SurfaceCode(m)
        dists[i] = (code.distance_x(), code.distance_z())
    # The three PSL(2,13) Hurwitz maps really do differ in distance.
    assert dists == {1: (12, 6), 2: (15, 6), 3: (14, 7)}
    ours = psl2_map(13, 7, 3).dual()
    code = SurfaceCode(ours)
    code.verify()
    assert (code.distance_x(), code.distance_z()) == (15, 6)
    assert isomorphic(ours, maps[2])
