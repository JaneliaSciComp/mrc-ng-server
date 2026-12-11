import json

import numpy as np
import pytest

from mrcng import crop as cropmod
from mrcng.crop import Crop, Window
from mrcng.fingerprint import Params
from mrcng.paths import cache_dir_for, dataset_id
from mrcng.pyramid import build_one


# --- parse / clamp ---------------------------------------------------------

def test_parse_crop_is_x0_x1_y0_y1_z0_z1():
    assert cropmod.parse_crop("1_5_2_9_3_4") == Crop(lo=(1, 2, 3), hi=(5, 9, 4))


@pytest.mark.parametrize("bad", [
    "", "1_2_3", "1_2_3_4_5_6_7", "a_b_c_d_e_f", "-1_5_0_5_0_5", "1.5_5_0_5_0_5",
    "5_5_0_5_0_5",   # empty x
    "0_5_6_5_0_5",   # inverted y
    "0_5_0_5_3_3",   # empty z
    "1_2_3_4_5_6/",  # trailing junk
])
def test_parse_crop_rejects_malformed_or_empty(bad):
    with pytest.raises(ValueError):
        cropmod.parse_crop(bad)


def test_clamp_clips_hi_to_the_volume_and_rejects_boxes_outside():
    size = (36, 20, 12)
    assert cropmod.clamp(Crop((0, 0, 0), (999, 999, 999)), size) == Crop((0, 0, 0), size)
    assert cropmod.clamp(Crop((4, 4, 4), (8, 8, 8)), size) == Crop((4, 4, 4), (8, 8, 8))
    for lo in [(36, 0, 0), (0, 20, 0), (0, 0, 12)]:
        hi = tuple(l + 4 for l in lo)
        with pytest.raises(ValueError):
            cropmod.clamp(Crop(lo, hi), size)


# --- level_window ----------------------------------------------------------

C = (8, 8, 8)


def test_level_0_window_is_the_chunks_touched_by_the_box():
    # x [9, 17) touches chunks 1 and 2; origin 8, so shape 16.
    w = cropmod.level_window(Crop((9, 0, 0), (17, 8, 8)), (1, 1, 1), C, (36, 20, 12))
    assert w == Window(origin=(8, 0, 0), shape=(16, 8, 8))


def test_box_inside_one_chunk_is_one_chunk():
    w = cropmod.level_window(Crop((10, 10, 3), (12, 12, 5)), (1, 1, 1), C, (36, 20, 12))
    assert w == Window(origin=(8, 8, 0), shape=(8, 8, 8))


def test_window_is_clipped_to_the_level_at_the_volume_edge():
    # x chunk 4 covers [32, 40) but the level is 36 wide.
    w = cropmod.level_window(Crop((33, 0, 0), (36, 8, 8)), (1, 1, 1), C, (36, 20, 12))
    assert w.origin[0] == 32 and w.shape[0] == 36 - 32


def test_coarser_level_uses_ceil_for_hi_and_floor_for_lo():
    # factor 2: box x [15, 17) touches level voxels [7, 9), i.e. chunks 0 and 1.
    w = cropmod.level_window(Crop((15, 0, 0), (17, 2, 2)), (2, 2, 2), C, (18, 10, 6))
    assert w.origin[0] == 0 and w.shape[0] == 16


def test_odd_hi_rounds_up_to_the_voxel_that_contains_it():
    # factor 4, hi = 17: level voxel 4 covers [16, 20) and holds the last box voxel.
    w = cropmod.level_window(Crop((0, 0, 0), (17, 4, 4)), (4, 4, 4), (4, 4, 4), (9, 5, 3))
    assert w.shape[0] == 8        # voxels [0, 5) -> chunks 0..1 of 4 -> 8, clipped to 9


def test_stack_z_factor_of_one_keeps_z_unscaled():
    w = cropmod.level_window(Crop((0, 0, 20), (8, 8, 30)), (2, 2, 1), C, (18, 10, 40))
    assert w.origin[2] == 16 and w.shape[2] == 16


def test_full_volume_box_gives_the_whole_level():
    for factors, size in [((1, 1, 1), (36, 20, 12)), ((2, 2, 2), (18, 10, 6)), ((4, 4, 2), (9, 5, 3))]:
        w = cropmod.level_window(Crop((0, 0, 0), (36, 20, 12)), factors, C, size)
        assert w == Window(origin=(0, 0, 0), shape=size)


def test_window_helpers():
    w = Window(origin=(8, 16, 0), shape=(16, 9, 8))
    assert cropmod.window_chunk_counts(w, C) == (2, 2, 1)
    assert cropmod.window_origin_voxels(w, C) == (8, 16, 0)
    assert cropmod.window_translation_nm(w, C, (2, 2, 1), (1.0, 0.5, 3.0)) == (16.0, 16.0, 0.0)
    assert cropmod.to_source_chunk((1, 0, 0), w, C) == (2, 2, 0)
    for bad in [(2, 0, 0), (0, 2, 0), (0, 0, 1), (-1, 0, 0)]:
        with pytest.raises(ValueError):
            cropmod.to_source_chunk(bad, w, C)


# --- exact windows (level 0, read live) ---------------------------------------

def test_exact_window_is_the_box_itself():
    w = cropmod.level_window(Crop((9, 3, 2), (27, 15, 10)), (1, 1, 1), C, (36, 20, 12), exact=True)
    assert w == Window(origin=(9, 3, 2), shape=(18, 12, 8), aligned=False)


def test_exact_window_is_clamped_to_the_level():
    w = cropmod.level_window(Crop((30, 14, 7), (99, 99, 99)), (1, 1, 1), C, (36, 20, 12), exact=True)
    assert w.origin == (30, 14, 7) and w.shape == (6, 6, 5)


def test_windows_makes_level_0_exact_and_the_rest_chunk_aligned():
    from mrcng.precomputed import ScaleLevel
    scales = [ScaleLevel("1_1_1", (36, 20, 12), (1, 1, 1)), ScaleLevel("2_2_2", (18, 10, 6), (2, 2, 2))]
    w0, w1 = cropmod.windows(Crop((9, 3, 2), (27, 15, 10)), scales, C)
    assert not w0.aligned and w0.origin == (9, 3, 2)
    assert w1.aligned and all(o % c == 0 for o, c in zip(w1.origin, C))
    w0b, _ = cropmod.windows(Crop((9, 3, 2), (27, 15, 10)), scales, C, exact_level0=False)
    assert w0b.aligned and w0b.origin == (8, 0, 0)


def test_unaligned_window_has_no_source_chunk_but_has_a_region():
    w = cropmod.level_window(Crop((9, 3, 2), (27, 15, 10)), (1, 1, 1), C, (36, 20, 12), exact=True)
    with pytest.raises(ValueError):
        cropmod.to_source_chunk((0, 0, 0), w, C)
    # chunk (1, 0, 0) starts 8 voxels in; x is clipped by the window's end (9 + 18 = 27)
    assert cropmod.window_chunk_region(w, (1, 0, 0), C) == (17, 25, 3, 11, 2, 10)
    assert cropmod.window_chunk_region(w, (2, 1, 0), C) == (25, 27, 11, 15, 2, 10)
    with pytest.raises(ValueError):
        cropmod.window_chunk_region(w, (3, 0, 0), C)


# --- round trip against a real built cache ----------------------------------
#
# The arithmetic above has to agree with how mrc-pyramid actually lays chunks
# out, so check it there: for every level, map each in-box voxel through
# window -> crop-local index -> crop chunk -> source chunk file and confirm the
# voxel found there is the one at the same *global* index in the uncropped level.

def _fill(zz, yy, xx):
    return (xx + 1000 * yy + 1_000_000 * zz) % 30000


CS = (8, 8, 8)
PARAMS = Params(chunk_size=CS, downsample="mean", min_axis_size=8,
                max_levels=3, dtype="int16", encoding="raw")
SIZE = (36, 20, 12)


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    # make_mrc_file is function-scoped; build the source directly.
    from tests.conftest import make_mrc
    root = tmp_path_factory.mktemp("crop")
    source_root, cache_root = root / "source", root / "cache"
    source_root.mkdir(); cache_root.mkdir()
    make_mrc(source_root / "tomo.mrc", SIZE, mode=1, fill=_fill)
    build_one(source_root, cache_root, "tomo.mrc", PARAMS)
    cache_dir = cache_dir_for(cache_root, dataset_id("tomo.mrc"))
    fp = json.loads((cache_dir / "fingerprint.json").read_text())
    return cache_dir, fp


def _read_chunk_file(cache_dir, level, kx, ky, kz):
    raw = (cache_dir / "omezarr" / str(level) / "c" / str(kz) / str(ky) / str(kx)).read_bytes()
    return np.frombuffer(raw, dtype=np.int16).reshape(CS[2], CS[1], CS[0])


def _full_level(cache_dir, level, size_xyz):
    """The uncropped level as one (z, y, x) array, assembled by *global* index."""
    counts = [-(-s // c) for s, c in zip(size_xyz, CS)]
    out = np.zeros([n * c for n, c in zip(reversed(counts), reversed(CS))], dtype=np.int16)
    for kz in range(counts[2]):
        for ky in range(counts[1]):
            for kx in range(counts[0]):
                out[kz * CS[2]:(kz + 1) * CS[2], ky * CS[1]:(ky + 1) * CS[1],
                    kx * CS[0]:(kx + 1) * CS[0]] = _read_chunk_file(cache_dir, level, kx, ky, kz)
    return out


BOXES = [
    ("whole volume", Crop((0, 0, 0), SIZE)),
    ("corner origin", Crop((0, 0, 0), (5, 5, 5))),
    ("single voxel", Crop((17, 9, 5), (18, 10, 6))),
    ("unaligned interior", Crop((9, 3, 2), (27, 15, 10))),
    ("touches far x/y/z edge", Crop((30, 14, 7), SIZE)),
    ("one thin slab", Crop((0, 0, 6), (36, 20, 7))),
    ("odd bounds", Crop((7, 7, 3), (25, 13, 9))),
]


@pytest.mark.parametrize("name,box", BOXES, ids=[b[0] for b in BOXES])
def test_every_in_box_voxel_round_trips_through_the_window_at_every_level(cache, name, box):
    cache_dir, fp = cache
    assert box == cropmod.clamp(box, SIZE)
    # fp["scales"] lists the cached levels only: level 0 is read live from the
    # MRC, never on disk. Level n is the n-th entry; z stops halving at 2 here
    # (6 < min_axis_size) so the level-2 key is 4_4_2, not 4_4_4.
    levels = sorted(fp["scales"].items(), key=lambda kv: int(kv[0].split("_")[0]))
    assert [k for k, _ in levels] == ["2_2_2", "4_4_2"]

    for level, (key, level_size) in enumerate(levels, start=1):
        factors = tuple(int(f) for f in key.split("_"))
        full = _full_level(cache_dir, level, level_size)
        window = cropmod.level_window(box, factors, CS, level_size)
        counts = cropmod.window_chunk_counts(window, CS)
        origin = cropmod.window_origin_voxels(window, CS)

        # the window is inside the level and made of whole chunks of it
        assert all(o + s <= n for o, s, n in zip(origin, window.shape, level_size))

        for z0 in range(box.lo[2], box.hi[2]):
            for y0 in range(box.lo[1], box.hi[1]):
                for x0 in range(box.lo[0], box.hi[0]):
                    g = (x0 // factors[0], y0 // factors[1], z0 // factors[2])   # global level voxel
                    local = tuple(gi - oi for gi, oi in zip(g, origin))
                    assert all(0 <= li < s for li, s in zip(local, window.shape)), (key, (x0, y0, z0))
                    k = tuple(li // c for li, c in zip(local, CS))
                    src = cropmod.to_source_chunk(k, window, CS)      # the cache file the server would serve
                    chunk = _read_chunk_file(cache_dir, level, *src)
                    within = tuple(li % c for li, c in zip(local, CS))
                    got = chunk[within[2], within[1], within[0]]
                    assert got == full[g[2], g[1], g[0]], (key, (x0, y0, z0))

        # every chunk of the crop grid is a real file (the server would never 404 inside the window)
        for kz in range(counts[2]):
            for ky in range(counts[1]):
                for kx in range(counts[0]):
                    sx, sy, sz = cropmod.to_source_chunk((kx, ky, kz), window, CS)
                    assert (cache_dir / "omezarr" / str(level) / "c" / str(sz) / str(sy) / str(sx)).is_file()

        # the window is tight: no chunk beyond it touches the box
        for axis in range(3):
            first_voxel = box.lo[axis] // factors[axis]
            last_voxel = -(-box.hi[axis] // factors[axis]) - 1
            assert window.origin[axis] == (first_voxel // CS[axis]) * CS[axis]
            assert origin[axis] + window.shape[axis] > last_voxel
            assert counts[axis] == last_voxel // CS[axis] - first_voxel // CS[axis] + 1


@pytest.mark.parametrize("name,box", BOXES, ids=[b[0] for b in BOXES])
def test_level_0_window_holds_the_box_voxels(cache, name, box):
    # Level 0 is the same arithmetic with factor 1; check against the fill function directly.
    window = cropmod.level_window(box, (1, 1, 1), CS, SIZE)
    origin = cropmod.window_origin_voxels(window, CS)
    for axis in range(3):
        assert origin[axis] <= box.lo[axis]
        assert origin[axis] + window.shape[axis] >= box.hi[axis]
        assert window.shape[axis] <= (box.hi[axis] - box.lo[axis]) + 2 * (CS[axis] - 1)


def test_translation_keeps_every_level_at_its_uncropped_physical_position(cache):
    # The group JSON places level voxel g at (g * f + (f - 1) / 2) * voxel. A crop's
    # voxel j is global voxel (origin + j), so the crop translation must be exactly
    # origin * f * voxel for the two to agree.
    box = BOXES[3][1]
    voxel = (1.0, 2.0, 3.0)
    for key in ("1_1_1", "2_2_2", "4_4_2"):
        factors = tuple(int(f) for f in key.split("_"))
        size = tuple(-(-n // f) for n, f in zip(SIZE, factors))
        w = cropmod.level_window(box, factors, CS, size)
        origin = cropmod.window_origin_voxels(w, CS)
        t = cropmod.window_translation_nm(w, CS, factors, voxel)
        for j in [(0, 0, 0), (3, 1, 2)]:
            g = tuple(o + ji for o, ji in zip(origin, j))
            uncropped = tuple((gi * f) * v for gi, f, v in zip(g, factors, voxel))
            cropped = tuple(ti + (ji * f) * v for ti, ji, f, v in zip(t, j, factors, voxel))
            assert cropped == uncropped
