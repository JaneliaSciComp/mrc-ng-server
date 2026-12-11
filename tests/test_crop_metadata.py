"""Cropped zarr.json documents (group + per-level array) against a real cache."""
import json

import pytest

from mrcng import crop as cropmod
from mrcng.crop import Crop
from mrcng.fingerprint import Params
from mrcng.paths import cache_dir_for, dataset_id
from mrcng.pyramid import build_one
from mrcng.server.fdcache import FdCache
from tests.conftest import make_mrc

CS = (8, 8, 8)
SIZE = (36, 20, 12)
PARAMS = Params(chunk_size=CS, downsample="mean", min_axis_size=8,
                max_levels=3, dtype="int16", encoding="raw")
# 10/20/30 A voxels = 1/2/3 nm, so an x/y/z mix-up changes the numbers.
VOXEL_A = (10.0, 20.0, 30.0)


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    root = tmp_path_factory.mktemp("cropmeta")
    source_root, cache_root = root / "source", root / "cache"
    source_root.mkdir(); cache_root.mkdir()
    make_mrc(source_root / "tomo.mrc", SIZE, mode=1, voxel_size_angstrom=VOXEL_A)
    build_one(source_root, cache_root, "tomo.mrc", PARAMS)
    cache_dir = cache_dir_for(cache_root, dataset_id("tomo.mrc"))
    fp = json.loads((cache_dir / "fingerprint.json").read_text())
    fd_cache = FdCache(max_size=4, source_root=source_root)
    with fd_cache.open(source_root / "tomo.mrc") as (_, hdr):
        pass
    yield cache_dir, fp, hdr
    fd_cache.close_all()


def _cached(cache_dir, rel):
    return json.loads((cache_dir / "omezarr" / rel).read_text())


def test_scales_from_fingerprint_is_level_0_plus_the_cached_levels(ctx):
    _, fp, _ = ctx
    scales = cropmod.scales_from_fingerprint(fp, SIZE)
    assert [(s.key, s.size) for s in scales] == [
        ("1_1_1", SIZE), ("2_2_2", (18, 10, 6)), ("4_4_2", (9, 5, 6))]
    assert scales[2].factors == (4, 4, 2)
    assert [s.key for s in cropmod.scales_from_fingerprint(None, SIZE)] == ["1_1_1"]


def test_whole_volume_crop_reproduces_the_cached_documents_exactly(ctx):
    cache_dir, fp, hdr = ctx
    scales = cropmod.scales_from_fingerprint(fp, SIZE)
    whole = Crop((0, 0, 0), SIZE)
    assert cropmod.cropped_group_json(hdr, scales, CS, whole, "tomo.mrc") == _cached(cache_dir, "zarr.json")
    for level in range(3):
        assert cropmod.cropped_array_json(hdr, scales, level, CS, whole) == _cached(cache_dir, f"{level}/zarr.json")


def test_oversized_crop_is_clamped_to_the_whole_volume(ctx):
    cache_dir, fp, hdr = ctx
    scales = cropmod.scales_from_fingerprint(fp, SIZE)
    big = Crop((0, 0, 0), (999, 999, 999))
    assert cropmod.cropped_group_json(hdr, scales, CS, big, "tomo.mrc") == _cached(cache_dir, "zarr.json")


BOXES = [
    Crop((9, 3, 2), (27, 15, 10)),
    Crop((30, 14, 7), SIZE),
    Crop((17, 9, 5), (18, 10, 6)),
    Crop((0, 0, 6), (36, 20, 7)),
]


@pytest.mark.parametrize("box", BOXES, ids=lambda b: f"{b.lo}-{b.hi}")
def test_array_json_has_the_window_shape_and_the_uncropped_chunking(ctx, box):
    cache_dir, fp, hdr = ctx
    scales = cropmod.scales_from_fingerprint(fp, SIZE)
    wins = cropmod.windows(box, scales, CS)
    for level, win in enumerate(wins):
        doc = cropmod.cropped_array_json(hdr, scales, level, CS, box)
        full = _cached(cache_dir, f"{level}/zarr.json")
        assert doc["shape"] == list(reversed(win.shape))            # (z, y, x)
        assert all(d <= f for d, f in zip(doc["shape"], full["shape"]))
        # everything but the shape is the cache's own
        assert {k: v for k, v in doc.items() if k != "shape"} == {k: v for k, v in full.items() if k != "shape"}


@pytest.mark.parametrize("box", BOXES, ids=lambda b: f"{b.lo}-{b.hi}")
def test_every_cropped_voxel_keeps_its_physical_position(ctx, box):
    cache_dir, fp, hdr = ctx
    scales = cropmod.scales_from_fingerprint(fp, SIZE)
    group = cropmod.cropped_group_json(hdr, scales, CS, box, "tomo.mrc")
    uncropped = _cached(cache_dir, "zarr.json")
    got = group["attributes"]["ome"]["multiscales"][0]["datasets"]
    want = uncropped["attributes"]["ome"]["multiscales"][0]["datasets"]
    wins = cropmod.windows(box, scales, CS)

    def place(transforms, j):
        scale = next(t["scale"] for t in transforms if t["type"] == "scale")
        trans = next((t["translation"] for t in transforms if t["type"] == "translation"), [0.0, 0.0, 0.0])
        return [tr + ji * sc for tr, ji, sc in zip(trans, j, scale)]          # (z, y, x) nm

    for level, (g, w, win) in enumerate(zip(got, want, wins)):
        assert g["path"] == w["path"] == str(level)
        # scale itself never changes
        assert [t for t in g["coordinateTransformations"] if t["type"] == "scale"] == \
               [t for t in w["coordinateTransformations"] if t["type"] == "scale"]
        origin_zyx = list(reversed(cropmod.window_origin_voxels(win, CS)))
        for j in [(0, 0, 0), (1, 2, 3), (4, 0, 5)]:
            global_j = [o + ji for o, ji in zip(origin_zyx, j)]
            assert place(g["coordinateTransformations"], j) == pytest.approx(place(w["coordinateTransformations"], global_j)), (level, j)


def test_translation_is_in_zyx_order_with_the_right_voxel_axis(ctx):
    # Level 0 window starts at voxel x=9 exactly -> 9 voxels * 1 nm along x, which is the
    # LAST element of a (z, y, x) translation. Level 0 has no cached translation to add to.
    cache_dir, fp, hdr = ctx
    scales = cropmod.scales_from_fingerprint(fp, SIZE)
    group = cropmod.cropped_group_json(hdr, scales, CS, Crop((9, 0, 0), (17, 8, 8)), "tomo.mrc")
    ds0 = group["attributes"]["ome"]["multiscales"][0]["datasets"][0]
    assert ds0["coordinateTransformations"] == [
        {"type": "scale", "scale": [3.0, 2.0, 1.0]},
        {"type": "translation", "translation": [0.0, 0.0, 9.0]},
    ]
    # y origin 8 -> 8 voxels * 2 nm = 16 on the middle element; z origin 8 -> 8 * 3 = 24 first.
    group = cropmod.cropped_group_json(hdr, scales, CS, Crop((0, 8, 8), (8, 16, 12)), "tomo.mrc")
    ds0 = group["attributes"]["ome"]["multiscales"][0]["datasets"][0]
    assert ds0["coordinateTransformations"][1]["translation"] == [24.0, 16.0, 0.0]


def test_level_above_zero_adds_to_its_centring_translation(ctx):
    cache_dir, fp, hdr = ctx
    scales = cropmod.scales_from_fingerprint(fp, SIZE)
    uncropped = _cached(cache_dir, "zarr.json")["attributes"]["ome"]["multiscales"][0]["datasets"][1]
    centring = uncropped["coordinateTransformations"][1]["translation"]
    box = Crop((17, 0, 0), (36, 20, 12))        # level 1, factor 2: first voxel 8 -> chunk 1, origin 8 voxels
    group = cropmod.cropped_group_json(hdr, scales, CS, box, "tomo.mrc")
    ds1 = group["attributes"]["ome"]["multiscales"][0]["datasets"][1]
    trans = [t for t in ds1["coordinateTransformations"] if t["type"] == "translation"]
    assert len(trans) == 1                       # added to, not appended alongside
    assert trans[0]["translation"] == pytest.approx([centring[0], centring[1], centring[2] + 8 * 2 * 1.0])


def test_uncached_crop_is_level_0_only(ctx):
    _, _, hdr = ctx
    scales = cropmod.scales_from_fingerprint(None, SIZE)
    group = cropmod.cropped_group_json(hdr, scales, CS, Crop((9, 3, 2), (27, 15, 10)), "tomo.mrc")
    assert [d["path"] for d in group["attributes"]["ome"]["multiscales"][0]["datasets"]] == ["0"]
    assert cropmod.cropped_array_json(hdr, scales, 0, CS, Crop((9, 3, 2), (27, 15, 10)))["shape"] == [
        8, 12, 18]    # level 0 is exact: z 2..10, y 3..15, x 9..27
    with pytest.raises(IndexError):
        cropmod.cropped_array_json(hdr, scales, 1, CS, Crop((0, 0, 0), SIZE))


def test_box_outside_the_volume_is_a_value_error(ctx):
    _, fp, hdr = ctx
    scales = cropmod.scales_from_fingerprint(fp, SIZE)
    with pytest.raises(ValueError):
        cropmod.cropped_group_json(hdr, scales, CS, Crop((40, 0, 0), (50, 8, 8)), "tomo.mrc")


def test_output_is_json_serialisable_and_does_not_mutate_between_calls(ctx):
    _, fp, hdr = ctx
    scales = cropmod.scales_from_fingerprint(fp, SIZE)
    box = Crop((9, 3, 2), (27, 15, 10))
    a = cropmod.cropped_group_json(hdr, scales, CS, box, "tomo.mrc")
    b = cropmod.cropped_group_json(hdr, scales, CS, box, "tomo.mrc")
    assert json.dumps(a) == json.dumps(b)
