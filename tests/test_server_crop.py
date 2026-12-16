"""/omezarr-crop/{box}/{relpath}/...: the cropped store, over HTTP.

The invariant everything hangs on: crop chunk k of a level is byte-for-byte the
uncropped chunk k + window origin, and the crop's metadata puts it at the same
physical position. Both are checked against the plain /omezarr route.
"""
import itertools
import json
import os
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mrcng import crop as cropmod
from mrcng.crop import Crop
from mrcng.fingerprint import Params
from mrcng.pyramid import build_one
from mrcng.server.app import create_app
from mrcng.server.config import Settings
from tests.conftest import make_mrc

CS = (8, 8, 8)
SIZE = (36, 20, 12)
PARAMS = Params(chunk_size=CS, downsample="mean", min_axis_size=8,
                max_levels=3, dtype="int16", encoding="raw")
VOXEL_A = (10.0, 20.0, 30.0)


def _fill(zz, yy, xx):
    return (xx + 1000 * yy + 1_000_000 * zz) % 30000


def _client(source_root, cache_root):
    return TestClient(create_app(Settings(source_root=source_root, cache_root=cache_root, chunk_size=CS)))


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    root = tmp_path_factory.mktemp("servercrop")
    source_root, cache_root = root / "source", root / "cache"
    source_root.mkdir(); cache_root.mkdir()
    make_mrc(source_root / "tomo.mrc", SIZE, mode=1, voxel_size_angstrom=VOXEL_A, fill=_fill)
    return source_root, cache_root


@pytest.fixture(scope="module")
def cached(roots):
    source_root, cache_root = roots
    build_one(source_root, cache_root, "tomo.mrc", PARAMS)
    return _client(source_root, cache_root)


@pytest.fixture
def uncached(tmp_path):
    source_root, cache_root = tmp_path / "source", tmp_path / "cache"
    source_root.mkdir(); cache_root.mkdir()
    make_mrc(source_root / "tomo.mrc", SIZE, mode=1, voxel_size_angstrom=VOXEL_A, fill=_fill)
    return _client(source_root, cache_root), source_root


def seg(box: Crop) -> str:
    return cropmod.format_crop(box)


def chunk(client, prefix, level, kx, ky, kz):
    return client.get(f"{prefix}/tomo.mrc/{level}/c/{kz}/{ky}/{kx}")


def plain_level(client, level, size_xyz):
    """A whole level of the plain store as one padded (z, y, x) array, by global index."""
    n = [-(-s // c) for s, c in zip(size_xyz, CS)]
    out = np.zeros([n[2] * CS[2], n[1] * CS[1], n[0] * CS[0]], dtype=np.int16)
    for kz, ky, kx in itertools.product(range(n[2]), range(n[1]), range(n[0])):
        r = chunk(client, "/omezarr", level, kx, ky, kz)
        assert r.status_code == 200
        out[kz * CS[2]:(kz + 1) * CS[2], ky * CS[1]:(ky + 1) * CS[1], kx * CS[0]:(kx + 1) * CS[0]] = \
            np.frombuffer(r.content, dtype="<i2").reshape(CS[2], CS[1], CS[0])
    return out


def expected_chunk(full, win, k):
    """What crop chunk k of a window must hold: the window's slice of the plain level, zero padded."""
    x0, x1, y0, y1, z0, z1 = cropmod.window_chunk_region(win, k, CS)
    out = np.zeros((CS[2], CS[1], CS[0]), dtype=np.int16)
    out[:z1 - z0, :y1 - y0, :x1 - x0] = full[z0:z1, y0:y1, x0:x1]
    return out


BOXES = [
    Crop((0, 0, 0), SIZE),
    Crop((9, 3, 2), (27, 15, 10)),
    Crop((30, 14, 7), SIZE),
    Crop((17, 9, 5), (18, 10, 6)),
    Crop((0, 0, 6), (36, 20, 7)),
]
ids = lambda b: seg(b)


@pytest.fixture(scope="module")
def scales(roots, cached):
    _, cache_root = roots
    (fp_path,) = cache_root.rglob("fingerprint.json")
    return cropmod.scales_from_fingerprint(json.loads(fp_path.read_text()), SIZE)


@pytest.mark.parametrize("box", BOXES, ids=ids)
def test_every_crop_chunk_holds_the_window_slice_of_the_plain_level(cached, scales, box):
    client = cached
    wins = cropmod.windows(box, scales, CS)
    for level, win in enumerate(wins):
        full = plain_level(client, level, scales[level].size)
        counts = cropmod.window_chunk_counts(win, CS)
        for kz, ky, kx in itertools.product(range(counts[2]), range(counts[1]), range(counts[0])):
            got = chunk(client, f"/omezarr-crop/{seg(box)}", level, kx, ky, kz)
            assert got.status_code == 200, (level, (kx, ky, kz))
            assert len(got.content) == 8 * 8 * 8 * 2          # always a full, padded chunk
            want = expected_chunk(full, win, (kx, ky, kz))
            assert np.array_equal(np.frombuffer(got.content, dtype="<i2").reshape(8, 8, 8), want), \
                (level, (kx, ky, kz))
            if win.aligned:                                   # cached levels are a pure file remap
                sx, sy, sz = cropmod.to_source_chunk((kx, ky, kz), win, CS)
                assert got.content == chunk(client, "/omezarr", level, sx, sy, sz).content


def test_level_0_window_is_the_box_not_whole_chunks(cached, scales):
    box = Crop((9, 3, 2), (27, 15, 10))
    win = cropmod.windows(box, scales, CS)[0]
    assert win.origin == (9, 3, 2) and win.shape == (18, 12, 8)
    arr = cached.get(f"/omezarr-crop/{seg(box)}/tomo.mrc/0/zarr.json").json()
    assert arr["shape"] == [8, 12, 18]


@pytest.mark.parametrize("box", BOXES, ids=ids)
def test_level_0_crop_holds_the_source_voxels_at_the_right_global_position(cached, box):
    client = cached
    win = cropmod.level_window(box, (1, 1, 1), CS, SIZE, exact=True)
    ox, oy, oz = win.origin
    counts = cropmod.window_chunk_counts(win, CS)
    arr = np.zeros((counts[2] * 8, counts[1] * 8, counts[0] * 8), dtype=np.int16)
    for kz, ky, kx in itertools.product(range(counts[2]), range(counts[1]), range(counts[0])):
        r = chunk(client, f"/omezarr-crop/{seg(box)}", 0, kx, ky, kz)
        assert r.status_code == 200
        arr[kz * 8:(kz + 1) * 8, ky * 8:(ky + 1) * 8, kx * 8:(kx + 1) * 8] = \
            np.frombuffer(r.content, dtype="<i2").reshape(8, 8, 8)
    for z, y, x in itertools.product(range(box.lo[2], box.hi[2]), range(box.lo[1], box.hi[1]),
                                     range(box.lo[0], box.hi[0])):
        assert arr[z - oz, y - oy, x - ox] == _fill(z, y, x), (x, y, z)


@pytest.mark.parametrize("box", BOXES, ids=ids)
def test_metadata_over_http_matches_the_builders_and_the_window(cached, scales, box):
    client = cached
    group = client.get(f"/omezarr-crop/{seg(box)}/tomo.mrc/zarr.json")
    assert group.status_code == 200 and group.headers["content-type"].startswith("application/json")
    datasets = group.json()["attributes"]["ome"]["multiscales"][0]["datasets"]
    assert [d["path"] for d in datasets] == ["0", "1", "2"]
    for level, win in enumerate(cropmod.windows(box, scales, CS)):
        arr = client.get(f"/omezarr-crop/{seg(box)}/tomo.mrc/{level}/zarr.json")
        assert arr.status_code == 200
        assert arr.json()["shape"] == list(reversed(win.shape))
        assert arr.json()["chunk_grid"]["configuration"]["chunk_shape"] == [8, 8, 8]


def test_whole_volume_crop_serves_the_same_documents_as_the_plain_route(cached):
    client = cached
    box = seg(Crop((0, 0, 0), SIZE))
    assert client.get(f"/omezarr-crop/{box}/tomo.mrc/zarr.json").json() == client.get("/omezarr/tomo.mrc/zarr.json").json()
    for level in range(3):
        assert client.get(f"/omezarr-crop/{box}/tomo.mrc/{level}/zarr.json").json() == \
               client.get(f"/omezarr/tomo.mrc/{level}/zarr.json").json()


def test_translation_over_http_places_a_cropped_voxel_where_the_uncropped_one_is(cached):
    client = cached
    box = Crop((9, 3, 2), (27, 15, 10))
    got = client.get(f"/omezarr-crop/{seg(box)}/tomo.mrc/zarr.json").json()["attributes"]["ome"]["multiscales"][0]["datasets"]
    want = client.get("/omezarr/tomo.mrc/zarr.json").json()["attributes"]["ome"]["multiscales"][0]["datasets"]
    # level 0 starts at the box itself: voxel (9, 3, 2) of 1/2/3 nm voxels -> (z, y, x) = [6, 6, 9] nm
    assert got[0]["coordinateTransformations"][-1] == {"type": "translation", "translation": [6.0, 6.0, 9.0]}
    assert want[0]["coordinateTransformations"] == [{"type": "scale", "scale": [3.0, 2.0, 1.0]}]


def test_chunks_outside_the_window_are_404_at_every_level(cached, scales):
    client = cached
    box = Crop((9, 3, 2), (27, 15, 10))
    for level, win in enumerate(cropmod.windows(box, scales, CS)):
        nx, ny, nz = cropmod.window_chunk_counts(win, CS)
        for k in [(nx, 0, 0), (0, ny, 0), (0, 0, nz), (nx + 5, ny + 5, nz + 5)]:
            assert chunk(client, f"/omezarr-crop/{seg(box)}", level, *k).status_code == 404, (level, k)
        # a chunk that exists in the plain store but sits before the window
        assert chunk(client, f"/omezarr-crop/{seg(box)}", level, nx - 1, ny - 1, nz - 1).status_code == 200


def test_levels_beyond_the_cache_are_404(cached):
    box = seg(Crop((0, 0, 0), SIZE))
    assert cached.get(f"/omezarr-crop/{box}/tomo.mrc/3/zarr.json").status_code == 404
    assert chunk(cached, f"/omezarr-crop/{box}", 3, 0, 0, 0).status_code == 404


def test_cache_headers_follow_the_plain_route(cached):
    box = seg(Crop((9, 3, 2), (27, 15, 10)))
    level0 = chunk(cached, f"/omezarr-crop/{box}", 0, 0, 0, 0)
    assert level0.headers["cache-control"] == "no-cache, must-revalidate" and level0.headers["etag"]
    level1 = chunk(cached, f"/omezarr-crop/{box}", 1, 0, 0, 0)
    assert level1.headers["cache-control"] == "public, max-age=31536000, immutable"
    meta = cached.get(f"/omezarr-crop/{box}/tomo.mrc/zarr.json")
    assert meta.headers["cache-control"] == "no-cache, must-revalidate"


def test_metadata_etag_is_per_crop(cached):
    a = cached.get(f"/omezarr-crop/{seg(Crop((0, 0, 0), (8, 8, 8)))}/tomo.mrc/zarr.json").headers["etag"]
    b = cached.get(f"/omezarr-crop/{seg(Crop((8, 0, 0), (16, 8, 8)))}/tomo.mrc/zarr.json").headers["etag"]
    plain = cached.get("/omezarr/tomo.mrc/zarr.json").headers["etag"]
    assert len({a, b, plain}) == 3 and a.startswith('"') and a.endswith('"')


# --- no cache ----------------------------------------------------------------

def test_uncached_crop_serves_level_0_only(uncached):
    client, _ = uncached
    box = Crop((9, 3, 2), (27, 15, 10))
    group = client.get(f"/omezarr-crop/{seg(box)}/tomo.mrc/zarr.json").json()
    assert [d["path"] for d in group["attributes"]["ome"]["multiscales"][0]["datasets"]] == ["0"]
    assert client.get(f"/omezarr-crop/{seg(box)}/tomo.mrc/0/zarr.json").json()["shape"] == [8, 12, 18]
    assert client.get(f"/omezarr-crop/{seg(box)}/tomo.mrc/1/zarr.json").status_code == 404
    assert chunk(client, f"/omezarr-crop/{seg(box)}", 1, 0, 0, 0).status_code == 404
    got = chunk(client, f"/omezarr-crop/{seg(box)}", 0, 0, 0, 0)
    assert got.status_code == 200
    first = np.frombuffer(got.content, dtype="<i2").reshape(8, 8, 8)
    assert first[0, 0, 0] == _fill(2, 3, 9)             # the box's own first voxel is the chunk's first


def test_stale_cache_degrades_the_crop_to_level_0(roots, tmp_path):
    source_root, cache_root = tmp_path / "s", tmp_path / "c"
    source_root.mkdir(); cache_root.mkdir()
    make_mrc(source_root / "tomo.mrc", SIZE, mode=1, fill=_fill)
    build_one(source_root, cache_root, "tomo.mrc", PARAMS)
    client = _client(source_root, cache_root)
    box = seg(Crop((0, 0, 0), SIZE))
    assert len(client.get(f"/omezarr-crop/{box}/tomo.mrc/zarr.json").json()["attributes"]["ome"]["multiscales"][0]["datasets"]) == 3
    time.sleep(0.01)
    os.utime(source_root / "tomo.mrc", None)
    assert len(client.get(f"/omezarr-crop/{box}/tomo.mrc/zarr.json").json()["attributes"]["ome"]["multiscales"][0]["datasets"]) == 1
    assert chunk(client, f"/omezarr-crop/{box}", 1, 0, 0, 0).status_code == 404


# --- errors ------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["nope", "1_2_3", "0_8_0_8_0", "-1_8_0_8_0_8", "8_8_0_8_0_8", "8_0_0_8_0_8",
                                 "0_8_0_8_5_5", "a_b_c_d_e_f", "0_8_0_8_0_8_9"])
def test_malformed_or_empty_crop_is_400(cached, bad):
    assert cached.get(f"/omezarr-crop/{bad}/tomo.mrc/zarr.json").status_code == 400
    assert cached.get(f"/omezarr-crop/{bad}/tomo.mrc/0/c/0/0/0").status_code == 400


def test_box_wholly_outside_the_volume_is_404(cached):
    box = seg(Crop((40, 0, 0), (50, 8, 8)))
    assert cached.get(f"/omezarr-crop/{box}/tomo.mrc/zarr.json").status_code == 404
    assert cached.get(f"/omezarr-crop/{box}/tomo.mrc/0/zarr.json").status_code == 404
    assert chunk(cached, f"/omezarr-crop/{box}", 0, 0, 0, 0).status_code == 404
    assert chunk(cached, f"/omezarr-crop/{box}", 1, 0, 0, 0).status_code == 404


@pytest.mark.parametrize("path", [
    "missing.mrc/zarr.json",
    "..%2Foutside.mrc/zarr.json",
    "tomo.mrc/.zattrs", "tomo.mrc/.zgroup", "tomo.mrc/0/.zarray",
    "tomo.mrc/notalevel/zarr.json",
    "missing.mrc/0/c/0/0/0",
    "..%2Foutside.mrc/0/c/0/0/0",
    "zarr.json",
])
def test_the_crop_route_is_as_strict_about_paths_as_the_plain_one(cached, path):
    box = seg(Crop((0, 0, 0), SIZE))
    assert cached.get(f"/omezarr-crop/{box}/{path}").status_code == 404


def test_plain_omezarr_route_is_unchanged_by_a_crop_sibling(cached):
    # a relpath literally starting "omezarr-crop" is not special on the plain route
    assert cached.get("/omezarr/omezarr-crop/0_8_0_8_0_8/tomo.mrc/zarr.json").status_code == 404


# --- a volume big enough that every level's window starts past chunk 0 -------

def test_deep_interior_box_remaps_every_cached_level(tmp_path):
    big = (130, 100, 70)
    source_root, cache_root = tmp_path / "s", tmp_path / "c"
    source_root.mkdir(); cache_root.mkdir()
    make_mrc(source_root / "tomo.mrc", big, mode=1, voxel_size_angstrom=VOXEL_A, fill=_fill)
    params = Params(chunk_size=CS, downsample="mean", min_axis_size=8,
                    max_levels=4, dtype="int16", encoding="raw")
    build_one(source_root, cache_root, "tomo.mrc", params)
    client = _client(source_root, cache_root)
    (fp_path,) = cache_root.rglob("fingerprint.json")
    scales = cropmod.scales_from_fingerprint(json.loads(fp_path.read_text()), big)
    assert len(scales) == 4

    box = Crop((70, 50, 30), (110, 80, 55))
    wins = cropmod.windows(box, scales, CS)
    # the point of this fixture: every cached level, not just the first, starts past chunk 0 in x
    assert all(w.origin[0] > 0 for w in wins), wins
    for level, win in enumerate(wins):
        counts = cropmod.window_chunk_counts(win, CS)
        full = plain_level(client, level, scales[level].size)
        for kz, ky, kx in itertools.product(range(counts[2]), range(counts[1]), range(counts[0])):
            got = chunk(client, f"/omezarr-crop/{seg(box)}", level, kx, ky, kz)
            assert got.status_code == 200, (level, (kx, ky, kz))
            want = expected_chunk(full, win, (kx, ky, kz))
            assert np.array_equal(np.frombuffer(got.content, dtype="<i2").reshape(8, 8, 8), want), \
                (level, (kx, ky, kz))
        assert chunk(client, f"/omezarr-crop/{seg(box)}", level, counts[0], 0, 0).status_code == 404
