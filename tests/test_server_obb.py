"""/omezarr-obb/{box}/{relpath}/...: the store restricted to a rotated box, over HTTP.

Ground truth is built without mrcng.obb: the plain store's own chunks, sliced to
the window, then zeroed by a plain per-voxel loop over the definition (a voxel is
kept when its centre is within the box, grown by half a coarse voxel).
"""
import itertools
import json
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mrcng import crop as cropmod
from mrcng import obb as obbmod
from mrcng.crop import Crop
from mrcng.fingerprint import Params
from mrcng.pyramid import build_one
from mrcng.server.app import create_app
from mrcng.server.config import Settings
from tests.conftest import make_mrc
from tests.test_obb import make, rot

CS = (8, 8, 8)
SIZE = (96, 80, 64)
PARAMS = Params(chunk_size=CS, downsample="mean", min_axis_size=8,
                max_levels=4, dtype="int16", encoding="raw")
VOXEL_A = (10.0, 20.0, 30.0)


def _fill(zz, yy, xx):
    return 1 + (xx + 100 * yy + 10_000 * zz) % 30000          # never 0, so a zero is always a mask


def _client(source_root, cache_root):
    return TestClient(create_app(Settings(source_root=source_root, cache_root=cache_root, chunk_size=CS)))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("obb")
    source_root, cache_root = root / "source", root / "cache"
    source_root.mkdir(); cache_root.mkdir()
    make_mrc(source_root / "tomo.mrc", SIZE, mode=1, voxel_size_angstrom=VOXEL_A, fill=_fill)
    build_one(source_root, cache_root, "tomo.mrc", PARAMS)
    client = _client(source_root, cache_root)
    (fp_path,) = cache_root.rglob("fingerprint.json")
    scales = cropmod.scales_from_fingerprint(json.loads(fp_path.read_text()), SIZE)
    assert len(scales) == 4
    return client, scales, source_root, cache_root


# A tilted, anisotropically-scaled box well inside the volume.
BOX = make((48, 40, 32), (22, 12, 9), rot(20, 0, 30))
SPEC = obbmod.format_obb(BOX)


def chunk(client, prefix, level, kx, ky, kz):
    return client.get(f"{prefix}/tomo.mrc/{level}/c/{kz}/{ky}/{kx}")


def plain_level(client, level, size_xyz):
    n = [-(-s // c) for s, c in zip(size_xyz, CS)]
    out = np.zeros([n[2] * CS[2], n[1] * CS[1], n[0] * CS[0]], dtype=np.int16)
    for kz, ky, kx in itertools.product(range(n[2]), range(n[1]), range(n[0])):
        r = chunk(client, "/omezarr", level, kx, ky, kz)
        assert r.status_code == 200
        out[kz * 8:(kz + 1) * 8, ky * 8:(ky + 1) * 8, kx * 8:(kx + 1) * 8] = \
            np.frombuffer(r.content, dtype="<i2").reshape(8, 8, 8)
    return out


def reference_keep(obb, level_voxels_xyz_origin, shape_zyx, factors):
    """Per-voxel loop straight from the definition. No vectorising, no shared code."""
    h = np.array(obb.axes).T
    # A voxel with factor f spans f level-0 voxels on that axis (none if f == 1);
    # each box axis grows by the reach of that slack box along its direction.
    slack_xyz = np.array([0.0 if f <= 1 else f / 2.0 for f in factors])
    cols = []
    for i in range(3):
        n = np.linalg.norm(h[:, i])
        cols.append(h[:, i] * (n + np.abs(h[:, i] / n) @ slack_xyz) / n)
    hinv = np.linalg.inv(np.array(cols).T)
    keep = np.zeros(shape_zyx, dtype=bool)
    for z in range(shape_zyx[0]):
        for y in range(shape_zyx[1]):
            for x in range(shape_zyx[2]):
                g = (level_voxels_xyz_origin[0] + x, level_voxels_xyz_origin[1] + y,
                     level_voxels_xyz_origin[2] + z)
                p = np.array([g[i] * factors[i] + (factors[i] - 1) / 2.0 for i in range(3)])
                t = hinv @ (p - np.array(obb.center))
                keep[z, y, x] = bool(np.all(np.abs(t) <= 1.0 + 1e-9))
    return keep


def expected(full, win, k, obb, factors):
    """The window slice of the plain level, zeroed outside the box, padded."""
    x0, x1, y0, y1, z0, z1 = cropmod.window_chunk_region(win, k, CS)
    block = full[z0:z1, y0:y1, x0:x1].copy()
    keep = reference_keep(obb, (x0, y0, z0), block.shape, factors)
    block[~keep] = 0
    out = np.zeros((8, 8, 8), dtype=np.int16)
    out[:z1 - z0, :y1 - y0, :x1 - x0] = block
    return out, bool(keep.any()), bool(keep.all())


def test_every_chunk_at_every_level_is_the_masked_window_or_404(world):
    client, scales, _, _ = world
    box = obbmod.aabb(BOX, SIZE)
    wins = cropmod.windows(box, scales, CS)
    stats = {"inside": 0, "straddle": 0, "culled": 0}
    for level, win in enumerate(wins):
        full = plain_level(client, level, scales[level].size)
        counts = cropmod.window_chunk_counts(win, CS)
        for kz, ky, kx in itertools.product(range(counts[2]), range(counts[1]), range(counts[0])):
            want, any_kept, all_kept = expected(full, win, (kx, ky, kz), BOX, scales[level].factors)
            r = chunk(client, f"/omezarr-obb/{SPEC}", level, kx, ky, kz)
            where = (level, (kx, ky, kz))
            if r.status_code == 404:
                assert not any_kept, where           # never drops a chunk that holds box voxels
                stats["culled"] += 1
                continue
            assert r.status_code == 200, where
            got = np.frombuffer(r.content, dtype="<i2").reshape(8, 8, 8)
            assert np.array_equal(got, want), where
            stats["inside" if all_kept else "straddle"] += 1
    # the fixture has to exercise all three behaviours, or the test proves nothing
    assert all(v > 0 for v in stats.values()), stats


def test_masked_voxels_are_exactly_zero_and_the_rest_are_untouched(world):
    client, scales, _, _ = world
    win = cropmod.windows(obbmod.aabb(BOX, SIZE), scales, CS)[0]
    full = plain_level(client, 0, SIZE)
    zeroed = kept = 0
    counts = cropmod.window_chunk_counts(win, CS)
    for kz, ky, kx in itertools.product(range(counts[2]), range(counts[1]), range(counts[0])):
        r = chunk(client, f"/omezarr-obb/{SPEC}", 0, kx, ky, kz)
        if r.status_code != 200:
            continue
        got = np.frombuffer(r.content, dtype="<i2").reshape(8, 8, 8)
        x0, x1, y0, y1, z0, z1 = cropmod.window_chunk_region(win, (kx, ky, kz), CS)
        src = full[z0:z1, y0:y1, x0:x1]
        g = got[:z1 - z0, :y1 - y0, :x1 - x0]
        same = g == src
        assert np.all(same | (g == 0))                # every voxel is original or zero
        assert np.all(src != 0)                       # (the fill never produces 0)
        zeroed += int((g == 0).sum()); kept += int(same.sum())
    assert zeroed > 0 and kept > 0
    # roughly the box's share of its bounding box
    box_vox = 8 * 22 * 12 * 9
    assert 0.8 * box_vox < kept < 1.2 * box_vox


def test_level_0_is_much_less_than_the_bounding_boxs_chunks(world):
    client, scales, _, _ = world
    win = cropmod.windows(obbmod.aabb(BOX, SIZE), scales, CS)[0]
    counts = cropmod.window_chunk_counts(win, CS)
    served = sum(
        chunk(client, f"/omezarr-obb/{SPEC}", 0, kx, ky, kz).status_code == 200
        for kz, ky, kx in itertools.product(range(counts[2]), range(counts[1]), range(counts[0])))
    total = counts[0] * counts[1] * counts[2]
    assert served < 0.8 * total, (served, total)


def test_metadata_is_the_bounding_boxs_metadata(world):
    client, scales, _, _ = world
    box = obbmod.aabb(BOX, SIZE)
    crop_prefix = f"/omezarr-crop/{cropmod.format_crop(box)}/tomo.mrc"
    obb_prefix = f"/omezarr-obb/{SPEC}/tomo.mrc"
    assert client.get(f"{obb_prefix}/zarr.json").json() == client.get(f"{crop_prefix}/zarr.json").json()
    for level in range(4):
        assert client.get(f"{obb_prefix}/{level}/zarr.json").json() == \
               client.get(f"{crop_prefix}/{level}/zarr.json").json()
    assert client.get(f"{obb_prefix}/4/zarr.json").status_code == 404


def test_level_0_window_is_the_exact_bounding_box(world):
    client, scales, _, _ = world
    box = obbmod.aabb(BOX, SIZE)
    shape = client.get(f"/omezarr-obb/{SPEC}/tomo.mrc/0/zarr.json").json()["shape"]
    assert shape == [box.hi[2] - box.lo[2], box.hi[1] - box.lo[1], box.hi[0] - box.lo[0]]


def test_headers(world):
    client, scales, _, _ = world
    # A box big enough that cached level 1 has chunks wholly inside it (pass-through), on its
    # edge (masked), and outside (404); the small BOX has no whole level-1 chunk inside it.
    big = obbmod.format_obb(make((48, 40, 32), (44, 36, 28), rot(0, 0, 10)))
    win = cropmod.windows(obbmod.aabb(obbmod.parse_obb(big), SIZE), scales, CS)
    seen = set()
    for level in (0, 1):
        counts = cropmod.window_chunk_counts(win[level], CS)
        for kz, ky, kx in itertools.product(range(counts[2]), range(counts[1]), range(counts[0])):
            r = chunk(client, f"/omezarr-obb/{big}", level, kx, ky, kz)
            if r.status_code != 200:
                continue
            masked = "-m" in r.headers["etag"]
            seen.add((level, masked))
            assert r.headers["etag"].startswith('"') and r.headers["etag"].endswith('"')
            if level == 1 and not masked:
                assert r.headers["cache-control"] == "public, max-age=31536000, immutable"
            else:
                assert r.headers["cache-control"] == "no-cache, must-revalidate"
    assert seen == {(0, True), (0, False), (1, True), (1, False)}


def test_a_different_box_gets_a_different_etag(world):
    client, scales, _, _ = world
    other = obbmod.format_obb(make((48, 40, 32), (22, 12, 9), rot(20, 0, 35)))
    win = cropmod.windows(obbmod.aabb(BOX, SIZE), scales, CS)[0]
    for kz, ky, kx in itertools.product(range(3), range(3), range(3)):
        a = chunk(client, f"/omezarr-obb/{SPEC}", 0, kx + 3, ky + 3, kz + 2)
        b = chunk(client, f"/omezarr-obb/{other}", 0, kx + 3, ky + 3, kz + 2)
        if a.status_code == b.status_code == 200 and "-m" in a.headers["etag"] and "-m" in b.headers["etag"]:
            assert a.headers["etag"] != b.headers["etag"]
            return
    pytest.fail("no masked chunk found to compare")


# --- degraded modes and errors -----------------------------------------------------

def test_uncached_serves_a_masked_level_0_only(tmp_path):
    source_root, cache_root = tmp_path / "s", tmp_path / "c"
    source_root.mkdir(); cache_root.mkdir()
    make_mrc(source_root / "tomo.mrc", SIZE, mode=1, voxel_size_angstrom=VOXEL_A, fill=_fill)
    client = _client(source_root, cache_root)
    win = cropmod.windows(obbmod.aabb(BOX, SIZE), cropmod.scales_from_fingerprint(None, SIZE), CS)[0]
    full = plain_level(client, 0, SIZE)
    assert client.get(f"/omezarr-obb/{SPEC}/tomo.mrc/1/zarr.json").status_code == 404
    assert chunk(client, f"/omezarr-obb/{SPEC}", 1, 0, 0, 0).status_code == 404
    counts = cropmod.window_chunk_counts(win, CS)
    masked = 0
    for kz, ky, kx in itertools.product(range(counts[2]), range(counts[1]), range(counts[0])):
        want, any_kept, _ = expected(full, win, (kx, ky, kz), BOX, (1, 1, 1))
        r = chunk(client, f"/omezarr-obb/{SPEC}", 0, kx, ky, kz)
        if r.status_code == 404:
            assert not any_kept
        else:
            assert np.array_equal(np.frombuffer(r.content, dtype="<i2").reshape(8, 8, 8), want)
            masked += "-m" in r.headers["etag"]
    assert masked > 0


@pytest.mark.parametrize("bad", [
    "nope", "1_2_3", "nan_40_32_22_0_0_0_12_0_0_0_9", "48_40_32_0_0_0_0_12_0_0_0_9",
    "48_40_32_22_0_0_44_0_0_0_0_9", "48_40_32_22_0_0_0_12_0_0_0_9_1",
])
def test_malformed_box_is_400(world, bad):
    client = world[0]
    assert client.get(f"/omezarr-obb/{bad}/tomo.mrc/zarr.json").status_code == 400
    assert client.get(f"/omezarr-obb/{bad}/tomo.mrc/0/c/0/0/0").status_code == 400


def test_box_outside_the_volume_is_404(world):
    client = world[0]
    spec = obbmod.format_obb(make((500, 40, 32), (5, 5, 5)))
    assert client.get(f"/omezarr-obb/{spec}/tomo.mrc/zarr.json").status_code == 404
    assert chunk(client, f"/omezarr-obb/{spec}", 0, 0, 0, 0).status_code == 404
    assert chunk(client, f"/omezarr-obb/{spec}", 1, 0, 0, 0).status_code == 404


@pytest.mark.parametrize("path", [
    "missing.mrc/zarr.json", "..%2Foutside.mrc/zarr.json", "tomo.mrc/.zattrs", "tomo.mrc/0/.zarray",
    "tomo.mrc/notalevel/zarr.json", "missing.mrc/0/c/0/0/0", "zarr.json",
])
def test_paths_are_as_strict_as_the_plain_route(world, path):
    assert world[0].get(f"/omezarr-obb/{SPEC}/{path}").status_code == 404


def test_chunks_outside_the_window_are_404(world):
    client, scales, _, _ = world
    win = cropmod.windows(obbmod.aabb(BOX, SIZE), scales, CS)
    for level, w in enumerate(win):
        nx, ny, nz = cropmod.window_chunk_counts(w, CS)
        for k in [(nx, 0, 0), (0, ny, 0), (0, 0, nz)]:
            assert chunk(client, f"/omezarr-obb/{SPEC}", level, *k).status_code == 404


def test_an_axis_aligned_box_serves_exactly_its_voxels(world):
    client, scales, _, _ = world
    box = make((40, 30, 20), (10, 8, 6))                 # x 30..50, y 22..38, z 14..26
    spec = obbmod.format_obb(box)
    full = plain_level(client, 0, SIZE)
    win = cropmod.windows(obbmod.aabb(box, SIZE), scales, CS)[0]
    counts = cropmod.window_chunk_counts(win, CS)
    kept = 0
    for kz, ky, kx in itertools.product(range(counts[2]), range(counts[1]), range(counts[0])):
        r = chunk(client, f"/omezarr-obb/{spec}", 0, kx, ky, kz)
        assert r.status_code == 200
        got = np.frombuffer(r.content, dtype="<i2").reshape(8, 8, 8)
        x0, x1, y0, y1, z0, z1 = cropmod.window_chunk_region(win, (kx, ky, kz), CS)
        assert np.array_equal(got[:z1 - z0, :y1 - y0, :x1 - x0], full[z0:z1, y0:y1, x0:x1])   # fully inside
        kept += int((got != 0).sum())
    assert kept == 21 * 17 * 13                          # inclusive voxel centres 30..50, 22..38, 14..26
