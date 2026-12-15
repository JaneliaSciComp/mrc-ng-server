import itertools
import math

import numpy as np
import pytest

from mrcng import obb as obbmod
from mrcng.crop import Crop
from mrcng.obb import Obb, Overlap


def rot(ax_deg=0.0, ay_deg=0.0, az_deg=0.0):
    ax, ay, az = (math.radians(d) for d in (ax_deg, ay_deg, az_deg))
    rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    return rz @ ry @ rx


def make(center, half, r=None, aniso=(1.0, 1.0, 1.0)):
    """Obb from a rotation, half extents (in box units) and per-axis voxel anisotropy."""
    r = np.eye(3) if r is None else r
    h = np.diag(aniso) @ r @ np.diag(half)       # columns: half-axes in voxels
    return Obb(center=tuple(map(float, center)), axes=tuple(tuple(map(float, h[:, i])) for i in range(3)))


def brute_inside(obb, pts):
    """Independent reference: solve H t = p - c per point, inside iff |t|_inf <= 1."""
    h = obb.matrix()
    t = np.linalg.solve(h, (pts - np.array(obb.center)).T).T
    return np.all(np.abs(t) <= 1.0 + 1e-9, axis=1)


# --- parsing -----------------------------------------------------------------

def test_format_parse_round_trip():
    o = make((10.5, -3.25, 7), (4, 3, 2), rot(10, 20, 30))
    assert obbmod.parse_obb(obbmod.format_obb(o)) == o


GOOD = "10_20_30_5_0_0_0_4_0_0_0_3"


def test_parse_accepts_plain_numbers_and_negatives_and_exponents():
    o = obbmod.parse_obb("1.5_-2_3e1_5_0_0_0_4_0_0_0_3")
    assert o.center == (1.5, -2.0, 30.0) and o.axes[0] == (5.0, 0.0, 0.0)


@pytest.mark.parametrize("bad", [
    "", "1_2_3", GOOD + "_1", "a_b_c_d_e_f_g_h_i_j_k_l",
    "nan_20_30_5_0_0_0_4_0_0_0_3", "inf_20_30_5_0_0_0_4_0_0_0_3", "1e9_20_30_5_0_0_0_4_0_0_0_3",
    "10_20_30_0_0_0_0_4_0_0_0_3",                    # zero-length axis
    "10_20_30_5_0_0_10_0_0_0_0_3",                   # parallel axes
    "10_20_30_5_0_0_0_4_0_5_4_0",                    # coplanar axes
    "10_20_30_5_0_0_0_4_0_0_0_0",
])
def test_parse_rejects_malformed_and_degenerate(bad):
    with pytest.raises(ValueError):
        obbmod.parse_obb(bad)


# --- aabb --------------------------------------------------------------------

def test_aabb_of_an_axis_aligned_box_is_the_voxels_whose_centres_are_inside():
    o = make((10, 10, 10), (3.4, 2, 1))                  # x 6.6..13.4 -> voxels 7..13
    assert obbmod.aabb(o, (100, 100, 100)) == Crop((7, 8, 9), (14, 13, 12))


@pytest.mark.parametrize("seed", range(8))
def test_aabb_contains_every_voxel_centre_inside_the_box(seed):
    rng = np.random.default_rng(seed)
    o = make(rng.uniform(30, 50, 3), rng.uniform(4, 12, 3), rot(*rng.uniform(0, 360, 3)))
    box = obbmod.aabb(o, (80, 80, 80))
    pts = np.array(list(itertools.product(range(80), repeat=3)), dtype=float)
    inside = pts[brute_inside(o, pts)]
    assert len(inside) > 0
    for p in inside:
        assert all(box.lo[i] <= p[i] < box.hi[i] for i in range(3))
    # and it is exactly the box's continuous extent rounded to voxel centres. (Not tight to
    # the voxels themselves: a rotated box's extreme corner is a point, so the nearest
    # voxel centre inside it can be a voxel or two in.)
    corners = obbmod.corners(o)
    for axis in range(3):
        assert box.lo[axis] == math.ceil(corners[:, axis].min())
        assert box.hi[axis] == math.floor(corners[:, axis].max()) + 1
        assert box.lo[axis] <= inside[:, axis].min() <= box.lo[axis] + 3
        assert box.hi[axis] - 1 - 3 <= inside[:, axis].max() <= box.hi[axis] - 1


def test_aabb_is_clamped_and_rejects_boxes_outside():
    assert obbmod.aabb(make((0, 0, 0), (10, 10, 10)), (50, 50, 50)) == Crop((0, 0, 0), (11, 11, 11))
    assert obbmod.aabb(make((45, 45, 45), (10, 10, 10)), (50, 50, 50)) == Crop((35, 35, 35), (50, 50, 50))
    with pytest.raises(ValueError):
        obbmod.aabb(make((200, 5, 5), (3, 3, 3)), (50, 50, 50))
    with pytest.raises(ValueError):
        obbmod.aabb(make((-20, 5, 5), (3, 3, 3)), (50, 50, 50))


# --- expand / slack ------------------------------------------------------------

def test_expand_grows_each_axis_by_slack():
    o = make((0, 0, 0), (4, 3, 2), rot(10, 20, 30))
    e = obbmod.expand(o, 1.5)
    for a, b in zip(o.axes, e.axes):
        assert np.linalg.norm(b) == pytest.approx(np.linalg.norm(a) + 1.5)
        assert np.cross(a, b) == pytest.approx([0, 0, 0], abs=1e-9)      # same direction
    assert obbmod.expand(o, 0) is o and e.center == o.center


def test_level_slack():
    assert obbmod.level_slack((1, 1, 1)) == 0
    assert obbmod.level_slack((2, 2, 2)) == 1.0
    assert obbmod.level_slack((4, 4, 2)) == 2.0
    assert obbmod.level_slack((4, 4, 1)) == 2.0


# --- keep_mask ----------------------------------------------------------------

@pytest.mark.parametrize("factors", [(1, 1, 1), (2, 2, 2), (4, 4, 2), (4, 4, 1)])
@pytest.mark.parametrize("aniso", [(1, 1, 1), (1.0, 1.0, 3.0)])
def test_keep_mask_matches_the_voxel_centre_definition(factors, aniso):
    o = make((40, 33, 21), (9, 6, 4), rot(25, 40, 70), aniso=aniso)
    eo = obbmod.expand(o, obbmod.level_slack(factors))
    origin, shape_zyx = (34 // factors[0], 26 // factors[1], 14 // factors[2]), (9, 11, 13)
    got = obbmod.keep_mask(eo, origin, shape_zyx, factors)
    assert got.shape == shape_zyx
    zz, yy, xx = np.meshgrid(np.arange(shape_zyx[0]), np.arange(shape_zyx[1]), np.arange(shape_zyx[2]), indexing="ij")
    pts = np.stack([
        (origin[0] + xx) * factors[0] + (factors[0] - 1) / 2,
        (origin[1] + yy) * factors[1] + (factors[1] - 1) / 2,
        (origin[2] + zz) * factors[2] + (factors[2] - 1) / 2,
    ], axis=-1).reshape(-1, 3)
    want = brute_inside(eo, pts).reshape(shape_zyx)
    assert np.array_equal(got, want)
    assert 0 < got.sum() < got.size                                  # the block really straddles the box


def test_keep_mask_axis_order_is_zyx_with_x_fastest():
    o = make((5, 0, 0), (2.5, 0.4, 0.4))                         # a bar along x: x 2.5..7.5
    m = obbmod.keep_mask(o, (0, 0, 0), (1, 1, 10), (1, 1, 1))
    assert m.shape == (1, 1, 10)
    assert list(np.nonzero(m[0, 0])[0]) == [3, 4, 5, 6, 7]


# --- classify ------------------------------------------------------------------

def test_classify_agrees_with_enumerating_the_voxels():
    seen = {Overlap.OUTSIDE: 0, Overlap.INSIDE: 0, Overlap.STRADDLE: 0}
    for seed in range(6):
        rng = np.random.default_rng(100 + seed)
        o = make(rng.uniform(15, 25, 3), rng.uniform(5, 10, 3), rot(*rng.uniform(0, 360, 3)))
        for _ in range(250):
            lo = np.round(np.array(o.center) + rng.uniform(-16, 16, 3)).astype(int)
            n = rng.integers(1, 7, 3)
            hi = lo + n - 1
            pts = np.array(list(itertools.product(*[range(lo[i], hi[i] + 1) for i in range(3)])), dtype=float)
            inside = brute_inside(o, pts)
            verdict = obbmod.classify(o, lo.astype(float), hi.astype(float))
            seen[verdict] += 1
            if inside.all():
                assert verdict is Overlap.INSIDE
            elif inside.any():
                assert verdict is Overlap.STRADDLE
            else:
                assert verdict in (Overlap.OUTSIDE, Overlap.STRADDLE)   # hull may overlap with no centre inside
            if verdict is Overlap.OUTSIDE:
                assert not inside.any()
            if verdict is Overlap.INSIDE:
                assert inside.all()
    assert all(v > 20 for v in seen.values()), seen                     # every outcome was exercised


def test_classify_calls_a_box_far_from_a_region_outside_and_a_region_inside_a_box_inside():
    o = make((50, 50, 50), (20, 20, 20), rot(0, 0, 45))
    assert obbmod.classify(o, (0, 0, 0), (5, 5, 5)) is Overlap.OUTSIDE
    assert obbmod.classify(o, (48, 48, 48), (52, 52, 52)) is Overlap.INSIDE
    assert obbmod.classify(o, (30, 30, 30), (70, 70, 70)) is Overlap.STRADDLE


def test_classify_culls_the_empty_corner_of_a_rotated_boxs_bounding_box():
    # A 45-degree square (half 20) has its bounding box's corner empty: (72..78, 72..78) is 31 voxels
    # from the centre along the box's own axis, past its half-length of 20.
    o = make((50, 50, 50), (20, 20, 4), rot(0, 0, 45))
    assert obbmod.classify(o, (72, 72, 48), (78, 78, 52)) is Overlap.OUTSIDE
    # The same corner of the bounding box but nearer in: (64..70) reaches the box edge.
    assert obbmod.classify(o, (64, 64, 48), (70, 70, 52)) is Overlap.STRADDLE


def test_region_extent_uses_voxel_centres():
    assert obbmod.region_extent((0, 0, 0), (4, 4, 4), (1, 1, 1)) == ([0, 0, 0], [3, 3, 3])
    lo, hi = obbmod.region_extent((2, 0, 1), (3, 2, 1), (2, 2, 1))
    assert lo == [4.5, 0.5, 1.0] and hi == [8.5, 2.5, 1.0]


def test_expand_per_axis_slack_skips_undownsampled_axis():
    o = obbmod.Obb(center=(10, 10, 10), axes=((4, 0, 0), (0, 4, 0), (0, 0, 4)))
    e = obbmod.expand(o, obbmod.level_slack_xyz((4, 4, 1)))
    assert e.axes[0] == (6.0, 0.0, 0.0) and e.axes[2] == (0.0, 0.0, 4.0)
