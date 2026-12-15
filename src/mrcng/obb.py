"""Oriented boxes: which voxels of a level lie inside a rotated box.

A crop (``crop.py``) can only follow the volume's axes, so a tilted box comes
out as its axis-aligned bounding box -- several times the box's volume. An
``Obb`` is the box itself; the server uses it to drop the chunks that miss it
and to zero the voxels outside it in the chunks that straddle its edge.

Not a derivation module: nothing here lands in cache files (CLAUDE.md).

Coordinates are level-0 *voxel index space*: voxel ``i`` is centred on
coordinate ``i`` (OME-Zarr / zarr3 convention). A voxel ``g`` of a level with
factor ``f`` covers level-0 voxels ``g*f .. g*f + f - 1``, so its centre is at
``g*f + (f - 1) / 2`` -- the same offset ``omezarr.build_group_json`` writes.
Axis order is (x, y, z) throughout; arrays are (z, y, x).

The box is ``{ c + H t : |t_i| <= 1 }``: a centre ``c`` and three half-axis
vectors (the columns of ``H``), in voxels. That covers any rotation and any
voxel anisotropy, because the caller folds both into ``H``.

Wire form, one path segment of 12 numbers: ``cx_cy_cz_ux_uy_uz_vx_vy_vz_wx_wy_wz``
(centre, then half-axes u, v, w).
"""
from __future__ import annotations

import enum
import itertools
import math
from dataclasses import dataclass

import numpy as np

_EPS = 1e-9   # boundary tolerance shared by aabb, classify and keep_mask

from mrcng.crop import Crop

# Reject degenerate boxes: a half-axis shorter than this (voxels) is not a box.
MIN_HALF_AXIS = 1e-3
# ...and absurd numbers, so a typo cannot overflow the arithmetic below.
MAX_ABS = 1e7


@dataclass(frozen=True)
class Obb:
    center: tuple[float, float, float]
    # axes[i] is the i-th half-axis vector, (x, y, z).
    axes: tuple[tuple[float, float, float], ...]

    def matrix(self) -> np.ndarray:
        """H: columns are the half-axes."""
        return np.array(self.axes, dtype=np.float64).T


class Overlap(enum.Enum):
    OUTSIDE = "outside"      # no voxel of the region can be in the box
    INSIDE = "inside"        # every voxel of the region is in the box
    STRADDLE = "straddle"    # some may be: read and mask


def parse_obb(text: str) -> Obb:
    """``cx_cy_cz_ux_uy_uz_vx_vy_vz_wx_wy_wz`` -> Obb. ValueError on anything
    else, a non-finite or huge number, or a degenerate (flat or inverted-away) box."""
    parts = text.split("_")
    if len(parts) != 12:
        raise ValueError(f"obb must be 12 numbers (centre + 3 half-axes), got {len(parts)}")
    try:
        nums = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"obb has a non-numeric part: {text!r}") from exc
    if not all(math.isfinite(n) and abs(n) <= MAX_ABS for n in nums):
        raise ValueError("obb numbers must be finite and below 1e7")
    obb = Obb(center=tuple(nums[:3]), axes=(tuple(nums[3:6]), tuple(nums[6:9]), tuple(nums[9:12])))
    if any(np.linalg.norm(a) < MIN_HALF_AXIS for a in obb.axes):
        raise ValueError("obb has a zero-length half-axis")
    h = obb.matrix()
    # Conditioning, not just det != 0: parallel-ish axes make the inverse blow up.
    if abs(np.linalg.det(h)) < 1e-9 * np.prod([np.linalg.norm(a) for a in obb.axes]):
        raise ValueError("obb half-axes are not independent")
    return obb


def format_obb(obb: Obb) -> str:
    """Inverse of parse_obb (to the precision ``repr`` keeps)."""
    nums = list(obb.center) + [v for a in obb.axes for v in a]
    return "_".join(repr(float(n)) for n in nums)


def expand(obb: Obb, slack) -> Obb:
    """The box grown along each of its own axes.

    ``slack`` is a number of voxels (the same for every axis), or a per-volume-axis
    (x, y, z) triple: each box axis then grows by the reach of that slack box
    along its own direction, ``sum_j |u_j| * slack_j``."""
    per_axis = not np.isscalar(slack)
    if (not per_axis and slack <= 0) or (per_axis and max(slack) <= 0):
        return obb
    axes = []
    for a in obb.axes:
        n = float(np.linalg.norm(a))
        if per_axis:
            g = sum(abs(v) / n * s for v, s in zip(a, slack))
        else:
            g = slack
        k = (n + g) / n
        axes.append(tuple(k * v for v in a))
    return Obb(center=obb.center, axes=tuple(axes))


def corners(obb: Obb) -> np.ndarray:
    """The 8 corners, (8, 3)."""
    c = np.array(obb.center)
    h = obb.matrix()
    return np.array([c + h @ np.array(s) for s in itertools.product((-1.0, 1.0), repeat=3)])


def aabb(obb: Obb, size_xyz) -> Crop:
    """Axis-aligned bounding box of the voxels whose centres can lie in the box,
    as a half-open level-0 Crop clamped to the volume. ValueError if it misses
    the volume entirely."""
    pts = corners(obb)
    # Same tolerance as keep_mask/classify: a centre exactly on a face stays in.
    lo = [max(math.ceil(v - _EPS), 0) for v in pts.min(axis=0)]
    hi = [min(math.floor(v + _EPS) + 1, int(n)) for v, n in zip(pts.max(axis=0), size_xyz)]
    if any(l >= h for l, h in zip(lo, hi)):
        raise ValueError(f"box lies outside the volume of size {tuple(size_xyz)}")
    return Crop(lo=tuple(lo), hi=tuple(hi))


def _normalised(obb: Obb, points: np.ndarray) -> np.ndarray:
    """Box coordinates t of points (..., 3): inside iff all |t_i| <= 1."""
    return (points - np.array(obb.center)) @ np.linalg.inv(obb.matrix()).T


def classify(obb: Obb, lo_xyz, hi_xyz) -> Overlap:
    """Overlap of the box with the *set of voxel centres* in the axis-aligned
    region ``[lo, hi]`` (both inclusive, level-0 coordinates). The set is convex
    (its hull is the region), so: separated -> OUTSIDE; all 8 corners inside ->
    INSIDE; otherwise STRADDLE (which can still turn out empty, harmlessly)."""
    lo = np.array(lo_xyz, dtype=np.float64)
    hi = np.array(hi_xyz, dtype=np.float64)
    corner_pts = np.array([[lo[0] if i == 0 else hi[0], lo[1] if j == 0 else hi[1],
                            lo[2] if k == 0 else hi[2]]
                           for i, j, k in itertools.product((0, 1), repeat=3)])
    eps = _EPS
    if np.all(np.abs(_normalised(obb, corner_pts)) <= 1.0 + eps):
        return Overlap.INSIDE

    # Separating-axis test: the 3 region axes, the 3 box axes, and their 9 cross products.
    h = obb.matrix()
    box_axes = [h[:, i] for i in range(3)]
    region_axes = [np.eye(3)[i] for i in range(3)]
    axes = region_axes + box_axes + [np.cross(a, b) for a in region_axes for b in box_axes]
    d = np.array(obb.center) - (lo + hi) / 2
    half_region = (hi - lo) / 2
    for ax in axes:
        n = np.linalg.norm(ax)
        if n < 1e-12:
            continue
        ax = ax / n
        r_region = float(np.sum(half_region * np.abs(ax)))
        r_box = float(sum(abs(h[:, i] @ ax) for i in range(3)))
        if abs(d @ ax) > r_region + r_box + eps:
            return Overlap.OUTSIDE
    return Overlap.STRADDLE


def level_slack(factors) -> float:
    """Voxels to grow the box by at a level: a coarse voxel covers ``f`` level-0
    voxels, so keep it when its *centre* is within half that of the box. Level 0
    samples are points: no slack."""
    f = max(factors)
    return 0.0 if f <= 1 else f / 2.0


def level_slack_xyz(factors) -> tuple:
    """Per-volume-axis version of ``level_slack``: an axis that is not downsampled
    (e.g. z of an image stack) gets no slack."""
    return tuple(0.0 if f <= 1 else f / 2.0 for f in factors)


def region_extent(origin_xyz, count_xyz, factors):
    """(lo, hi) level-0 coordinates of the first and last voxel centres of a
    block of ``count`` voxels starting at level voxel ``origin``."""
    lo = [o * f + (f - 1) / 2.0 for o, f in zip(origin_xyz, factors)]
    hi = [(o + n - 1) * f + (f - 1) / 2.0 for o, n, f in zip(origin_xyz, count_xyz, factors)]
    return lo, hi


def keep_mask(obb: Obb, origin_xyz, shape_zyx, factors) -> np.ndarray:
    """Boolean (z, y, x) array: which voxels of a block are in the box.

    ``origin_xyz`` is the level-voxel index of the block's first voxel,
    ``shape_zyx`` its extent. ``obb`` must already be expanded for the level
    (``expand(obb, level_slack_xyz(factors))``)."""
    nz, ny, nx = shape_zyx
    f = factors
    px = ((origin_xyz[0] + np.arange(nx)) * f[0] + (f[0] - 1) / 2.0 - obb.center[0])[None, None, :]
    py = ((origin_xyz[1] + np.arange(ny)) * f[1] + (f[1] - 1) / 2.0 - obb.center[1])[None, :, None]
    pz = ((origin_xyz[2] + np.arange(nz)) * f[2] + (f[2] - 1) / 2.0 - obb.center[2])[:, None, None]
    inv = np.linalg.inv(obb.matrix())
    inside = np.ones((nz, ny, nx), dtype=bool)
    for i in range(3):
        t = inv[i, 0] * px + inv[i, 1] * py + inv[i, 2] * pz
        inside &= np.abs(t) <= 1.0 + _EPS
    return inside
