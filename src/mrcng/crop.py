"""Crop windows over the OME-Zarr pyramid: pure arithmetic, no I/O.

A crop is a box in level-0 voxel coordinates. Each level is cropped to the
chunks that intersect the box, so a crop chunk is just a source chunk with an
index offset -- cached levels need no recomputation and no new files.

Not a derivation module: nothing here lands in cache files, so changing it
does not need a fingerprint.DERIVATION_VERSION bump (see CLAUDE.md). The
window arithmetic must agree with how the cache is laid out, though --
``omezarr.chunk_region`` and ``precomputed.plan_scales`` -- which the round-trip
tests pin against a real built cache.

Axis order: every tuple here is (x, y, z), like ``hdr``/``ScaleLevel``; the
wire order (z, y, x) is the caller's business.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from mrcng import omezarr
from mrcng.precomputed import ScaleLevel

_CROP_RE = re.compile(r"^(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)$")


@dataclass(frozen=True)
class Crop:
    """Half-open box [lo, hi) in level-0 voxels, (x, y, z)."""
    lo: tuple[int, int, int]
    hi: tuple[int, int, int]


@dataclass(frozen=True)
class Window:
    """One level's crop: the region of the level that is served.

    ``origin`` is the level-voxel index of the window's first voxel and
    ``shape`` its size, both (x, y, z). Two kinds:

    * ``aligned`` (levels read from the cache): ``origin`` is a multiple of the
      chunk size and ``shape`` is clipped to the level, so crop chunk ``k`` is
      exactly source chunk ``k + origin // chunk_size`` -- a file remap.
    * not aligned (level 0, read live): ``origin`` is the box's own first voxel,
      so nothing beyond the box is served. Crop chunk ``k`` covers
      ``origin + k * chunk_size`` and is read from the MRC like any region.
    """
    origin: tuple[int, int, int]
    shape: tuple[int, int, int]
    aligned: bool = True


def parse_crop(text: str) -> Crop:
    """``x0_x1_y0_y1_z0_z1`` -> Crop. ValueError on anything else, or on an
    empty axis (x1 <= x0, ...)."""
    m = _CROP_RE.match(text)
    if m is None:
        raise ValueError(f"crop must be x0_x1_y0_y1_z0_z1 (non-negative integers), got {text!r}")
    x0, x1, y0, y1, z0, z1 = (int(g) for g in m.groups())
    if x1 <= x0 or y1 <= y0 or z1 <= z0:
        raise ValueError(f"crop is empty: {text!r}")
    return Crop(lo=(x0, y0, z0), hi=(x1, y1, z1))


def format_crop(crop: Crop) -> str:
    """Inverse of parse_crop: ``x0_x1_y0_y1_z0_z1``."""
    return "_".join(f"{crop.lo[a]}_{crop.hi[a]}" for a in range(3))


def clamp(crop: Crop, size_xyz) -> Crop:
    """Clip to the level-0 volume. ValueError if nothing of the box is inside."""
    hi = tuple(min(h, s) for h, s in zip(crop.hi, size_xyz))
    if any(l >= h for l, h in zip(crop.lo, hi)):
        raise ValueError(f"crop {crop} is outside the volume of size {tuple(size_xyz)}")
    return Crop(lo=crop.lo, hi=hi)


def level_window(crop: Crop, factors, chunk_size, level_size, exact: bool = False) -> Window:
    """The window of one level covering ``crop``.

    ``crop`` must already be clamped to level 0. ``factors`` is the level's
    per-axis downsample factor (z is 1 throughout for an image stack),
    ``level_size`` its full size. Level voxel ``g`` covers level-0 voxels
    ``[g*f, (g+1)*f)``, so the box touches level voxels
    ``[lo//f, ceil(hi/f))``. ``exact`` stops there -- the window starts at the
    box's first voxel (level 0, which is read live). Otherwise it is widened to
    whole chunks so each crop chunk is a cached chunk file.
    """
    origin, shape = [], []
    for lo, hi, f, c, n in zip(crop.lo, crop.hi, factors, chunk_size, level_size):
        first = lo // f
        last = min(-(-hi // f), n)          # exclusive, ceil(hi / f)
        if exact:
            origin.append(first)
            shape.append(last - first)
        else:
            o = first // c
            e = -(-last // c)               # exclusive chunk index
            origin.append(o * c)
            shape.append(min(e * c, n) - o * c)
    return Window(origin=tuple(origin), shape=tuple(shape), aligned=not exact)


def window_chunk_counts(window: Window, chunk_size) -> tuple[int, int, int]:
    """Chunks per axis in the window's grid, (x, y, z)."""
    return tuple(-(-s // c) for s, c in zip(window.shape, chunk_size))


def window_origin_voxels(window: Window, chunk_size=None) -> tuple[int, int, int]:
    """Level-voxel index of the window's first voxel, (x, y, z)."""
    return window.origin


def window_translation_nm(window: Window, chunk_size, factors, voxel_nm_xyz) -> tuple[float, float, float]:
    """Physical offset of the window's first voxel from the level's origin, nm,
    (x, y, z). Adds to the level's own centring translation so a cropped array
    sits at the coordinates it has in the uncropped one."""
    return tuple(o * f * v for o, f, v in zip(window.origin, factors, voxel_nm_xyz))


def to_source_chunk(k_xyz, window: Window, chunk_size) -> tuple[int, int, int]:
    """Crop chunk index (x, y, z) -> source chunk index, for an aligned window.
    ValueError when the index is outside the window's chunk grid, or the window
    is not chunk-aligned (read it with ``window_chunk_region`` instead)."""
    if not window.aligned:
        raise ValueError("window is not chunk-aligned: no source chunk to remap to")
    counts = window_chunk_counts(window, chunk_size)
    if any(k < 0 or k >= n for k, n in zip(k_xyz, counts)):
        raise ValueError(f"chunk index {tuple(k_xyz)} outside window grid {counts}")
    return tuple(k + o // c for k, o, c in zip(k_xyz, window.origin, chunk_size))


def window_chunk_region(window: Window, k_xyz, chunk_size):
    """Level-voxel region ``(x0, x1, y0, y1, z0, z1)`` of crop chunk ``k``,
    clipped to the window (so never past the box, or the level). ValueError when
    the index is outside the window's chunk grid."""
    counts = window_chunk_counts(window, chunk_size)
    if any(k < 0 or k >= n for k, n in zip(k_xyz, counts)):
        raise ValueError(f"chunk index {tuple(k_xyz)} outside window grid {counts}")
    out = []
    for k, o, s, c in zip(k_xyz, window.origin, window.shape, chunk_size):
        lo = o + k * c
        out += [lo, min(lo + c, o + s)]
    return tuple(out)


# --- metadata ---------------------------------------------------------------
#
# Cropped zarr.json documents are generated, never read from the cache: the
# cached ones describe the whole volume. They start from the same builders the
# cache build uses (omezarr.build_group_json / build_array_json), so a crop that
# covers the whole volume reproduces the cached documents exactly.


def scales_from_fingerprint(fp: dict | None, size0_xyz) -> list[ScaleLevel]:
    """Level 0 plus the cached levels, as ``plan_scales`` returned them at build
    time. ``fp["scales"]`` lists levels 1 and up (level 0 is read live, never
    on disk), keyed by factor and in level order. ``fp=None`` (no valid cache)
    is level 0 alone."""
    levels = [ScaleLevel(key="1_1_1", size=tuple(size0_xyz), factors=(1, 1, 1))]
    for key, size in (fp or {}).get("scales", {}).items():
        levels.append(ScaleLevel(key=key, size=tuple(size), factors=tuple(int(f) for f in key.split("_"))))
    return levels


def windows(crop: Crop, scales: list[ScaleLevel], chunk_size, exact_level0: bool = True) -> list[Window]:
    """One Window per level. ``crop`` is clamped to level 0 first (idempotent).
    Level 0 is read live, so by default its window is the box itself; the
    cached levels are chunk-aligned."""
    crop = clamp(crop, scales[0].size)
    return [
        level_window(crop, lvl.factors, chunk_size, lvl.size, exact=(exact_level0 and i == 0))
        for i, lvl in enumerate(scales)
    ]


def cropped_group_json(hdr, scales: list[ScaleLevel], chunk_size, crop: Crop, name: str) -> dict:
    """The group ``zarr.json`` for a crop: the uncropped group with each level's
    translation shifted by its window origin, so every voxel keeps the physical
    position it has in the uncropped array. Axes are (z, y, x) here, as in OME."""
    doc = omezarr.build_group_json(hdr, scales, name)
    base_nm = [a / 10.0 for a in hdr.voxel_size_angstrom]      # (x, y, z)
    datasets = doc["attributes"]["ome"]["multiscales"][0]["datasets"]
    for dataset, lvl, win in zip(datasets, scales, windows(crop, scales, chunk_size)):
        shift_xyz = window_translation_nm(win, chunk_size, lvl.factors, base_nm)
        if not any(shift_xyz):
            continue                                            # leaves the document untouched
        shift_zyx = list(reversed(shift_xyz))
        transforms = dataset["coordinateTransformations"]
        existing = next((t for t in transforms if t["type"] == "translation"), None)
        if existing is None:
            transforms.append({"type": "translation", "translation": shift_zyx})
        else:
            existing["translation"] = [e + s for e, s in zip(existing["translation"], shift_zyx)]
    return doc


def cropped_array_json(hdr, scales: list[ScaleLevel], level: int, chunk_size, crop: Crop) -> dict:
    """One level's array ``zarr.json`` for a crop: the window's shape, the same
    chunking, dtype and codecs as the uncropped array. IndexError for a level the
    cache does not have."""
    if not 0 <= level < len(scales):
        raise IndexError(f"level {level} not in 0..{len(scales) - 1}")
    win = windows(crop, scales, chunk_size)[level]
    return omezarr.build_array_json(win.shape, chunk_size, hdr.served_dtype)
