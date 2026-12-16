# Design: cropped OME-Zarr views (axis-aligned and oriented box)

## Goal

Let a client load only the part of a volume it needs — in practice, the
neighbourhood of a bounding-box annotation — without the server storing or
computing anything new. Two routes over the existing OME-Zarr cache:

- `/omezarr-crop/{x0}_{x1}_{y0}_{y1}_{z0}_{z1}/<relpath>`: the store cropped to an
  axis-aligned box.
- `/omezarr-obb/{cx}_{cy}_{cz}_{ux}_{uy}_{uz}_{vx}_{vy}_{vz}_{wx}_{wy}_{wz}/<relpath>`:
  the store restricted to a rotated box.

The motivating case is the AI-CryoET portal's Annotate view. Its boxes are
axis-aligned only in their own frame: the layer's `source.transform` carries a
rotation (determinant 1, measured on three real boxes), so the box is tilted in
the volume and its bounding box is 2.7–4.0× its volume.

## Decisions already made

- **Request-time views, no new cache.** The server's core rule is that it serves
  what a build wrote and derives nothing on the request path. A crop respects it
  for the cached levels by *remapping chunk indices* onto existing files. This is
  not a derivation (no `DERIVATION_VERSION` bump, no rebuild).
- **The box is in the URL path, not a query string.** Neuroglancer appends
  `/zarr.json` and chunk keys to the source URL; a query string would not survive.
- **Cropped arrays keep physical coordinates.** Each level's shape shrinks to its
  window and its `translation` is shifted by the window origin, so a voxel sits
  where it does in the full volume and saved annotations need no change.
- **Level 0 is exact; cached levels are chunk-aligned.** Level 0 is read live from
  the MRC, so its window can start on any voxel. Cached levels are static files
  with a fixed chunk grid, so their window is widened to whole chunks to stay a
  pure file remap. Measured on a real box, chunk-aligning level 0 too served ~6× the
  box's volume; exact level 0 brought the window to ~3× (the bounding box).
- **An oriented box is a pose, not a bounding box.** `centre + three half-axis
  vectors` (the columns of H) in level-0 voxel index space. Rotation, units and
  voxel anisotropy are folded in by the caller, so the server needs no notion of
  any of them. The server derives the bounding-box window itself, so the two can
  never disagree.
- **Mask at every level, on a copy.** Chunks that miss the box are 404; chunks that
  straddle its edge are read, zeroed outside the box, and served; chunks wholly
  inside pass through untouched (keeping the cached fast path and `immutable`
  headers). Cached chunk files are never modified. This does add compute to the
  request path for edge chunks, which is a deliberate, narrow exception to "derive
  nothing": it is a mask, not a downsample, and the served bytes are a function of
  the cache entry and the URL.
- **Fill value 0.** It is Zarr's `fill_value` and what edge padding already uses.
  In the portal's min-intensity projection, a high fill hides nothing but a low
  fill would dominate; tomogram values sit on both sides of zero, so zero is
  neutral there. It renders mid-grey in a slice, which is the cost.
- **Not access control.** The box is whatever the URL says. Real restriction would
  need the server to look the box up itself (by annotation id or a signed URL).

## 1. Coordinates

Level-0 voxel index space, (x, y, z). Voxel `i` is centred on coordinate `i`
(OME-Zarr / zarr3). A voxel `g` of a level with per-axis factor `f` covers
level-0 voxels `g*f … g*f + f − 1`, centred at `g*f + (f − 1)/2` — the offset
`omezarr.build_group_json` writes as the level's translation. Arrays are
(z, y, x) on the wire; every tuple in `crop.py` / `obb.py` is (x, y, z).

## 2. Windows (`crop.py`)

`level_window(crop, factors, chunk_size, level_size, exact)`: the box touches level
voxels `[lo // f, ceil(hi / f))`, clipped to the level.

- `exact` (level 0): that range is the window; `aligned = False`.
- otherwise: widened to whole chunks; `origin` is a multiple of the chunk size and
  `shape` is clipped to the level, `aligned = True`.

Crop chunk `k` of an aligned window is source chunk `k + origin // chunk_size`
(`to_source_chunk`). For an unaligned window it covers `origin + k * chunk_size`,
clipped to the window (`window_chunk_region`) and read from the MRC. Fewer than
`chunk_size` voxels on a window's last chunk are zero-padded, as the plain route
pads edge chunks.

Metadata is generated, not read from the cache: the group document starts from
`omezarr.build_group_json` and adds `origin * f * voxel_nm` to each level's
translation (appended at level 0, added to the existing one above it); each array
document is `omezarr.build_array_json` with the window's shape. A crop covering
the whole volume therefore reproduces the cached documents exactly (tested).

## 3. Oriented boxes (`obb.py`)

The box is `{ c + H t : |t_i| ≤ 1 }`.

- `aabb(obb, size)`: the bounding box of the voxel centres that can lie in it
  (`ceil(min corner)` to `floor(max corner) + 1`), clamped; `ValueError` if it
  misses the volume. This is the window for every route that takes a pose.
- `level_slack(factors)`: `0` at level 0, else `max(f) / 2`. The box is grown by
  this many voxels along its own axes for that level, so a coarse voxel that
  overlaps the box by its edge is kept. Culling and masking use the same grown box.
- `classify(obb, lo, hi)`: for the voxel centres in an axis-aligned region
  (inclusive). Eight corners inside → `INSIDE` (convex, so this is exact);
  separating-axis test (3 + 3 + 9 axes) separated → `OUTSIDE`; else `STRADDLE`
  (which may hold no centre, harmlessly).
- `keep_mask(obb, origin, shape_zyx, factors)`: per-voxel `|H⁻¹ (p − c)|∞ ≤ 1`,
  vectorised by broadcasting; zeros are written to a copy.

`parse_obb` rejects the wrong count, non-numeric or non-finite parts, anything
beyond `1e7`, a zero-length half-axis, and half-axes that are not independent.

## 4. Serving (`server/app.py`)

`/omezarr-crop/` and `/omezarr-obb/` share one dispatcher with `/omezarr/`; path
validation (traversal, missing file, v2 probes) is identical.

| Request | Status |
|---|---|
| malformed, empty or degenerate box | 400 |
| box wholly outside the volume | 404 |
| level beyond the cache, or no valid cache above level 0 | 404 |
| chunk outside the window | 404 |
| (oriented) chunk that does not touch the box | 404 |

Headers: level 0 stays `no-cache` with the source ETag. Cached chunks that pass
through keep the `immutable` headers. Masked chunks are `no-cache` with an ETag of
`<fingerprint or source etag>-m<digest of the box>`. Metadata ETags carry the crop.

## 5. Non-goals

- Access control (above).
- Re-chunking or resampling into the box's frame: interpolation on the request
  path, and annotations would no longer be in the volume's frame.
- Masking by writing to the cache, or caching masked chunks.
- A `precomputed` equivalent. The portal uses zarr3 only.
- Exact trimming of cached levels: they are static files; their slack is at most
  one chunk and they hold little data.

## 6. Testing

Every check compares against ground truth built without the code under test.

- `tests/test_crop.py`: window arithmetic, and a round trip against a **real built
  cache**: each in-box voxel at each cached level, followed through the window to
  the chunk file the server would serve, equals the voxel at the same global index
  in the uncropped level.
- `tests/test_crop_metadata.py`: whole-volume crop equals the cached documents
  byte for byte; physical position is preserved through the generated translations,
  using anisotropic voxels so an axis mix-up changes the numbers.
- `tests/test_server_crop.py`: over HTTP, every crop chunk equals the window slice
  of the plain store, including on a volume where every cached level's window starts
  past chunk 0.
- `tests/test_obb.py`: `aabb`, `keep_mask` and `classify` against brute-force
  enumeration of voxel centres, including anisotropy and coarse levels.
- `tests/test_server_obb.py`: every chunk at every level is either 404 (and then
  holds no box voxel) or equals the plain store's window slice zeroed by a
  per-voxel loop written in the test from the definition; all of pass-through,
  masked and culled must occur.

The portal-side pose (`bbox_obb` in `ai-cryoet-portal`) is tested against three real
boxes.

## 7. Rollout

1. Release `mrc-ng-server` (no cache rebuild; the new routes are additive and the
   plain `/omezarr` behaviour is unchanged).
2. Bump the portal's `mrc-ng-server` image tag (the server is versioned
   separately; see the portal's `deploy/DEPLOYMENT.md`).
3. Wire the portal's Annotate launch to the new route: `bbox_obb` →
   `/omezarr-obb/…` in the image `source_url`, view centred on the box. Until then
   the portal is unchanged. Saved annotation files embed their full-volume source
   URLs and keep opening the full volume.
