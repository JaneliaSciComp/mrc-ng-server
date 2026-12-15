"""FastAPI service speaking the Neuroglancer precomputed protocol.

Scale 0 is always read directly from the MRC. Scales 1..N are served from
the cache only when a fingerprint validates -- otherwise info advertises a
single scale and chunk requests above scale 0 404, never computing anything
on the request path.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from mrcng import crop as cropmod, obb as obbmod, omezarr
from mrcng.fingerprint import Params, Validity
from mrcng.mrcheader import MrcFormatError
from mrcng.paths import resolve_source, PathNotAllowed, dataset_id, cache_dir_for
from mrcng.precomputed import (
    plan_scales, build_info, parse_chunk_name, clip_chunk_to_scale, encode_chunk, ScaleLevel,
)
from mrcng.reader import read_chunk, choose_strategy, ChunkOutOfBounds, UnexpectedEOF
from mrcng.server.browse import create_browse_router
from mrcng.server.config import parse_globs
from mrcng.server.fdcache import FdCache

MRCNG_VERSION = version("mrc-ng-server")

_SCALE_KEY_RE = re.compile(r"^\d+_\d+_\d+$")
_CHUNK_RE = re.compile(r"^\d+-\d+_\d+-\d+_\d+-\d+$")
_INT_RE = re.compile(r"^\d+$")

_access_logger = logging.getLogger("mrcng.access")
_logger = logging.getLogger("mrcng.server")


def _source_etag(hdr) -> str:
    # Scale-0 content is a pure function of the source file's identity, which
    # is exactly what the fd cache already keys on -- reuse it here.
    return f'"{hdr.mtime_ns:x}-{hdr.file_size:x}"'


def _fingerprint_etag(fp: dict) -> str:
    return f'"{fp["source_header_sha256"][:16]}-{fp["derivation_version"]}"'


def _valid_fp(handle, cache_dir: Path, params: Params, fmt: str) -> dict | None:
    """The fingerprint if this entry is VALID *and* the build wrote layout `fmt`,
    else None. Every cache read in the server goes through here, so a format the
    build did not write is indistinguishable from no cache at all."""
    validity, fp = handle.validity_for(cache_dir, params)
    if validity != Validity.VALID or fp is None or fmt not in fp.get("formats", ()):
        return None
    return fp


def _header_error_response(e: MrcFormatError) -> Response:
    # A data problem an operator needs to see, per spec sec 9 -- name the
    # exception type and its message rather than returning a bare 500.
    return Response(
        content=json.dumps({"error": type(e).__name__, "detail": str(e)}),
        media_type="application/json",
        status_code=422,
    )


def _current_params(settings, hdr) -> Params:
    return Params(
        chunk_size=tuple(settings.chunk_size), downsample="mean",
        min_axis_size=32, max_levels=6, dtype=hdr.served_dtype.name, encoding="raw",
    )


def _cache_dir_for(settings, relpath: str) -> Path:
    return cache_dir_for(settings.cache_root, dataset_id(relpath))


def _log_access(relpath: str, scale_key: str, chunk: str, cache_hit: bool, start: float,
                crop: "cropmod.Crop | None" = None, obb=None) -> None:
    entry = {
        "relpath": relpath, "scale_key": scale_key, "chunk": chunk,
        "cache_hit": cache_hit, "duration_ms": round((time.monotonic() - start) * 1000, 2),
    }
    if crop is not None:
        entry["crop"] = cropmod.format_crop(crop)
    if obb is not None:
        entry["obb"] = obbmod.format_obb(obb)
    _access_logger.info(json.dumps(entry))


def get_app() -> FastAPI:
    """uvicorn factory entry point: `uvicorn mrcng.server.app:get_app --factory`.
    Reads Settings from the MRCNG_* environment at call time (not import
    time), so importing this module for tests never requires source_root/
    cache_root to be set."""
    from mrcng.server.config import Settings
    return create_app(Settings())


def create_app(settings) -> FastAPI:
    fd_cache = FdCache(max_size=settings.fd_cache_size, assume_mode0=settings.assume_mode0,
                       stack_globs=parse_globs(settings.stack_globs),
                       volume_globs=parse_globs(settings.volume_globs),
                       source_root=settings.source_root)
    semaphore = asyncio.Semaphore(settings.max_concurrent_reads)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        fd_cache.close_all()

    app = FastAPI(lifespan=lifespan)
    app.state.fd_cache = fd_cache
    if settings.cors_origins == "*":
        origins = ["*"]
    else:
        origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET"],
        allow_headers=["*"],
    )
    app.include_router(create_browse_router(settings))

    @app.get("/healthz")
    def healthz():
        return {
            "status": "ok",
            "version": MRCNG_VERSION,
            "source_root": str(settings.source_root),
            "cache_root": str(settings.cache_root),
        }

    @app.get("/data/{full_path:path}")          # legacy alias, kept for saved links
    @app.get("/precomputed/{full_path:path}")
    async def dispatch(full_path: str):
        segments = full_path.split("/")

        if segments[-1] == "info":
            relpath = "/".join(segments[:-1])
            return await _serve_info(settings, fd_cache, relpath)

        if len(segments) >= 2 and _SCALE_KEY_RE.match(segments[-2]) and _CHUNK_RE.match(segments[-1]):
            relpath = "/".join(segments[:-2])
            return await _serve_chunk(settings, fd_cache, semaphore, relpath, segments[-2], segments[-1])

        return Response(status_code=404)

    @app.get("/omezarr/{full_path:path}")
    async def dispatch_omezarr(full_path: str):
        return await _dispatch_omezarr(full_path, None)

    # The same store, cropped to a box (level-0 voxels, x0_x1_y0_y1_z0_z1): the
    # arrays shrink to the chunks that intersect it and keep their physical
    # coordinates. A loading limit, not access control: the box is whatever the
    # URL says. See mrcng/crop.py.
    @app.get("/omezarr-crop/{crop}/{full_path:path}")
    async def dispatch_omezarr_crop(crop: str, full_path: str):
        try:
            box = cropmod.parse_crop(crop)
        except ValueError:
            return Response(status_code=400)
        return await _dispatch_omezarr(full_path, box)

    # The same, restricted to a rotated box: the served window is the box's
    # bounding box, chunks that miss the box are 404, and voxels outside it in
    # the chunks that straddle its edge are zero. A loading limit, not access
    # control (the box is whatever the URL says). See mrcng/obb.py.
    @app.get("/omezarr-obb/{spec}/{full_path:path}")
    async def dispatch_omezarr_obb(spec: str, full_path: str):
        try:
            box = obbmod.parse_obb(spec)
        except ValueError:
            return Response(status_code=400)
        return await _dispatch_omezarr(full_path, box)

    async def _dispatch_omezarr(full_path: str, crop):
        seg = full_path.split("/")

        # <relpath>/<level>/c/<kz>/<ky>/<kx> -- unambiguous: relpath must be a
        # file, and a file has no children.
        if (len(seg) >= 6 and seg[-4] == "c"
                and all(_INT_RE.match(s) for s in (seg[-5], seg[-3], seg[-2], seg[-1]))):
            return await _serve_zarr_chunk(
                settings, fd_cache, semaphore, "/".join(seg[:-5]),
                int(seg[-5]), int(seg[-3]), int(seg[-2]), int(seg[-1]), crop,
            )

        if seg[-1] == "zarr.json":
            # "a/b/1/zarr.json" is level 1 of a/b if a/b is a file, else the
            # group of a file literally named a/b/1. Costs one extra resolve.
            if len(seg) >= 3 and _INT_RE.match(seg[-2]):
                relpath = "/".join(seg[:-2])
                try:
                    resolve_source(settings.source_root, relpath)
                except PathNotAllowed:
                    pass
                else:
                    return await _serve_zarr_metadata(settings, fd_cache, relpath, int(seg[-2]), crop)
            return await _serve_zarr_metadata(settings, fd_cache, "/".join(seg[:-1]), None, crop)

        return Response(status_code=404)   # includes .zattrs/.zgroup/.zarray v2 probes

    return app


async def _serve_info(settings, fd_cache: FdCache, relpath: str) -> Response:
    start = time.monotonic()
    try:
        path = resolve_source(settings.source_root, relpath)
    except PathNotAllowed:
        return Response(status_code=404)

    body: bytes | None = None
    etag: str | None = None
    try:
        with fd_cache.open(path) as handle:
            hdr = handle.hdr
            cache_dir = _cache_dir_for(settings, relpath)
            fp = _valid_fp(handle, cache_dir, _current_params(settings, hdr), "precomputed")
            cache_hit = fp is not None
            if cache_hit:
                # The built artifact is authoritative. It and the chunk files
                # next to it came out of the same build, so info can never
                # advertise a level the cache does not have -- which is what
                # recomputing the scale plan here and intersecting it with
                # fp["scales"] used to risk, silently, whenever the server's
                # plan disagreed with the builder's.
                #
                # Safe only because validate() returns OUTDATED when
                # fingerprint.DERIVATION_VERSION moves, so a derivation change
                # invalidates every entry instead of leaving stale bytes served
                # forever (46e8a88) -- which means that constant MUST be bumped
                # whenever a derivation changes.
                try:
                    body = (cache_dir / "precomputed" / "info").read_bytes()
                    json.loads(body)
                except (OSError, json.JSONDecodeError):
                    # Unreachable in a complete entry: fingerprint.json is
                    # written last, after info is fsynced. Degrade rather than
                    # 500, per the missing/stale/corrupt-all-read-as-no-cache
                    # ground rule.
                    _logger.error(
                        "%s: fingerprint is valid but cache info is unreadable or "
                        "corrupt; falling back to single scale", relpath,
                    )
                    cache_hit = False
                else:
                    etag = _fingerprint_etag(fp)
            if not cache_hit:
                scales = plan_scales((hdr.nx, hdr.ny, hdr.nz), min_axis_size=32, max_levels=1)
                body = json.dumps(build_info(hdr, scales, chunk_size=settings.chunk_size)).encode()
                etag = _source_etag(hdr)
    except MrcFormatError as e:
        return _header_error_response(e)

    _log_access(relpath, "info", "", cache_hit, start)
    return Response(
        content=body,
        media_type="application/json",
        headers={"Cache-Control": "no-cache, must-revalidate", "ETag": etag},
    )


async def _serve_chunk(settings, fd_cache: FdCache, semaphore: asyncio.Semaphore,
                        relpath: str, scale_key: str, chunk_str: str) -> Response:
    start = time.monotonic()
    try:
        path = resolve_source(settings.source_root, relpath)
    except PathNotAllowed:
        return Response(status_code=404)

    x0, x1, y0, y1, z0, z1 = parse_chunk_name(chunk_str)
    if x1 <= x0 or y1 <= y0 or z1 <= z0:
        return Response(status_code=400)

    try:
        with fd_cache.open(path) as handle:
            fd, hdr = handle.fd, handle.hdr
            if scale_key == "1_1_1":
                scale0 = ScaleLevel(key="1_1_1", size=(hdr.nx, hdr.ny, hdr.nz), factors=(1, 1, 1))
                try:
                    cx0, cx1, cy0, cy1, cz0, cz1 = clip_chunk_to_scale(
                        scale0, x0, x1, y0, y1, z0, z1, chunk_size=settings.chunk_size,
                    )
                except ValueError:
                    return Response(status_code=404)

                threshold = settings.read_row_bytes_threshold
                async with semaphore:
                    try:
                        arr = await asyncio.to_thread(
                            read_chunk, fd, hdr, cx0, cx1, cy0, cy1, cz0, cz1, threshold,
                        )
                    except ChunkOutOfBounds:
                        return Response(status_code=404)
                    except UnexpectedEOF as e:
                        # The file shrank under us between header parse and read --
                        # a data problem, not an absent tile. Log loudly (sec 9).
                        _logger.error(
                            "unexpected EOF reading %s %s/%s: %s", relpath, scale_key, chunk_str, e,
                        )
                        return Response(status_code=500)

                body = encode_chunk(arr)
                _log_access(relpath, scale_key, chunk_str, False, start)
                return Response(
                    content=body,
                    media_type="application/octet-stream",
                    headers={
                        # Unlike a cached (scale>=1) chunk, this URL bakes in no
                        # fingerprint or mtime -- the source is mutable at the
                        # same relpath, so "immutable, 1yr" would have a CDN
                        # serve year-old voxels after a replace with no way to
                        # invalidate. Revalidate on every request instead; the
                        # ETag makes that cheap (304 when unchanged).
                        "Cache-Control": "no-cache, must-revalidate",
                        "ETag": _source_etag(hdr),
                        "X-Mrcng-Read-Strategy": choose_strategy(
                            cx0, cx1, hdr.dtype.itemsize, threshold).value,
                    },
                )

            cache_dir = _cache_dir_for(settings, relpath)
            fp = _valid_fp(handle, cache_dir, _current_params(settings, hdr), "precomputed")
            if fp is None:
                return Response(status_code=404)  # no valid cache for this layout -> nothing above scale 0

            # The fingerprint is authoritative about which scales this build wrote.
            # A key that is on disk but not in the list is a leftover from an
            # earlier build of a different source, and its bytes are stale.
            if scale_key not in fp.get("scales", ()):
                return Response(status_code=404)

            # The level's size comes from the build that wrote these chunks, so
            # validation cannot drift from them -- recomputing the scale plan
            # here meant the server had to re-derive downsample_z and agree with
            # the builder, or 404 levels that exist. Validates the chunk spec
            # against the grid before touching the filesystem, per sec 9.
            try:
                scale = ScaleLevel(
                    key=scale_key,
                    size=tuple(fp["scales"][scale_key]),
                    factors=tuple(int(f) for f in scale_key.split("_")),
                )
                clip_chunk_to_scale(scale, x0, x1, y0, y1, z0, z1, chunk_size=settings.chunk_size)
            except (TypeError, ValueError):
                return Response(status_code=404)
    except MrcFormatError as e:
        return _header_error_response(e)

    chunk_path = cache_dir / "precomputed" / scale_key / chunk_str
    if not chunk_path.is_file():
        return Response(status_code=404)

    _log_access(relpath, scale_key, chunk_str, True, start)
    return _cached_file_response(settings, chunk_path)


def _cached_file_response(settings, chunk_path: Path) -> Response:
    """A built chunk file, in either layout. Immutable: the URL bakes in the
    level and index and the fingerprint guards the content."""
    if settings.serve_cache_via_sendfile:
        return FileResponse(
            chunk_path,
            media_type="application/octet-stream",
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    # nginx serves the body itself via X-Accel-Redirect; Python only sets
    # headers and is out of the data path entirely.
    rel = chunk_path.relative_to(settings.cache_root).as_posix()
    return Response(
        media_type="application/octet-stream",
        headers={
            "Cache-Control": "public, max-age=31536000, immutable",
            "X-Accel-Redirect": f"{settings.cache_internal_location}/{rel}",
        },
    )


def _resolve_selection(sel, size0_xyz):
    """A request's crop or oriented box -> (Crop clamped to the volume, Obb or
    None). ValueError when it misses the volume."""
    if isinstance(sel, obbmod.Obb):
        return obbmod.aabb(sel, size0_xyz), sel
    return cropmod.clamp(sel, size0_xyz), None


async def _serve_zarr_metadata(settings, fd_cache: FdCache, relpath: str, level: int | None,
                               crop=None) -> Response:
    """Group zarr.json (level None) or one level's array zarr.json. Cached and
    valid for omezarr: the build's file, verbatim. Otherwise a single-level
    document from the live header, mirroring the uncached precomputed info.

    With ``crop``, the document is generated instead (the cached ones describe
    the whole volume): the same levels, shrunk to the crop's windows. 404 when
    the box is wholly outside the volume."""
    start = time.monotonic()
    try:
        path = resolve_source(settings.source_root, relpath)
    except PathNotAllowed:
        return Response(status_code=404)

    rel = "zarr.json" if level is None else f"{level}/zarr.json"
    body: bytes | None = None
    etag: str | None = None
    try:
        with fd_cache.open(path) as handle:
            hdr = handle.hdr
            cache_dir = _cache_dir_for(settings, relpath)
            fp = _valid_fp(handle, cache_dir, _current_params(settings, hdr), "omezarr")
            cache_hit = fp is not None
            if crop is not None:
                scales = cropmod.scales_from_fingerprint(fp, (hdr.nx, hdr.ny, hdr.nz))
                if level is not None and level >= len(scales):
                    return Response(status_code=404)
                try:
                    # An oriented box serves its bounding box's window; the mask
                    # is applied to chunk bytes, so the metadata is the same.
                    box, _ = _resolve_selection(crop, (hdr.nx, hdr.ny, hdr.nz))
                    if level is None:
                        doc = cropmod.cropped_group_json(
                            hdr, scales, settings.chunk_size, box, name=relpath.rsplit("/", 1)[-1])
                    else:
                        doc = cropmod.cropped_array_json(hdr, scales, level, settings.chunk_size, box)
                except ValueError:
                    return Response(status_code=404)     # box outside the volume
                crop = box                                # for the log line below
                body = json.dumps(doc).encode()
                base = _fingerprint_etag(fp) if cache_hit else _source_etag(hdr)
                etag = f'{base[:-1]}-c{cropmod.format_crop(box)}"'
            elif cache_hit:
                if level is not None and level > len(fp["scales"]):
                    return Response(status_code=404)
                try:
                    body = (cache_dir / "omezarr" / rel).read_bytes()
                    json.loads(body)
                except (OSError, json.JSONDecodeError):
                    _logger.error(
                        "%s: fingerprint is valid but omezarr/%s is unreadable or corrupt; "
                        "falling back to single level", relpath, rel,
                    )
                    cache_hit = False
                else:
                    etag = _fingerprint_etag(fp)
            if crop is None and not cache_hit:
                if level not in (None, 0):
                    return Response(status_code=404)
                scales = plan_scales((hdr.nx, hdr.ny, hdr.nz), min_axis_size=32, max_levels=1)
                if level is None:
                    doc = omezarr.build_group_json(hdr, scales, name=relpath.rsplit("/", 1)[-1])
                else:
                    doc = omezarr.build_array_json(scales[0].size, settings.chunk_size, hdr.served_dtype)
                body = json.dumps(doc).encode()
                etag = _source_etag(hdr)
    except MrcFormatError as e:
        return _header_error_response(e)

    _log_access(relpath, rel, "", cache_hit, start, crop)
    return Response(
        content=body,
        media_type="application/json",
        headers={"Cache-Control": "no-cache, must-revalidate", "ETag": etag},
    )


def _mask_tag(obb) -> str:
    """Short digest of the box, folded into masked chunks' ETags."""
    return hashlib.sha1(obbmod.format_obb(obb).encode()).hexdigest()[:8]


def _mask_and_encode(arr: np.ndarray, region, eobb, factors) -> bytes:
    """Mask a copy of ``arr`` and encode it (blocking; run in a thread)."""
    arr = arr.copy()
    _zero_outside(arr, region, eobb, factors)
    return encode_chunk(np.ascontiguousarray(arr))


def _masked_response(body: bytes, base_etag: str, obb, extra_headers: dict | None = None) -> Response:
    headers = {
        # Depends on the source (or its cache) and on the box in the URL.
        "Cache-Control": "no-cache, must-revalidate",
        "ETag": f'{base_etag[:-1]}-m{_mask_tag(obb)}"',
    }
    headers.update(extra_headers or {})
    return Response(content=body, media_type="application/octet-stream", headers=headers)


def _zero_outside(arr: np.ndarray, region, eobb, factors) -> None:
    """Zero, in place, the voxels of ``arr`` (a padded chunk whose valid part is
    ``region``) that lie outside the box. Padding beyond ``region`` is already 0."""
    x0, x1, y0, y1, z0, z1 = region
    keep = obbmod.keep_mask(eobb, (x0, y0, z0), (z1 - z0, y1 - y0, x1 - x0), factors)
    sub = arr[: z1 - z0, : y1 - y0, : x1 - x0]
    sub[~keep] = 0


async def _serve_zarr_chunk(settings, fd_cache: FdCache, semaphore: asyncio.Semaphore,
                            relpath: str, level: int, kz: int, ky: int, kx: int,
                            crop=None) -> Response:
    """One OME-Zarr chunk. ``crop`` is None (the plain store), a Crop (the store
    cropped to that box: level 0 read from inside it, cached levels remapped by
    the window offset) or an Obb (the same, plus: chunks that miss the box are
    404 and voxels outside it in straddling chunks are zero)."""
    start = time.monotonic()
    try:
        path = resolve_source(settings.source_root, relpath)
    except PathNotAllowed:
        return Response(status_code=404)

    cx, cy, cz = settings.chunk_size
    chunk_label = f"{kz}/{ky}/{kx}"
    box = eobb = None            # the crop window's Crop, and the level-grown Obb
    obb = crop if isinstance(crop, obbmod.Obb) else None
    straddle = False
    region = factors = None
    try:
        with fd_cache.open(path) as handle:
            fd, hdr = handle.fd, handle.hdr
            size0 = (hdr.nx, hdr.ny, hdr.nz)
            cache_dir = _cache_dir_for(settings, relpath)
            fp = None
            if level > 0:
                fp = _valid_fp(handle, cache_dir, _current_params(settings, hdr), "omezarr")
                if fp is None or level > len(fp["scales"]):
                    return Response(status_code=404)

            if crop is not None:
                try:
                    box, _ = _resolve_selection(crop, size0)
                    scales = cropmod.scales_from_fingerprint(fp, size0)
                    window = cropmod.windows(box, scales, settings.chunk_size)[level]
                    region = cropmod.window_chunk_region(window, (kx, ky, kz), settings.chunk_size)
                    if level > 0:
                        sx, sy, sz = cropmod.to_source_chunk((kx, ky, kz), window, settings.chunk_size)
                except ValueError:
                    return Response(status_code=404)    # outside the window, or off the volume
                factors = scales[level].factors
                if obb is not None:
                    eobb = obbmod.expand(obb, obbmod.level_slack_xyz(factors))
                    x0, x1, y0, y1, z0, z1 = region
                    lo, hi = obbmod.region_extent((x0, y0, z0), (x1 - x0, y1 - y0, z1 - z0), factors)
                    overlap = obbmod.classify(eobb, lo, hi)
                    if overlap is obbmod.Overlap.OUTSIDE:
                        return Response(status_code=404)
                    straddle = overlap is obbmod.Overlap.STRADDLE
                if level > 0:
                    kz, ky, kx = sz, sy, sx            # the cache file to serve

            if level == 0:
                if region is None:
                    try:
                        region = omezarr.chunk_region(size0, settings.chunk_size, kz, ky, kx)
                    except ValueError:
                        return Response(status_code=404)
                x0, x1, y0, y1, z0, z1 = region

                threshold = settings.read_row_bytes_threshold
                async with semaphore:
                    try:
                        arr = await asyncio.to_thread(
                            read_chunk, fd, hdr, x0, x1, y0, y1, z0, z1, threshold,
                        )
                    except ChunkOutOfBounds:
                        return Response(status_code=404)
                    except UnexpectedEOF as e:
                        _logger.error(
                            "unexpected EOF reading %s omezarr/0/%s: %s", relpath, chunk_label, e,
                        )
                        return Response(status_code=500)

                # Zarr chunks are always chunk_shape-sized; precomputed clips instead.
                arr = np.ascontiguousarray(omezarr.pad_chunk(arr, (cz, cy, cx)))
                strategy = {"X-Mrcng-Read-Strategy": choose_strategy(
                    x0, x1, hdr.dtype.itemsize, threshold).value}
                _log_access(relpath, "0", chunk_label, False, start, box, obb)
                if straddle:
                    body = await asyncio.to_thread(_mask_and_encode, arr, region, eobb, factors)
                    return _masked_response(body, _source_etag(hdr), obb, strategy)
                return Response(
                    content=encode_chunk(arr),
                    media_type="application/octet-stream",
                    headers={
                        # Same reasoning as the precomputed scale-0 path: the source
                        # is mutable at this relpath, so revalidate every time.
                        "Cache-Control": "no-cache, must-revalidate",
                        "ETag": _source_etag(hdr),
                        **strategy,
                    },
                )
            fp_etag = _fingerprint_etag(fp)
    except MrcFormatError as e:
        return _header_error_response(e)

    # No grid check against the fingerprint here, unlike precomputed: the key
    # is four integers, so there is nothing path-unsafe to validate, and an
    # index outside the grid is simply not a file.
    chunk_path = cache_dir / "omezarr" / omezarr.chunk_rel_path(level, kz, ky, kx)
    if not chunk_path.is_file():
        return Response(status_code=404)

    _log_access(relpath, str(level), chunk_label, True, start, box, obb)
    if straddle:
        dtype = hdr_dtype_le(hdr)
        async with semaphore:
            raw = await asyncio.to_thread(chunk_path.read_bytes)
        if len(raw) != cz * cy * cx * dtype.itemsize:
            _logger.error("cached chunk %s has %d bytes, expected %d", chunk_path,
                          len(raw), cz * cy * cx * dtype.itemsize)
            return Response(status_code=500)
        arr = np.frombuffer(raw, dtype=dtype).reshape(cz, cy, cx)
        body = await asyncio.to_thread(_mask_and_encode, arr, region, eobb, factors)
        return _masked_response(body, fp_etag, obb)
    return _cached_file_response(settings, chunk_path)


def hdr_dtype_le(hdr) -> np.dtype:
    """The wire dtype of a chunk body: ``served_dtype``, little-endian."""
    return np.dtype(hdr.served_dtype).newbyteorder("<")
