#!/usr/bin/env python
"""
Per-slice normalized Macenko H&E deconvolution for a pyramidal CZYX uint8 OME-TIFF.

Each Z slice gets its own:
  1. white point (background RGB)   -> fixes scanner white-balance differences
  2. Macenko stain matrix            -> fixes stain hue differences
  3. per-stain scaling (cmax)        -> fixes stain intensity differences
Slices where estimation fails fall back to a global matrix (estimated from all
white-balanced slices) while keeping their own white point.

Input : data/5xHE.ome.tiff          (C=3 RGB planes, ZYX, DimensionOrder XYZCT, SubIFD pyramid)
Output: data/5xHE_HE_norm.ome.tiff  (ZCYX, C=2: Hematoxylin, Eosin; same pyramid levels)

Usage:
  python deconv_norm.py --preview                     # estimates + preview grid, then exits
  python -u deconv_norm.py 2>&1 | tee deconv_norm.log # full run (inside tmux)
"""
import json
import re
import sys
import time

import numpy as np
import tifffile

SRC = "data/5xHE.ome.tiff"
DST = "data/5xHE_HE_norm.ome.tiff"
PREVIEW = "data/preview_norm.tif"
PARAMS_OUT = "data/per_slice_params.json"

IO_DEFAULT = 240          # white point if a slice has too little background
ALPHA, BETA = 1, 0.15     # Macenko: angle percentile, OD tissue threshold
CMAX_PCT = 99             # per-stain scaling percentile
BLACK_MAX = 0             # all channels <= this -> padding -> output 0
BG_MIN = 200              # pixel with all channels > this = background (for white point)
MIN_BG_PX = 500           # min background pixels to trust a per-slice white point
MIN_PX = 2000             # min tissue pixels for a per-slice stain estimate
MIN_ANGLE = 10            # deg; H-E angle below this = degenerate -> fallback
MAX_DEV = 35              # deg; per-slice H or E this far from global -> fallback
EST_LEVEL = 4             # pyramid level used for per-slice estimation (761x995)
SAMPLE_PER_SLICE = 20000  # tissue OD rows per slice pooled for the global matrix
PREVIEW_LEVEL = 5
PREVIEW_Z = [0, 1, 2, 3, 4, 5, 73, 74, 77]
TH = TW = 1024
BAND = 1024


# ---------------------------------------------------------------- helpers
def is_padding(rgb):
    return (rgb <= BLACK_MAX).all(0)


def make_lut(io):
    """io: (3,) white point -> (3, 256) uint8 -> optical density tables."""
    v = np.arange(256, dtype=np.float32)
    return np.stack([-np.log(np.clip(v, 1, i) / i) for i in io]).astype(np.float32)


def to_od(rgb, lut):
    """rgb: (3, ...) uint8 -> (3, ...) float32 OD with per-channel white point."""
    return np.stack([lut[c][rgb[c]] for c in range(3)])


def angle(u, v):
    return float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))))


def read_slice(lvl, z):
    """(3, H, W) RGB for slice z. Pages are XYZCT -> page index = c*Z + z."""
    _, nz, H, W = lvl.shape
    rgb = lvl.asarray(key=[z, nz + z, 2 * nz + z])
    assert rgb.shape == (3, H, W), rgb.shape
    return rgb


def macenko(od):
    """od: (N, 3) tissue OD rows -> stain matrix (3, 2) with columns [H, E]."""
    _, eig = np.linalg.eigh(np.cov(od.T))
    v = eig[:, 1:3]
    proj = od @ v
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, [ALPHA, 100 - ALPHA])
    a = np.abs(v @ [np.cos(lo), np.sin(lo)])
    b = np.abs(v @ [np.cos(hi), np.sin(hi)])
    he = np.stack([a, b], 1) if a[0] > b[0] else np.stack([b, a], 1)  # H has larger red OD
    return he / np.linalg.norm(he, axis=0)


def white_point(px):
    """px: (3, N) uint8 non-padding pixels -> (3,) background RGB."""
    bg = px[:, (px > BG_MIN).all(0)]
    if bg.shape[1] < MIN_BG_PX:
        return np.full(3, IO_DEFAULT, np.float32), False
    return np.median(bg, axis=1).astype(np.float32), True


def scaling(od_t, P):
    cmax = np.percentile(od_t @ P.T, CMAX_PCT, axis=0)
    return cmax, (255 / cmax).astype(np.float32)[:, None]


def deconv_slice(rgb, prm):
    """(3, H, W) uint8 RGB -> (2, H, W) uint8 [H, E] using this slice's params."""
    lut, P, scale = prm["lut"], prm["P"], prm["scale"]
    _, H, W = rgb.shape
    out = np.empty((2, H, W), np.uint8)
    for y in range(0, H, BAND):
        blk = rgb[:, y:y + BAND]
        b = blk.shape[1]
        c = (P @ to_od(blk, lut).reshape(3, -1)) * scale
        c = np.clip(c, 0, 255).reshape(2, b, W)
        c[:, is_padding(blk)] = 0
        out[:, y:y + BAND] = c
    return out


def iter_tiles(lvl, params):
    """Yield output tiles in ZCYX page order: for each z -> H plane tiles, then E plane tiles."""
    _, nz, H, W = lvl.shape
    t0 = time.time()
    for z in range(nz):
        for ch in deconv_slice(read_slice(lvl, z), params[z]):
            for y in range(0, H, TH):
                for x in range(0, W, TW):
                    t = ch[y:y + TH, x:x + TW]
                    if t.shape != (TH, TW):
                        t = np.pad(t, ((0, TH - t.shape[0]), (0, TW - t.shape[1])))
                    yield t
        if z % 25 == 0 or z == nz - 1:
            el = time.time() - t0
            print(f"  z {z + 1}/{nz}  {el / 60:.1f} min  (~{el / (z + 1) * (nz - z - 1) / 60:.0f} min left)",
                  flush=True)


def physical_sizes(ome_xml):
    meta = {}
    for k in ("PhysicalSizeX", "PhysicalSizeY", "PhysicalSizeZ"):
        m = re.search(rf'{k}="([\d.eE+-]+)"', ome_xml or "")
        if m:
            meta[k] = float(m.group(1))
    units = set(re.findall(r'PhysicalSize[XYZ]Unit="([^"]+)"', ome_xml or ""))
    assert units <= {"µm"}, f"non-µm units {units}: add PhysicalSize*Unit keys to metadata"
    return meta


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    with tifffile.TiffFile(SRC) as tif:
        s = tif.series[0]
        assert s.axes == "CZYX" and s.shape[0] == 3 and s.dtype == np.uint8, (s.axes, s.shape, s.dtype)
        phys = physical_sizes(tif.ome_metadata)
        nz = s.shape[1]
        est = s.levels[EST_LEVEL]
        print("levels:", [l.shape for l in s.levels], "| physical sizes:", phys, flush=True)

        # ---- pass 1: per-slice white point + pooled tissue OD for the global matrix
        t0 = time.time()
        slices = []  # per z: dict(io, io_ok, od_t)
        pool = []
        for z in range(nz):
            px = read_slice(est, z).reshape(3, -1)
            px = px[:, ~is_padding(px)]
            io, io_ok = white_point(px)
            od = to_od(px, make_lut(io)).T
            od_t = od[np.all(od > BETA, axis=1)]
            slices.append(dict(io=io, io_ok=io_ok, od_t=od_t))
            if len(od_t):
                pool.append(od_t[rng.choice(len(od_t), min(SAMPLE_PER_SLICE, len(od_t)), replace=False)])
            if z % 50 == 0:
                print(f"  estimate pass z {z}/{nz}  {(time.time() - t0) / 60:.1f} min", flush=True)

        G = macenko(np.concatenate(pool))
        PG = np.linalg.pinv(G)
        print("global (white-balanced) H:", G[:, 0].round(3), " E:", G[:, 1].round(3))

        # ---- pass 2: per-slice stain matrix + scaling, with fallback
        params, report, n_fb = [], [], 0
        for z, d in enumerate(slices):
            lut, od_t = make_lut(d["io"]), d["od_t"]
            reason = None
            if len(od_t) < MIN_PX:
                reason = "little tissue"
            else:
                he = macenko(od_t)
                a_he, dH, dE = angle(he[:, 0], he[:, 1]), angle(he[:, 0], G[:, 0]), angle(he[:, 1], G[:, 1])
                if a_he < MIN_ANGLE:
                    reason = f"degenerate ({a_he:.0f} deg)"
                elif max(dH, dE) > MAX_DEV:
                    reason = f"far from global (dH {dH:.0f}, dE {dE:.0f})"
            if reason is None:
                P = np.linalg.pinv(he)
            else:
                he, P, n_fb = G, PG, n_fb + 1
            cmax, scale = scaling(od_t, P) if len(od_t) else scaling(np.concatenate(pool), PG)
            params.append(dict(lut=lut, P=P.astype(np.float32), scale=scale))
            report.append(dict(z=z, io=d["io"].round(1).tolist(), io_from_bg=bool(d["io_ok"]),
                               H=he[:, 0].round(4).tolist(), E=he[:, 1].round(4).tolist(),
                               HE_angle=round(angle(he[:, 0], he[:, 1]), 2),
                               cmax=cmax.round(4).tolist(), fallback=reason))
        del slices, pool

        with open(PARAMS_OUT, "w") as f:
            json.dump(report, f, indent=1)
        io_all = np.array([r["io"] for r in report])
        print(f"per-slice estimates done: global fallback on {n_fb}/{nz} slices "
              f"({sum(not r['io_from_bg'] for r in report)} without background for white point)")
        print("white point R,G,B  min:", io_all.min(0), " max:", io_all.max(0))
        print("params ->", PARAMS_OUT)
        for r in report:
            if r["fallback"]:
                print("  fallback z", r["z"], ":", r["fallback"])

        # ---- preview grid: rows = RGB | H | E, columns = PREVIEW_Z
        pv = s.levels[PREVIEW_LEVEL]
        cols = []
        for z in [z for z in PREVIEW_Z if z < nz]:
            rgb = read_slice(pv, z)
            hed = deconv_slice(rgb, params[z])
            gray = lambda a: np.repeat(a[..., None], 3, -1)
            cols.append(np.concatenate([np.moveaxis(rgb, 0, -1), gray(hed[0]), gray(hed[1])], axis=0))
        grid = np.concatenate(cols, axis=1)
        tifffile.imwrite(PREVIEW, grid, photometric="rgb")
        print("preview written:", PREVIEW, grid.shape, "| columns z =", PREVIEW_Z, "| rows RGB / H / E")
        if "--preview" in sys.argv:
            sys.exit(0)

        # ---- full pyramid, slice by slice, each slice with its own params
        meta = {"axes": "ZCYX", "Channel": {"Name": ["Hematoxylin", "Eosin"]}, **phys}
        opts = dict(tile=(TH, TW), compression="zlib", photometric="minisblack", dtype=np.uint8)
        nlev = len(s.levels)
        with tifffile.TiffWriter(DST, bigtiff=True, ome=True) as tw:
            for i, lvl in enumerate(s.levels):
                _, nzl, H, W = lvl.shape
                print(f"level {i}: {(nzl, 2, H, W)}", flush=True)
                extra = (dict(subifds=nlev - 1, metadata=meta) if i == 0
                         else dict(subfiletype=1, metadata=None))
                tw.write(iter_tiles(lvl, params), shape=(nzl, 2, H, W), **opts, **extra)

    print("done:", DST)
    