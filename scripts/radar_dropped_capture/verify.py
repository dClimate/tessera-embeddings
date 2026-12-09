"""Check a capture against #294: main's loader + the capture == #294's loader, on real tiles.

Usage: verify.py <zone> <year> <orbit> <n_tiles> [targets] [out_root]

``targets`` is an optional comma list of ``row_col_slot`` records to test, e.g. ``443_20_101``.

For up to ``n_tiles`` captured tiles it takes one recorded slot, builds a one-month window around it,
and loads the tile with main's ``_load_sar_orbit`` and with #294's (its three changed lines inlined)
at two strip plans: eight 256-row strips (the minimum strip) and one full-tile strip. It then
rewrites main's planes from the capture with the patch rule: a pixel recorded 0 whose captured index
is above 0 becomes minus that index, with no knowledge of the strips. The two must be equal.
"""

# ruff: noqa: C408  (dict() keyword calls read better for record fields)

import json
import sys
from collections.abc import Callable

import fsspec
import numcodecs
import numpy as np

from tessera_embeddings.config.time_windows import TimeWindow
from tessera_embeddings.inference import data_loading as dl
from tessera_embeddings.inference.chunk_spec import ChunkSpec
from tessera_embeddings.inference.provenance import SourcePlanes, read_source_pieces
from tessera_embeddings.storage.zarr_store import open_store_as_zarr_group

CODEC = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)


def load_294(
    mosaic_base: str,
    chunk: ChunkSpec,
    orbit: str,
    time_window: TimeWindow,
    y_sub: slice | None = None,
    store_opener: Callable | None = None,
) -> tuple:
    """``_load_sar_orbit`` as PR #294 changes it."""
    root = store_opener(f"{mosaic_base}/sar_{orbit}.zarr")
    window_indices, doys_full, months_full = dl._filter_times_from_zarr(root, time_window)
    y_slice = dl._resolve_slice(chunk.y_start, chunk.y_stop, y_sub)
    x_slice = slice(chunk.x_start, chunk.x_stop)
    bands, kept = dl._load_sar_bands_from_zarr(root, window_indices, y_slice, x_slice)
    rows = y_sub if y_sub is not None else slice(0, chunk.height)
    valid = np.zeros((len(window_indices), *bands.shape[1:3]), dtype=bool)
    valid[kept] = np.any(bands != 0, axis=-1)
    pieces = read_source_pieces(root, window_indices, (y_slice, x_slice), valid, (rows, slice(0, chunk.width)))
    return bands, doys_full[kept], months_full[kept], pieces


def planes(
    loader: Callable, base: str, chunk: ChunkSpec, orbit: str, window: TimeWindow, strips: list, opener: Callable
) -> dict[int, np.ndarray]:
    """``{slot: int32 plane}`` for one tile, loaded strip by strip with ``loader``."""
    sp = SourcePlanes(chunk.height, chunk.width)
    for s in strips:
        sp.add("s1_asc", loader(base, chunk, orbit, window, y_sub=s, store_opener=opener)[3])
    return {d.time: d.plane.astype(np.int32) for d in sp.dates("s1_asc")}


def main(
    zone: str,
    year: str,
    orbit: str,
    n_tiles: int,
    targets: str = "",
    out_root: str = "s3://global-tessera-embeddings/_radar-dropped-capture",
) -> None:
    """Check up to ``n_tiles`` captured records (or ``targets``) against #294's loader."""
    out = f"{out_root}/{zone}/{year}/{orbit}"
    fs, _ = fsspec.url_to_fs(out)
    meta = json.load(fs.open(f"{out}/meta.json"))
    opener = lambda p: open_store_as_zarr_group(p, snapshot_id=meta["snapshot"])  # noqa: E731
    base = f"s3://global-tessera-inputs/mosaics/{zone}/{year}"
    tested = 0
    for path in sorted(fs.glob(f"{out}/shard_*.npz")):
        with fs.open(path, "rb") as f, np.load(f) as z:
            rec = {k: z[k] for k in z.files}
        for i in range(len(rec["slot"])):
            if tested >= n_tiles:
                return
            tr, tc = map(int, rec["tile"][i])
            t = int(rec["slot"][i])
            if targets and f"{tr}_{tc}_{t}" not in targets.split(","):
                continue
            h, w = map(int, rec["shape"][i])
            day = np.datetime64(meta["slot_day"][t])
            ym = (int(str(day)[:4]), int(str(day)[5:7]))
            window = TimeWindow(ym, ym, (ym,), f"{ym[0]}-{ym[1]:02d}-01")
            chunk = ChunkSpec(tr, tc, tr * 2048, tr * 2048 + h, tc * 2048, tc * 2048 + w)
            for strips in ([slice(a, min(a + 256, h)) for a in range(0, h, 256)], [None]):
                old = planes(dl._load_sar_orbit, base, chunk, orbit, window, strips, opener)
                new = planes(load_294, base, chunk, orbit, window, strips, opener)
                rows = [s or slice(0, h) for s in strips]
                patched, n_fixed = {k: v.copy() for k, v in old.items()}, 0
                for j in np.flatnonzero((rec["tile"] == (tr, tc)).all(axis=1)):  # every capture of this tile
                    tj = int(rec["slot"][j])
                    if tj not in new and tj not in old:
                        continue
                    sj = np.frombuffer(
                        CODEC.decode(rec["si_blob"][rec["si_off"][j] : rec["si_off"][j + 1]].tobytes()), np.uint16
                    ).reshape(h, w)
                    plane = patched.setdefault(tj, np.zeros((h, w), np.int32))
                    fix = (plane == 0) & (sj > 0)  # the patch rule: no strip plan needed
                    plane[fix] = -sj[fix].astype(np.int32)
                    n_fixed += int(fix.sum())
                patched = {k: v for k, v in patched.items() if v.any()}
                ok = patched.keys() == new.keys() and all(np.array_equal(patched[k], new[k]) for k in new)
                print(
                    json.dumps(
                        dict(
                            tile=f"chunk_{tr}_{tc}",
                            slot=t,
                            day=str(day),
                            strip_h=rows[0].stop - rows[0].start,
                            slots_old=len(old),
                            slots_new=len(new),
                            match=ok,
                            pixels_patched=n_fixed,
                            neg_new=int(sum((v < 0).sum() for v in new.values())),
                        )
                    ),
                    flush=True,
                )
                assert ok
            tested += 1


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], int(a[3]), *a[4:])
