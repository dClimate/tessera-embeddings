r"""Time the block-worker S2 ingest on one box: the Phase 0 go/no-go for moving ingest off Dask.

Drives the library's own pieces, ``block_load`` and ``block_pool``, over real imagery: one catalogue
query, then for each process count a fresh store, and for each batch of dates a plan, a coverage gate
and a write that ends in one icechunk commit. The next batch is planned and gated while the current
one writes, as the ingest will do it. One JSON line per batch and one per process count go to
``<out>/results.jsonl``, with every worker's CPU and wall time, the box's CPU, memory and network,
the size of a pickled fork and the time spent merging.

CPU seconds per block at each process count is the memory-bandwidth measurement: the work is the
same, so a figure that climbs with the count is cores waiting on memory.

``--compare A B`` instead reports what differs between two stores: pixels, attributes, array layouts,
granule lists and coordinates. Stores written by two versions of the ingest differ in their recorded code
identity, which is listed like anything else.

Run from the REPOSITORY ROOT on an in-region box::

    python scripts/diagnostic/ingest_block_bench.py --roi s3://<bucket>/rois/zarrs/zone_35N.zarr \
        --start 2024-01-01 --end 2024-01-07 --out s3://<bucket>/perf/block-bench/<run> --processes 192,240,288
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import logging
import math
import os
import pickle
import resource
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from typing import Any, cast

import fsspec
import numpy as np
import psutil
import zarr

from tessera_embeddings.config.ingest import INGEST_CHUNKS, INGEST_MANIFEST_SPLIT
from tessera_embeddings.ingest._pipeline import pipelined
from tessera_embeddings.ingest.block_load import (
    Block,
    BlockSpec,
    DayPlan,
    blocks_in,
    count_valid,
    plan_day,
    read_block,
    split_windows,
)
from tessera_embeddings.ingest.block_pool import WORKER_ENV, BlockPool
from tessera_embeddings.ingest.live_windows import run_live_windows, windows_for_date
from tessera_embeddings.ingest.roi import ROIMetadata, _open_roi_mask, read_roi_metadata
from tessera_embeddings.ingest.s2_roi import _group_by_budget
from tessera_embeddings.ingest.solar_days import (
    normalize_to_solar_day,
    owned_items,
    solar_grouping_longitude,
    whole_window_range,
)
from tessera_embeddings.ingest.stac import group_items_by_date, query_stac_items, s2_source_for_window
from tessera_embeddings.storage.empty_store import create_empty_store
from tessera_embeddings.storage.zarr_store import (
    RegionWriteBatch,
    batched_region_writes,
    credentials_provider,
    manifest_split,
    open_or_create_repo,
    open_repo,
)

log = logging.getLogger("block_bench")
MIN_COVERAGE = 5.0


# ------------------------------------------------------------------------------------- worker side


@functools.cache
def _mask(roi_path: str) -> zarr.Array:
    return _open_roi_mask(roi_path, None)


def _roi_block(roi_path: str, block: Block) -> np.ndarray:
    y0, y1, x0, x1 = block.window
    return np.asarray(_mask(roi_path)[y0:y1, x0:x1])


@dataclass(frozen=True)
class _Cost:
    wall_s: float
    cpu_s: float
    rss_mb: float
    peak_mb: float


def _measured(started: tuple[float, float]) -> _Cost:
    return _Cost(
        time.monotonic() - started[0],
        time.process_time() - started[1],
        psutil.Process().memory_info().rss / 1e6,
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )


def _gate(job: tuple[str, Block, int]) -> tuple[int, int]:
    roi_path, block, i = job
    return i, count_valid(block, _roi_block(roi_path, block))


def _write(job: tuple[str, Block, bytes, int]) -> tuple[bytes, _Cost]:
    started = time.monotonic(), time.process_time()
    roi_path, block, fork_bytes, t_index = job
    fork = pickle.loads(fork_bytes)
    store = RegionWriteBatch(fork)
    y0, y1, x0, x1 = block.window
    for name, pixels in read_block(block, _roi_block(roi_path, block)):
        store.write_window(t_index, slice(y0, y1), slice(x0, x1), {name: pixels})
    return pickle.dumps(fork), _measured(started)


def _roi_pixels(job: tuple[str, tuple[int, int, int, int]]) -> int:
    y0, y1, x0, x1 = job[1]
    return int(np.asarray(_mask(job[0])[y0:y1, x0:x1]).sum())


# ------------------------------------------------------------------------------------- the box


class BoxSampler(threading.Thread):
    """The box's CPU, memory and network every two seconds."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.samples: list[dict[str, float]] = []
        self._stopped = threading.Event()

    def run(self) -> None:
        """Sample until stopped."""
        psutil.cpu_percent()
        net, at = psutil.net_io_counters(), time.monotonic()
        while not self._stopped.wait(2.0):
            now, t = psutil.net_io_counters(), time.monotonic()
            self.samples.append(
                {
                    "at": t,
                    "cpu": psutil.cpu_percent(),
                    "mem_gb": psutil.virtual_memory().used / 1e9,
                    "rx_gbs": (now.bytes_recv - net.bytes_recv) / (t - at) / 1e9,
                    "tx_gbs": (now.bytes_sent - net.bytes_sent) / (t - at) / 1e9,
                }
            )
            net, at = now, t

    def stop(self) -> None:
        """End the sampling."""
        self._stopped.set()

    def over(self, start: float, end: float) -> dict[str, float]:
        """Means over a span, and the peak memory in it."""
        rows = [s for s in self.samples if start <= s["at"] <= end]
        if not rows:
            return {}
        out = {f"{k}_mean": round(float(np.mean([r[k] for r in rows])), 2) for k in rows[0] if k != "at"}
        return {**out, "mem_gb_peak": round(max(r["mem_gb"] for r in rows), 1)}


# ------------------------------------------------------------------------------------- the ingest


@dataclass
class _Batch:
    days: list[tuple[str, DayPlan]]
    """The dates that pass the coverage gate, with their plans."""
    rejected: int
    build_s: float
    gate_s: float

    @property
    def blocks(self) -> list[tuple[int, Block]]:
        """Every block with its date's position, heaviest first across the whole batch."""
        jobs = [(i, b) for i, (_, plan) in enumerate(self.days) for b in plan.blocks]
        return sorted(jobs, key=lambda job: -sum(len(band.sources) for band in job[1].bands.values()))


@dataclass
class _Run:
    args: argparse.Namespace
    roi: ROIMetadata
    dates: dict[str, list[Any]]
    spec: BlockSpec
    run_windows: list[Any]
    window_cost: int
    worker_env: dict[str, str]
    roi_pixels: int = 0

    def windows(self, date: str) -> list[tuple[int, int, int, int]]:
        """The live windows the date's imagery reaches."""
        narrowed = windows_for_date(
            self.run_windows,
            [i.bbox for i in self.dates[date]],
            self.roi.geobox,
            window_cost_in_chunks=self.window_cost,
        )
        return [(w.y0, w.y1, w.x0, w.x1) for w in narrowed]

    def batches(self, processes: int) -> list[list[str]]:
        """Consecutive dates per commit, up to the block budget; one dense date is a batch alone."""
        dates = list(self.dates)
        weights = [len(blocks_in(self.windows(d))) for d in dates]
        budget = self.args.blocks_per_process * processes
        return [[dates[i] for i in group] for group in _group_by_budget(weights, self.args.batch_dates, budget)]

    def prepare(self, pool: BlockPool, batch: list[str]) -> _Batch:
        """Plan a batch's dates and count each one's usable pixels."""
        started = time.monotonic()
        plans = [plan_day(self.dates[d], self.spec, self.roi.geobox, self.windows(d)) for d in batch]
        built, valid = time.monotonic(), [0] * len(batch)
        for i, n in pool.run(_gate, ((self.args.roi, b, i) for i, plan in enumerate(plans) for b in plan.blocks)):
            valid[i] += n
        passing = [
            (d, plan)
            for d, plan, n in zip(batch, plans, valid, strict=True)
            if 100.0 * n / self.roi_pixels >= MIN_COVERAGE
        ]
        return _Batch(passing, len(batch) - len(passing), built - started, time.monotonic() - built)


def _load_run(args: argparse.Namespace, worker_env: dict[str, str]) -> _Run:
    roi = read_roi_metadata(args.roi)
    provider, collection = s2_source_for_window(args.start, args.end, (None, None), None, None)
    mid = solar_grouping_longitude(roi)
    window = whole_window_range(args.start, args.end)
    started = time.monotonic()
    items, _ = query_stac_items(
        provider=provider, collection=collection, tile_id=None, start_date=window.query_start,
        end_date=window.query_end, bbox=roi.bbox_wgs84, extra_bands=["scl"], mid_longitude=mid,
    )  # fmt: skip
    owned = owned_items(normalize_to_solar_day(items, mid_longitude=mid), window)
    by_date = dict(sorted(group_items_by_date(owned).items()))
    log.info("%d item(s) on %d date(s) in %.0fs", len(owned), len(by_date), time.monotonic() - started)
    cost, windows, _ = run_live_windows(args.roi)
    spec = BlockSpec(provider=provider, collection=collection, extra_bands=["scl"], source_index=args.provenance)
    return _Run(args, roi, by_date, spec, windows, cost, worker_env)


def _write_batch(run: _Run, pool: BlockPool, store: str, ready: _Batch) -> dict[str, Any]:
    """A batch's blocks into one commit, and what each part of it cost."""
    started, costs, merge_s, returned, blocks = time.monotonic(), [], 0.0, 0, ready.blocks
    with batched_region_writes(store, message=f"dates {ready.days[0][0]}..{ready.days[-1][0]}") as batch:
        slots = [batch.append_time_slot(np.datetime64(date, "ns")) for date, _ in ready.days]
        fork = pickle.dumps(batch.session.fork())
        for back, cost in pool.run(_write, ((run.args.roi, b, fork, slots[i]) for i, b in blocks)):
            costs.append(cost)
            merging = time.monotonic()
            batch.session.merge(pickle.loads(back))
            merge_s, returned = merge_s + time.monotonic() - merging, returned + len(back)
        written = time.monotonic()
    done = time.monotonic()
    return {
        "blocks": len(blocks),
        "write_s": round(written - started, 1),
        "commit_s": round(done - written, 2),
        "merge_s": round(merge_s, 2),
        "fork_kb": round(len(fork) / 1e3, 1),
        "fork_back_kb": round(returned / max(len(costs), 1) / 1e3, 1),
        "block_cpu_s": round(float(np.mean([c.cpu_s for c in costs])), 2),
        "block_wall_s": round(float(np.mean([c.wall_s for c in costs])), 2),
        "block_wall_max_s": round(max(c.wall_s for c in costs), 1),
        "worker_rss_mb": round(float(np.mean([c.rss_mb for c in costs]))),
        "worker_peak_mb": round(max(c.peak_mb for c in costs)),
    }


def _worker_env(run: _Run) -> dict[str, str]:
    """The pool's settings with this variant's overrides; an empty value drops the setting."""
    env = {**WORKER_ENV, **run.worker_env, **dict(pair.split("=", 1) for pair in run.args.worker_env)}
    return {k: v for k, v in env.items() if v}


def _sweep(run: _Run, processes: int, emit: Any) -> None:  # noqa: ANN401
    name = f"p{processes}" + (f"-{run.args.label}" if run.args.label else "")
    store, sampler = f"{run.args.out}/{name}/reflectance.zarr", BoxSampler()
    sampler.start()
    launched = time.monotonic()
    with BlockPool(processes, env=_worker_env(run)) as pool:
        start_s = time.monotonic() - launched
        windows = [(w.y0, w.y1, w.x0, w.x1) for w in run.run_windows]
        run.roi_pixels = sum(pool.run(_roi_pixels, ((run.args.roi, w) for w in split_windows(windows))))
        first = last = time.monotonic()
        written = batches = 0
        for ready, stall in pipelined(run.batches(processes), functools.partial(run.prepare, pool)):
            if ready.rejected:
                log.info("%d date(s) failed the coverage gate", ready.rejected)
            if not ready.days:
                continue
            if not written:
                create_empty_store(
                    store,
                    roi=run.roi,
                    times=np.array([], dtype="datetime64[ns]"),
                    var_dtypes=dict(ready.days[0][1].dtypes),
                    tile_id=run.args.roi,
                    crs=run.roi.native_crs,
                    chunks=INGEST_CHUNKS,
                    baselines={},
                    manifest=None,
                    repo=open_or_create_repo(store)[0],
                )
            # Skipped if the next batch's gate got to the pool first, so `restarted` records what happened.
            workers, due = pool._executor, batches % 2 == run.args.restart_batches
            if run.args.restart_batches is not None:
                pool.restart_above_gib = 0 if due else math.inf
            row = _write_batch(run, pool, store, ready) | {"restarted": pool._executor is not workers}
            if run.args.restart_batches is not None:
                pool.restart_above_gib = math.inf  # not between a late gate's reads
            batches += 1
            now = time.monotonic()
            written += len(ready.days)
            emit(
                {
                    "kind": "batch",
                    "variant": name,
                    "processes": processes,
                    "dates": [d for d, _ in ready.days],
                    "build_s": round(ready.build_s, 1),
                    "gate_s": round(ready.gate_s, 1),
                    "stall_s": round(stall, 1),
                    "cycle_s": round(now - last, 1),
                    **row,
                    **sampler.over(last, now),
                }
            )
            last = now
    sampler.stop()
    emit(
        {
            "kind": "sweep",
            "variant": name,
            "processes": processes,
            "store": store,
            "pool_start_s": round(start_s, 1),
            "dates": written,
            "total_s": round(last - first, 1),
            "s_per_date": round((last - first) / written, 1),
            "usd_per_date": round((last - first) / written / 3600 * run.args.usd_per_hour, 4),
            **sampler.over(first, last),
        }
    )


# ------------------------------------------------------------------------------------- comparison


@functools.cache
def _root(store: str) -> zarr.Group:
    return zarr.open_group(open_repo(store).readonly_session("main").store, mode="r")


def _differs(job: tuple[str, str, str, int, tuple[int, int, int, int]]) -> tuple[str, int, int, int]:
    """``(array, pixels compared, pixels that differ, largest difference)`` for one chunk of two stores."""
    left, right, name, t, (y0, y1, x0, x1) = job
    a, b = (np.asarray(cast("zarr.Array", _root(s)[name])[t, y0:y1, x0:x1]).astype(np.int64) for s in (left, right))
    gap = np.abs(a - b)
    return name, int(((a != 0) | (b != 0)).sum()), int((gap != 0).sum()), int(gap.max())


def _described(root: zarr.Group) -> dict[str, str]:
    """Everything a store holds besides its pixels, by name: attributes, array layouts and small arrays."""
    out: dict[str, str] = {}

    def add(key: str, value: Any) -> None:  # noqa: ANN401
        if isinstance(value, dict):
            for k, v in value.items():
                add(f"{key}/{k}", v)
        else:
            out[key] = json.dumps(value, default=str)

    add("attrs", dict(root.attrs))
    for name, array in root.arrays():
        add(f"{name}/attrs", dict(array.attrs))
        add(f"{name}/layout", [array.shape, str(array.dtype), array.chunks, array.shards])
        if array.ndim != 3:  # granule lists, skipped days and coordinates
            add(f"{name}/values", np.asarray(array[...]).tolist())
    return out


def _metadata_differences(a: zarr.Group, b: zarr.Group) -> dict[str, list[str]]:
    """What :func:`_described` finds different, with each side's value from just before the first difference."""
    left, right = _described(a), _described(b)
    out: dict[str, list[str]] = {}
    for key in sorted(left.keys() | right.keys()):
        sides = [side.get(key, "absent") for side in (left, right)]
        if sides[0] != sides[1]:
            start = max(0, len(os.path.commonprefix(sides)) - 60)
            out[key] = [side[start : start + 200] for side in sides]
    return out


def _same_contents(a: zarr.Group, b: zarr.Group) -> tuple[int, list[str]]:
    """How many dates two stores hold, and their data arrays' names. Refuses stores that do not hold the same."""
    left, right = (
        (np.asarray(cast("zarr.Array", g["time"])[:]).tolist(), sorted(n for n, arr in g.arrays() if arr.ndim == 3))
        for g in (a, b)
    )
    if left != right or not left[0]:
        raise SystemExit(f"the stores do not hold the same dates and arrays: {left} against {right}")
    return len(left[0]), left[1]


def _compare(args: argparse.Namespace, emit: Any) -> None:  # noqa: ANN401
    left, right = args.compare
    a, b = _root(left), _root(right)
    dates, names = _same_contents(a, b)
    _, windows, _ = run_live_windows(args.roi)
    tiles = list(split_windows([(w.y0, w.y1, w.x0, w.x1) for w in windows]))
    jobs = [(left, right, n, i, w) for i in range(dates) for n in names for w in tiles]
    totals = {n: [0, 0, 0] for n in names}
    with ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn")) as pool:
        for name, seen, wrong, largest in pool.map(_differs, jobs, chunksize=16):
            row = totals[name]
            row[0], row[1], row[2] = row[0] + seen, row[1] + wrong, max(row[2], largest)
    emit(
        {
            "kind": "compare",
            "left": left,
            "right": right,
            "dates": dates,
            "chunks": len(jobs),
            "arrays": totals,
            "metadata": _metadata_differences(a, b),
        }
    )


def main() -> None:
    """Parse arguments and run one mode."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roi", required=True)
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--end", default="2024-01-07")
    p.add_argument("--out", required=True, help="prefix for the stores and results.jsonl")
    p.add_argument("--processes", default="192", help="comma-separated process counts to sweep")
    p.add_argument("--blocks-per-process", type=int, default=4, help="a batch's budget, in blocks a process")
    p.add_argument("--batch-dates", type=int, default=16, help="the most dates one commit holds")
    p.add_argument("--label", default="", help="names this variant's store and rows")
    p.add_argument(
        "--worker-env", action="append", default=[], metavar="K=V", help="override a pool setting; K= drops it"
    )
    p.add_argument("--usd-per-hour", type=float, default=8.34624, help="the box's price (c9g.48xlarge on demand)")
    p.add_argument("--provenance", action="store_true")
    p.add_argument(
        "--restart-batches",
        type=int,
        choices=(0, 1),
        help="replace the workers before every second batch, from the first (0) or second (1), and at no other time. "
        "Run both and compare each date with itself to price a restart",
    )
    p.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two finished stores instead")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    rows: list[dict[str, Any]] = []

    def emit(row: dict[str, Any]) -> None:
        rows.append(row)
        print("RESULT " + json.dumps(row), flush=True)

    from tessera_embeddings.providers.aws.credentials import iam_icechunk_credentials, shared_role_credentials

    # The production credential path: every fork a worker unpickles resolves the box's role through it.
    on_s3 = args.out.startswith("s3://")
    role = credentials_provider(iam_icechunk_credentials) if on_s3 else contextlib.nullcontext()
    shared = shared_role_credentials() if on_s3 else contextlib.nullcontext({})
    with role, shared as worker_env, manifest_split(INGEST_MANIFEST_SPLIT):
        if args.compare:
            os.environ.update({**WORKER_ENV, **worker_env})  # for the comparison's own processes
            _compare(args, emit)
        else:
            run = _load_run(args, worker_env)
            for processes in map(int, args.processes.split(",")):
                _sweep(run, processes, emit)
    with fsspec.open(f"{args.out}/results-{int(time.time())}.jsonl", "w") as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)


if __name__ == "__main__":
    main()
