# Provenance publication at zone scale

**Status.** Measured on the v2 campaign in prod on 2026-12-09: the first two zone-years to publish a
provenance record at full size (48N-2020, run `v2-utm48n-2020-6475fba4`, and 37N-2020, run
`v2-utm37n-2020-75222f28`), and a benchmark on the campaign's own runner shape reading 48N-2020's
staged tiles. The change it motivated, copying on forked processes and raising the trailing-assembly
ceiling, shipped in [#293](https://github.com/dClimate/tessera-embeddings/pull/293) with the copy
beside the shard write on the fill's own task. The first live readings of that shared task, on
2026-12-10, moved the copy to a task of its own, its own Prefect flow run, in the PR that adds the
section on them.

## Summary

- **Publication took 7.8 hours on a dense zone-year,** not the hour and a half the dev test
  projected, and the shard write after it 1.3 hours: 9.1 hours of trailing assembly against 8.1 of
  inference, so the assembly backlog grew with every dense cell.
- **Threads cannot speed it up.** One process copies at most about eight cores' worth, however many
  threads it has: every zarr call in a process queues behind that process's single event-loop
  thread. Eight threads and twenty-four copied at the same rate.
- **Processes do.** Spawned processes, each writing into a fork of one session as the shard write
  does, scale nearly linearly to 16 and saturate the 32-vCPU box at 24–32: about 3.6 times the
  thread rate at 24.
- **Each shard's copy writes every slot of the mosaic's time axis,** 306–366 slots for v2, whatever
  the shard's own date count, which is why the dev rate (about 120 slots) did not carry over.
- **The old 6-hour trailing-assembly ceiling could not hold a dense cell:** in a final backlog drain
  the cell would be abandoned, re-dispatched, restart its copy from nothing and be abandoned again.
- **Sharing the fill's task slowed the write by about a quarter** in its first live readings, and
  held provenance to 3.5–4 hours: the two compete for the same 32 vCPUs.
- **The change:** each run's provenance is a `publish-zone-provenance` flow run on a 32 vCPU task of
  its own, on 32 processes, started by the fill when the run's assembly starts. The fill's task only
  writes, and commits without waiting for provenance; a run's staging and mosaics are kept until its
  record exists. The ceiling is 12 hours. Estimated dense cell: the write about 1.3 hours and
  provenance about 2 hours, side by side.

## What was measured in the campaign

**Phases.** From the fill runner's log (CloudWatch `/ecs/global-tessera-prod`) and the S3 listing of
`provenance/pixel_sources.icechunk/`:

| | 48N-2020 | 37N-2020 |
|---|---|---|
| live tiles, all staged | 9,057 | 9,315 |
| inference, queued to staged | 05:10:39Z to 13:16:22Z, 8.1 h | 04:56Z to 14:08:02Z, 9.2 h |
| opening the staged tiles, granule tables, group creation | 13:16:22Z to 13:30:58Z, 14.6 min | 14:08:02Z to 14:24:20Z, 16.3 min |
| objects per tile | 2.57 (200-tile sample: every tile has optical, 62% ascending, 95% descending) | 2.6 |
| copy, 8 threads | 13:30:58Z to its commit at 21:02:21Z, 7.52 h: 20.1 tiles/min | ran alongside; the two did not slow each other |
| shard write, 32 workers (`ASSEMBLY_SUMMARY`) | 21:04:25Z to its commit at 22:22:12Z: 4,665 s, 1.30 h | |

The opening phase was a serial loop over the staged tiles, about 0.2 vCPU: latency, not work.
**Corrected in place:** this table first gave the copy as "projected 8.9 h" from 17 tiles/min, a
rate read in the copy's first two hours; the whole copy averaged 20.1 and took 7.52 h.

**The shard write.** Its 32 workers used 87,137 CPU-seconds over 4,665 s, 18.7 cores on average
(0.58 per worker); the runner family's per-minute maximum during it had a median of 20.3 vCPU, a
peak of 24.1, and a memory peak of 79 GiB.

**The runner during the copy.** Container Insights for the `yield-tessera-assembly-large-flow-runner-prod`
family (Fargate ARM64, 32 vCPU / 244 GiB; the metrics carry no task dimension, only the family's
per-minute maximum):

| | before publication | during the copy |
|---|---|---|
| CPU, maximum per minute | 30–40 units (0.03 vCPU) | 7,500–8,260 units, i.e. 8 vCPU busy |
| memory, maximum | 1.4 GB | 11–12 GB of 244 |
| network | negligible | 4 MB/s in, 2.3 MB/s out |

**Corrected in place:** this document first read the 8 busy vCPUs as "bound by processor time on
eight threads", one core per thread, and so projected that 24 threads would copy three times as fast.
The benchmark below shows eight cores is the ceiling of one process, not of eight threads: 24 threads
also kept about eight cores busy, at the same rate.

**Why a shard costs what it does.** A shard's planes are read per date (about 6 MB in about 190
objects), checked, and written as one sharded object holding every slot of the mosaic's axis: for
48N-2020 a 3.07 GB optical year, 2.57 GB ascending and 3.07 GB descending in memory, mostly zeros,
compressed to a median 2.1 MB object (10th percentile 0.8 MB, 90th 5.0 MB, largest 16 MB). On an
M3 Max, one thread, one three-sensor tile (`chunk_389_1`) took 3.6 s to build and encode those years
and 2.2 s for the checks. The cost scales with slots times shard area, not with the dates the shard
has.

## The benchmark: threads against processes

**Method.** One Fargate task on the campaign's runner task definition
(`yield-tessera-assembly-large-flow-runner-prod:4`: 32 vCPU / 244 GiB, ARM64, the prod image),
2026-12-09 17:19–17:40Z. It read 96 staged tiles of 48N-2020, a seeded random sample, read-only, and
copied them with the production `_copy_shard` into an icechunk repo on the task's own disk: on one
process with N threads (`tN`), or on N spawned processes, each copying its share serially into a
fork of one session (`pN`). Rate is tiles over the arm's wall clock, including process start-up;
cores busy is the process tree's CPU time over that wall clock; memory is the peak resident total of
the tree, sampled each second. Script: `bench_copy.py` in the investigation's scratch directory, not
kept in the repository.

| arm | tiles/min | cores busy | core-seconds per tile | peak memory |
|---|---|---|---|---|
| t8 | 20.0 | 7.2 | 21.7 | 14.7 GiB |
| t24 | 22.0 | 8.0 | 21.7 | 33.0 GiB |
| p8 | 37.4 | 13.9 | 22.3 | 18.9 GiB |
| p16 | 63.3 | 24.4 | 23.1 | 39.9 GiB |
| p24 | 72.4 | 28.5 | 23.6 | 60.7 GiB |
| p32 | 75.2 | 30.0 | 24.0 | 72.8 GiB |

- **Threads plateau at one process's eight cores.** t24 copies 10% faster than t8 for 2.2 times the
  memory. The campaign's 8 threads averaged 20.1 tiles/min, the benchmark's t8 20.0, so the
  benchmark's local disk in place of S3 does not change the rate.
- **A process uses nearly two cores** (p8: 13.9), its event-loop thread beside its own, so 16
  processes already use 24 cores and 24 saturate the box. p24 to p32 adds 4%.
- **Memory is about 2.5 GiB per process,** not the 6–9 GiB a full year per sensor at once would
  suggest: a process holds one sensor's year at a time.

**Beside a stand-in for the write.** The same task shape, 2026-12-09 19:01–19:10Z, with 26 busy-loop
processes beside the copy, measured at 26.0 cores before each arm. (A first attempt at these arms is
void: its stand-in never started.)

| arm | tiles/min | copy cores | stand-in cores during the arm | peak memory |
|---|---|---|---|---|
| p16 + 26 | 33.6 | 12.8 | 19.1 | 38.0 GiB |
| p24 + 26 | 40.3 | 15.7 | 16.2 | 58.0 GiB |
| p32 + 26 | 46.6 | 18.4 | 13.4 | 70.4 GiB |

- **The box is shared, not added to:** copy and stand-in together keep 31.8–31.9 cores busy in every
  arm. More copy processes take more of it from the write, so the width moves cores between the two
  and leaves the pair's total time unchanged.
- **The write slows while both run,** from 26 cores to 13–19, and catches up once the copy is done.

**The shared task in prod, 2026-12-10.** The first two dense zone-years whose provenance ran on 24
processes beside the write, 37N-2019 and 47N-2019, read from the fill's log: the shard write was 19%
done after 20 minutes, against 78–86 minutes for a whole write alone, and provenance was 4–5% done
after 10 minutes. Carried forward at those rates, the write takes about 105 minutes, about 25% longer
than alone, and provenance 3.3–4.2 hours, above the 2.8–3 hours estimated below for the pair.

## Sizing the copy

The v1.1 measurements of a 32-worker shard write on this runner family
([`../assembly/what-bounds-assembly-2026-09-09.md`](../assembly/what-bounds-assembly-2026-09-09.md)):
peak memory 93.5 GiB, CPU reaching 99.7% of 32 vCPU at moments, and 0.75–0.83 core per worker on
average, about 24–27 of the 32 vCPUs. The v2 write of 48N-2020 above was lighter: 1.3 hours, 18.7
cores on average and 79 GiB at its peak.

**Memory is not the limit:** 24 copy processes (61 GiB) beside the write (79 GiB) peak near 140 GiB
of 244. **Processor time is.** The copy of a dense zone-year is about 59 core-hours (9,057 tiles ×
23.6 core-seconds at p24) and the write 24 core-hours (48N-2020's `worker_cpu_s`). Sharing the box,
with two of its 32 cores left for everything else, the pair needs about (59 + 24) / 30 = 2.8 hours,
and never less than the copy alone (estimates, for a cell like 48N-2020):

| | dense cell | what it needs |
|---|---|---|
| as first shipped: 8 threads, then the write | 7.8 + 1.3 = 9.1 h (measured) | |
| 24 processes, then the write | 0.1 + 2.1 + 1.3 = 3.5 h | this change, without the overlap |
| 24 processes beside the write | estimated 2.8–3 h until both are done; the commit lands when the write does. Read live: the write about 25% slower than alone, provenance 3.3–4.2 h | shipped in #293, replaced |
| provenance on its own task, 32 processes | about 2.0 h (75.2 tiles/min alone), beside a 1.3 h write on the fill's task | **shipped**: a second 32 vCPU task per marked run, a deployment in yield-embeddings, and a dispatch from the fill; whichever of the commit and the record lands second settles the run |
| a larger runner | | nothing larger on Fargate (32 vCPU / 244 GiB is its largest task, and the cluster has only Fargate capacity), so EC2 capacity in yield-embeddings infrastructure |

The loaded arms confirm the box-sharing arithmetic: the pair keeps all 32 cores busy, so the
estimate is the pair's total processor time over the box, whatever the width. That is why sharing
was chosen first: it needed no infrastructure. It was replaced because the write is the campaign's
tail, one trailing assembly per cluster, and every minute provenance takes from it delays the next
cell's commit; on a task of its own, provenance has the whole box and the write keeps its 1.3 hours.
On its own task the width is 32, not 24: alone the two differ by 4%, and nothing else needs the
cores. Up to about 20 provenance tasks run at once across 10 clusters (an assembly about every 1.3
hours per cluster, each provenance about 2 hours), 640 vCPU, far under the account's 25,000 vCPU
Fargate quota. A caller that names no width, as the `sweep-pending-provenance` flow does by default,
gets 8 processes, about 19 GiB, which fits the 64 GiB flow runner.

The ceiling is 12 hours, chosen before the write was measured: it holds even a cell that falls back
to publishing first on the old thread pool (9.1 hours for 48N-2020), and a ceiling below a dense
cell's whole assembly would re-dispatch that cell forever.

## The change

- **Provenance runs on processes.** `publish_provenance(copy_workers=…)` writes on that many spawned
  processes through `run_forked`, each taking a round-robin share of the shards into a fork of the
  run's session, merged before the commit; the staged tiles are opened on that many threads first.
  The fork-stall watchdog covers it as it covers the shard write.
- **Retries do not multiply.** Each shard is retried on its own under the store-write policy; when
  its attempts run out it raises `ProvenanceCopyFailedError`, which the publication-level retry
  does not retry.
- **On its own task, without holding the commit.** yield-embeddings registers a
  `publish-zone-provenance` deployment with `copy_workers=32` on the 32 vCPU / 244 GiB runner and
  names it to the chained fill as `provenance_deployment`. The fill dispatches it once per run id as
  the run's assembly starts, and the write commits and tags without waiting. #293's provenance
  thread beside the write, its one-at-a-time lock and the fill's closing wait for it are gone.
- `TRAILING_ASSEMBLY_CEILING_S` is 12 hours, still per assembly and reset on each completion.
- **The backlog is logged:** `Cell <zone>-<year> queued for trailing assembly: N cell(s) pending` and
  `Trailing assembly of <zone>-<year> starting: N cell(s) waiting behind it`.

How a run's staging and mosaics are kept until its record exists, what each failure leaves behind
and the `sweep-pending-provenance` flow are in the provenance section of the
[inference README](../../src/tessera_embeddings/inference/README.md). ADR 035 decision 6 and the
plan's rule 3 carry the rule and its history.

## Still to measure

- Provenance's rate on its own task and the write's time alone, from the first dense cells published
  after deploy.

## Follow-ups

- Provenance that is run again, by a retry or by the sweep, still starts from nothing; resuming it would
  need the uncommitted session, which dies with the process.
- Radar planes record "index names a granule, no data" as rejected in some strips and absent in
  others; tracked in its own issue.
