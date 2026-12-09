# Provenance publication at zone scale

**Status.** Measured on the v2 campaign in prod on 2026-12-09, on the first two zone-years to publish
a provenance record at full size (48N-2020, run `v2-utm48n-2020-6475fba4`, and 37N-2020, run
`v2-utm37n-2020-75222f28`). The change it motivated, running the copy beside the shard write on a
wider pool and raising the trailing-assembly ceiling, is in the PR that adds this document.

## Summary

- **Publication takes about nine hours on a dense zone-year,** not the hour and a half the dev test
  projected. A cell's trailing assembly (publication, then the shard write) then takes 13–15 hours
  against about 8 hours of inference, so the assembly backlog grows with every dense cell.
- **It is bound by processor time on eight threads,** not by S3 or memory. The task has 32 vCPUs and
  used 8 of them.
- **Each shard's copy writes every slot of the mosaic's time axis,** 306–366 slots for v2, whatever
  the shard's own date count. That is why the dev rate (about 120 slots, 3,000 shards) did not
  carry over.
- **The old 6-hour trailing-assembly ceiling could not hold a dense cell:** in a final backlog drain
  the cell would be abandoned, re-dispatched, restart its copy from nothing and be abandoned again.
- **The fix:** the campaign's chained fill now copies on 24 threads beside the shard write, the
  write's merge and commits wait for the record, and the ceiling is 8 hours.

## What was measured

**Phases.** From the fill runner's log (CloudWatch `/ecs/global-tessera-prod`) and the S3 listing of
`provenance/pixel_sources.icechunk/`:

| | 48N-2020 | 37N-2020 |
|---|---|---|
| live tiles, all staged | 9,057 | 9,315 |
| inference, queued to staged | 05:10:39Z to 13:16:22Z, 8.1 h | 04:56Z to 14:08:02Z |
| opening the staged tiles, granule tables, group creation | 13:16:22Z to 13:30:58Z, 14.6 min | 14:08:02Z to 14:24:20Z, 16.3 min |
| copy rate | 43.6 objects/min, steady | about the same; the two did not slow each other |
| objects per tile | 2.57 (200-tile sample: every tile has optical, 62% ascending, 95% descending) | 2.6 |
| copy, projected from the rate | 9,057 / 17.0 tiles/min = 8.9 h | |

The opening phase is a serial loop over the staged tiles, about 0.2 vCPU, so it is latency, not work.

**What bounds the copy.** Container Insights for the `yield-tessera-assembly-large-flow-runner-prod`
family (Fargate ARM64, 32 vCPU / 244 GiB; the metrics carry no task dimension, only the family's
per-minute maximum):

| | before publication | during the copy |
|---|---|---|
| CPU, maximum per minute | 30–40 units (0.03 vCPU) | 7,500–8,260 units, i.e. 8 vCPU busy |
| memory, maximum | 1.4 GB | 11–12 GB of 244 |
| network | negligible | 4 MB/s in, 2.3 MB/s out |

Eight threads use eight cores, so the copy is processor-bound at its pool width, and the interpreter
lock does not bind at eight. Whether it scales linearly past eight is not measured.

**Why a shard costs what it does.** A shard's planes are read per date (about 6 MB in about 190
objects), checked, and written as one sharded object holding every slot of the mosaic's axis: for
48N-2020 a 3.07 GB optical year, 2.57 GB ascending and 3.07 GB descending in memory, mostly zeros,
compressed to a median 2.1 MB object (10th percentile 0.8 MB, 90th 5.0 MB, largest 16 MB). On an
M3 Max, one thread, one three-sensor tile (`chunk_389_1`) took 3.6 s to build and encode those years
and 2.2 s for the checks; on the runner the same work is about 28 core-seconds per tile. The cost
scales with slots times shard area, not with the dates the shard has.

## What it cost before the fix

- **The backlog.** Admission to inference is unbounded and nothing waits on an assembly, so the GPUs
  and ingest are unaffected; but a dense cell's trailing assembly (about 0.25 h + 8.9 h + the write)
  outran its 8 hours of inference by 4–7 hours, and every queued cell kept its mosaic (about 14 TB
  on average) and staging (about 6.7 TB for 48N-2020) until it landed: about $15 a day per dense
  cell at S3 Standard prices (estimate).
- **The ceiling.** `TRAILING_ASSEMBLY_CEILING_S` applies to each assembly in the final backlog drain.
  At 6 hours a dense cell could never pass it, and a re-dispatched dense cell resumes straight into a
  drain, so it would be abandoned on every attempt.
- **Retries.** A transient error anywhere in nine hours of copy restarted the whole copy (three
  attempts at the publication level, the run's group rewritten).

## Can the assembly box be shared?

The v1.1 measurements of a 32-worker shard write on this runner family
([`../assembly/what-bounds-assembly-2026-09-09.md`](../assembly/what-bounds-assembly-2026-09-09.md)):
peak memory 93.5 GiB, CPU reaching 99.7% of 32 vCPU at moments, and 0.75–0.83 core per worker on
average, so about 24–27 of the 32 vCPUs. The box is processor-bound, not memory-bound: the copy
adds about 1.4 GB per thread. A v2 shard write has not yet been measured.

With W the write's hours on its own, about 26 cores of it, and the copy's 71 core-hours (8 vCPU ×
8.9 h), the options for a dense cell (estimates):

| option | dense cell | what it needs |
|---|---|---|
| today: copy on 8 threads, then the write | 0.25 + 8.9 + W, 13–15 h | |
| (a) a larger runner | | nothing larger on Fargate: 32 vCPU / 244 GiB is its largest task, and this cluster has only Fargate capacity. EC2 capacity in yield-embeddings infra |
| (b) the copy on its own task | about max(W, 2.5 h) | a second 32 vCPU task per dense cell for about 2.5 h, and a cross-task wait for the record: yield-embeddings infra plus dispatch code |
| (c) the copy first, on most of the box | 2.5 + W, 6.5–8.5 h | a wider pool |
| (c') the copy beside the write, on the same box | at least (71 + 26 W) / 30 cores, 5.8–7.6 h for W = 4–6 h | a wider pool and the gate below |

(c') wins over (c) only by the cores the write leaves idle, about an hour per dense cell, but it costs
no infrastructure and is all in this library, so it is what shipped; (b) is the follow-up if the
48N-2020 write measures W at about 6 hours or more, which would leave (c') within the hour of the
new ceiling. Opening the staged tiles adds minutes now that it runs on the pool, not the quarter of
an hour it took serially. Twenty-four copy threads keep memory near half the box (94 + 34 GiB) and give the copy
most of the processor once the write has finished.

## The change

- `publish_provenance(copy_workers=…, stop=…)`: the staged tiles are opened on the pool too, and
  each shard's copy is retried on its own under the store-write policy.
- `assemble_zone_year(provenance_copy_workers=…)`, set to 24 by the campaign's chained fill: the copy
  starts on a thread beside `assemble_global`, and the write's `before_merge` waits for it after the
  forks finish and before the merge, inside the catch-up timer, so the waiting session stays cheap to
  keep current and the fork-stall watchdog, which watches only the forks, is untouched. Unset, the
  record is published before the write, as before.
- Failures: a failed copy raises at `before_merge` and nothing merges or commits; a failed write
  stops the copy, joins it and re-raises the write's error, logging the copy's own failure if it had
  one. Staging and mosaics are kept, as for any failed assembly. The store root's inference-stack
  stamp (`claim_root_stack`) can now land before the copy has finished; it is not a shard commit, so
  no reader reaches the run through it.
- `TRAILING_ASSEMBLY_CEILING_S` is 8 hours. It still applies per assembly and resets on each
  completion.

ADR 035 decision 6 and the plan's rule 3 require the record to be published before the run's shards
commit, not before they are written; the gate keeps exactly that.

## Still to measure

- The v2 shard write's own time, CPU and memory, from 48N-2020's `ASSEMBLY_SUMMARY`. It decides
  whether 8 hours has enough margin and whether (b) is needed.
- Whether the copy scales from 8 to 24 threads, from the first cell published after deploy.

## Follow-ups

- A re-dispatched cell still restarts its copy from nothing; resuming it would need the uncommitted
  session, which dies with the process.
- Radar planes record "index names a granule, no data" as rejected in some strips and absent in
  others; tracked in its own issue.
