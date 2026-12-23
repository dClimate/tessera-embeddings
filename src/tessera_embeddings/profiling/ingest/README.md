# Ingest performance harness

> **Scope: the INGEST half of the pipeline** — the containers that download and mosaic S1/S2 into
> per-zone stores. For the inference half (the Ray / GPU fill), see
> [`../inference/`](../inference/README.md). Start at [`../README.md`](../README.md) for which harness to
> reach for.

An ingest leg is one container running its own worker processes, and everything it knows about its speed
is in its log. These tools read that log from CloudWatch. What the lines mean, and what bounds a leg, is in
[`docs/ingest/performance.md`](../../../../docs/ingest/performance.md).

Credentials come from the ambient AWS chain, so `export AWS_PROFILE=<your-profile>` once and the examples
below run as written; `--profile` / `--region` override per call. `--log-group` is whichever one your
deployment gives its ingest containers. Both tools need only CloudWatch Logs read access.

## The pool's health line

Every leg logs one every 30 seconds (`BlockPool._health`):

```
Block pool: busy=180/180 queued=172 blocks/s=11.40 mem=141.2GiB rx=2.90GB/s tx=0.41GB/s
```

- `busy` — processes with a block, of all of them. Low with `queued=0` means the pool is short of work, as at
  the end of a batch; it is not slow.
- `queued` — blocks waiting for a process.
- `mem` — what the leg's processes hold, shared libraries left out.
- `rx` / `tx` — the network interface's, which legs on one machine may share.

## Tools

- **`ingest_log_queries.py`** — a Logs-Insights query pack over a run's time window: per-date and per-batch
  timings, pool health and lost pools, and what came from outside (catalog HTTP retries by service and
  status, store-write retries, S3 SlowDown). `--list` shows the queries; it runs one, several, or all, and
  returns JSON.
- **`report.py`** — assembles the per-run **dossier** from that JSON: a markdown skeleton with an
  **Interpretation** section for the operator to fill in. Pure over the JSON — the raw JSON stays the system
  of record.

## Per-run workflow

```
export AWS_PROFILE=<your-profile>   # or add --profile <p> to each call below

te-ingest-log-queries --log-group <group> --since <t0> --until <t1> > logs.json
te-ingest-report --logs logs.json --run-id <id> --zone <z> --year <y> --processes <n> --out dossier.md
```

To time the pieces of an S2 ingest on one machine without Prefect, use
[`scripts/diagnostic/ingest_block_bench.py`](../../../../scripts/diagnostic/ingest_block_bench.py).
