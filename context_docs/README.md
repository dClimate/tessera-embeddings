# context_docs/

**The rationale behind the code, not documentation of it.** Reference documentation lives in
`docs/`. Read this if you are trying to understand *why* the code looks the way it does, or if you
are proposing a change that conflicts with one of these decisions.

Two kinds of thing live here. **Decision records** are one page each and answer "why is X the way it
is?". **Stage records** are long-form and answer "what did we measure, what did it cost, what did we
try that failed?" — one per pipeline stage, so a question about ingest has exactly one place to go.

## Layout

```
context_docs/
├── corrections-register.md        EVERY withdrawn figure, grouped by how it went wrong
├── evaluation/                    testing changes on small areas: why these areas, what a run costs
├── test-suite-reduction/          this repo's own test suite: the 2026-11 reduction plan and
│                                  the record of what it did
│
├── decisions/                     Architecture Decision Records — 1 page each, append-only
│   ├── 001-thin-prefect-wrapping.md
│   ├── 002-shape-c-task-shells.md
│   ├── 003-tenacity-retries-not-prefect-native.md
│   ├── 004-duck-typed-providers.md
│   ├── 005-multi-lock-file-strategy.md
│   ├── 006-adapter-policy.md
│   ├── 007-icechunk-chunk-cache-disabled.md
│   ├── 008-global-store-architecture.md
│   ├── 009-native-cmr-granule-query.md
│   ├── 010-landmask-registry-coverage.md
│   ├── 011-campaign-zone-ingestion.md
│   ├── 012-validated-equivalence-for-inference-outputs.md
│   ├── 013-optional-s1-s2-only-pixels.md
│   ├── 014-architecture-rules-scan-the-package.md
│   ├── 015-regrouping-the-unit-tests.md
│   ├── 016-scripts-layout-and-shared-modules.md
│   ├── 017-no-antarctic-coverage.md
│   ├── 018-refuse-pixels-below-minimum-optical-depth.md
│   ├── 019-validation-modules-belong-in-the-library.md
│   ├── 020-boa-offset-applies-to-every-valid-dn.md
│   ├── 021-correct-the-boa-offset-per-image.md
│   ├── 022-resolve-the-roi-mask-credential-at-read-time.md
│   ├── 023-the-single-path-end-to-end-is-the-quickstart-run.md
│   ├── 024-spatial-transform-origin-is-the-pixel-corner.md
│   ├── 025-library-upgrades-ship-on-measured-usability-at-a-store-boundary.md
│   ├── 026-v1-1-runs-the-gru-it-was-trained-with.md
│   ├── 027-targeted-updates.md
│   ├── 028-embed-every-pixel-with-an-optical-observation.md
│   ├── 029-one-flow-per-ingest.md
│   ├── 030-forward-pass-reorderings-ship-at-a-store-boundary.md
│   ├── 031-the-v2-store-chunks-the-band-axis-at-16.md
│   ├── 032-v2-stores-name-their-axes-y-and-x.md
│   ├── 033-radar-overlaps-go-to-the-most-acquired-burst.md
│   ├── 034-an-acquisition-is-one-datastrip-of-one-pass.md
│   ├── 035-a-provenance-record-for-the-published-store.md
│   ├── 036-the-registry-folder-is-runs.md
│   ├── 037-v2-stores-use-the-utm-zones-layout.md
│   ├── 038-the-campaign-fills-a-utm-column-in-two-halves.md
│   ├── 039-architecture-rules-run-on-import-linter-and-ruff.md
│   ├── 040-new-code-is-gated-on-duplication-and-complexity.md
│   ├── 041-unit-tests-run-the-forked-writer-in-threads.md
│   ├── 042-chunked-graph-replay-ships-above-the-two-card-yardstick.md
│   ├── 043-a-per-class-gate-for-precision-changes.md
│   ├── 044-sentinel-2-reads-collection-1-where-it-is-complete.md
│   └── 045-sentinel-2-sources-are-chosen-per-calendar-year.md
│
├── campaign/                      THE GLOBAL CAMPAIGN — start here
│   ├── campaign-plan.md                        <- START HERE. What runs, with what settings, in
│   │                                              what order, and what to do when it breaks.
│   │                                              §11 is the authority map over everything else
│   ├── campaign-cost-model.md                  every cost, rate, fleet size and GPU-hour, plus
│   │                                              how work balances across N clusters (§5b)
│   ├── v2-campaign-cost.md                     what the 2019–2025 v2 campaign cost, by line, stage,
│   │                                              latitude, density, cloud and radar, and the rates
│   │                                              for costing a new campaign, zone or update
│   ├── v2-campaign-cost-by-zone.md             the same, for each of the 114 half-zones with land
│   ├── v2-campaign-cost-data/                  the timings behind both: every tile's GPU time and
│   │                                              every ingest run, as Parquet
│   ├── campaign-validation-and-monitoring.md   how each published cell is checked, and how a
│   │                                              finding reaches a person
│   ├── latin-america-update.md                 filling Latin America's 2024–2025 gaps and small
│   │                                              islands, the first targeted updates: why, cost,
│   │                                              checks, lessons
│   ├── radar-coverage-by-zone.md               which zones publish no usable radar, and why
│   │                                              three quarters of that is a polarisation choice
│   ├── stack-dev-verification.md               #219, #221 and #223 checked together on dev, and
│   │                                              what hole-aware reads save
│   └── update-dev-verification.md              targeted updates checked end to end on dev: only
│                                                  target shards change, holes match full inference
│
├── ingest/                        BUILDING THE MOSAICS
│   ├── campaign-ingest-measurements.md         what ingest costs, what made it faster, and what
│   │                                              limits it now — the graph budget, the catalogue
│   │                                              budget, live-tile cropping, region writes
│   ├── planetary-computer-dev-tests.md         Sentinel-2 from Planetary Computer on dev: pixels
│   │                                              agree, 3.5× slower, ~1.3 GB/s per address, costs
│   ├── source-read-failures.md                 fourteen ways a source read fails, the guard each
│   │                                              earned, and the retry budget they share
│   ├── solar-day-fusion-order.md               which scene or burst wins a contested pixel, and
│   │                                              why the optical answer was inverted for the
│   │                                              life of the code
│   └── split-datastrips.md                     why a pass split across datastrips keeps every
│                                                  granule, and what dropping one cost
│
├── inference/                     RUNNING THE ENCODER
│   ├── simplifying-the-strip-loader.md         the October 2026 loading experiments: what was
│   │                                              tried, measured and shipped — the simpler strip
│   │                                              loader on sharded mosaics, densest-first strips,
│   │                                              the forward-pass benchmark
│   ├── inference-on-gpus.md                    throughput, which cards may be rented, why the
│   │                                              batch is sized to the card, what the campaign
│   │                                              path itself measured, and what the v2 Large
│   │                                              student measured against that baseline (§7)
│   ├── validating-a-model-change.md            how a store is proved correct when the ENCODER
│   │                                              changed — the checks, their thresholds, and the
│   │                                              same-model ceiling they were calibrated from
│   ├── v1.1-against-the-published-store.md     what PR #98's precision fix did to v1.1: one
│   │                                              published tile re-made at three commits
│   ├── minimum-optical-depth.md                the one data-quality rule: embed any pixel with
│   │                                              one observation. Four measurement campaigns
│   ├── gpu-fleet-launch-throttling.md          why several clusters asking EC2 for GPUs at once
│   │                                              throttle each other, and the two bounds
│   ├── v2-on-blackwell.md                      the g7e (RTX PRO 6000) against the fleet's cards,
│   │                                              v2's fused add + LayerNorm, prep workers by host
│   │                                              size, outputs across cards, g7e capacity
│   ├── v2-chunked-graph-replay.md              v2 in small chunks replaying a CUDA graph: the
│   │                                              gain per card, chunk sizes, outputs, and the C++
│   │                                              encoder it came from
│   ├── fresh-worker-start.md                   a new worker's first minutes are its EBS volume
│   │                                              loading the AMI, and the mounted venv image that
│   │                                              removes them
│   ├── reduced-precision-inference.md          FP8 on the g6e: slower than bf16 at production
│   │                                              chunk sizes (0.89x, ceiling 1.02x), not adopted;
│   │                                              int8 on Intel AMX: ~g5 parity on spot, parked;
│   │                                              why the neighbour gate over-penalises
│   └── the-fleet-and-the-work-source.md        a fleet lives for one `run_inference` call, so a
│                                                  retry through a second call rebuilt one; the
│                                                  wind-down, and why the fleet is not held
│                                                  through the assembly backlog drain
│
├── assembly/                      WHEN AN ASSEMBLY STOPS
│   ├── assembly-wedges-during-fork-phase-2026-09-04.md   five fills froze in the shard-write tail
│   │                                                      for four days; the root cause, what was
│   │                                                      removed, and the two bounds kept
│   ├── icechunk-max-concurrent-requests-1-deadlock.md    the upstream fault behind it: a request
│   │                                                      cap of 1 deadlocks commit and rebase
│   └── what-bounds-assembly-2026-09-09.md                measured PER TASK at 16 and 32 workers:
│                                                          40 and 94 GiB peaks, and why a family
│                                                          metric cannot measure one task
│
└── storage/                       WRITING AND KEEPING THE RESULT
    ├── writing-to-the-global-store.md          assembly's fork pool, the session catch-up, the
    │                                              credential incident, why commits are ungated,
    │                                              and the registry published beside the store
    ├── reading-the-published-store.md          the reader's side: no credentials needed, what
    │                                              conforms, measured speeds in two regions, and
    │                                              what would surprise a consumer
    ├── conforming-to-the-zarr-conventions.md   which proj, spatial and geoemb versions the stores
    │                                              follow, how that is validated (not draft-07),
    │                                              and the fields deliberately left out
    ├── staging-identity-and-resume.md          what a run id identifies, and what resumes
    ├── registry-master.md                      the one registry consumers read: merged in place
    │                                              by every fill, tile by tile, never dropping an
    │                                              untouched tile; its checks, repair, versioned
    │                                              rollback, and the v1.1 equivalence check
    ├── registry-backfill.md                    how the 47% of registry rows the campaign left
    │                                              unmeasured were re-derived from the store, why
    │                                              that is a re-derivation rather than an
    │                                              estimate, and the v1.1 run
    ├── registry-provenance-plan.md             the provenance record: which granule supplied
    │                                              every pixel on every date, for reviewers new to
    │                                              the pipeline
    ├── provenance-dev-verification.md          its end-to-end dev test, and what it costs
    ├── provenance-at-zone-scale.md             how long publication takes on a dense v2 zone-year,
    │                                              why threads cannot speed it up, and the copy on
    │                                              processes beside the shard write
    ├── provenance-dropped-radar-patch.md       the one-off fix for radar dates the loader dropped
    │                                              before #294: what changes, commit, rollback
    └── icechunk-api-ledger.md                  signatures and gotchas the scale tests earned
```

## How to read these

**Decision records** have a fixed shape — Context, Decision, Rejected alternatives, Consequences —
so you can scan to the part you need. They are **append-only**: supersede one with a new record
rather than editing it in place.

**Stage records** are grouped by the pipeline stage they belong to, which is also how the code is
grouped. Each one is the single place for its subject: what was measured, what each change bought,
what was tried and abandoned, and what is still open. They carry their own withdrawn claims beside
the corrected ones, on purpose — a reader who sees only the final number learns nothing about how it
went wrong.

**The corrections register** is the index over everything this programme has published and then
withdrawn, grouped by the eight mechanisms that produced them rather than by which file they sit in.
It does not replace the withdrawals themselves, which stay beside the claims they correct; it exists
because the same mistake has recurred across documents that never cite each other, and no single
document can see that. **Read it before publishing a figure or quoting one.**

**For the global campaign specifically**, [`campaign/campaign-plan.md`](campaign/campaign-plan.md)
is the entry point: what will run, with what settings, at what cost, and what is still open. It
links onward to the sizing, cost and ingest evidence rather than restating it, and its §11 states
which document is authoritative for what.

## Conventions

**One subject, one file.** If a finding belongs to ingest, it goes in the ingest record — not in a
new document that the ingest record then has to cite. The corpus reached 29 topical files once, and
the cost was not the reading: it was that a superseded number could sit uncorrected in a neighbouring
file for weeks. Add a section, not a file.

**Name a file for its subject, not for when it was written.** Dates belong inside the document, on
the measurement they qualify.

**Keep the layout block above current** — add a row in the same commit that adds a file, and remove
one in the same commit that removes a file. There is no test enforcing this, deliberately: the
documentation tree is not a subject for the test suite.

## When to add a new ADR

- A change PR conflicts with an existing ADR.
- A change adds a new architectural constraint future contributors need to know about.
- Multiple PRs have hit the same surprise; the ADR makes the reasoning durable.

We don't write ADRs for trivial choices (variable names, file layout) — only for decisions that
shape multiple components or constrain future work.
