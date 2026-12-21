# docs/

**How to use this library.** Everything here answers "how do I run it, configure it, or plug it
into my own stack?"

If your question starts with *why* — why is the code shaped like this, why was that number chosen,
what was tried and abandoned — you want [`context_docs/`](../context_docs/) instead.

## Which one do I want?

| you want to… | go to |
|---|---|
| run the pipeline for the first time | [`quickstart.md`](quickstart.md) |
| know what the configuration objects hold, and what each field does | [`configuration.md`](configuration.md) |
| get a working Python environment | [`environment-setup.md`](environment-setup.md) |
| stand up the reference orchestrator | [`prefect-setup.md`](prefect-setup.md) |
| run it on AWS | [`providers/aws.md`](providers/aws.md) |
| run it on something other than AWS | [`providers/adding-your-own.md`](providers/adding-your-own.md) |
| use a different orchestrator than Prefect | [`orchestrator-swap.md`](orchestrator-swap.md) |
| know which names are stable to import | [`public-api.md`](public-api.md) |
| read the published global dataset | [`global-store.md`](global-store.md); the v2 store, [`store-v2.md`](store-v2.md) |
| redo or fill part of a store you have already filled | [`updates.md`](updates.md) |
| check a model or pipeline change on small labelled areas before a global run | [`evaluation.md`](evaluation.md) |
| find out what the global dataset covers, and how well, without opening it | [`registry.md`](registry.md) (v2), [`registry-v1-1.md`](registry-v1-1.md) (v1.1) |
| find which satellite images went into a pixel's embedding | [`provenance.md`](provenance.md) |
| see what other people have built with TESSERA embeddings | [`example-uses-of-tessera.md`](example-uses-of-tessera.md) |
| choose between one area and the whole globe | [`single-vs-global.md`](single-vs-global.md) |
| work out why an ingest failed or is slow, or how it handles solar days, radar, Sentinel-2 copies and offsets, credentials or zone masks | [`ingest/`](ingest/README.md) |
| work out why the GPU is idle during inference, and which levers to reach for | [`inference-performance.md`](inference-performance.md) |
| read how a pipeline stage works internally | its package README, e.g. [`src/tessera_embeddings/ingest/README.md`](../src/tessera_embeddings/ingest/README.md) |
| understand *why* a design is the way it is | [`../context_docs/`](../context_docs/) |
| understand what the code *is* | the [top-level README](../README.md) |

## The difference, in one line each

**`docs/` is reference.** It describes the current state of the software and is expected to be
correct. If something here is wrong or stale, that is a bug — please say so.

**`context_docs/` is the record.** It holds decision records ("why is X the way it is?") and stage
records ("what did we measure, what did it cost, what did we try that failed?"). It is deliberately
historical: it keeps superseded figures next to the corrections that replaced them, because a
number you can still see, with its correction attached, cannot be quoted by accident. It is not a
description of how to use anything, and some of it describes code that no longer exists.

**The top-level [README](../README.md) is the overview** — what the library does, how it is
layered, and how the global embeddings store is shaped. Start there if you have not used the
project before.

## A note on numbers

Measurements do not belong in this directory. If you find a throughput figure, a cost, or a
benchmark here, it is either a short summary with a link, or it has drifted from
`context_docs/` and should be replaced by one.
[`ingest/performance.md`](ingest/performance.md) is the exception that proves the rule: it
carries a lot of figures, because a lever is useless without its price, and every one of them
cites the derivation in
[`campaign-ingest-measurements.md`](../context_docs/ingest/campaign-ingest-measurements.md)
rather than restating the working. The reason is that a figure quoted in two places
gets corrected in one of them — which has happened often enough in this repository to have its own
index, [`context_docs/corrections-register.md`](../context_docs/corrections-register.md).
