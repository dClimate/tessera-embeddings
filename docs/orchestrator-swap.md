# Running without Prefect

Prefect is the **reference orchestrator** for `tessera_embeddings`,
not a requirement. The architecture is designed so the flow layer
can be replaced without touching domain code. This doc walks through
exactly what that means in practice, using **Dagster as the worked
example**.

## The contract

```
┌──────────────────────────────────────────────────────────────┐
│ Layer 3:   Orchestrator-specific definitions                 │
│            (Prefect @flow / Dagster job / Airflow DAG / …)   │
│  --- swap this layer ---                                     │
└──────────────────────────────────┬───────────────────────────┘
                                   │ delegates to
┌──────────────────────────────────▼───────────────────────────┐
│ Layer 2:   Thin task shells                                  │
│            Pull `log` from orchestrator context, start the   │
│            workers, call domain function, result to dict.    │
│  --- rewrite this layer (~20 LOC per task) ---               │
└──────────────────────────────────┬───────────────────────────┘
                                   │ delegates to
┌──────────────────────────────────▼───────────────────────────┐
│ Layer 1:   Domain functions                                  │
│            Plain Python; workers and log as parameters.      │
│  --- you don't touch this ---                                │
└──────────────────────────────────────────────────────────────┘
```

Layers 1 and 2 are unchanged across orchestrators. Only Layer 3
needs rewriting.

## The Prefect reference

The S2 ingest flow only calls a task shell:

```python
# src/tessera_embeddings/orchestration/prefect/flows/ingest_s2_roi_reflectance.py
@flow(name="ingest_s2_roi_reflectance")
def ingest_s2_roi_reflectance(*, roi_zarr_path, start_date, end_date, store_path, processes=4, ...):
    return process_roi_reflectance(roi_zarr_path=roi_zarr_path, ..., processes=processes)
```

And the @task shell gathers what the domain function cannot make for itself:

```python
# src/tessera_embeddings/orchestration/prefect/tasks/ingest.py
from prefect import get_run_logger, task

from tessera_embeddings.ingest.block_pool import BlockPool
from tessera_embeddings.ingest.s2_roi import ingest_s2_roi_reflectance


@task(name="process-roi-reflectance")
def process_roi_reflectance(*, roi_zarr_path, start_date, end_date, store_path, processes, ...):
    with BlockPool(processes) as pool:        # ← worker processes, in this container
        result = ingest_s2_roi_reflectance(   # ← the domain function
            roi_zarr_path=roi_zarr_path,
            start_date=start_date,
            end_date=end_date,
            store_path=store_path,
            pool=pool,
            log=get_run_logger(),             # ← from Prefect context
            ...
        )
    return asdict(result)
```

The real shell also gives the workers this machine's role when the stores are on S3
([authentication.md](ingest/authentication.md#the-projects-own-bucket-is-read-and-written-with-the-iam-role)).

## The Dagster equivalent

Same domain function, different glue. Sketch:

```python
# my_dagster_project/orchestration/dagster/ops/ingest.py
from dagster import OpExecutionContext, job, op

from tessera_embeddings.ingest.block_pool import BlockPool
from tessera_embeddings.ingest.s2_roi import ingest_s2_roi_reflectance


@op
def process_roi_reflectance(
    context: OpExecutionContext,
    roi_zarr_path: str,
    start_date: str,
    end_date: str,
    store_path: str,
    processes: int,
) -> dict:
    """Dagster op shell. Takes the logger from context; delegates to domain."""
    with BlockPool(processes) as pool:
        result = ingest_s2_roi_reflectance(   # ← same domain function
            roi_zarr_path=roi_zarr_path,
            start_date=start_date,
            end_date=end_date,
            store_path=store_path,
            pool=pool,
            log=context.log,                  # ← from Dagster context
        )
    return asdict(result)


@job
def ingest_s2_roi_reflectance_job():
    process_roi_reflectance()
```

Inference is the stage with a cluster to manage. Its provider, `ray_cluster`, is a context manager, so it
wraps into a Dagster `@resource` the same way it sits in the Prefect flow's body.

## What changed

```
                              Prefect              Dagster
                              ─────────            ─────────
flow definition               @flow                @job
task definition               @task                @op
logger                        get_run_logger()     context.log
ingest workers                BlockPool            BlockPool
Ray cluster lifecycle         inside @flow body    @resource (also a ctx manager)
parameter passing             function args        op inputs / config
result conversion             dataclass→dict       dataclass→dict
```

Note what **didn't** change:

* The domain function (`ingest_s2_roi_reflectance` from
  `tessera_embeddings.ingest.s2_roi`) is identical.
* The worker pool (`BlockPool` from
  `tessera_embeddings.ingest.block_pool`) is identical.
* The result dataclass (`IngestResult`) is identical.
* The error handling, the retry policy (tenacity, inside the domain
  function), the credential refresh logic — all unchanged.

## How to verify it works

The **parity contract**: your adapter must produce identical output
to `runners/plain.py` for the same inputs.

```
┌──────────────────────┐       ┌──────────────────────┐
│   plain.py           │       │   your adapter       │
│  (no orchestrator)   │       │  (Dagster job)       │
│                      │       │                      │
│  identical inputs    │       │  identical inputs    │
│         │            │       │         │            │
│         ▼            │       │         ▼            │
│  identical domain    │       │  identical domain    │
│  function call       │       │  function call       │
│         │            │       │         │            │
│         ▼            │       │         ▼            │
│  output Zarr A       │  ===  │  output Zarr B       │
└──────────────────────┘       └──────────────────────┘
                  │                    │
                  └────────┬───────────┘
                           ▼
              assert_zarr_equivalent(A, B)
              from tests/parity/helpers.py
```

To accept a community adapter, we require this test to pass in CI.
See [`tests/parity/adapter_template/`](../tests/parity/adapter_template/)
for the starter template.

## Other orchestrators

Same pattern works for:

| Orchestrator | Layer-3 idiom | Layer-2 fetch idiom |
|---|---|---|
| Prefect | `@flow` + `@task` | `get_run_logger()` |
| Dagster | `@job` + `@op` | `context.log` |
| Airflow | `DAG` + `PythonOperator` | `**context['ti'].kwargs`, custom hooks |
| Flyte | `@workflow` + `@task` | `flytekit.current_context()` |
| Argo Workflows | YAML + container steps | env vars / mounted secrets |
| Kubeflow Pipelines | `@dsl.pipeline` + `@func_to_container_op` | passed-in args |

The Layer-1 domain functions don't care which one you pick.

## What we accept upstream

Community-maintained orchestrator adapters land in
`src/tessera_embeddings/orchestration/<adapter_name>/` with a parity
test under `tests/parity/<adapter_name>/`. Maintenance commitment is
required — see the README's "Contributing" section.

An adapter under `orchestration/<adapter_name>/` sits in the
`orchestration` layer of [`.importlinter`](../.importlinter), so it may
import the domain and providers and nothing may import it. Its own
framework imports trip nothing; Prefect stays forbidden outside
`orchestration/prefect/`, so the adapter must not reach Prefect either.
