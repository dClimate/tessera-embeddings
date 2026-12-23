# providers/

Cloud-substrate provisioning for the reference orchestration layer.

Each provider owns a concrete cloud (or local) implementation of the
one substrate the pipeline provisions:

* **Ray clusters** — for distributed GPU inference.

Ingest and assembly need no cluster. They run worker processes in the flow's own container, and what they
take from a provider is credentials (`aws/credentials.py`).

There is no abstract `Provider` base class — providers are
**duck-typed context managers** that yield substrate handles. The
contract is "what the orchestration layer calls", not "what an
interface declares":

```
with ray_cluster(log, ami_ssm_name=...) as resolved_yaml:
    # `ray.init()` already called by the context manager
    actors = [InferenceActor.options(num_gpus=1).remote(cfg, ckpt)
              for _ in range(num_actors)]
    ...
```

If your context manager has those shapes, the orchestration layer
doesn't care what's underneath.

## Layout

```
providers/
├── aws/                      Fully maintained AWS reference
│   ├── ray.py                ray_cluster + SSM-driven YAML resolution
│   ├── credentials.py        the role, for stores, masks and worker processes
│   ├── ecs.py                find and stop ECS tasks by flow run
│   ├── diagnostics.py        CloudWatch fetch_events for inference.diagnostics
│   ├── cluster.yaml.template Ray autoscaler template with INJECT comments
│   ├── cloudwatch-agent.json.tpl
│   └── gotchas.md            operational knowledge: AMI bake, teardown, etc.
└── local/                    Single-machine fallbacks
    └── ray.py                ray.init / ray.shutdown ctx manager
```

## When a provider is needed

```
flow runner (or plain.py)
        │
        │   with ray_cluster(...):                   ← provider call
        │       …                                     ← your work runs here
        │   # cluster torn down on exit
        │
        ▼
production: EC2 GPU instances (providers/aws)
local dev:  Ray in local mode (providers/local)
your cloud: fork a sibling directory; same context-manager shape
```

Providers are imported **explicitly** by the flow file —
`from tessera_embeddings.providers.aws.ray import ray_cluster`.
There's no plugin discovery, no entry-point magic, no `Provider`
factory. To swap clouds: edit the import.

## Adding a new cloud

Step-by-step in
[`docs/providers/adding-your-own.md`](../../../docs/providers/adding-your-own.md).
The short version:

1. Create `providers/<your_cloud>/`.
2. Implement `ray_cluster(...)` as a context manager yielding a handle
   compatible with the consumers in `orchestration/prefect/flows/`, and
   the credential callables the ingest's worker processes need.
3. If your cluster YAML / DAG-runner config differs from AWS's, ship
   templates next to the Python code (as we do with
   `cluster.yaml.template`).
4. Update or fork the flow file to import your provider instead of
   the AWS one.
5. Add a parity test under `tests/parity/<your_cloud>/` proving your
   provider produces the same outputs as `runners/plain.py` on the
   bundled quickstart ROI. See
   [`tests/parity/adapter_template/`](../../../tests/parity/adapter_template/).

The AWS provider's `gotchas.md` documents what we wished we'd known —
worth skimming before you start.

## Why no abstraction?

Cloud APIs are too different to share a useful base class — AWS uses
SSM + EC2 + ECS Fargate where GCP would use Secret Manager + GCE and
on-prem might use Slurm — so anything fitting all three is too thin to
help or too thick to evolve. Parameter surfaces make it worse: an
`ami_ssm_name` kwarg is meaningless on GCP, and a shared signature
would carry dead parameters and surprise `NotImplementedError`s.
Forking is cheap by comparison: a provider is ~500 LOC and shares
essentially nothing cloud-specific with its siblings.

Full argument in
[`context_docs/decisions/004-duck-typed-providers.md`](../../../context_docs/decisions/004-duck-typed-providers.md).
