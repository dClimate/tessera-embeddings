# AWS Ray provider — gotchas, ops, and how to add a new cloud

The `tessera_embeddings.providers.aws.ray` module ships a reference
implementation of the Ray cluster provisioning contract on AWS. This
doc covers the concepts and operational quirks that aren't obvious
from reading the code.

The two-line summary: **the cluster YAML is a template, and SSM is
the source of truth for environment-specific resource IDs**. There
are no hardcoded AWS account IDs in source control.

---

## Contents

- [The provisioning contract](#the-provisioning-contract)
- [The cluster YAML template](#the-cluster-yaml-template)
- [Subnet / AZ placement — multi-AZ with capacity failover](#subnet--az-placement--multi-az-with-capacity-failover)
- [Worker image: an AMI plus an environment image](#worker-image-an-ami-plus-an-environment-image)
- [Code sync (`sync_source_path`)](#code-sync-sync_source_path)
- [CloudWatch logging](#cloudwatch-logging)
- [Teardown — three layers of defence](#teardown--three-layers-of-defence)
- [Launch throttling — the account quota nobody owns](#launch-throttling--the-account-quota-nobody-owns)
- [Connection modes](#connection-modes)
- [Adding a new cloud provider](#adding-a-new-cloud-provider)
- [Kubernetes](#kubernetes)

---

## The provisioning contract

A "Ray provider" is duck-typed: a `ray_cluster` context manager that
yields *something* (a head address, a YAML path, `None`, …) and tears
the cluster down on exit. Adding a new cloud means a new sibling
directory whose `ray_cluster` takes whatever inputs that cloud needs.
Why there is no base class: [`../README.md`](../README.md#why-no-abstraction).

The AWS implementation owns five concerns:

1. **Resolve the cluster YAML.** Read SSM for environment-specific
   IDs, pick a subnet, materialise the SSH key, inject the CloudWatch
   agent config, write a resolved tempfile.
2. **Optional code-sync.** When `sync_source_path` is set, tar the
   source tree and upload it to S3 so workers can pull it on boot.
3. **`ray up`.** Launch the cluster from the resolved YAML.
4. **`ray.init`.** Connect the orchestration runtime (Prefect flow
   runner, plain runner, local script) to the head node.
5. **Teardown.** `ray.shutdown` + `ray down` + clean up tempfiles.

---

## The cluster YAML template

`providers/aws/cluster.yaml.template` ships a working default for an
L40S GPU pool on `g6e.xlarge`. Account-bound IDs are absent; comments
flag every injection point with `# INJECT: <what>`.

**Why runtime injection from SSM?** Account-bound IDs (security
group, subnets, IAM role, key pair) are not known at template-write
time and can't be committed to source. The SSH private key in
particular must never be in source control. SSM is also where AWS
stores the key material when EC2 creates a key pair, so reading from
SSM at runtime is the natural retrieval point. The same template
works across environments — dev branches just point at a different
AMI parameter (e.g. `/tessera/ray/ami-id-mybranch`).

Required SSM keys under `ssm_prefix` (default `/tessera/ray/`):

| Key | Type | Purpose |
|---|---|---|
| `security-group-id` | String | Cluster security group |
| `instance-profile-arn` | String | IAM instance profile ARN |
| `private-subnet-ids` | StringList (comma-sep) | Private subnets, in launch-preference order (see "Subnet / AZ placement") |
| `key-pair-name` | String | EC2 key pair name (for SSH) |
| `key-pair-id` | String | EC2 key pair ID (for SSH key lookup) |

The AMI ID lives in a separate SSM parameter, named via the
`ami_ssm_name` argument to `ray_cluster`.

---

## Subnet / AZ placement — multi-AZ with capacity failover

`_resolve_ray_config` puts **every** subnet from `private-subnet-ids` into
every node type's `SubnetIds`, preserving the SSM-param order. Ray's AWS
node provider launches each instance in the **first** listed subnet and
rotates to the next on a launch `ClientError` (notably
`InsufficientInstanceCapacity`), trying every subnet before failing — so
the fleet lands mostly in one AZ, with automatic spillover when that AZ
runs out of GPU capacity (a 2026-07-17 run stalled at 2 workers under a
single-AZ pin for exactly this reason). **SSM order = launch preference.**

**Why cross-AZ spread is safe for this workload:** inference's bulk data
plane is actor↔S3 only — mosaic reads, staging writes, checkpoint
download. Workers never exchange data with each other, and head↔worker
traffic is KB/s control RPCs (chunk specs, status dicts, heartbeats), so
cross-AZ transfer exposure is cents per run. This rests on an INVARIANT:
**Ray actors must never exchange bulk data node-to-node; all bulk I/O goes
to S3.** Any future feature that ships tensors/arrays between nodes (e.g.
peer-to-peer prefetch) breaks the cost model and must revisit AZ pinning.
The Dask provider (`providers/aws/dask.py`) is different — Dask genuinely
shuffles between workers — and keeps its single-AZ pin.

**In-region S3 is only free via the S3 gateway endpoint.** A subnet whose
route table lacks the endpoint route sends S3 traffic through the NAT
gateway at ~$0.045/GB — ~$45/TB, silently, and inference reads TBs. When
adding or changing subnets, verify every subnet's route table is attached
to the S3 gateway endpoint:

```bash
# The S3 gateway endpoint and the route tables it serves:
aws ec2 describe-vpc-endpoints \
  --filters Name=service-name,Values=com.amazonaws.<region>.s3 \
            Name=vpc-endpoint-type,Values=Gateway \
  --query 'VpcEndpoints[].{id:VpcEndpointId,rts:RouteTableIds}'
# Each subnet's route table (falls back to the VPC main table if empty):
aws ec2 describe-route-tables \
  --filters Name=association.subnet-id,Values=<subnet-id> \
  --query 'RouteTables[0].RouteTableId'
```

Every subnet's route table must appear in the endpoint's `RouteTableIds`.
Post-change backstop: Cost Explorer's "EC2: Data Transfer — Regional" line
for a run window should read cents.

---

## Worker image: an AMI plus an environment image

Strongly recommended for production. The default `cluster.yaml.template`
runs Ray from `/opt/tessera/venv` and expects two artifacts:

- **An AMI** with NVIDIA drivers and CUDA (the AWS Ubuntu 22.04 GPU DLAMI
  as base) and the `aws` CLI. It changes rarely: nothing about the Python
  environment is in it.
- **An environment image**: an ext4 filesystem holding Python 3.12 and
  every inference dependency (`torch`, `ray`, ...), laid out as it will be
  mounted at `/opt/tessera` (`python/` and `venv/`). Upload it to S3 and
  write its URI to `s3://{code_bucket}/code/env-image{code_suffix}.uri`,
  beside the source tarball. The provider reads that pointer once per
  cluster, and a campaign pins it like the AMI ID. Every node, head
  included, copies the image and mounts it read-only before Ray starts:
  onto the instance store where there is one (`/opt/dlami/nvme`), else
  the root volume. A node that cannot mount it fails its setup. The node's instance profile must be
  able to read the image.

**Build rather than install on boot:** at 100–500 workers, `pip install`
of `torch` + `ray` and their transitives dominates provisioning at ~5 min
per worker. **Keep the environment out of the AMI:** a dependency change
then ships as a new image in a few minutes, where re-baking an AMI waited
on an EBS snapshot of the whole venv. The image also starts workers faster,
because a fresh EBS volume reads an AMI's snapshot block by block on first
use, holding a new worker's first forward back by minutes. Measurements:
[`fresh-worker-start.md`](../../../../context_docs/inference/fresh-worker-start.md).
The reference repo builds the image in CI, content-addressed by its
dependency closure, and bakes the AMI with Packer.

**An AMI that carries its own venv** at `/opt/tessera/venv` skips the
image and runs its baked venv; that is how a per-model worker AMI (an
`ami_ssm_name_by_model` entry, such as v1.1's PyTorch 2.5.1 one) keeps
its own environment. If such an AMI also writes the URI of an image of
its venv to `/opt/tessera/env-image.uri`, `worker_setup_commands`
mounts that image over the venv on the instance store; without the
file, nothing changes.

For a different layout, edit `setup_commands` and the `*_start_ray_commands`.

---

## Code sync (`sync_source_path`)

Three supported paths for getting application code onto workers,
selected by which of `code_bucket` / `sync_source_path` you set:

1. **AMI-baked (default — neither set).** The source is already
   inside the AMI's venv. Leave both `None`; the provider drops every
   `setup_commands` entry naming `{CODE_BUCKET}`, which includes the
   environment image's, so this path needs an AMI that carries its
   own venv.
2. **Pre-uploaded tarball (`code_bucket` only).** The provider
   rewrites the `setup_commands` `aws s3 cp` line to pull
   `s3://{code_bucket}/code/src{code_suffix}.tar.gz`, but does **not**
   upload anything — the tarball must already exist, having been put
   there by an external/CI workflow. This is the general production
   path when code ships as a versioned S3 artifact rather than baked
   into the AMI. ⚠️ If you set `code_bucket` but the tarball isn't
   present, `setup_commands` fails at `ray up`.
3. **Runtime sync (`code_bucket` + `sync_source_path` — dev
   iteration).** Set `sync_source_path=Path("src/tessera_embeddings")`
   and `code_bucket="my-dev-bucket"`. The provider tars the directory,
   uploads it to the same key, *then* launches — so workers pull
   whatever is in your working tree. Skips the CI round-trip for fast
   local iteration.

`code_suffix` lets multiple branches coexist in the same bucket
(e.g. `-mybranch` → `src-mybranch.tar.gz`). The reference repo
auto-derives this from the git branch; in the OSS provider you pass
it explicitly so the orchestration layer is in charge of the
convention.

---

## CloudWatch logging

Each Ray node ships `/tmp/ray/session_latest/logs/*` to a CloudWatch
log group (`cloudwatch_log_group`, default `/ec2/tessera/ray`). Log
streams are namespaced by instance ID:

| Stream suffix | Source |
|---|---|
| `{instance-id}/raylet` | `raylet.log` |
| `{instance-id}/gcs_server` | `gcs_server.log` (head only in practice) |
| `{instance-id}/dashboard` | `dashboard.log` |
| `{instance-id}/monitor` | `monitor.log` (autoscaler) |
| `{instance-id}/workers` | `worker-*.log` (actor stdout) |
| `{instance-id}/actors` | `worker-*.err` (actor stderr / tracebacks) |

The agent config lives in `cloudwatch-agent.json.tpl` as readable
JSON with `__LOG_GROUP__` and `__INSTANCE_ID__` placeholders. At
resolve time, `_build_cloudwatch_setup_command` compacts it to a
single line, substitutes the log group, and wraps it in a shell
command that resolves the real instance ID at boot via the EC2 IMDS.

This avoids heredocs in `setup_commands` — which break when Ray
sends them over SSH (indented `EOF` terminators are never matched
by bash).

`providers/aws/diagnostics.py::make_cloudwatch_fetcher` returns a
`fetch_events(instance_id) -> list[dict]` callable that the
domain-pure `inference/diagnostics.py` accepts. Wire it in at flow
boundaries when you want post-mortem memory-ramp tables on actor
failures.

---

## Teardown — three layers of defence

GPU instances are expensive; leaks are felt fast. The provider has
three lines of defence:

1. **Per-actor retirement** (in the inference scheduler, not this
   provider): retire idle actors during inference. Pair with
   `make_instance_terminator` so the underlying EC2 instance is
   terminated immediately rather than waiting for the autoscaler.
2. **`ray down`** at context-manager exit. Terminates everything
   `ray up` provisioned. The resolved YAML is bound *before* `ray up`
   runs, so even a launch that fails partway tears down whatever it
   provisioned (a failed launch used to run `ray down` against the
   unresolved template, whose un-suffixed `cluster_name` matches
   nothing — that leaked a head on 2026-07-16).
3. **Autoscaler idle timeout** (2 min in the YAML template). Damage
   limitation, NOT a safety net: it only drains workers *above* each
   node type's `min_workers` floor (keep GPU floors at 0 — a leaked
   cluster holds any positive floor forever) and it never terminates
   the head node.

Because layer 3 cannot finish the job, orphan handling falls to the
orchestrator. `tessera_embeddings.py` derives the cluster name
deterministically from the Prefect flow-run id and registers an
`on_cancellation` + `on_crashed` hook that re-derives the name and
calls `terminate_ray_instances_by_tag`. Prefect runs these hooks in a
fresh process after killing the flow's child process, so the hook must
not rely on state the flow body stored — only on what it can recompute
from the hook's `flow_run` argument.

### The Dask/ECS analogue

The ingest clusters have the same failure mode with a simpler fix.
`ecs_cluster` tears down at context-manager exit, which a hard cancel
skips (the flow process is killed first) — a cancelled ingest once left
23 workers plus a scheduler running in ECS. (NOT the `skip_cleanup`
flag: that only disables dask-cloudprovider's startup sweep for debris
from *prior* runs, and turning it off breaks cluster construction under
AWS SSO.) So the ingest flows tag every cluster resource with their
flow-run id (`ecs_cluster(resource_tags=...)`) and register
`_dask_lifecycle.dask_cleanup_on_cancellation` for both cancellation
and crash, which calls `stop_ecs_tasks_by_tag` — purely tag-based, so
it needs no module state to survive the fresh-import hook process.

```text
normal exit    ── ecs_cluster finally ──► cluster.close()
hard cancel ┐
crash       ┴─ on_cancellation/on_crashed ──► stop_ecs_tasks_by_tag(
                                                 "tessera-flow-run-id" = flow_run.id)
```

### Worker processes inside the flow's own container

A hook cannot reach these. `run_forked` starts up to 32 worker processes for assembly and provenance,
and a hard cancel kills only the flow process that started them. The workers inherit the container's
output pipe, and Prefect's runner waits for that pipe to close, so a surviving worker keeps the whole
container running after the run reads Cancelled. Each worker therefore watches its coordinator and
exits when it dies (`shard_writer._exit_with_coordinator`). Nothing is lost: a worker's writes join the
store only when the coordinator merges and commits them.

To check for containers left behind, look at the ECS tasks. Prefect shows only the run's state.

### Cancel ONE run — terminal-state hooks are not deduplicated

Cancelling a parent run and its child together delivers the transition twice,
and the teardown hook runs twice. Diagnosed 2026-07-25 after a doubled
`dask_cleanup_on_cancellation` was traced to the cancellation *method*, not to
Prefect: a single `set_flow_run_state(Cancelling)` on one run runs the hook
exactly once. Registering the same callable on both `on_cancellation` and
`on_crashed` is fine and is deliberate — a crashed run leaks exactly like a
cancelled one.

Survivable because both teardown hooks are idempotent by construction, and they
must stay that way — the Ray hook especially, since two concurrent `ray down`
invocations against one cluster is worse than two ECS sweeps. So: **cancel from
the UI, or set `Cancelling` on one run**, and never add non-idempotent work to
either hook.

**Validating a change to these hooks needs a killed process, not a polite
cancel.** In the observed run `ecs_cluster`'s `finally` had already removed 9 of
10 tasks before the hook fired — a graceful cancel tests the hook against an
already-empty cluster.

### Logging: do not add a handler when the root logger is configured

Prefect's `setup_logging()` puts a `PrefectConsoleHandler` on the **root**
logger. `config/environment.py` also attached one to the `tessera_embeddings`
package logger, and with propagation on that emitted every line twice to
CloudWatch in two formats — a straight 2x on log ingest across the campaign,
and silently inflated counts in any line-counting analysis (see
`profiling/ingest/ingest_log_queries.py`). The handler is now conditional on the
root logger being unconfigured; the package logger's LEVEL is still set
unconditionally, which is the part that actually matters. Prefect UI logs are
unaffected either way — they come from the `APILogHandler` on `prefect.flow_runs`,
never from our package logger.

Scope, measured rather than assumed: **only the flow-runner streams doubled.**
The Dask scheduler and worker containers are launched by dask-cloudprovider and
use `distributed`'s own logging, verified single-delivery (consecutive
`scheduler health:` heartbeats carry unique timestamps). So the profiling tools
read single-delivery streams and **their counts need no correction** —
`ingest_log_queries.py` counts worker-stream lines and `watch_scheduler` parses
the scheduler stream. Do not "fix" those numbers.

---

## Launch throttling — the account quota nobody owns

Every cluster's autoscaler launches EC2 instances by calling `RunInstances`, and the
account meters that call with a **request bucket**: a small burst capacity refilled at
a fixed rate. Both numbers are Service Quotas, both are marked non-adjustable, and the
bucket is shared by every caller in the account. Concurrent clusters therefore contend
for one allowance that cannot be raised, and the way they contend is unhelpful — the
refusals are retried, and the retries drain the bucket again.

**None of that loop is ours.** Read it before proposing a place to put backoff:

| Where | What it does |
|---|---|
| `ray.autoscaler._private.autoscaler` | Splits a fleet request into `AUTOSCALER_MAX_LAUNCH_BATCH` chunks, drained by `ceil(AUTOSCALER_MAX_CONCURRENT_LAUNCHES / AUTOSCALER_MAX_LAUNCH_BATCH)` launcher threads |
| `ray.autoscaler._private.aws.node_provider` | Calls `create_instances` on a client built with **zero** botocore retries, and wraps it in its OWN loop that rotates to the next subnet on any `ClientError`, with no delay between attempts |
| `botocore` | Under the default retry mode, sends whenever asked |

So the retry is Ray's, in a loop with no sleep, and the launch client refuses botocore's
retries outright. Two consequences worth knowing:

* An attempt refused for throttling **spends a subnet rotation**, because the loop
  rotates on any error. Throttling therefore eats into the multi-AZ capacity failover
  described above — a fleet can exhaust its subnet list on refusals without ever
  having asked the later zones for capacity.
* `AWS_MAX_ATTEMPTS` cannot reach that client. An explicitly configured attempt count
  wins over the environment, and Ray configures one.

### What we can reach: the pacing environment

Ray sets the attempt count but **not** the retry MODE, and the mode is still resolved
from the environment. That is the one seam into the launch path. `ray_cluster(
launch_pacing=True)` assigns the pacing on the head's `ray start` command, and the
autoscaler — a child of that process — inherits it.

**It is split in two, by audience, and the split is load-bearing:**

| Constant | Who gets it | Why |
|---|---|---|
| `LAUNCH_PACING_CLIENT_ENV` | any process that launches instances, `ray up` included | Only spaces attempts out; never removes one |
| `LAUNCH_PACING_AUTOSCALER_ENV` | the head-resident autoscaler only | Changes how many attempts a launch gets |

The distinction is whether a failed launch will be made again. A worker request is
reissued on the autoscaler's next cycle, so trading attempts for a gentler burst is a
fair trade. **The head-node launch happens once**: `ray up` runs the node provider in
the flow-runner process, nothing retries a head that failed to start, and losing it
fails the whole fill. Giving the bootstrap the autoscaler's reduced attempt budget once
cut it from five passes over the subnets to one — worst exactly when several clusters
start together, which is the scenario the option exists for. So `_start_ray_cluster`
passes the client half alone.

The settings themselves:

* `AWS_RETRY_MODE=adaptive` puts a client-side rate limiter in front of every send,
  narrowing when EC2 answers with a throttle and widening on success. **botocore floors
  that limiter's fill rate**, which is the property that makes it safe to hand a fleet's
  growth to: a paced client never stops asking. That floor is per client, and every
  cluster runs its own, so the aggregate floor scales with the cluster count.
* `AUTOSCALER_MAX_LAUNCH_BATCH` raised buys more instances per call. The quota meters
  CALLS, not instances, and `MinCount` stays 1, so a call the region can only partly
  fill returns what it can rather than failing. It also narrows the burst, since the
  launcher-thread count is derived from it.
* `BOTO_CREATE_MAX_RETRIES` below the subnet count leaves exactly one pass over the
  zones: capacity failover intact, surplus no-delay attempts gone.

The assignments must ride on the `ray start` command itself. Ray runs each entry of
`head_start_ray_commands` as its own shell command over SSH, so an `export` on its own
line reaches nothing. Worker commands are deliberately untouched — a worker runs no
autoscaler.

Default off. Enabling it changes how a live fleet grows, so it is a decision, not a
release. One cluster alone contends with nothing and gains only a smaller call count;
the setting is for when several clusters grow at once.

### The larger half is upstream, in the scheduler

Pacing makes each launch request cheaper. What makes there be fewer of them is
`inference/scheduling.py::ACTOR_REQUEST_HEADROOM`: with it set, a run may never request
more actors than the actor SLOTS it actually holds plus that constant — slots, not
nodes, since the two are equal only at one actor per node and a node count stalls the
fleet permanently anywhere else. Without it, a run
whose placements are timing out requests another full batch on each expiry and climbs
to its target against a handful of placed instances — and every request that never
places is retried by the autoscaler, against this same bucket, for as long as the fill
lives. Bounding the request is what stops the bursts being generated; pacing is what
makes the survivors cost less.

---


---

## Connection modes

`ray_cluster` supports two modes:

| Mode | How to invoke | Use case |
|---|---|---|
| **Managed** | default | Production: provider owns full lifecycle |
| **Attach** | `ray_address="ray://..."` | Debug against a running cluster; provider does NOT call `ray up`/`ray down` |

Local single-node mode lives in
`tessera_embeddings.providers.local.ray::ray_cluster` — it's a
separate context manager because the AWS argument surface (SSM
prefix, AMI, tags, …) is irrelevant locally. Code that wants to be
substrate-agnostic should accept a `ray_cluster` callable as a
parameter and let the caller pick the provider.

---

## Adding a new cloud provider

The AWS provider is the reference. To add GCP, Azure, on-prem, or
Kubernetes:

1. **Create a sibling directory** under `providers/`, e.g.
   `providers/gcp/`. Add a `__init__.py` and a `ray.py`.
2. **Write your own `ray_cluster` context manager.** Match the AWS
   signature loosely — same idea (provision, connect, yield, tear
   down), different arguments. Don't try to inherit from the AWS one.
3. **Resolve substrate-specific config however your cloud does it.**
   GCP would read from Secret Manager + GCE metadata; Azure from Key
   Vault. The AWS path through SSM is one example, not a contract.
4. **Provide your own `cluster.yaml.template`** if the Ray autoscaler
   cluster YAML differs in shape from AWS (`provider.type` will
   differ; node config keys will differ). Mark injection points with
   `# INJECT: <what>` comments matching the AWS template's style.
5. **Wire your terminator** (`make_instance_terminator` equivalent)
   into the inference scheduler via the `on_actor_retire` callback so
   idle actors terminate their underlying VMs promptly.
6. **Document the gotchas in a sibling `gotchas.md`.** What surprised
   you, what credential resolution looks like, how teardown is
   defended in depth.

The orchestration layer (Phase 8 onwards) accepts a `ray_cluster`
callable as a parameter — there is no enum of supported clouds. If
you wrote a context manager, it works.

---

## Kubernetes

Not currently shipped; the pattern would be a `providers/k8s/ray.py`
that wraps a `KubeRay` cluster CR. Many of the AWS concerns
(SSM resolution, `ray up`/`ray down`, EC2 termination) collapse on
Kubernetes — the cluster is reconciled by an operator and teardown
is `kubectl delete`. The CloudWatch fetcher would be replaced by a
pod-log fetcher (e.g. via the Kubernetes API). Open to PRs.
