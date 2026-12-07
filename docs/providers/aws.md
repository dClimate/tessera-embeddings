# AWS provider

The fully-maintained reference cloud. This doc covers what you need
to provision in AWS for `tessera_embeddings.providers.aws.*` to work
end-to-end. The package itself ships zero IaC — VPCs, IAM, ECR,
ECS, etc. are your responsibility.

For day-to-day operations (Ray cluster behaviour, AMI baking,
teardown defence-in-depth), see
[`src/tessera_embeddings/providers/aws/gotchas.md`](../../src/tessera_embeddings/providers/aws/gotchas.md) —
that's the operational companion to this provisioning doc.

## What lives where

```
                ┌──────────────────────────────────────────┐
                │     Prefect server (your responsibility) │
                │                                          │
                │     Triggers a flow run                  │
                └────────────────────┬─────────────────────┘
                                     │
                                     ▼
                ┌──────────────────────────────────────────┐
                │     Flow runner (ECS Fargate task)       │
                │                                          │
                │     reads VPC_ID, PRIVATE_SUBNETS, ...   │
                │     from work-pool job-template env vars │
                └────────────────────┬─────────────────────┘
                                     │
                ┌────────────────────┴─────────────────────┐
                │                                          │
                ▼                                          ▼
   ┌──────────────────────────┐              ┌──────────────────────────┐
   │  Ray cluster on EC2      │              │  Dask cluster on Fargate │
   │                          │              │                          │
   │  reads SSM /tessera/ray/ │              │  reads env vars from     │
   │  for SG, subnets, IAM,   │              │  the flow runner's job   │
   │  AMI, SSH key            │              │  template                │
   │                          │              │                          │
   │  GPU inference           │              │  Ingest fan-out,         │
   │                          │              │  embedding assembly      │
   └──────────────────────────┘              └──────────────────────────┘
```

Two distinct config surfaces:

* **SSM Parameter Store** for the **Ray cluster** — runtime YAML
  injection. Account-bound IDs (security group, subnets, IAM, key
  pair, AMI) live in SSM because they're not known until your IaC
  has run, and the SSH key in particular cannot be in source
  control.

* **Env vars on the flow runner's ECS task definition** for the
  **Dask cluster** — read at flow start by `get_fargate_config()`.

The two surfaces don't overlap; the AWS Ray provider doesn't read
env vars, the AWS Dask provider doesn't read SSM.

## Required SSM keys (Ray)

Under the prefix you pass to `ray_cluster(ssm_prefix=...)` (default
`/tessera/ray/`):

| Key | Type | Purpose |
|---|---|---|
| `security-group-id` | String | Ray cluster security group |
| `instance-profile-arn` | String | IAM instance profile ARN for cluster nodes |
| `private-subnet-ids` | StringList (comma-sep) | Private subnets to choose from |
| `key-pair-name` | String | EC2 key pair name (for SSH from flow runner) |
| `key-pair-id` | String | EC2 key pair ID (used to look up the SSH key material at `/ec2/keypair/<id>`) |

Plus an AMI parameter at the path you pass via `ami_ssm_name`,
e.g. `/tessera/ray/ami-id`. The AMI ID points at the GPU AMI you've
baked (see `gotchas.md` for the AMI-bake pattern).

### Optional SSM key: `gpu-worker-ladder`

| Key | Type | Purpose |
|---|---|---|
| `gpu-worker-ladder` | String | Per-instance-type GPU worker ceilings, e.g. `g6e.xlarge:101,g5.2xlarge:105` |

**Absent is the default, and it means the cluster template's node types stand
exactly as shipped.** Set it and `_resolve_ray_config` rewrites the `max_workers`
of each on-demand GPU rung from the value, letting you change which EC2 instance
types a fleet may buy — and how many of each — without a release, a deployment
re-registration, or an AMI re-bake. It does still require provisioning a cluster
after the edit; see the first bullet below. Every `g6e` size is the same L40S on x86_64,
so one AMI serves all of them.

Four properties worth knowing before you set it:

- **It is read ONCE, when a cluster's config is resolved before `ray up`.** The
  running autoscaler never re-reads it, so editing the parameter does nothing to a
  fleet that is already up: it keeps requesting the rung it launched with, however
  long the capacity refusal lasts. **Failover therefore requires a new cluster**,
  not a parameter edit — set the value first, then provision. Treat this as the
  operational cost of the mechanism: it is a pre-launch knob, not a live one.
- **It is authoritative, not additive.** A rung the value does not name is set to
  `0`. So `g6e.2xlarge:150` alone also closes `g6e.xlarge`; name every rung you
  want the fleet to use.
- **It refuses rather than warns.** A malformed entry, a repeated instance type,
  or an instance type no shipped rung offers fails the cluster launch. A ladder
  that part-applied would grow a fleet nobody asked for.
- **`max_workers` is the only mechanism that moves Ray's choice.** Ray's
  autoscaler scores node types purely from their resources; its scorer takes a
  `node_availability_summary` and never reads it, so an `InsufficientInstanceCapacity`
  has *no* influence on which type it asks for next. Two consequences:
  `max_workers: 0` makes a rung genuinely unreachable, and **opening a second rung
  beside an unrestricted first one buys nothing** — you must lower the first rung's
  count to push demand onto the second. See `TestRayNodeTypePreference`.

Spot rungs are outside the ladder's domain and are never touched by it.

Populate these with whatever IaC you use:

```
# Pulumi sketch
ray_sg = aws.ec2.SecurityGroup("tessera-ray-sg", ...)
ssm.Parameter("ray-sg-id",
    name=f"{ssm_prefix}security-group-id",
    type="String", value=ray_sg.id)

ray_role = aws.iam.Role("tessera-ray-instance-role", ...)
ray_profile = aws.iam.InstanceProfile("tessera-ray-profile", role=ray_role.name)
ssm.Parameter("ray-instance-profile-arn",
    name=f"{ssm_prefix}instance-profile-arn",
    type="String", value=ray_profile.arn)

# ... and so on for the other keys
```

## Required env vars (Dask)

Set these on your flow runner's ECS task definition (typically via
your work-pool job template):

| Env var | Purpose |
|---|---|
| `ECS_CLUSTER_ARN` | Target ECS cluster ARN for Fargate workers |
| `DASK_ECR_IMAGE_URI` (or `ECR_IMAGE_URI`) | Container image (must have `dask`, `xarray`, `tessera_embeddings` installed) |
| `VPC_ID` | VPC for Fargate networking |
| `PRIVATE_SUBNETS` | Comma-separated private subnet IDs |
| `SECURITY_GROUP_ID` | Security group for Fargate tasks |
| `ECS_EXECUTION_ROLE_ARN` | ECS execution role (pulls image, writes logs) |
| `DASK_TASK_ROLE_ARN` | Task role used by Dask worker tasks (S3 access, etc.) |
| `CLOUDWATCH_LOG_GROUP` | CloudWatch log group for Dask agent logs (default `/ecs/tessera/dask`) |

For the optional EC2-scheduler mode (`ec2_scheduler=True` on
`ecs_cluster`), also set:

| Env var | Purpose |
|---|---|
| `EC2_SCHEDULER_CAPACITY_PROVIDER` | ECS capacity provider name backed by an EC2 ASG |
| `EC2_SCHEDULER_SUBNET` | Single subnet for both scheduler and workers (avoids cross-AZ transfer) |

**Worker shape.** Ingest workers are 4 vCPU, 24576 MiB and six task threads
(`DEFAULT_INGEST_WORKER_CPU`, `_MEM` and `_NTHREADS` in `providers/aws/dask.py`; why each, in
`context_docs/ingest/campaign-ingest-measurements.md` §8). The thread count and Dask's memory
limit travel in each run's worker command. When `DASK_WORKER_TASK_DEFINITION_ARN` and
`DASK_SCHEDULER_TASK_DEFINITION_ARN` pin the task definitions, the container's CPU and memory are
whatever those definitions registered, so raise the definition whenever the memory constant rises.

## IAM you'll need

The flow runner's task role needs:

```
- ssm:GetParameter, ssm:GetParametersByPath  → for the Ray provider's SSM reads
- ec2:DescribeSubnets, ec2:RunInstances, ec2:TerminateInstances,
  ec2:DescribeInstances, ec2:CreateTags                → for ray up/down
- iam:PassRole (for the Ray instance profile)         → for ec2:RunInstances
- ecs:RunTask, ecs:DescribeTasks, ecs:ListTasks,
  ecs:RegisterTaskDefinition, ecs:DescribeTaskDefinition → for dask-cloudprovider
- iam:PassRole (for the Dask task + execution roles)  → for ECS RunTask
- s3:* on your input/output buckets                    → for fsspec operations
- logs:CreateLogStream, logs:PutLogEvents              → for CloudWatch
- logs:FilterLogEvents                                 → for the diagnostics fetcher
```

The Ray cluster instance profile (the one whose ARN sits in SSM)
needs:

```
- s3:* on your buckets                  → for the inference workers themselves
- ssm:GetParameter                      → for any per-instance config
- ec2:DescribeInstances                 → for the autoscaler
- logs:* on the Ray log group           → for the CloudWatch agent
```

Both roles also need the standard ECS / EC2 trust policies for the
tasks/instances they're attached to.

## The cluster YAML template

Lives at
[`src/tessera_embeddings/providers/aws/cluster.yaml.template`](../../src/tessera_embeddings/providers/aws/cluster.yaml.template).
INJECT comments mark every account-bound field. Don't edit the
template unless you're changing cluster shape (instance type,
worker counts) — the resource-ID injection is automated.

Default node config:

```
head:        m5.2xlarge          (8 vCPU, 32 GB)   GCS + autoscaler
workers:     g6e.xlarge          (4 vCPU, 32 GB,    1 InferenceActor each
                                  1× L40S 45,776 MiB,
                                  250 GB NVMe)
```

The L40S carries **45,776 MiB — 44.7 GiB, or 48.0 GB decimal**. All three numbers
name the same card, so quote the unit. 250 GB NVMe is fast enough for `torch.load` of the
checkpoint without EBS stalls, and the NIC is rated "up to 20 Gbps" — a burst
credit, not a sustained floor — for the S3-heavy load phase. ~$1.86/hr on-demand
at us-west-2; spot varies (~$0.5–0.9/hr).

Scaling is horizontal: one GPU, one `InferenceActor`. The 4 vCPUs make host-side
data loading the tight resource per worker, and the template ships three
**capacity-fallback** rungs, all at `max_workers: 0`:

| rung | card | vCPU/GPU | host GiB | v2 work vs an L40S | cost per unit of work vs an L40S |
|---|---|---:|---:|---:|---:|
| `g7e.2xlarge` | RTX PRO 6000 | 8 | 64 | 1.96× | 0.92 |
| `g5.2xlarge` | A10G | 8 | 32 | 0.46× | 1.30–1.55 |
| `g6.2xlarge` | L4 | 8 | 32 | 0.32× | 1.53–1.79 |

The RTX PRO 6000 is the best of them, and the only card cheaper per unit of work than the
L40S, but it is the hardest to get: on the day it was measured, us-west-2 refused it in every
zone. Its work per vCPU of quota sits just under the L40S's, so the L40S stays first. It is a
Blackwell card and needs PyTorch 2.14 or later, which v2's worker image has and v1.1's does
not, so `run-global-campaign` refuses it for a v1.1 store. Its outputs differ from an L40S's
by no more than the A10G's do (ADR 030). Measurements: the A10G and L4 in
[`context_docs/inference/inference-on-gpus.md`](../../context_docs/inference/inference-on-gpus.md#4-which-gpu-and-whether-a-different-one-is-worth-its-availability) §4,
the RTX PRO 6000 in [`context_docs/inference/v2-on-blackwell.md`](../../context_docs/inference/v2-on-blackwell.md) §2 and §6.

**Opening one is a campaign parameter, not a release.** Pass
`gpu_fallback_instance_types=["g5.2xlarge"]` to `run-global-campaign`. That does two things per fill,
and neither works without the other:

1. **Opens the card's rung** at the same ceiling as the production rung, so either card
   can carry the whole fleet.
2. **Starts publishing a per-rung fleet request.** Opening a rung only makes it
   *reachable*; it does not make the autoscaler use it. Ray picks node types with a
   greedy loop and stops choosing a type only when that type's own `max_workers` is
   exhausted — so while demand stays under the production rung's ceiling, an open
   fallback is **never asked for at all**, however long the primary has been refusing —
   measured as eighteen consecutive launch attempts for a refusing L40S rung with an open
   A10G rung untouched beside it. What breaks that is `providers/aws/fleet_mix.py`, which
   states how many of each card the fleet should hold through `request_resources`.
   Autoscaler v2 satisfies that request in the **same scheduling pass** as ordinary actor
   demand, so both pools are asked for at once.

**There is no capacity-aware scorer any more, and there was never a working one in
production.** The `RAY_AUTOSCALER_UTILIZATION_SCORER` hook belongs to autoscaler **v1**,
and `ray up` has started **v2** by default since Ray 2.50 — which every one of our
clusters runs. v2 has no plugin point for a scoring function at all, so that module was
dead code and has been deleted. v2's own capacity signal is unreachable twice over: it
is only the tiebreak *after* the utilisation score, which our rungs never tie on
(`g6e.xlarge` at 4 vCPU packs a one-CPU one-GPU actor more tightly than any 8 vCPU
fallback), and it is only populated on `ALLOCATION_TIMEOUT` while our refusals arrive as
`ALLOCATION_FAILED`. The mix is therefore **stated rather than inferred**.

**Still one fallback at a time.** Stating the mix removes Ray's node-name tie for the
machines the request covers, but the request is a floor — ordinary actor demand above it
is scored by Ray as before, and the supported fallbacks are identical to that scorer.
Both `run-global-campaign` and `_apply_gpu_fallback` refuse a second one; the registry
and the allocation policy are n-ary and ready for the day that lifts.

**How the ask is sized.** Rungs are ranked by throughput per vCPU, because the quota is
counted in vCPU and the cards are not equally priced in it — `GPU_RUNGS` carries that
order, derived from the measured ratios in [`context_docs/inference/inference-on-gpus.md`](../../context_docs/inference/inference-on-gpus.md#4-which-gpu-and-whether-a-different-one-is-worth-its-availability) §4. Each rung in turn takes what the remaining demand and
budget afford, bounded by its ceiling. The **best** rung is asked for what it currently
holds plus a small probe rather than for its ceiling: a ceiling-sized ask would reserve
budget for machines AWS is refusing, and a live-sized ask would never grow.

**Two behaviours to know, both measured rather than assumed.** An ask above a rung's
ceiling provisions **nothing at all** — a partially infeasible constraint is discarded
whole rather than filled as far as it goes, so the ceiling clamp is load-bearing. And
machines held by a standing request are exempt from the idle timeout, which is why the
ask is recomputed every round and allowed to fall.

**An ask is a floor, not a delivery.** Ray launches with `MinCount=1`, so AWS fills what
it can and reports success — an ask for six A10G has returned one, with a launch-failure
count of zero throughout. **The fallback pool is supply-constrained too**
— opening it buys a second pool, not an unlimited one — and anything monitoring this
must compare asked against live, because a failure count cannot see partial fulfilment.

Three things to know before you turn it on.

**It costs double the quota per GPU.** The G-and-VT quota is counted in vCPU. These
sizes are 8 vCPU per GPU against `g6e.xlarge`'s 4, so a 10,000 vCPU quota buys either
2,500 L40S or 1,250 A10G. A fleet fully on fallback is therefore half the card count —
and then each of those cards is slower as well, by the measured ratio in [`context_docs/inference/inference-on-gpus.md`](../../context_docs/inference/inference-on-gpus.md#4-which-gpu-and-whether-a-different-one-is-worth-its-availability) §4.

**Recovery applies to new demand, not to running nodes.** When L40S supply returns the
published ask shifts back toward it, and fallback machines above the new ask lose their
constraint protection and drain on the idle timeout — but nothing evicts a *busy* A10G
to make room for an L40S. Under the chained-cluster strategy actors are long-lived, so a
cluster that filled with fallback early holds that composition until those actors go
idle.

That is deliberate rather than an oversight: draining healthy workers mid-chunk to trade
cards would discard the work in flight. But it is a real operational cost, and the
practical remedy is that **the next cluster starts fresh** — ceilings and preference are
resolved per provision. If a long-running cluster is stuck on the fallback while L40S
capacity has visibly returned, the lever is to let that fill finish rather than to fight
it. An explicit probe-and-drain would be a feature, and is not here.

**Only genuine capacity refusals move the fleet.** A throttle (`RequestLimitExceeded`)
clears in seconds, and a quota refusal (`InstanceLimitExceeded`) only gets worse on a
rung that spends more quota — so neither demotes.

**Setting the ceilings is arithmetic against the vCPU quota, and you have to do it
yourself.** A configuration looks like this:

```
gpu_fallback_instance_types = ["g5.2xlarge"]
gpu_fallback_vcpu_budget    = 840
gpu-worker-ladder (SSM)     = g6e.xlarge:101
```

which yields ceilings of 101 L40S and 105 A10G per cluster. Size the pair against the
supply you are actually getting, not against both ceilings: a primary ceiling well above
what AWS is supplying costs nothing unclaimed and converts straight into more actors per
vCPU if supply recovers, while the fallback ceiling is what decides the bill in the
meantime.

**Two caps sit on each cluster, and the smaller one binds.** The rung ceilings cap *nodes* —
101 primary plus 105 fallback, so 206 GPUs — while `num_actors` caps how many of those a
cluster can ever occupy, because a production actor reserves a whole GPU. Establish which is
binding before doing any vCPU arithmetic: the campaign's two shapes were governed by
different ones.

| shape | nodes allowed | actors allowed | binds | vCPU over all clusters |
|---|---|---|---|---|
| 10 × 250, to 2026-09-08 | 206 | 250 | the rung ceilings | 12,440 (`10 × 1,244`) |
| 25 × 100, after | 206 | 100 | **the actor cap** | 10,000 all-L40S, 20,000 all-A10G |

One cluster at both node ceilings is `101 × 4 + 840 = 1,244` vCPU, well inside a 10,000 vCPU
quota; on that shape the breach starts at **nine concurrent clusters**, at 11,196, and eight
fit at 9,952. Both campaign shapes overrun the quota, with one exception worth noticing: 25 ×
100 running entirely on the primary rung lands exactly on 10,000. So AWS refusing launches did
much of the enforcing, not the configuration.

Ray's ceilings count nodes and cannot be jointly weighted, so there is nowhere to express the
combined limit. That is an accepted limitation rather than an oversight, but size it yourself
before assuming the ceilings bind — **and count the two rungs separately**, because they have
independent ceilings and different vCPU costs. Per cluster:

```
primary_nodes  = min(primary_ceiling,  num_actors)
fallback_nodes = min(fallback_ceiling, num_actors - primary_nodes)
vCPU           = 4 * primary_nodes + 8 * fallback_nodes    # g6e.xlarge, g5.2xlarge
```

then multiply by the cluster count. Collapsing that to a single rung understates a mixed
fleet: at 150 actors it is 101 primary plus 49 fallback, **796 vCPU**, where multiplying 150
by 4 would say 600.

**For quota planning take the fallback-heavy case rather than that one.** The order above
assumes the primary rung fills first, which is what happens when supply allows. When it does
not — the situation the fallback exists for — the fallback fills first, and the same 150
actors become 45 primary plus 105 fallback, **1,020 vCPU**. The quota you need is set by the
arrangement you get on a bad day, not a good one.
`TestTheCampaignRestartConfiguration` pins the configuration the library ships with.

**The vCPU-matched sizes are deliberately not offered.** `g5.xlarge` and `g6.xlarge` are
4 vCPU per GPU like the production rung, but carry only 16 GiB of host RAM in total, and
measurement puts about that much in one actor's working set on its own — so the machine has
nothing left for anything else. These are the cheapest sizes per GPU-hour in either family,
which is why the exclusion is worth stating rather than leaving to be discovered. The
measurement is in [`context_docs/inference/inference-on-gpus.md`](../../context_docs/inference/inference-on-gpus.md#4-which-gpu-and-whether-a-different-one-is-worth-its-availability) §4.

**The L4 has half the L40S's VRAM**, which is the one hard fact about it. Whether that is
enough is a question about how much VRAM this model needs at a given optical depth, and an
`nvidia-smi` reading cannot answer it: that number is the caching allocator's *reserved*
pool, which sizes itself to whatever card it is given rather than to the work. Read
`vram_peak_gib` against `t_kept` on the `CHUNK_SUMMARY` line instead. The measured
allocations, on both fallback cards, are in [`context_docs/inference/inference-on-gpus.md`](../../context_docs/inference/inference-on-gpus.md#4-which-gpu-and-whether-a-different-one-is-worth-its-availability) §4.

## Region

Default is `us-west-2`. The Sentinel-1 OPERA RTC archive is hosted
in us-west-2 and **only authenticates from in-region clients** (not
just an egress-cost preference — cross-region requests are
**rejected**). If you operate elsewhere, expect S1 ingest to fail
until you stand up a us-west-2 footprint.

`zarr_store._create_storage` defaults its S3 region to us-west-2 for
the same reason; override per-bucket if you have a multi-region
setup.

## Costs

Order-of-magnitude:

```
Inference, 5 km × 5 km ROI, 1 month of S2 + S1:
─────────────────────────────────────────────────
ROI generation                            $0.001    (Fargate, ~5 s)
S2 ingest    (Fargate, ~10 min × 4 wkrs)  $0.10
S1 ingest    (Fargate, ~10 min × 4 wkrs)  $0.10
Inference    (1 g6e.xlarge spot × 30 min) $0.35
Assembly     (Fargate, ~5 min × 20 wkrs)  $0.30
─────────────────────────────────────────────────
Total                                     ~$0.85

Inference, 100 km × 100 km ROI:
─────────────────────────────────────────────────
Ingest scales linearly; inference uses ~10–20 spot GPUs (~$2-4/run)
Total                                     ~$8-15
```

These are budgetary; profile your specific AOI before scaling
billing assumptions. **What drives the figure is the area you keep, not the box you
draw** — both ingest and inference skip whole chunks that fall outside your mask, so a
compact area costs close to its own extent while a scattered one pays for every tile it
lands on. The mechanism, and the measured saving, are in
[the ingest performance notes](../ingest/performance.md#cropping-to-live-windows-unconditional).

**Do not extrapolate them to a global run.** A campaign's bill is not a per-area figure
multiplied up: storage, S3 requests and the container fleet together came to more than a
third of the real total, and none of them scales the way the lines above do. The measured
outturn of the global campaign — every line, with the usage it was derived from — is
[`context_docs/campaign/campaign-cost-model.md`](../../context_docs/campaign/campaign-cost-model.md) §12.

## See also

- [`src/tessera_embeddings/providers/aws/gotchas.md`](../../src/tessera_embeddings/providers/aws/gotchas.md) —
  AMI baking, teardown defence-in-depth, CloudWatch wiring,
  diagnostics shim.
- [`docs/prefect-setup.md`](../prefect-setup.md) — Prefect-server side
  of the deployment.
- [`docs/providers/adding-your-own.md`](adding-your-own.md) —
  applying these patterns to GCP, Azure, or k8s.
