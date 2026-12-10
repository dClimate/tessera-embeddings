"""Domain-pure inference runner.

Orchestrates a Ray-based embedding-inference run end-to-end without any Prefect or
cloud-provider coupling: create actors, wait for readiness, dispatch chunks via the
work-stealing scheduler, tear down actors. The caller connects to Ray (``ray.init`` or an
existing cluster) and supplies the ``InferenceConfig``.

Output goes to staging via :class:`ZarrWriter`; final assembly is a separate step
(:meth:`ZarrWriter.assemble`), which keeps GPU actors free of icechunk write contention.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable, Mapping
from typing import Any

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from tessera_embeddings.config.inference import InferenceConfig, assert_run_id_matches_model
from tessera_embeddings.inference.actors import InferenceActor
from tessera_embeddings.inference.assembly import ZarrWriter
from tessera_embeddings.inference.chunk_spec import ChunkSpec
from tessera_embeddings.inference.progress import ProgressTracker
from tessera_embeddings.inference.scheduling import FleetDemand, WorkItem, _process_chunks_work_stealing


def _resumed_result(label: str, *, skipped: bool) -> dict:
    """One restored outcome for a tile a previous attempt already staged.

    ``status`` mirrors what the actor reported at the time — ``skipped`` for a tile it found
    nothing to write in, ``success`` otherwise — so a resume and a fresh run agree on what
    happened. The counters are zeroed because this run measured nothing; a consumer must not
    read that zero as a measurement of none.
    """
    return {
        "chunk": label,
        "status": "skipped" if skipped else "success",
        "valid_pixels": 0,
        "elapsed_sec": 0.0,
        "resumed": True,
    }


# jscpd:ignore-start: explicit keyword signature and Args, mirroring the scheduler it drives
def run_inference(
    num_actors: int,
    config: InferenceConfig,
    chunks: list[ChunkSpec],
    mosaic_base: str,
    staging_base: str,
    run_id: str,
    t0: float,  # noqa: ARG001 — accepted and ignored; see the docstring and public-api.md
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    *,
    on_actor_retire: Callable[[str], None] | None = None,
    on_fleet_demand: Callable[[int], None] | None = None,
    get_credentials: Callable[[], Any] | None = None,
    s3_region: str | None = None,
    retire_idle_actors: bool = True,
    more_work: Callable[[], list[WorkItem] | None] | None = None,
    source_has_work: Callable[[], bool] | None = None,
    on_item_done: Callable[[WorkItem, dict], None] | None = None,
    cell: str | None = None,
    mosaic_snapshots: Mapping[str, str] | None = None,
) -> list[dict]:
    """Create Ray actors, run work-stealing inference, return per-chunk results.

    Pure-domain function — no Prefect, no cloud SDKs. The caller must already be connected
    to Ray and have a placement group if one is required.

    Args:
        num_actors: Number of GPU/CPU inference actors to create. Must be at least 1.
        config: Inference configuration. ``config.num_gpus`` is the per-actor resource
            reservation passed to ``.options()``.
        chunks: Spatial chunks to process.
        mosaic_base: Base path for input mosaic stores (any fsspec URI).
        staging_base: Base path for staged output stores.
        run_id: Unique run identifier, for resume detection and staging-path namespacing.
            Must be non-empty and carry the prefix for ``config.model_version`` (see
            :func:`~tessera_embeddings.config.inference.run_id_prefix`).
        t0: **Accepted and ignored.** For a chained session the run's start is the top of
            the whole stream, so this counted the ingest look-ahead, ``ray up``, EC2 bringup
            and model load, and read as though inference had been running that long; it also
            disagreed with the GPU-hours on its own line, which measures actor time. The
            progress line now starts its clock when the dispatch loop does. Kept in the
            signature only because ``run_inference`` is documented in ``docs/public-api.md``
            — remove it on the next deliberate pass at that API.
        log: Logger.
        on_fleet_demand: Optional callback ``(want_gpus) -> None`` letting the AWS provider
            publish a per-instance-type fleet request each scheduling round; see
            ``providers.aws.fleet_mix``.
        on_actor_retire: Optional callback ``(instance_id) -> None`` invoked when a
            misbehaving actor leaves the pool. The AWS provider injects an EC2-terminator
            here so dead instances stop billing immediately; the local provider passes None.
        get_credentials: Optional icechunk S3 credential provider injected into every actor
            so store opens refresh credentials. The AWS provider passes
            ``iam_icechunk_credentials``; the local provider passes ``None`` (icechunk's
            default chain). See :class:`InferenceActor`.
        s3_region: Optional S3 region for the mosaic repos, injected into every actor so its
            reads open the store in the same region the caller's preflight/assembly opens
            use. ``None`` uses icechunk's default region.
        retire_idle_actors: Kill actors idle past the grace period (default). For a chained
            session this also winds the fleet down whenever its work source has nothing ready,
            keeping one actor alive; see ``scheduling._process_chunks_work_stealing`` for the
            full rule and for when a caller passes False.
        more_work: Optional chained-session work source (see the scheduler's docstring). With
            a source, ``chunks`` is typically empty and every item carries its own
            :class:`~tessera_embeddings.inference.scheduling.ZoneContext`; the single-zone
            resume scan is skipped, since the source's feeder scans per zone before
            enqueueing.
        source_has_work: Optional non-blocking predicate — is there inference work available
            right now that a ``[]`` poll merely withheld? Keeps the fleet through an operator
            pause that is holding real work; see the scheduler's docstring.
        on_item_done: Optional per-item final-outcome callback (chained sessions use it for
            per-zone completion accounting). Runs on the scheduler thread — must not block.
        cell: What to call this run's cell in the progress line (:attr:`ZoneContext.cell`).
        mosaic_snapshots: Mosaic store path to the snapshot every actor read must open
            (:attr:`ZoneContext.mosaic_snapshots`). ``None`` reads each store's tip.
            ``None`` for a single-area run, whose ``run_id`` names nothing to a reader.

    Returns:
        Per-chunk result dicts (status, valid pixel count, timing, etc.), with
        ``"resumed": True`` on entries already staged by a prior run.

    Raises:
        ValueError: If ``num_actors < 1``, if ``run_id`` is empty, or if ``run_id``'s encoder
            prefix contradicts ``config.model_version``.
        RuntimeError: If too few actors initialize within the timeout (see
            :func:`tessera_embeddings.inference.runner.wait_for_actors`).
    """
    # jscpd:ignore-end
    if num_actors < 1:
        raise ValueError(f"num_actors must be >= 1, got {num_actors}")

    # A staging NAMESPACE, which is why this is checked for both models and separately from the
    # encoder rule below. `run_id` is interpolated straight into `staging_base/<run_id>/<label>`,
    # so an empty one resolves to `staging_base//<label>` — a single prefix that every run passing
    # an empty id shares. The resume scan then reports one run's tiles as another's already-staged
    # work, and on a local filesystem the `//` collapses so they land loose in `staging_base`
    # beside the per-run directories.
    if not run_id or not run_id.strip():
        raise ValueError(
            f"run_id={run_id!r} is empty. It namespaces the staging prefix, so an empty one makes "
            f"every run share one directory and resume over each other's tiles. Mint it as "
            f"run_id_prefix(config.model_version) + <uuid>."
        )

    # BEFORE anything is reused. This is a public entry point, so a caller can arrive here
    # with a run_id and a config that disagree about the encoder without ever passing through
    # the Prefect flow's guard — and the artifacts themselves cannot settle it, being the same
    # shape and dtype under either student. Checked even when `chunks` is empty: a chained
    # session reuses the same run_id for the work that arrives later.
    assert_run_id_matches_model(run_id, config.model_version)

    # --- Resume check: skip chunks already staged from a prior run ---
    # Gated on a non-empty chunk list: a chained session starts empty (work
    # arrives via more_work, each zone pre-scanned by its feeder), and its
    # placeholder staging_base must not be listed.
    already_done: set[str] = set()
    resumed_skips: set[str] = set()
    if chunks:
        writer = ZarrWriter(staging_base)
        # The ARTIFACT form, not the label-set form: both mean "do not re-infer", but a
        # staged zarr produced pixels while a skip marker recorded that the tile had none.
        # Restoring both as successes makes a resumed zone's tally disagree with a fresh
        # run's, and the year's radar-coverage provenance derives from those statuses —
        # `summarise_radar_coverage` returns None when tiles report no counters, so
        # miscounted skips can suppress the whole summary.
        staged = writer.scan_existing_staged_artifacts(
            run_id,
            chunks,
            log=log,
        )
        already_done, resumed_skips = staged.done, staged.skipped
    if already_done:
        remaining = len(chunks) - len(already_done)
        log.info(
            "Resuming: %d/%d chunks already staged, %d remaining",
            len(already_done),
            len(chunks),
            remaining,
        )
        chunks = [c for c in chunks if c.label not in already_done]
        if not chunks:
            log.info("All chunks already staged — skipping inference entirely")
            return [_resumed_result(label, skipped=label in resumed_skips) for label in already_done]

    # --- Create actors ---
    log.info(
        "Creating %d inference actors (num_gpus=%s, checkpoint: %s)",
        num_actors,
        config.num_gpus,
        config.checkpoint_path,
    )
    t_actors = time.monotonic()
    actor_cls = InferenceActor.options(num_gpus=config.num_gpus)

    def actor_factory(n: int) -> list[ray.actor.ActorHandle]:
        """Request ``n`` new inference actors (one .remote() each)."""
        return [actor_cls.remote(config, config.checkpoint_path, get_credentials, s3_region) for _ in range(n)]  # ty: ignore[invalid-return-type]  # ray types .remote() as handle-or-class

    # Request the first batch up front; the work-stealing scheduler requests the rest as
    # slots are placed (scheduling._maybe_request_next_batch). The size is the config's to
    # decide — the batching sentinel and the headroom's cold start live in one method there,
    # so this cannot drift from what the scheduler goes on to do.
    batch_size = config.actor_request_batch_size
    first_batch = config.initial_actor_request(num_actors)
    # BEFORE the first batch, because the scheduler republishes every round but does not
    # start until `wait_for_actors` returns — and under a total primary drought no
    # first-batch actor ever initializes, so that wait runs to its hours-long timeout and
    # the run dies having never once asked for the fallback.
    fleet = FleetDemand(on_fleet_demand, config.num_gpus, log)
    outstanding = num_actors if more_work is not None else len(chunks)
    fleet.send(target=num_actors, outstanding=outstanding, requested=first_batch, retry=True)

    actors: list[ray.actor.ActorHandle] = []
    progress_tracker: ray.actor.ActorHandle | None = None
    # The try opens BEFORE the first batch, because the fleet floor is already published
    # by this point: an actor-creation failure outside this scope would leave that floor
    # standing, holding GPU nodes on a cluster where inference never started.
    try:
        actors = actor_factory(first_batch)
        if batch_size > 0 and first_batch < num_actors:
            log.info(
                "Actor batching enabled: requesting %d at a time (batch 1/%d actors now)",
                batch_size,
                num_actors,
            )
        # Start as soon as a single actor is live: cloud providers roll instances out with
        # huge timing variation, so blocking on a fraction of the fleet just stalls the run.
        # The work-stealing scheduler dispatches to the rest as they come online.
        min_required = 1
        log.info("Waiting for actors to initialize (need at least %d / %d)...", min_required, num_actors)
        actors, actor_instance_ids, still_initializing = wait_for_actors(
            actors, len(actors), min_required, t_actors, log
        )

        # --- Process chunks with work-stealing ---
        if more_work is not None:
            log.info("Processing a chained multi-zone stream across %d actors (work-stealing)", len(actors))
        else:
            log.info("Processing %d chunks across %d actors (work-stealing)", len(chunks), len(actors))

        # Pin the lightweight ProgressTracker to a GPU-less node (typically the head): off
        # the GPU workers it neither competes with actors for memory nor loses progress
        # state when a worker dies.
        head_nodes = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU", 0) == 0]
        if head_nodes:
            head_strategy = NodeAffinitySchedulingStrategy(node_id=head_nodes[0]["NodeID"], soft=True)
            progress_tracker = ProgressTracker.options(scheduling_strategy=head_strategy).remote()  # ty: ignore[invalid-assignment]
            log.info("ProgressTracker pinned to head node %s", head_nodes[0]["NodeID"][:8])
        else:
            log.warning("Could not identify head node — ProgressTracker will use default scheduling")
            progress_tracker = ProgressTracker.remote()  # ty: ignore[invalid-assignment]

        results = _process_chunks_work_stealing(
            actors=actors,
            actor_instance_ids=actor_instance_ids,
            chunks=chunks,
            mosaic_base=mosaic_base,
            staging_base=staging_base,
            run_id=run_id,
            config=config,
            log=log,
            tracker=progress_tracker,
            still_initializing=still_initializing,
            on_actor_retire=on_actor_retire,
            fleet=fleet,
            get_credentials=get_credentials,
            s3_region=s3_region,
            actor_factory=actor_factory,
            total_actors_target=num_actors,
            placement_timeout_sec=config.actor_batch_placement_timeout_sec,
            retire_idle_actors=retire_idle_actors,
            more_work=more_work,
            source_has_work=source_has_work,
            on_item_done=on_item_done,
            cell=cell,
            mosaic_snapshots=mosaic_snapshots,
        )
    finally:
        fleet.clear()
        log.info("Killing %d actors to release resource reservations", len(actors))
        for actor in actors:
            with contextlib.suppress(Exception):
                ray.kill(actor)
        del actors
        if progress_tracker is not None:
            with contextlib.suppress(Exception):
                ray.kill(progress_tracker)

    # Merge resumed chunks (already staged) with newly-processed results
    if already_done:
        resumed = [_resumed_result(label, skipped=label in resumed_skips) for label in already_done]
        results = resumed + results

    return results


#: How long to wait for a fleet's FIRST actor before giving the fill up (12 h).
#:
#: The wait ends as soon as ``min_required`` actors answer, so a healthy fill never reaches it; it
#: binds only when the region cannot supply a single GPU instance. The outcomes are asymmetric —
#: waiting costs an idle head node, while giving up fails a chained fill that owns a whole roster
#: of zones and takes its ingest with it — so err long. Bounded rather than infinite because a
#: misconfigured launch (stale image, revoked permission, exhausted subnet) looks exactly like a
#: capacity drought, and this number is the only thing that turns "waits forever looking patient"
#: back into a failure that says what went wrong. A driver dispatch round closes only when every
#: fill returns, so an unbounded wait would also block the re-dispatch a starved fill needs.
#: Sizing history: 600 s -> 1800 s (PR #140) -> 21600 s (PR #142), after a fill carrying 81 cells
#: across 9 zones aborted at 600 s because the GPU instance type was exhausted in every AZ of the
#: region -> 43200 s, after a regional GPU drought outlasted six hours and would have failed
#: clusters whose only fault was supply. What the longer wait COSTS is measured in
#: context_docs/inference/gpu-fleet-launch-throttling.md: a pending actor is unsatisfied demand the
#: autoscaler keeps re-placing against a five-token bucket, so this deadline sits through ~144
#: placement intervals instead of 6. NOT to be confused with `max_leg_wall_clock_s` (six hours),
#: which bounds an INGEST leg's retries — a different stage, a different quantity.
ACTOR_INIT_TIMEOUT_SEC = 43200
"""Maximum wall-clock seconds to wait for actor ``__init__``: instance launch, container pull,
checkpoint download and model load to GPU. Override via ``run_inference``, not by patching this."""


def wait_for_actors(
    actors: list[ray.actor.ActorHandle],
    num_requested: int,
    min_required: int,
    started_at: float,
    log: logging.Logger | logging.LoggerAdapter[logging.Logger],
    *,
    init_timeout_sec: float = ACTOR_INIT_TIMEOUT_SEC,
) -> tuple[list[ray.actor.ActorHandle], list[str], set[int]]:
    """Wait for enough actors to initialize, then return all actors with readiness info.

    Returns as soon as ``min_required`` of the requested actors are ready, or raises at
    ``init_timeout_sec``. Not-yet-ready actors stay in the returned lists; the work-stealing
    scheduler dispatches to them once they come online. Callers typically pass
    ``min_required=1`` — instance launch times vary widely, so waiting for a fraction of the
    fleet just stalls the run, and the 30 s poll window still scoops up fast arrivals.

    Args:
        actors: List of actor handles (just created, not yet confirmed ready).
        num_requested: Original number of actors requested.
        min_required: Minimum number of actors that must be ready before work
            starts. Usually 1 so the run starts with the first live actor and
            the rest join via work-stealing.
        started_at: Monotonic timestamp when actor creation started.
        log: Logger.
        init_timeout_sec: Per-call timeout override.

    Returns:
        Tuple of (actors, actor_instance_ids, still_initializing). Instance
        IDs are real for ready actors and ``"pending-init"`` placeholders
        for still-initializing ones. ``still_initializing`` is the set of
        actor indices that haven't responded yet.

    Raises:
        RuntimeError: If fewer than ``min_required`` actors initialized
            within the timeout.
    """
    ping_refs: list[Any] = [a.ping.remote() for a in actors]
    ref_to_idx: dict[Any, int] = {ref: i for i, ref in enumerate(ping_refs)}

    ready_indices: set[int] = set()
    pending: list[Any] = list(ping_refs)

    # 30 s sub-timeouts so progress logs land while waiting. Ray queues calls to a still-pending
    # actor behind its __init__, so it picks up whatever the scheduler already dispatched.
    deadline = time.monotonic() + init_timeout_sec
    while pending and time.monotonic() < deadline:
        remaining_sec = max(0, deadline - time.monotonic())
        timeout = min(remaining_sec, 30.0)
        done, pending = ray.wait(pending, num_returns=len(pending), timeout=timeout)
        for ref in done:
            try:
                ray.get(ref)
                ready_indices.add(ref_to_idx[ref])
            except Exception as exc:
                idx = ref_to_idx[ref]
                log.warning("Actor %d failed during init: %s", idx, exc)
        log.info(
            "%d / %d actors ready (%.0fs elapsed)",
            len(ready_indices),
            num_requested,
            time.monotonic() - started_at,
        )
        if len(ready_indices) >= min_required and not pending:
            break
        if len(ready_indices) >= min_required and pending:
            log.info(
                "%d actors still initializing — starting work with %d ready actors; "
                "remaining actors will join as they come online",
                len(pending),
                len(ready_indices),
            )
            break

    if len(ready_indices) < min_required:
        msg = (
            f"Only {len(ready_indices)} / {num_requested} actors initialized "
            f"within {init_timeout_sec:.0f}s (minimum required: {min_required}). Cannot proceed."
        )
        raise RuntimeError(msg)

    # Ready actors are confirmed live, so resolving their instance IDs is fast; the rest get
    # placeholders and the scheduler resolves them lazily once the actor responds.
    actor_instance_ids: list[str] = ["pending-init"] * len(actors)
    if ready_indices:
        sorted_ready = sorted(ready_indices)
        iid_refs = [actors[i].get_instance_id.remote() for i in sorted_ready]
        iids: list[str] = ray.get(iid_refs, timeout=30)
        for i, iid in zip(sorted_ready, iids, strict=True):
            actor_instance_ids[i] = iid

    still_initializing = set(range(len(actors))) - ready_indices
    for i, iid in enumerate(actor_instance_ids):
        status = " (still initializing)" if i in still_initializing else ""
        log.info("Actor %d → %s%s", i, iid, status)

    return actors, actor_instance_ids, still_initializing
