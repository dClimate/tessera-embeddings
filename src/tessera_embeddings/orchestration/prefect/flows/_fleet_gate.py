"""Fleet-wide concurrency gates that HOLD when their limit is lowered below what they need.

The campaign bounds how many zone ingests run at once with a named Prefect global concurrency
limit, acquired through :class:`FleetGate`; each fill also READS that limit to size its own share
of it (:func:`fair_share_width`). A second limit is only read, as the inference pause flag
(:func:`pause_signal`).

**Why this exists rather than a bare ``concurrency()`` call.** Prefect's server refuses a request
for more slots than a limit holds with ``422``, a client error the acquisition service does not
retry, so the acquirer raises immediately: *lowering a gate to zero* — the obvious way to hold
work back — fails the next thing to reach it instead of making it wait, leaving no way to stop a
campaign taking on new cells short of cancelling runs. This class turns that state into what an
operator means by it:

* **limit at or above what the acquirer needs, slots free** — proceeds.
* **limit satisfiable but currently full** — Prefect answers ``423`` and already waits and
  retries. Untouched; that is ordinary queueing.
* **limit lowered below what the acquirer needs (in practice, zero)** — HOLD. Log it and keep
  asking until the limit rises or the run is cancelled. This is the pause lever.
* **limit does not exist** — still fails immediately, loudly, as it must: an absent gate is a
  misconfiguration and running ungated is the thing the gate exists to prevent.

The four cases are distinguished by what the server said, not by reading the limit ourselves: a
limit read before acquiring is a different fact from the one the acquisition acted on.

**A hold is not free and does not stop a running fleet.** A cluster holds its GPU fleet across its
whole multi-cell walk, so holding the ingest gate stops new cells being taken up while the cell
already in flight finishes — after which the fleet idles at full width and full cost. Holding is
"stop taking on work", not "stop the meter"; only cancelling does that.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from types import TracebackType
from typing import TYPE_CHECKING, Any

from prefect.concurrency.sync import concurrency
from prefect.exceptions import PrefectHTTPStatusError

if TYPE_CHECKING:
    import logging

#: How long to wait between attempts while a gate is holding. Tens of seconds, not seconds: what
#: is being waited for is a human raising a limit, and the cells behind the gate run for hours, so
#: a tighter poll only adds orchestrator load to a paused campaign.
HOLD_POLL_S = 30.0
#: How often a holding gate repeats itself in the log. A hold is indefinite by design, so silence
#: would be indistinguishable from a hung run — and the elapsed time is the number an operator
#: wants when deciding whether the pause was forgotten.
HOLD_LOG_EVERY_S = 300.0

#: The server's message when a request asks for more slots than the limit holds. Matched only as a
#: belt-and-braces companion to the 422 status; the status is the signal.
_TOO_SMALL = "greater than the limit"


def _is_request_validation_error(response: Any) -> bool:  # noqa: ANN401 — httpx.Response, loose for fakes
    """Is this ``422`` FastAPI refusing our REQUEST, rather than the server refusing the ask?

    Both arrive as ``422`` and only one is a hold. The concurrency router raises
    ``HTTPException(422, detail="Slots requested is greater than the limit")``, which serialises
    ``detail`` as a **string**; a parameter-validation failure (``slots`` at or below zero, a
    ``lease_duration`` outside the server's ``ge=60, le=86400``) never reaches that code and
    carries ``detail`` as a **list** of per-field objects with ``loc``. Verified against Prefect
    3.7.0. An unreadable body answers False — still a hold, the recoverable direction.
    """
    getter = getattr(response, "json", None)
    if not callable(getter):
        return False
    try:
        body = getter()
    except Exception:
        return False
    if not isinstance(body, dict):
        return False
    detail = body.get("detail")
    return isinstance(detail, list) and any(isinstance(e, dict) and "loc" in e for e in detail)


def gate_is_holding(exc: BaseException) -> bool:
    """Did this acquisition failure mean "the limit is currently too small", or something else?

    ``422`` is the server's answer to a request for more slots than the limit holds — which, with
    every caller here occupying one slot, means the limit is zero. Anything else (a missing limit
    under ``strict``, a network failure, an unauthorised client) is a real failure and must
    propagate: treating those as a hold would park a run forever on a misconfiguration.

    The status has to be dug out of the cause chain because Prefect wraps the HTTP error in
    ``ConcurrencySlotAcquisitionError``, whose own message and type say nothing about which of the
    two happened.

    One ``422`` is excluded — a FastAPI request-validation failure, which shares the status but
    is a permanent mistake in our own call, so holding on it parks the gate forever. Matching on
    the status rather than the message keeps the pause lever robust to Prefect rephrasing it; see
    :func:`_is_request_validation_error`.
    """
    seen: set[int] = set()
    cause: BaseException | None = exc
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        response = getattr(cause, "response", None)
        status = getattr(response, "status_code", None)
        if (
            status == 422
            and not _is_request_validation_error(response)
            and (isinstance(cause, PrefectHTTPStatusError) or _TOO_SMALL in str(cause))
        ):
            return True
        cause = cause.__cause__
    return False


class FleetGate(AbstractContextManager):
    """One slot of a named Prefect global concurrency limit, held for the ``with`` body.

    THREAD-SAFE: the active context lives in a per-thread stack rather than an instance slot, so a
    gate shared across threads always releases the slot its own thread acquired.

    ``strict=True`` on every acquisition: an absent or misspelled limit must fail closed. Prefect
    defaults to warning and proceeding UNGATED, which would silently lift the bound the gate is for.
    """

    def __init__(
        self,
        name: str,
        *,
        log: logging.Logger | logging.LoggerAdapter | None = None,
        occupy: int = 1,
        poll_s: float = HOLD_POLL_S,
        should_stop: Callable[[], bool] | None = None,
        **concurrency_kwargs: float | bool | None,
    ) -> None:
        """Args:
        name: The global concurrency limit to acquire from.
        log: Where a hold announces itself. A hold with no log line is a hung run to anyone
            reading the run's output.
        occupy: Slots per acquisition. One everywhere today, which is what makes "limit below
            what we need" and "limit zero" the same state.
        poll_s: Seconds between attempts while holding.
        should_stop: Consulted while holding, so a runner that is winding down abandons the wait
            instead of parking past its own shutdown. Its exception is the original acquisition
            error, which is the honest one for the caller.
        concurrency_kwargs: Passed through to :func:`concurrency` — lease duration and
            lease-renewal policy differ between the two gates.
        """
        self._name = name
        self._log = log
        self._occupy = occupy
        self._poll_s = poll_s
        self._should_stop = should_stop
        # Typed loosely at the splat, deliberately: the parameter above declares what a CALLER may
        # pass, which is the useful contract, while `concurrency` itself takes heterogeneous
        # parameters (int | None, float, a lease holder, bool | None) that a homogeneous
        # `**dict[str, X]` cannot be checked against — a type checker reports one error per parameter
        # whatever X is. A `**kwargs` typing limitation, confined to this one attribute.
        self._kwargs: dict[str, Any] = dict(concurrency_kwargs)
        self._local = threading.local()

    def _acquire(self) -> AbstractContextManager[Any]:
        """Enter one ``concurrency`` context, holding while the gate's limit is too small."""
        held_for = 0.0
        announced_at: float | None = None
        while True:
            cm = concurrency(self._name, occupy=self._occupy, strict=True, **self._kwargs)
            try:
                cm.__enter__()
            # Caught broadly and re-raised unless the cause chain says "limit too small": Prefect's
            # ConcurrencySlotAcquisitionError lives in a private module, and the decision here
            # needs what the server answered, not its type.
            except Exception as exc:
                if not gate_is_holding(exc):
                    raise
                if self._should_stop is not None and self._should_stop():
                    raise
                if announced_at is None or held_for - announced_at >= HOLD_LOG_EVERY_S:
                    if self._log is not None:
                        self._log.warning(
                            "Gate %r is at zero — HELD, not failed: waiting for the limit to be "
                            "raised (%.0f min so far). Nothing is lost while held; raise the limit "
                            "with `prefect global-concurrency-limit update %s --limit N` to resume.",
                            self._name,
                            held_for / 60.0,
                            self._name,
                        )
                    announced_at = held_for
                time.sleep(self._poll_s)
                held_for += self._poll_s
                continue
            if held_for and self._log is not None:
                self._log.info("Gate %r released after a %.0f min hold — proceeding", self._name, held_for / 60.0)
            return cm

    def __enter__(self) -> None:
        cm = self._acquire()
        stack: list[AbstractContextManager[Any]] = getattr(self._local, "stack", [])
        stack.append(cm)
        self._local.stack = stack

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        """Release the slot; a failure to release never fails the work the slot guarded.

        The work is already done, and the slot is LEASED so the server reclaims it. The ``pop``
        stays outside the guard: an unbalanced stack is our own bug, not a server condition.
        """
        cm = self._local.stack.pop()
        try:
            cm.__exit__(exc_type, exc, tb)
        except Exception as release_exc:
            if self._log is not None:
                self._log.warning(
                    "Gate %r could not be released (%s: %s); continuing — the work is done and the slot is leased.",
                    self._name,
                    type(release_exc).__name__,
                    release_exc,
                )


#: How long a pause reading is trusted before the server is asked again. What is watched is a human
#: typing one command, so tens of seconds is responsive enough — and the read happens on the
#: inference driver of every cluster, a Prefect API client like any other, so a tight poll would
#: spend orchestrator capacity on asking whether to work.
PAUSE_TTL_S = 30.0


def pause_signal(
    name: str,
    *,
    log: logging.Logger | logging.LoggerAdapter | None = None,
    ttl_s: float = PAUSE_TTL_S,
    read_limit: Callable[[str], tuple[int, bool] | None] | None = None,
) -> Callable[[], bool]:
    """Is work paused? — a cheap callable for a loop that is not allowed to import Prefect.

    A gate used as a PAUSE FLAG rather than a capacity cap: the limit is READ, never acquired, and
    a limit of zero on an active gate means paused. Reading rather than acquiring is what makes
    this usable inside a dispatch loop — no slot to hold, no lease to renew, nothing to release if
    the process dies mid-pause.

    **Fail-open, always.** A read that errors, a gate that does not exist, a server that is unwell
    — all answer "not paused". A campaign that stops working because a monitoring-adjacent read
    failed is a far worse failure than a pause that takes another ``ttl_s`` to take effect. A pause
    is an operator's convenience; running is the job.

    The returned callable is cheap enough for a tight loop (one read per ``ttl_s`` at most) and is
    safe to share across threads: a stale answer by up to ``ttl_s`` is the contract, so a race that
    returns the previous reading is not a defect.

    Args:
        name: The global concurrency limit read as a flag.
        log: Where the transitions announce themselves — entering a pause, and leaving it.
        ttl_s: How long a reading is trusted.
        read_limit: Injection point for tests; returns ``(limit, active)`` or ``None`` when the
            gate is absent. Defaults to a Prefect client read.
    """
    reader = read_limit if read_limit is not None else _read_limit_via_prefect
    state: dict[str, Any] = {"checked_at": None, "paused": False, "since": None, "announced_at": None}
    lock = threading.Lock()

    def paused() -> bool:
        now = time.monotonic()
        with lock:
            fresh = state["checked_at"] is not None and now - state["checked_at"] < ttl_s
            if fresh:
                return bool(state["paused"])
        try:
            reading = reader(name)
        except Exception as exc:
            if log is not None:
                log.warning("Could not read pause gate %r (%s) — treating as NOT paused", name, exc)
            with lock:
                state["checked_at"] = now
                state["paused"] = False
            return False
        is_paused = reading is not None and reading[0] == 0 and reading[1]
        with lock:
            was = bool(state["paused"])
            state["checked_at"] = now
            state["paused"] = is_paused
            if is_paused and not was:
                state["since"] = now
                state["announced_at"] = None
            if is_paused:
                since = state["since"]
                held = now - (since if since is not None else now)
                announce = state["announced_at"] is None or held - state["announced_at"] >= HOLD_LOG_EVERY_S
                if announce:
                    state["announced_at"] = held
            else:
                announce = False
                # `is not None`, not truthiness: a pause that began at monotonic 0.0 is still a
                # pause, and treating it as absent loses the resume line for it.
                resumed_after = now - state["since"] if was and state["since"] is not None else None
                state["since"] = None
        if log is not None:
            if is_paused and announce:
                log.warning(
                    "Inference is PAUSED by gate %r (limit 0) — the fleet holds and takes on no new "
                    "cell (%.0f min so far). In-flight chunks finish and land. Raise the limit with "
                    "`prefect global-concurrency-limit update %s --limit 1` to resume.",
                    name,
                    held / 60.0,
                    name,
                )
            elif not is_paused and resumed_after:
                log.info("Pause gate %r cleared after %.0f min — resuming", name, resumed_after / 60.0)
        return is_paused

    return paused


def fair_share_width(
    name: str,
    share_of: int,
    slot: int,
    *,
    initial: int,
    log: logging.Logger | logging.LoggerAdapter | None = None,
    ttl_s: float = PAUSE_TTL_S,
    read_limit: Callable[[str], tuple[int, bool] | None] | None = None,
) -> Callable[[], int]:
    """Fill ``slot`` of ``share_of``'s ingest width: its exact share of gate ``name``'s LIVE limit.

    The limit is dealt out like cards — ``limit // share_of`` each, and one more to each of the
    first ``limit % share_of`` slots — so the shares SUM TO THE LIMIT. That is the fairness:
    :class:`FleetGate` has none, and any surplus over the limit would contend on it, where a fill
    releasing a slot re-takes it for its own next cell long before a blocked fill's retry, so a
    rounded-up share lets whole fills starve.

    The width source for an :class:`~tessera_embeddings.orchestration.runners.ordered_pool.OrderedPool`,
    so the limit is the one concurrency control and an operator can move it either way mid-campaign.

    Floored at 1: at limit 0 one cell still reaches the :class:`FleetGate`, which HOLDS and says so,
    keeping the pause lever and its log line. The same floor means a limit between 1 and
    ``share_of - 1`` is oversubscribed — every fill runs one cell and the gate decides the order,
    without fairness — so keep the limit at or above the fill count except to pause. A failed read
    or an absent gate keeps the last width (``initial`` before any reading), as
    :func:`pause_signal` fails open: a read must not stop work.
    """
    reader = read_limit if read_limit is not None else _read_limit_via_prefect
    state: dict[str, Any] = {"width": initial, "checked_at": None, "limit": None}
    lock = threading.Lock()

    def width() -> int:
        now = time.monotonic()
        with lock:
            if state["checked_at"] is not None and now - state["checked_at"] < ttl_s:
                return int(state["width"])
            state["checked_at"] = now  # claimed before reading, so concurrent callers use the cache
        try:
            reading = reader(name)
        except Exception as exc:
            if log is not None:
                log.warning("Could not read ingest gate %r (%s) — keeping width %d", name, exc, state["width"])
            return int(state["width"])
        if reading is None:
            return int(state["width"])
        limit = reading[0]
        with lock:
            old, old_limit = int(state["width"]), state["limit"]
            new = max(1, limit // share_of + (slot < limit % share_of))
            state["width"], state["limit"] = new, limit
        if log is not None and limit != old_limit and 0 < limit < share_of:
            log.warning(
                "Ingest gate %r at %d is below one cell per fill (%d fills): every fill still runs one "
                "and the gate shares them without fairness. Set it to 0 to pause, otherwise to at least %d.",
                name,
                limit,
                share_of,
                share_of,
            )
        if new != old and log is not None:
            log.info(
                "Ingest width %d -> %d: gate %r at %d, shared by %d fill(s) (this is slot %d)",
                old,
                new,
                name,
                limit,
                share_of,
                slot,
            )
        return new

    return width


def _read_limit_via_prefect(name: str) -> tuple[int, bool] | None:
    """``(limit, active)`` for one global concurrency limit, or ``None`` if it does not exist.

    Reads BY NAME rather than listing. The list form takes a `limit` whose default the server caps
    at 200 and truncates silently, so on a workspace holding more limits than that this gate could
    fall off the page and read as absent — and absent is "not paused". An operator lowering the
    gate to zero would then watch clusters keep taking cells, with nothing reporting that the pause
    had not been seen. Asking for the one name removes the boundary rather than moving it.
    """
    from prefect.client.orchestration import get_client
    from prefect.exceptions import ObjectNotFound
    from prefect.utilities.asyncutils import run_coro_as_sync

    async def _read() -> tuple[int, bool] | None:
        async with get_client() as client:
            try:
                gl = await client.read_global_concurrency_limit_by_name(name)
            except ObjectNotFound:
                # A gate that was never created is not a pause — same answer the list form gives
                # when no row matches, and `pause_signal` documents why.
                return None
            return int(gl.limit), bool(gl.active)

    return run_coro_as_sync(_read())
