"""Shared utility functions used across the src package."""

from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime


def utcnow_iso() -> str:
    """Get current UTC time as ISO format string."""
    return datetime.now(UTC).isoformat()


def terminate_pool(ex: ProcessPoolExecutor) -> None:
    """Tear a pool down without waiting on it, then kill whatever is still alive.

    Never joined, even on the clean path: a finished worker's results are already the parent's, so
    ``shutdown(wait=True)`` on one that will not exit is an unbounded park that would make a
    watchdog inert. Safe for a pool writing to a store because an unmerged ``ForkSession`` is
    icechunk's own way to orphan chunks — a kill costs unreferenced objects, never committed data.
    ``_processes`` is private (no public terminate API) and read BEFORE ``shutdown``, which nulls it; guarded so a
    rename degrades to a wait-free shutdown.
    """
    procs = list((getattr(ex, "_processes", None) or {}).values())
    ex.shutdown(wait=False, cancel_futures=True)
    for proc in procs:
        if proc.is_alive():
            proc.terminate()
