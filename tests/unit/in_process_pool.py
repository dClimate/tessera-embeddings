"""The block pool's stand-in: the same ``run``, in this process, with every payload still pickled."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterable, Iterator
from typing import Any


def _sent(value: Any) -> Any:
    return pickle.loads(pickle.dumps(value))


class InProcessPool:
    """Runs blocks one at a time. A failure arrives as raised, not rebuilt from a worker's report."""

    def __init__(self) -> None:
        self.payloads: list[Any] = []
        """What was run, in order."""

    def run(self, fn: Callable[[Any], Any], payloads: Iterable[Any]) -> Iterator[Any]:
        """As ``BlockPool.run``."""
        for payload in payloads:
            self.payloads.append(payload)
            yield _sent(_sent(fn)(_sent(payload)))
