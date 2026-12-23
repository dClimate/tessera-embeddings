"""The block pool's stand-in: the same ``run``, in this process, with every payload still pickled."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any


def _sent(value: Any) -> Any:
    return pickle.loads(pickle.dumps(value))


class InProcessPool:
    """Runs blocks one at a time. A failure arrives as raised, not rebuilt from a worker's report."""

    def __init__(self, processes: int = 1) -> None:
        self.processes = processes
        self.payloads: list[Any] = []
        """What was run, in order."""
        self._loan: tuple[Callable[[], Any], Callable[[Any], None]] | None = None

    @contextmanager
    def lending(self, current: Callable[[], Any], adopt: Callable[[Any], None]) -> Iterator[None]:
        """As ``BlockPool.lending``."""
        before, self._loan = self._loan, (current, adopt)
        try:
            yield
        finally:
            self._loan = before

    def run(self, fn: Callable[[Any], Any], payloads: Iterable[Any]) -> Iterator[Any]:
        """As ``BlockPool.run``."""
        for payload in payloads:
            self.payloads.append(payload)
            if self._loan is not None:
                current, adopt = self._loan
                _sent(adopt)(_sent(current()))
            yield _sent(_sent(fn)(_sent(payload)))
