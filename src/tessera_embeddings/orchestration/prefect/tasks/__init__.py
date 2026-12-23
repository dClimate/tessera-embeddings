"""Prefect task shells.

Each shell pulls ``log`` from the Prefect context, delegates to a domain function, and
converts the dataclass result to a dict at the boundary
so Prefect's UI can display it. Domain functions never reach for context — they take
their logger and their workers as explicit parameters, which keeps them testable without a
running orchestrator.
"""
