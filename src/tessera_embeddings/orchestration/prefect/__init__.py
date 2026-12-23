"""Prefect orchestration layer.

The **only** place in the package where ``import prefect`` is allowed; the
architecture tests in ``tests/architecture/`` enforce that.

* ``tasks/`` — thin ``@task`` shells that take ``log`` from
  :func:`prefect.get_run_logger`, then delegate to a domain function.
* ``flows/`` — ``@flow`` files that provision substrate (a Ray cluster) via the
  ``providers/`` package where a stage needs one, and call one or more task shells.

An ingest flow provisions nothing: its task shell runs in the flow's own process and starts its
worker processes beside it (see the "One flow per ingest" section of this package's README).
"""
