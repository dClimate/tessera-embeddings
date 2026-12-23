"""Prefect ``@flow`` definitions.

Each flow file binds a piece of domain logic to a substrate. The shape is consistent across files:

1. Validate / parse parameters.
2. Enter a provider context manager if the stage needs a cluster (``providers.aws.ray.ray_cluster``
   or its local equivalent). Ingest needs none.
3. Call a task shell that delegates to a domain function. It runs in the flow's process, and
   dispatches to Ray actors or to worker processes of its own.
4. Return the task's result.
"""
