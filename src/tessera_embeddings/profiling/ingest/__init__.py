"""Ingest-stage profiling, from the logs the legs leave in CloudWatch.

- :mod:`.ingest_log_queries` — Logs-Insights aggregates over a run: what each date or batch cost, and
  whether anything outside pushed back (catalog throttling, retry storms, S3 SlowDown, lost pools).
- :mod:`.report` — assembles them into a per-run dossier.

See ``README.md`` in this directory for the per-run workflow.
"""
