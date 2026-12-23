"""Assemble a per-run ingest dossier from the log queries' JSON output.

The dossier is the deliverable of every at-scale ingest run: it renders the aggregates
(``ingest_log_queries.py``) into one markdown skeleton, leaving a
clearly-marked **Interpretation** section for the operator to fill in with the
bottleneck verdict and what to try next.

Pure: it reads JSON the other tool already produced and touches no AWS, so it is
deterministic and unit-testable, and the raw JSON stays the system of record.

Usage::

    te-ingest-log-queries ... > logs.json
    te-ingest-report --logs logs.json --run-id abc123 --zone 32633 --year 2025 --processes 180 --out dossier.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load_json(path: str) -> dict:
    """Read one profiling JSON file.

    Raises :class:`ValueError` for an unreadable or malformed file so ``main`` can turn it
    into a one-line message: the operator has usually mistyped a path or piped a tool's
    stderr over its stdout, and a traceback is a poor way to say so.
    """
    try:
        return json.loads(Path(path).read_text())
    except OSError as e:
        raise ValueError(f"cannot read {path}: {e}") from e
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON ({e}) — is it a profiling tool's stdout?") from e


def _md_table(rows: list[dict], limit: int = 25) -> str:
    """Render Insights rows (list of {col: val}) as a markdown table."""
    if not rows:
        return "_no matching log lines_\n"
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    head = "| " + " | ".join(cols) + " |\n"
    sep = "| " + " | ".join("---" for _ in cols) + " |\n"
    body = ""
    for r in rows[:limit]:
        body += "| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n"
    if len(rows) > limit:
        body += f"\n_({len(rows) - limit} more rows in the raw JSON)_\n"
    return head + sep + body


#: Marker appended to any section built from a capped (partial) result set. The producing
#: tools flag truncation in their JSON (``truncated``); the dossier is what an operator
#: reads, so it must carry the flag through rather than present a capped series as a full
#: run — peaks and onsets below a cap are lower bounds, and an onset may be missing entirely.
_PARTIAL = "**PARTIAL — hit the Insights row cap; figures below are lower bounds.**"


def _truncation_banner(logs: dict) -> list[str]:
    """A top-of-dossier warning naming every capped input, or [] when all complete.

    Repeated at the top because the per-section markers are easy to skim past, and a reader
    who misses the cap draws conclusions ("the retries stopped at 19:10")
    from a series that simply stopped early.
    """
    capped = [f"log query `{name}`" for name, q in logs.get("queries", {}).items() if q.get("truncated")]
    if not capped:
        return []
    return [
        f"> ⚠️ {_PARTIAL}",
        ">",
        f"> Capped inputs: {', '.join(capped)}. Re-run those over a narrower window "
        "before treating this dossier as a full-run profile.",
        "",
    ]


def _logs_section(logs: dict) -> str:
    out = ["### What the logs say", ""]
    for name, q in logs.get("queries", {}).items():
        out.append(f"**{name}** — {q['description']}")
        out.append("")
        rows = q.get("rows")
        if rows is None:
            out.append("_query failed (permission/timeout) — see stderr from the run_\n")
        else:
            if q.get("truncated"):
                out += [_PARTIAL, ""]
            out.append(_md_table(rows))
        out.append("")
    return "\n".join(out)


def build_dossier(args: argparse.Namespace, logs: dict) -> str:
    """Render the log-query JSON into the dossier markdown skeleton."""
    title = args.title or f"Ingest run {args.run_id or '(unlabeled)'}"
    meta = [
        f"# {title}",
        "",
        "| field | value |",
        "| --- | --- |",
        f"| run id | {args.run_id or '—'} |",
        f"| zone / year | {args.zone or '—'} / {args.year or '—'} |",
        f"| worker processes | {args.processes or '—'} |",
    ]
    win = logs.get("window")
    if win:
        meta.append(f"| window | {win['start']} → {win['end']} |")
    meta.append("")

    interpretation = [
        "## Interpretation",
        "",
        "> _Fill in from the sections below. Answer explicitly:_",
        "> - **Bottleneck verdict** — the machine's own cores, or waiting on something outside?",
        "> - **Limiting factor** — which signal capped this run (gate or write time, a stall between "
        "batches, a lost pool, an external 429/503 curve, S3 SlowDown)?",
        "> - **Next step** — more processes, fewer, larger batches; and any setting to try first.",
        "",
    ]

    # Above the Interpretation prompts on purpose: the operator must know a figure
    # is a lower bound BEFORE writing a verdict against it.
    banner = _truncation_banner(logs)

    return "\n".join(
        [
            "\n".join(meta),
            *(["\n".join(banner)] if banner else []),
            "\n".join(interpretation),
            _logs_section(logs),
            "---",
            "",
            f"_Raw JSON is the system of record: `{args.logs}`._",
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    """Parse args, load the profiling JSON, and emit the dossier."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs", required=True, help="ingest_log_queries.py JSON file")
    parser.add_argument("--run-id")
    parser.add_argument("--zone")
    parser.add_argument("--year")
    parser.add_argument("--processes", help="the leg's worker processes")
    parser.add_argument("--title")
    parser.add_argument("--out", help="write the dossier here (default: stdout)")
    args = parser.parse_args(argv)

    try:
        logs = _load_json(args.logs)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    dossier = build_dossier(args, logs)
    if args.out:
        Path(args.out).write_text(dossier)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(dossier)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
