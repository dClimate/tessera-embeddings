"""Offline tests for the ingest dossier assembler.

``build_dossier`` is a pure merge over the profiling JSON; these tests pin that
it renders each section, tolerates a missing input, and surfaces the operator's
Interpretation prompts — no AWS involved.
"""

from __future__ import annotations

import argparse

from tessera_embeddings.profiling.ingest import report as rep

_LOGS = {
    "log_group": "/ecs/tessera/ingest",
    "window": {"start": "2026-07-24T18:00:00Z", "end": "2026-07-24T20:00:00Z"},
    "queries": {
        "http_retries_by_service": {
            "description": "retries by service",
            "rows": [{"service": "CMR", "retries": "418"}, {"service": "STAC", "retries": "12"}],
        },
        "s3_slowdown": {"description": "503s per bin", "rows": []},
        "lost_pools": {"description": "raw losses", "rows": None},
    },
}


def _args(**over):
    base = dict(
        logs="logs.json",
        run_id="abc123",
        zone="32633",
        year="2025",
        processes="180",
        title=None,
        out=None,
    )
    base.update(over)
    return argparse.Namespace(**base)


def test_full_dossier_has_all_sections():
    md = rep.build_dossier(_args(), _LOGS)
    assert "# Ingest run abc123" in md
    assert "## Interpretation" in md and "Bottleneck verdict" in md
    # log query tables + states rendered
    assert "http_retries_by_service" in md and "| CMR | 418 |" in md
    assert "_no matching log lines_" in md  # s3_slowdown rows == []
    assert "query failed" in md  # lost_pools rows == None
    # run metadata
    assert "32633 / 2025" in md and "| worker processes | 180 |" in md
    assert "2026-07-24T18:00:00Z → 2026-07-24T20:00:00Z" in md


class TestBadInputFiles:
    """A mistyped path or a stderr-polluted file is a message, not a traceback."""

    def test_missing_file_exits_nonzero_with_a_message(self, tmp_path, capsys):
        rc = rep.main(["--logs", str(tmp_path / "nope.json")])
        assert rc == 1
        assert "cannot read" in capsys.readouterr().err

    def test_malformed_json_names_the_likely_cause(self, tmp_path, capsys):
        bad = tmp_path / "logs.json"
        bad.write_text("WARNING: query hit the cap\n{}")
        rc = rep.main(["--logs", str(bad)])
        assert rc == 1
        assert "not valid JSON" in capsys.readouterr().err


class TestTruncationIsNeverSilent:
    """A capped input must never be presented as a full-run profile.

    The producing tools flag the Insights row cap in their JSON, but the dossier
    is what an operator actually reads and writes a verdict against — so if it
    dropped the flag, a series that merely stopped early would be read as "the retries
    stopped". Both the banner and the per-section markers are pinned here.
    """

    def test_untruncated_dossier_has_no_partial_warning(self):
        """The fixtures carry no ``truncated`` key, as older JSON written before the flag did."""
        md = rep.build_dossier(_args(), _LOGS)
        assert "PARTIAL" not in md

    def test_truncated_log_query_is_flagged_and_named(self):
        logs = {
            **_LOGS,
            "queries": {
                "http_retries_by_service": {
                    **_LOGS["queries"]["http_retries_by_service"],
                    "truncated": True,
                },
                "s3_slowdown": {**_LOGS["queries"]["s3_slowdown"], "truncated": False},
            },
        }
        md = rep.build_dossier(_args(), logs)
        assert "log query `http_retries_by_service`" in md
        assert "s3_slowdown" in md and "log query `s3_slowdown`" not in md
        # In the banner above the verdict, and again at the figures themselves.
        assert md.index("PARTIAL") < md.index("## Interpretation")
        assert md.count("PARTIAL") >= 2
