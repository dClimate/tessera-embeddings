"""Ingest settings arrive as Prefect JSON and are checked before any leg starts."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tessera_embeddings.config.ingest import IngestSettings


def test_sources_from_json_parameters_are_read_per_year() -> None:
    settings = IngestSettings.model_validate({"s2_sources": {"2017": ["planetary-computer", "sentinel-2-l2a"]}})
    assert settings.s2_sources == {2017: ("planetary-computer", "sentinel-2-l2a")}


@pytest.mark.parametrize(
    "source",
    [
        ["nowhere", "sentinel-2-l2a"],
        ["earth-search", "sentinel-2-c9"],
        ["planetary-computer", "landsat-c2-l2"],  # registered, but not Sentinel-2
        ["earth-search", "sentinel-2-l1c"],  # Sentinel-2, but no scene classification
    ],
)
def test_a_source_that_is_not_sentinel_2_l2a_is_refused_at_run_start(source: list[str]) -> None:
    with pytest.raises(ValidationError, match="s2_sources\\[2017\\]"):
        IngestSettings(s2_sources={2017: source})


@pytest.mark.parametrize("retired", ["max_workers", "min_workers", "s1_worker_fraction", "perf_report_uri"])
def test_a_setting_that_no_longer_exists_is_refused_not_ignored(retired: str) -> None:
    """Ignored, a dispatch that still caps its workers would run at the default width instead."""
    with pytest.raises(ValidationError, match=retired):
        IngestSettings.model_validate({retired: 1})
