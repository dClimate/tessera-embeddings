"""Seed the UTM-zone groups of the global embeddings store (ADR-008 D1, ADR-037).

Metadata-only and cluster-less: it runs entirely on the flow runner, because a zone
group is a handful of schema arrays with no chunk data and so costs the same at any
extent. Idempotent — it seeds only the groups not already present, so a re-run after a
partial seed finishes the job without touching (and thus corrupting) the zones already
landed.

The first step of the global campaign: run it once before any :mod:`fill_zone_year`,
which treats the seeded group as the grid authority and creates nothing.
"""

from __future__ import annotations

from typing import Any, cast

import icechunk
import zarr
import zarr.errors
from prefect import flow, get_run_logger

from tessera_embeddings.config.inference import DEFAULT_MODEL_VERSION, ModelVersion, model_family
from tessera_embeddings.config.paths import BucketPaths
from tessera_embeddings.config.store_geometry import level0, spatial_dims_of
from tessera_embeddings.config.store_layout import layout_for
from tessera_embeddings.ingest.land_mask import read_registry
from tessera_embeddings.storage.campaign import campaign_status
from tessera_embeddings.storage.global_store import (
    _check_layout_matches,
    append_years,
    check_root_identity,
    create_global_repo,
    missing_seeded_arrays,
    open_global_repo,
    record_land_mask,
    seed_zone_groups,
    stamp_root_identity,
)
from tessera_embeddings.storage.time_axis import CAMPAIGN_YEARS, read_time_values, year_of
from tessera_embeddings.storage.zarr_store import is_missing_repo
from tessera_embeddings.storage.zone_grid import zone_layout_of, zones


def _land_mask_record(address: str | None) -> dict[str, str | int] | None:
    """The ``land_mask`` root attr for the registry at ``address``: address, SHA-256, cell count."""
    if not address:
        return None
    names, sha = read_registry(address)
    return {"registry": address, "sha256": sha, "cells": len(names)}


@flow(name="seed-global-store")
def seed_global_store(
    *,
    paths: BucketPaths,
    name: str = "tessera",
    years: tuple[int, ...] = CAMPAIGN_YEARS,
    model_version: ModelVersion = DEFAULT_MODEL_VERSION,
    optical_min_obs: int | None = None,
    land_mask: str | None = None,
    s3_region: str | None = None,
) -> dict[str, Any]:
    """Create the global-store repo (if absent) and seed every unseeded zone group.

    Args:
        paths: Deployment storage contract; the repo is ``paths.global_store(name)``.
        name: Global-store repo basename (default ``"tessera"``).
        years: The whole year axis. A new store is created with it. On a store whose zones all
            exist, years after its last are added, empty, to every zone (:func:`append_years`):
            run that with no fill in flight.
        model_version: The model this store holds, stamped on the root as ``geoemb:model``.
            Every later fill and update reads it there and runs that model, so this is the
            one place a global store's model is chosen. Its checkpoint, stamped as
            ``checkpoint_id``, is the model's own (:func:`checkpoint_filename`), the one every
            fill runs. A new store also takes the model's zone layout — ``utm01``…``utm60``
            for v2 onward, ``01N``…``60S`` for v1.1 (ADR 037); an existing store keeps its own.
        optical_min_obs: Minimum valid optical observations for a pixel to be embedded,
            stamped on the root as part of its write-once identity. **Deliberately has no
            default and is not read from the config constant**: it decides what the product
            contains, can never be changed for this store afterwards, and a value inherited
            from whatever a module happened to hold is not a decision anyone took. ``None``
            seeds a store with no such rule, as older stores have.
        land_mask: Address of the land-mask cell list the store's cells come from (one
            ``grid_<lon>_<lat>.tiff`` name per line). The seed reads it and records its address,
            SHA-256 and cell count on the root as ``land_mask``, so the published store names its
            own mask. ``None`` records nothing.
        s3_region: Optional S3 region for the global store, forwarded to open/create — like
            the campaign and fill paths, so a non-default-region deployment can seed at all.

    Returns:
        Summary: store path, zones seeded this run, zones already present, total, and any years added.
    """
    log = get_run_logger()

    # Lazy AWS import so the flow file imports on non-AWS machines (arch tests). This
    # mandatory FIRST step opens/creates the repo, so a callback-only or non-default-region
    # deployment needs the credential callback + region here too, not just in the campaign
    # and fill flows.
    from tessera_embeddings.providers.aws.credentials import iam_icechunk_credentials, icechunk_credentials_for

    store_path = paths.global_store(name)
    # CHOSEN FROM THE DESTINATION, not hard-wired. When the store lives in the partner-owned
    # published bucket and a writer role is configured, the task role cannot create or open it
    # and the seed fails with AccessDenied before anything exists. `icechunk_credentials_for`
    # returns the task-role provider unchanged for our own buckets, so the substitution only
    # happens where it is required.
    store_credentials = icechunk_credentials_for(store_path, iam_icechunk_credentials)

    # Read before anything is created, so a wrong address fails the seed rather than leaving a
    # store that names no mask.
    mask = _land_mask_record(land_mask)

    # Open-or-create with the global config (manifest split + preload). A missing repo raises
    # on open; create_global_repo persists the config via save_config.
    seeded: set[str]
    try:
        repo = open_global_repo(store_path, get_credentials=store_credentials, region=s3_region)
    except FileNotFoundError:
        log.info("Creating global store %s", store_path)
        repo = create_global_repo(store_path, get_credentials=store_credentials, region=s3_region)
        seeded = set()
        # A just-created store holds nothing; initialised because the unstamped-store refusal
        # below reads it on EVERY path, not only the every-zone-exists one.
        cells_landed = 0
    except icechunk.IcechunkError as exc:
        # Only a genuinely-missing repo means "create it". Auth/throttle/timeout/corruption
        # errors must NOT fall into the create path: it would fail against the live repo once
        # the transient error clears, and buries the real cause. Mirrors the ingest/campaign
        # is_missing_repo handling.
        if not is_missing_repo(exc):
            raise
        log.info("Creating global store %s", store_path)
        repo = create_global_repo(store_path, get_credentials=store_credentials, region=s3_region)
        seeded = set()
        # A just-created store holds nothing; initialised because the unstamped-store refusal
        # below reads it on EVERY path, not only the every-zone-exists one.
        cells_landed = 0
    else:
        # The repo exists but may still be UNSEEDED: a prior run can create it (and persist
        # its config) then crash BEFORE the first seed_zone_groups commit writes the root
        # group. campaign_status then reads a rootless store and raises GroupNotFoundError;
        # treat that as "nothing seeded yet" so this retry seeds the store (the flow's
        # advertised idempotency) instead of wedging every retry on the half-created repo.
        try:
            status = campaign_status(repo, years=years)
        except zarr.errors.GroupNotFoundError:
            log.info("Store %s exists but has no root group yet — treating as unseeded", store_path)
            seeded = set()
            cells_landed = 0
        else:
            # Kept whole, not reduced to its zone names: the every-zone-exists path below
            # needs to know whether any CELL has landed before it may stamp an identity.
            seeded = set(status.zones)
            cells_landed = status.zone_years_done

    # A new store takes its model's zone layout; one already seeded keeps its own (ADR 037), the
    # same rule as its Y/X names, so extending a store never mixes the two grids.
    all_zones = zones(zone_layout_of(seeded) or model_family(model_version).zone_layout)
    todo = [spec for zone_name, spec in all_zones.items() if zone_name not in seeded]

    # A retry after a partial seed must use the SAME year axis as the groups already
    # landed (ADR-008 D1): seeding the remainder with a different `years` would silently
    # leave the store with mixed axes. Later years are added once every zone exists, below.
    if seeded:
        root = zarr.open_group(repo.readonly_session(branch="main").store, mode="r")
        probe_name = sorted(seeded)[0]
        probe = cast("zarr.Group", root[probe_name])
        existing_years = tuple(year_of(t) for t in read_time_values(level0(probe)))
        if todo and existing_years != tuple(years):
            raise ValueError(
                f"years {tuple(years)} differ from the store's existing axis {existing_years} "
                f"({len(seeded)} zone(s) already seeded) — finish seeding with the store's own years, "
                "then add later ones."
            )
        # And the LAYOUT, alongside the axis it belongs with. `seed_zone_groups` runs this
        # check too, but only while it is CREATING something — so a rerun against a store whose
        # groups all exist reported "seeded successfully" without ever applying it, and an
        # older-schema store passed a seed the helper itself would have refused, failing later
        # at fill or read against a store an operator was told was fine. One group suffices:
        # every group shares one axis and one layout, the same invariant the helper's own
        # single-group check rests on.
        # Against the store's own Y/X names, which a store keeps whatever the model seeding it.
        layout = layout_for(model_version, single=False).with_spatial_dims(spatial_dims_of(probe))
        _check_layout_matches(probe, probe_name, layout)
        # And COMPLETENESS, which the layout check does not cover: it iterates `layout.arrays`,
        # the six data arrays, while a seed also writes six coordinates beside them. An older
        # store missing `month` or `time_bnds` therefore passed the layout check and still
        # failed at fill or read — the exact case this block exists to catch.
        if missing := missing_seeded_arrays(probe, layout):
            raise ValueError(
                f"Zone group {probe_name!r} in {store_path} is missing {sorted(missing)}. The store "
                f"was seeded by an older schema or a crashed run, so reporting this reseed as "
                f"successful would hand the campaign a store that fails at fill or read instead. "
                f"Reseed into a fresh store, or remove the incomplete groups and seed them again."
            )

    def _refuse_stamping_over_landed_cells(root_attrs: dict, how_many_groups: str) -> None:
        """Refuse to stamp a write-once identity onto a store that already holds cells.

        Called on BOTH seeding paths, because both stamp: the every-zone-exists path through
        `stamp_root_identity`, the incremental path as a side effect of `seed_zone_groups`,
        which writes the root identity whenever it is absent while adding groups. A store with
        SOME zones seeded, no root identity and landed cells would otherwise have those cells
        attributed to an encoder and a depth rule nobody verified — and the stamp is write-once
        and read by every later fill to decide what may write, so later fills would then mix
        under that false identity.
        """
        if "geoemb:model" in root_attrs or not cells_landed:
            return
        raise ValueError(
            f"Store {store_path} has {how_many_groups} and {cells_landed} landed cell(s) but no root "
            f"identity. Refusing to stamp one: this cannot know which encoder or minimum-depth rule "
            f"those cells were filled under, and the stamp is write-once and read by every later "
            f"fill. Verify the existing data's provenance and stamp it deliberately, or fill a "
            f"freshly seeded store."
        )

    if not todo:
        # seed_zone_groups is where the write-once root identity is checked, and it is not
        # reached when there is nothing to create — so a rerun asking for a different model
        # or minimum-depth rule would report a clean seed, leave the old identity standing and
        # let the campaign follow the OLD rule. Checked here too, on the path that skips the seed.
        root_attrs = dict(zarr.open_group(repo.readonly_session(branch="main").store, mode="r").attrs)
        # The model's layout is what the seed below uses (seed_zone_groups' default), so the
        # identity compared here is the identity that a seed would have written.
        check_root_identity(
            root_attrs,
            layout=layout_for(model_version, single=False),
            model_version=model_version,
            optical_min_obs=optical_min_obs,
        )
        _refuse_stamping_over_landed_cells(root_attrs, f"all {len(all_zones)} zone groups")
        # After every check above and before the stamp, so a refused request changes nothing.
        years_added = append_years(repo, years)
        if "geoemb:model" not in root_attrs:
            # UNSTAMPED, and no group is created here to stamp it as a side effect. Seeding a
            # store predating the root identity would otherwise report success having written
            # neither the model nor the depth rule asked for — and the fill gates pass on
            # an ABSENT attr (`if seeded is not None`, `optical_min_obs` compared to None), so
            # the store would accept anything while the operator was told it was seeded.
            snapshot = stamp_root_identity(
                repo,
                layout=layout_for(model_version, single=False),
                model_version=model_version,
                optical_min_obs=optical_min_obs,
            )
            log.info(
                "Store %s was seeded without a root identity and holds no data — stamped it (%s); "
                "minimum optical depth %s",
                store_path,
                snapshot,
                optical_min_obs if optical_min_obs is not None else "no rule",
            )
        record_land_mask(repo, mask)
        log.info("All %d zone groups already seeded in %s; years added: %s", len(all_zones), store_path, years_added)
        return {
            "store_path": store_path,
            "seeded_now": 0,
            "already_seeded": len(seeded),
            "total": len(all_zones),
            "years_added": list(years_added),
        }

    # BEFORE the incremental seed, because that seed stamps the root identity as a side effect
    # of adding groups: a partially seeded store predating the identity and holding cells would
    # otherwise have them attributed to an identity this call invented.
    if seeded:
        _refuse_stamping_over_landed_cells(
            dict(zarr.open_group(repo.readonly_session(branch="main").store, mode="r").attrs),
            f"{len(seeded)} of {len(all_zones)} zone groups",
        )
    snapshot = seed_zone_groups(
        repo,
        todo,
        years=years,
        model_version=model_version,
        optical_min_obs=optical_min_obs,
        commit_msg=f"seed {len(todo)} zone group(s)",
    )
    record_land_mask(repo, mask)
    log.info(
        "Seeded %d zone group(s) into %s (%s); minimum optical depth %s",
        len(todo),
        store_path,
        snapshot,
        optical_min_obs if optical_min_obs is not None else "no rule",
    )
    return {
        "store_path": store_path,
        "seeded_now": len(todo),
        "already_seeded": len(seeded),
        "total": len(all_zones),
        "snapshot_id": snapshot,
    }
