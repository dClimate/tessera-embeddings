# Storage

Everything that reads or writes the datasets on S3, so the rules about what a valid write
looks like live in one place rather than in each pipeline stage.

The data sits in Icechunk, which puts version control over Zarr arrays: a write opens a
session, changes things, and commits. Nothing is visible until the commit lands, so a job
that dies part way leaves nothing half-written.

## Start here if you are contributing

**`zone_grid.py`** defines the groups a global store is divided into, and each one's map
projection, extent and name. A v1.1 store has 120 groups, `01N` to `60S`: 60 longitude bands,
split north and south. A v2 store has 60, `utm01` to `utm60`, one whole band each, which the
campaign fills as two halves, `utm01n` and `utm01s` (ADRs 037, 038). Two functions translate
between them: `group_and_half` gives the group and half a fill zone writes, and refuses a band
named whole, which is never one cell; `fill_zones_of` gives the halves that make up a band named
whole, as the registry and an operator may name it. The writers take the fill zone's name and
work out the group and half themselves.
Changing the world's coverage means changing this.

**`conventions.py`** writes the labels that travel with the data, so someone opening it can
tell what the numbers mean without asking us. A new metadata standard goes here.

**`registry.py`** builds the summary table published beside the data: one row per tile per
year saying whether it was filled and how good the coverage was. New columns that help
someone judge whether an area is usable belong here. Each run, a fill or an update, writes one
raw file per zone-year to `runs/`, named by its run ID; `registry_master.py` merges it into the
zone-year's file in `master/`, the one registry consumers read, tile by tile, so `master/` always
describes what the store holds now. It writes each file conditionally, so concurrent writers
cannot lose each other's rows, and only when the store's record of the year's runs
(`published_store.committed_runs`) accounts for every run file. `registry_rebuild.py` re-derives
a row's measurements from the store when a fill left them null. Both sit outside the inference
code identity, so changing them never invalidates staged work. The design is in
[`context_docs/storage/registry-master.md`](../../../context_docs/storage/registry-master.md).

## The rest

`zarr_store.py` is the largest file and holds the general read and write operations. It is
mostly rules about what makes a write safe: matching grids, no duplicate dates, no two
writers on one dataset. `manifest.py` refuses a write whose settings do not match the
dataset's.

`empty_store.py` creates a dataset with the right shape but no values in it, and
`global_store.py` does that for every group at once, so filling never resizes anything. It also
stamps the store's minimum optical depth rule on the root at seeding, where it never moves; a
targeted update may apply a looser line to its own cells and records it there (`update.py`,
[ADR 028](../../../context_docs/decisions/028-embed-every-pixel-with-an-optical-observation.md)).
`shard_writer.py` then fills one group-year in parallel. What stops two writers overwriting each other is the conflict check at
commit time; `session_catch_up.py` only shortens the work that check has to do.

**`update.py`** is how a group-year that is already filled gets some of its tiles redone: a named,
write-once plan of which tiles, under which land mask, either filling only the store's holes or
rewriting tiles whole. It records each update beside the original fill in the group's `updates`
attr, never over it, and `shard_writer.py` merges a holes update into the tiles it touches
([ADR 027](../../../context_docs/decisions/027-targeted-updates.md)). It sits outside both code
identities, like `campaign.py`.

**`provenance.py`** lays out the provenance record published beside the registry for the public
store: which satellite images went into each day's mosaic, and which one supplied every pixel on
every date. **`provenance_reader.py`** reads it back as polars tables: a day's images, a tile's,
and a pixel's from a latitude and longitude, following the registry's `source_runs`.
**`readmes.py`** publishes the readers' guides wherever one is missing: `docs/store-v2.md` as
`v2/README.md`, `docs/registry.md` as `v2/dclimate.registry/README.md`, and `docs/provenance.md` as
`v2/dclimate.registry/provenance/README.md`. The provenance record's design is in
[`context_docs/storage/registry-provenance-plan.md`](../../../context_docs/storage/registry-provenance-plan.md).

`campaign.py` tracks what is finished and clears out old versions, `published_store.py`
checks a finished dataset from outside, and `object_store.py` deletes what we no longer need.
`time_axis.py` and `icechunk_logging.py` are small shared helpers.
