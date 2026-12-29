# Conforming to the Zarr conventions: what the stores declare, how it is checked, and why

Every output store describes itself through the metadata conventions GeoZarr currently consists of,
plus the geoembeddings convention for the embeddings themselves. This records which versions we
follow, how conformance was verified, and the handful of places where following a convention meant
writing less rather than more, and the STAC catalogue entry kept beside each global store (§7).
The code is `storage/conventions.py`; this was last audited in
PR #218 (2026-10-22).

## 1. What a store declares

| node | conventions registered | what it carries |
|---|---|---|
| root (global store) | `geoemb` | encoder, source data, quantization, `gsd`; once for every zone; `spatial_layout` in a `utm_zones` store |
| zone group, or root of a single-ROI store | `proj`, `spatial` (+ `geoemb` on a single-ROI root) | CRS as `proj:code`, `proj:wkt2` and `proj:projjson`; the grid as `spatial:dimensions`, `transform`, `shape`, `bbox`, `registration` |
| zone group, or root of a single-ROI store, of a **v2** store | `multiscales` as well | a `layout` with one entry, `0`: the child group holding the 10 m arrays (ADR 031 §1) |
| every array spanning both spatial dimensions | `spatial` | `spatial:dimensions` repeated from the group |
| the Y and X coordinate arrays | none (CF attributes) | `standard_name`, `units: m`, `axis`, only for real coordinates in a metre CRS |

The Y and X dimensions are `northing`/`easting` in a v1.1 store and `y`/`x` from v2 on
([ADR 032](../decisions/032-v2-stores-name-their-axes-y-and-x.md)); every attribute above names
whichever the store has. A v2 store's arrays sit in its level group `0`: the group attributes in
the table stay on the group above it, and each array's own attributes travel with it into `0`; the root also names v2's usable prefixes in
`embedding_prefixes` (16, 32, 64, 128).

| convention | version followed | latest upstream |
|---|---|---|
| [proj](https://github.com/zarr-conventions/proj) | v0.1 | v0.1 (`main` is identical) |
| [spatial](https://github.com/zarr-conventions/spatial) | v0.1 | v0.1 (`main` is identical) |
| [geoemb](https://github.com/geo-embeddings/embeddings-zarr-convention) | v1, as its schema names it | `main`; no tag has been cut |
| [multiscales](https://github.com/zarr-conventions/multiscales) (v2 stores) | v0.1 | v0.1, a pilot; v1 expected by the end of 2026 |
| [zarr-conventions-spec](https://github.com/zarr-conventions/zarr-conventions-spec) | v1 | v1 |

[GeoZarr's own list](https://github.com/zarr-developers/geozarr-spec) is proj, spatial and
multiscales, with "CF in Zarr" still under consideration. A v2 zone group is a multiscales
pyramid of one level so far: no coarser level is built, because a mean of embeddings is not a
sound coarser embedding and the aggregation is still being researched. A later level is a new
group beside `0` and a new `layout` entry naming the level it derives from.

## 2. How conformance is checked

Seed a two-zone global store and assemble a single-ROI store locally. Then validate every node's
`zarr.json` against the schema of each convention it registers, matched by `uuid`, and add the
cross-node checks a schema cannot express: `spatial:shape` against the coordinate arrays, and every
spatial array carrying its own `spatial:dimensions`. `proj:projjson` is validated separately against
[PROJJSON v0.7](https://proj.org/schemas/v0.7/projjson.schema.json), which the proj schema
references remotely.

**Use a JSON Schema 2020-12 validator, not the draft-07 the schemas declare.** Draft-07 ignores
every keyword beside a `$ref` ([proj#28](https://github.com/zarr-conventions/proj/issues/28)), and
that is exactly where the proj and spatial schemas check the `zarr_conventions` entry. A control
array registered as `"spatial:"`, and another with no registration at all, both pass draft-07 with
zero errors; 2020-12 rejects each. A corrupted `proj:projjson` is likewise rejected.

| store | built by main | built by PR #218 |
|---|---|---|
| two-zone global store | 21 problems | 0 |
| single-ROI store | 5 problems | 0 |

These counts cover the schemas and the cross-node checks. The decisions in section 3 that concern
meaning (which layout to claim, which source URLs to list) were checked by reading each
specification's prose.

## 3. Decisions

**The registration names stay `"proj"` and `"spatial"`, without a colon.** Upstream dropped the
colon on 2026-05-14 (spatial#27, proj#22), and both v0.1 schemas pin the bare name as a `const`.
rioxarray (0.22 and 0.23) still looks for `"spatial:"` and `"proj:"`, but the conventions spec says
a `name` "MUST NOT be used by tools to identify the Convention", so we follow the schema rather than
the reader. The published store matched rioxarray until ADR 024's repair corrected the names.

**The geoemb registration carries its `uuid` and no URLs.** Its schema pins `schema_url` and
`spec_url` to `refs/tags/v1` as `const`, a tag upstream has not cut, so those URLs 404, and the
conventions spec defines both as URLs that resolve. An earlier commit-SHA URL resolved but failed
the schema's `const`. The schema accepts a registration by `uuid` alone, which is how the geoemb
README's own examples register it; the URLs return once the tag exists.

**Every spatial array repeats `spatial:dimensions`.** The spatial spec requires it on every array
and makes it optional on groups. The group keeps its own copy, which the geoembeddings spec asks of
per-zone stores. The transform, bbox and CRS stay on the group only: the spatial spec lets child
arrays inherit group properties, and the v0.1 schema requires nothing else on arrays. So a variable
opened alone, such as an xarray `DataArray`, knows which of its dims are spatial but not where they
lie; repeating the transform and `proj:code` per array is a v2 question (§5).

**The coordinate arrays carry CF attributes, but CF is not registered.** `axis`, `standard_name` and
`units` are what CF-reading tools use to find the spatial axes. They claim the values are
projected metres, so they are written only when the group declares both halves of that claim:
real coordinates (`spatial:dimensions`, which a store whose Y/X coordinates are bare pixel
indices never gets) and a metre CRS in its own `proj:code`, the same rule as `geoemb:gsd`. Reading
the group's declarations, rather than the inputs, means the labels follow whatever the store
declares, including a CRS derived from the MGRS tile. A store with pixel-index coordinates gets no `proj:`
either: a reader pairing a CRS with indices would place the raster at that CRS's origin. The [CF convention for Zarr](https://github.com/zarr-conventions/CF)
is a proposal with no release, and its registration example adds a `version` field the conventions
spec forbids, so registering it would not validate.

**`geoemb:spatial_layout` is written only where it is true.** The schema allows two values:
`"utm_zones"`, defined as 60 groups named `utm01` to `utm60`, and `"global"`, one array in a global
CRS. A store in the `utm_zones` layout (v2 onward, [ADR 037](../decisions/037-v2-stores-use-the-utm-zones-layout.md))
declares the first on its root. Each of its groups is a full column in the northern CRS, with the
south as negative northings, as in the convention's own TESSERA example. A hemisphere-layout store
(120 groups named `01N` to `60S`, [ADR 011](../decisions/011-campaign-zone-ingestion.md)) and a
single-ROI store match neither value, so they omit the optional field: a tool following the spec
would look for `utm33` and not find it.

**`geoemb:source_data` lists resolvable dataset references:** the Earth Search `sentinel-2-l2a`
collection we query, which indexes both the `sentinel-cogs` and `sentinel-s2-l2a` buckets
([ADR 021](../decisions/021-correct-the-boa-offset-per-image.md)), and the OPERA RTC-S1 DOI. They
replace `s3://sentinel-cogs`, one of the two buckets, and an ASF datapool directory URL that 404s.

**`geoemb:model` names each model's Hugging Face repository**, which holds its checkpoints and
model card: `geotessera/TESSERA-V-1.1` and `geotessera/TESSERA-V-2.0-2B-L`. v1.1 first carried
`https://geotessera.org/model/1.1`, the pattern of the convention's own TESSERA example
(`examples/tessera_example.json`, `/model/1.0`), which never resolved. The URL is part of the
store's identity, so the old one stays readable as v1.1 (`former_encoder_urls` in
`config/inference.py`), and the gates compare the model a URL names rather than the string.

## 4. What readers see

Measured with rioxarray 0.22 and odc-geo 0.5.1 on a seeded zone group:

| | built by main | built by PR #218 |
|---|---|---|
| rioxarray: spatial axes of a zone group / of one variable | neither found | both found |
| rioxarray: CRS of a zone group / of one variable | found / not found | found / not found |
| odc-geo: CRS of one variable | not found | not found |

The CRS lives on the zone group, which is where the proj spec recommends it, and xarray does not
pass a group's attributes to a variable ([rioxarray#888](https://github.com/vylor/rioxarray/issues/888)).
Readers write it themselves; the recipe is in
[reading the published store](reading-the-published-store.md#2a-georeferencing-where-a-pixel-actually-is).
Repeating `proj:` on every array, or adding a CF `grid_mapping` variable, would remove that step.

## 5. Upstream changes to watch before seeding v2

- **A single-source rule for `spatial:`** ([spatial#32](https://github.com/zarr-conventions/spatial/issues/32),
  [#23](https://github.com/zarr-conventions/spatial/issues/23)). Open, not released. It would put
  `dimensions`, `transform` and `shape` on arrays only, forbid `bbox` beside an affine transform, and
  leave groups only `bbox`. Our group-level transform and shape would then move to the arrays;
  v2 should decide then whether `proj:code` moves with them, so one variable read alone is
  georeferenced.
- **Versioning by `uuid`** ([zarr-conventions-spec#38](https://github.com/zarr-conventions/zarr-conventions-spec/issues/38)).
  Open. It may change how a registration names its version.
- **The geoemb `v1` tag**, which would let the registration carry its `schema_url` and `spec_url`.
- **geoemb following STAC Embeddings v1.0.0.** The STAC extension's v1.0.0 (2026-10-28) made
  `dimensions` an array, split quantization into `quantization_method` and `original_data_type`,
  and turned the model into an optional link. geoemb, which has no release since 2026-04-04, still
  requires the old shapes, so our root attributes keep them. If geoemb follows, the change is one
  root-attribute commit per store, after the fill flows' model gate (ADR 011) reads the new field.

## 6. The published v1.1 store

Its groups were seeded before this audit. It differs from what the code now writes in six ways,
all metadata: the geoemb registration's commit-SHA URLs, the old `geoemb:model` URL,
`geoemb:spatial_layout: "utm_zones"` on hemisphere groups, the earlier `geoemb:source_data`, no CF
attributes on `northing`/`easting`, and no `spatial:dimensions` on the arrays.

The first four are on the root, and `scripts/maintenance/restamp_root_metadata.py` repairs them in
one commit: dry run by default, the snapshot before it tagged `before-root-metadata-restamp`, and
`--rollback` to restore it. The store is written only through the ETLWriter role, so it runs on a
production box. Run it after the code with the new URL is deployed to the yield-embeddings images:
older code reading the new URL would refuse the store. The last two touch all 120 zone groups and
remain deferred; a repair would be one commit, made the way
[ADR 024](../decisions/024-spatial-transform-origin-is-the-pixel-corner.md) made its own.

## 7. The STAC collection beside each global store

A global store is also described by a [STAC](https://stacspec.org) Collection, `collection.json`,
kept beside the Icechunk repository rather than inside it, so search tools and catalogues can find
the store without opening it. It is built from the store itself by
`scripts/build/build_stac_collection.py`, with `build_stac_collection` in `storage/conventions.py`
mapping the root's `geoemb:` attributes onto the
[STAC Embeddings extension v1.0.0](https://github.com/stac-extensions/embeddings). Being outside the
store, it applies to a store after the fact, and writing it needs no store commit.

**Shape.** One Collection with no Items and one asset, with the roles `data` and `embeddings`,
pointing at the repository. This is the STAC shape for a single store with a time dimension; the
extension's rule that Items carry an `embeddings` asset applies only where there are Items. The
asset's media type is `application/vnd.zarr+icechunk`, the type xpystac reads, because a plain Zarr
reader cannot open the store. The [Storage extension](https://github.com/stac-extensions/storage)
states the bucket, region and anonymous access. The license is CC0-1.0, the README's for the data.

| STAC | from |
|---|---|
| `emb:type`, `emb:dimensions` (as `[n]`), `data_type`, `gsd` | `geoemb:type`, `geoemb:dimensions`, `geoemb:data_type`, `geoemb:gsd` |
| `emb:quantization_method`, `emb:original_data_type` | `geoemb:quantization.method` (`per_pixel_scale`), `.original_dtype` |
| `emb:temporal_period` | `P1Y`: the store's calendar-year slots |
| `emb:encoder_model` link | `geoemb:model` |
| `title` | the last part of `geoemb:model`, then ` global embeddings` |
| `derived_from` links | `geoemb:source_data` |
| temporal extent | the union of the zone groups' `years_complete`; open at both ends while it is empty |
| spatial extent | 59.45°S to 83.65°N, the product's extent ([ADR 017](../decisions/017-no-antarctic-coverage.md)) |

**Quantization.** Our scale is one float per pixel, in the `scales` array. STAC can express only a
per-band `raster:scale`, which would be false, so the collection leaves the Raster extension out,
names the `scales` array in its description, and links (`emb:quantization`) to the geoemb
convention's definition of an array scale.

**What is left out, so the file does not drift.** No snapshot id (it changes on every commit), no
`updated` time, no `geoemb:build_version` (rewritten whenever the root is stamped), and no
statement of how much is filled. The temporal extent comes from `years_complete` rather than the
`time` axis because every year slot is seeded up front: the axis would advertise all nine years
on the day a v2 store is seeded.

**When to rebuild it.** Hole fills, shard rewrites and zone fills within years already complete
change nothing in it. Rebuild after a year is first completed in any zone, or after the store's
`geoemb:source_data` changes. The collection repeats the root's values, so a repair of the root (§6)
reaches it on its next rebuild.
