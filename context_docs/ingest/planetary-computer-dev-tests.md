# Reading Sentinel-2 from Planetary Computer: dev tests, November 2026

Tests of the Planetary Computer read path (PR #279) on global-tessera-dev, 24–27 November 2026,
before any year is routed to it. Every run used the S2 ROI ingest flow with `provider` and
`collection` named, 60 ARM Fargate workers per ingest unless stated, against an Earth Search
control run at the same time. All test data has been deleted.

## Summary

- **Pixels are right** (§1). Values differ slightly because the two catalogues hold different ESA
  processing runs.
- **One ingest is about 3.5 times slower than Collection 1** (§2). Every request crosses a 160 ms
  round trip to Azure West Europe, against 1 ms to S3 in Oregon. On the standing `t4g.micro` NAT
  instances it is 40–50 times slower, because their connection table fills.
- **Microsoft holds each client address to about 1.3 GB/s** (§3). Past about three ingests per
  address each slows in proportion. Reading from Frankfurt meets the same ceiling (§4).
- **At 60 ingests at once the cheapest design is Oregon at one or two ingests per NAT address**:
  30–60 addresses, about $34,000–38,000 per global year against $9,000 from Earth Search (§5).
- **The read token works at scale** once a fleet shares one, and source reads are retried in place
  because a dropped connection can make GDAL call a sound file unreadable (§3).

## 1. Pixel agreement

Tiny ROI `tiny_epsg5070.zarr`, 4 workers. Ratio is the median of Planetary Computer ÷ control
over pixels whose scene classification is vegetation, bare soil or water in both mosaics.

| Window | Control | Dates kept (control / PC) | Median ratio, per date | SCL agreement |
|---|---|---|---|---|
| July 2023 | Collection 1 | 12 / 12, same dates | 1.000–1.006 at the same baseline (05.09); up to 1.015, and 0.925 in blue on one hazy date, where PC holds ESA's 2024 reprocessing (05.10) | 98.0–99.9% |
| July 2018 | legacy | 9 / 10 | 0.86–1.08; PC is baseline 02.12 processed by Esri, the legacy collection is Earth Search's own Sen2Cor runs | 88–100% |
| February 2018 | legacy | 4 / 7 (snow: too few clear pixels for ratios) | — | 92–100% |

In every pair, no pixel is empty in one mosaic while filled in the other, including on the 2018
files that declare no nodata of their own; `stac._rekey_assets` declares it.

## 2. Speed of one ingest

NAT instance raised to `c7gn.16xlarge`, which dropped no packets. Two Planetary Computer fleets
shared one address, so a lone ingest may be slightly faster. Times are ingest only.

| Area and window | Collection 1 | Planetary Computer | Ratio | Dates kept, both |
|---|---|---|---|---|
| Iowa, July 2023 | 3.6 min | 13.0 min | 3.6× | 21 / 25 |
| Zone 35N, 2024-01-01..07 | 14.1 min | 38.3 min | 2.7× | 6 / 7 |

The coverage gate and the write slow by the same factor (Iowa 3.7× and 3.9×), so the cost is in
each read. From the NAT instance a request to Azure West Europe takes a 160 ms round trip and a new
connection 0.65 s to its first byte, against 1 ms and 0.15 s to S3; 8 MB arrives in 2.9 s against
0.1 s. Planetary Computer's 512-pixel blocks, against Earth Search's 1,024, add requests per read.

- **The standing NAT instances are too small.** On dev's (and production's) `t4g.micro` the Iowa
  run kept 2 dates in 40 minutes and was cancelled: its connection table held 7,678 of a maximum
  7,680 entries, which scales with memory. One ingest peaks at 21,000–29,000 tracked connections.
- **A long run is fine.** Iowa, all of 2018: 188 of 280 dates kept in 2 h 10 min, no failures, the
  roughly 45-minute token renewed several times, no slowdown over the run.

## 3. Several ingests at once

A campaign runs up to 60 ingests at once. Each Dask cluster runs in one subnet, so its traffic
leaves through one NAT instance and one public address. Rounds pinned clusters to chosen subnets
and ran one-month Iowa 2023 ingests, each with a Collection 1 control for the same month.

**The token service throttles each address.** With each worker fetching its own token, two 60-worker
fleets behind one address were refused (HTTP 429) at start, and with ten jittered retries over ten
minutes so were six fleets behind two addresses. With one token per fleet
([authentication](../../docs/ingest/authentication.md#planetary-computer-read-tokens)), six fleets
behind one address all started, with no token error.

**Dropped connections failed two of those six.** Behind a `c7gn.8xlarge` NAT instance, GDAL logged
8,214 retries of range reads that got no HTTP status, and two ingests failed on sound files reported
as "not recognized as being in a supported file format": a connection lost during a file's header
read, which GDAL does not retry or log ([source-read failures, Cause 13](source-read-failures.md)).
EC2's counter showed why: the NAT instance dropped 15.2 million packets in 19 minutes for exceeding
its packets-per-second allowance (`pps_allowance_exceeded`, invisible to Linux), while bandwidth and
connection tracking stayed within limits. A NAT forwards every packet twice, so packet rate, not
bandwidth, sizes it. With each source read retried in place all six completed (32 reads succeeded
on a second try), and on a `c7gn.16xlarge` no round dropped a packet.

**Microsoft caps each address at about 1.3 GB/s.** With the NAT out of the way:

| Ingests per address | Ratio to Collection 1, per month | Mean | NAT instance throughput |
|---|---|---|---|
| one, over three addresses | 3.2–4.0× | 3.5× | |
| two, over three addresses | 3.4–4.6× | 4.0× | |
| three, over two addresses | 3.9–4.6× | 4.3× | 1.8 GB/s in total |
| six, behind one address | 5.2–6.8× | 5.9× | 1.25 GB/s |
| twelve, behind one address | 11.1–13.3× | 12.4× | 1.2–1.4 GB/s |

Every run completed with the same dates kept as its control, within one date where the catalogues
differ. Six and twelve behind one address carry the same total, with no packet dropped on our side,
so the limit is Microsoft's or the path to it: past about three ingests each gets an equal share and
slows in proportion. Below that the round trip sets the pace.

## 4. Reading from Frankfurt

One `c7g.4xlarge` in each region, each with its own public address, reading random 1,024-pixel
windows of 10 m red-band files from Iowa, July 2023 (`temp/pc-s2-dev/bench/bench.py`, not committed):

| | Oregon | Frankfurt |
|---|---|---|
| Round trip to Planetary Computer (TCP connect) | 155 ms | 9 ms |
| Planetary Computer, 1 thread | 2.4 windows/s | 10.1 windows/s |
| Planetary Computer, 96 threads | 158 windows/s, 0.53 GB/s | 382 windows/s, 1.28 GB/s |
| Collection 1 (S3 in Oregon), 1 thread | 11.3 windows/s | 3.6 windows/s |

From Frankfurt one thread reads Planetary Computer about as fast as Oregon reads Collection 1, and
96 threads reach the same per-address ceiling. Multi-threaded Collection 1 reads hung on a read with
no timeout and were not measured.

## 5. What each design costs

Per global year of imagery read from Planetary Computer, with 60 ingests at once. The basis is the
[campaign cost model](../campaign/campaign-cost-model.md) §13: about $9,000 of Graviton Fargate for
Sentinel-2 ingest per global year at Earth Search speed, about 780 fleet-hours. Fargate time scales
with the slowdown; NAT instance hours are fleet-hours ÷ ingests per address. Prices are us-west-2
and eu-central-1 on-demand from the AWS pricing API.

| Design | Addresses | Slowdown | Fargate | NAT instances | Transfer | Total |
|---|---|---|---|---|---|---|
| Earth Search (reference) | — | 1× | $9,000 | — | — | $9,000 |
| Oregon, today's three addresses (20 per address) | 3 | ~20× (from the ceiling) | ~$180,000 | ~$3,000 | — | ~$183,000 |
| Oregon, six per address | 10 | 5.9× | $53,000 | $3,000 | — | $56,000 |
| Oregon, two per address | 30 | 4.0× | $36,000 | $1,600 | — | $37,600 |
| **Oregon, one per address** | **60** | **3.5×** | **$31,500** | **$2,700** | — | **$34,200** |
| Frankfurt, one per address, mosaics written to Oregon | 60 | ~1.2× (estimated) | $12,400 (15% dearer) | $1,100 | $25,600 (1,280 TB at $20/TB) | ~$39,000 |
| Managed NAT gateway, Oregon | — | as above | as above | — | ~$45/TB processed | ruled out |

- **Addresses, not region, decide the cost.** Three addresses to thirty or sixty saves about
  $145,000 per global year. Frankfurt removes most of the Fargate time but pays it back in transfer,
  needs as many addresses, and needs an ingest deployment in another region; its slowdown and its
  cross-region writes are estimated, not measured.
- **NAT instance sizes are assumed**: `c7gn.4xlarge` ($1.00/h) for one or two ingests, `c7gn.8xlarge`
  for three, `c7gn.16xlarge` for six or more. A smaller size needs its packet counters checked first.
- **A public address per worker** instead of a NAT would remove the shared address for about $0.005
  per worker-hour, but takes workers out of the isolated network design.

## Open

- How to add NAT addresses (arbol-infra): more NAT instances per zone, or several addresses per
  instance.
- One write in the six-ingest round with retries sat idle for 13 minutes after the packet drops had
  stopped, its read threads waiting on a lock inside GDAL's `reproject`, then finished. Not seen
  again; native stacks were not taken.
