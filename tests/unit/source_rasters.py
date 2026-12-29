"""One solar day of real GeoTIFFs with their STAC items, on a grid the sources are not aligned to.

Every pixel is therefore resampled, and a block that clipped or resampled against anything but the
whole grid would show. The fixtures that build the days are in ``ingest/conftest.py``.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pystac
import rasterio
from odc.geo.geobox import GeoBox
from pyproj import Transformer
from rasterio.transform import from_origin

UTM = "EPSG:32633"
EAST, NORTH = 500_000.0, 5_000_000.0
RES, SIZE = 20, 48  # one source tile: 960 m
CHUNK = 32
RAW, HARMONISED = "sentinel-s2-l2a", "sentinel-cogs"

S2 = {"provider": "earth-search", "collection": "sentinel-2-l2a", "extra_bands": ["scl"]}
S1 = {"provider": "cmr-asf", "collection": "opera-rtc-s1"}

#: A grid rotated against the sources' (another projection), 5 by 4 blocks with a short last row.
GRID = GeoBox.from_bbox((EAST - 100, NORTH - 1500, EAST + 1180, NORTH + 40), UTM, resolution=10).to_crs("EPSG:3035")


def write_raster(path: pathlib.Path, pixels: np.ndarray, x0: float, y1: float, nodata: float) -> str:
    with rasterio.open(
        path, "w", driver="GTiff", height=SIZE, width=SIZE, count=1, dtype=pixels.dtype, crs=UTM,
        nodata=nodata, transform=from_origin(x0, y1, RES, RES),
    ) as dst:  # fmt: skip
        dst.write(pixels, 1)
    return str(path)


def stac_item(
    iid: str, hrefs: dict[str, str], x0: float, y1: float, dtypes: dict[str, str] | None = None, **props: object
) -> pystac.Item:
    to_wgs = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True)
    ring = [(x0, y1), (x0 + RES * SIZE, y1), (x0 + RES * SIZE, y1 - RES * SIZE), (x0, y1 - RES * SIZE), (x0, y1)]
    lonlat = [list(to_wgs.transform(*p)) for p in ring]
    lons, lats = zip(*lonlat, strict=True)
    return pystac.Item.from_dict(
        {
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": iid,
            "geometry": {"type": "Polygon", "coordinates": [lonlat]},
            "bbox": [min(lons), min(lats), max(lons), max(lats)],
            "properties": {
                "datetime": "2024-06-15T12:00:00Z",
                "proj:epsg": 32633,
                "proj:shape": [SIZE, SIZE],
                "proj:transform": [RES, 0, x0, 0, -RES, y1, 0, 0, 1],
                **props,
            },
            "links": [],
            "assets": {
                k: {
                    "href": h,
                    "type": "image/tiff",
                    "roles": ["data"],
                    **({"raster:bands": [{"data_type": dtypes[k], "nodata": 0}]} if dtypes and k in dtypes else {}),
                }
                for k, h in hrefs.items()
            },
            "stac_extensions": [],
        }
    )  # fmt: skip
