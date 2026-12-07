"""Pro map layers for planning fishing trips: sea temperature with its edges, water colour, and depth lines.

  seatemp       Copernicus Marine global ocean forecast (the same dataset as wbwx/ocean.py), surface temperature
                at 12 UTC today, 1/12 degree. Colours run from cold blue to warm red; places where the
                temperature changes fast (an "edge", where warm and cold water meet) are drawn as white lines.
                Daily. "Generated using E.U. Copernicus Marine Service Information."
  chlorophyll   Copernicus Marine global ocean colour, gap-free daily chlorophyll-a at 4 km (OCEANCOLOUR_GLO_BGC_L4_NRT
                _009_102, the newest day, usually 2 days old). Green water = more plankton. If Copernicus cannot be read,
                the newest NOAA CoastWatch VIIRS weekly composite from ERDDAP (NASA/NOAA open data, often weeks old).
  depth         NOAA ETOPO 2022 60 arc-seconds (public domain; it includes GEBCO). Lines at 10, 20, 50, 100,
                200, 500 and 1000 m below sea level. Static: built once. Not for navigation.

Each is drawn as web map tiles and packed into one frame (wbwx/maptiles.py), uploaded like the satellite layer.
The API gives these layers to Pro only.

    python -m wbwx.seamap seatemp|chlorophyll|depth --out build/seamap [--publish] [--force] [--source FILE]
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import math
import os
import time
import urllib.request
from pathlib import Path

import numpy as np

from . import maptiles
from .maptiles import TILE_PX

log = logging.getLogger("wbwx.seamap")

SST_ZOOM = 5  # about 5 km a pixel at the equator, close to the 1/12 degree source
CHL_ZOOM = 5
DEPTH_ZOOM = 6
#: An edge: the temperature changes by at least this much per kilometre (smoothed over about 25 km).
EDGE_C_PER_KM = 0.06
DEPTH_LEVELS = (10, 20, 50, 100, 200, 500, 1000)
CHL_CMEMS = "cmems_obs-oc_glo_bgc-plankton_nrt_l4-gapfree-multi-4km_P1D"
CHL_DATASETS = ("nesdisVHNchlaWeekly", "nesdisVHNnoaa20chlaWeekly", "nesdisVHNSQchlaWeekly")
ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap"
#: The depth map never changes: a fixed frame time (ETOPO 2022's release year) makes a second upload a no-op.
DEPTH_TIME = dt.datetime(2022, 1, 1, tzinfo=dt.timezone.utc)

CREDITS = {
    "seatemp": "Generated using E.U. Copernicus Marine Service Information",
    "chlorophyll": "Generated using E.U. Copernicus Marine Service Information",
    "chlorophyll-noaa": "NOAA STAR and the CoastWatch program (VIIRS)",
    "depth": "NOAA ETOPO 2022 (includes GEBCO). Not for navigation.",
}

# --- Colours -------------------------------------------------------------------------------------------------

SST_STOPS = [
    (-2.0, (40, 30, 120, 210)),
    (6.0, (30, 70, 190, 210)),
    (14.0, (30, 150, 210, 210)),
    (20.0, (60, 200, 150, 210)),
    (24.0, (220, 210, 70, 210)),
    (27.0, (245, 150, 50, 210)),
    (30.0, (225, 70, 50, 210)),
    (33.0, (150, 20, 40, 210)),
]
# Chlorophyll, mg/m3, on a log scale: clear blue water to green, then yellow-brown in very rich water.
CHL_STOPS = [
    (math.log10(0.03), (20, 40, 140, 200)),
    (math.log10(0.1), (30, 90, 200, 200)),
    (math.log10(0.3), (30, 170, 190, 200)),
    (math.log10(1.0), (60, 190, 90, 210)),
    (math.log10(3.0), (170, 200, 50, 215)),
    (math.log10(10.0), (200, 140, 40, 220)),
    (math.log10(30.0), (150, 80, 30, 225)),
]
EDGE_RGBA = (255, 255, 255, 235)
# Depth lines: dark blue that stands out on the light blue sea of the street map, darker further out.
DEPTH_RGBA = [(40, 110, 175, 235), (35, 95, 165, 235), (30, 82, 155, 235), (25, 70, 145, 235),
              (20, 58, 135, 235), (15, 46, 120, 235), (10, 35, 105, 235)]


def sst_colour(t: np.ndarray, edge: np.ndarray | None = None) -> np.ndarray:
    rgba = maptiles.ramp(t, SST_STOPS)
    if edge is not None:
        rgba[edge & np.isfinite(t)] = EDGE_RGBA
    return rgba


def chl_colour(c: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(c > 0, np.log10(np.maximum(c, 1e-6)), np.nan)
    return maptiles.ramp(v, CHL_STOPS)


# --- Grids --------------------------------------------------------------------------------------------------


class Grid:
    """A regular lat/lon grid (either latitude order, longitudes in -180..180 or 0..360) sampled at the nearest cell."""

    def __init__(self, values: np.ndarray, lat: np.ndarray, lon: np.ndarray):
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        if lat[0] > lat[-1]:
            lat, values = lat[::-1], values[::-1]
        self.v = np.asarray(values, dtype=np.float32)
        self.lat0, self.dlat, self.ny = float(lat[0]), float(lat[1] - lat[0]), len(lat)
        self.lon0, self.dlon, self.nx = float(lon[0]), float(lon[1] - lon[0]), len(lon)
        self.wraps = abs(self.nx * self.dlon - 360) < 1.5 * self.dlon

    def at(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        r = np.rint((lat - self.lat0) / self.dlat).astype(np.int64)
        c = np.rint(((lon - self.lon0) % 360) / self.dlon).astype(np.int64)
        if self.wraps:
            c %= self.nx
        ok = (r >= 0) & (r < self.ny) & (c >= 0) & (c < self.nx)
        out = np.full(lon.shape, np.nan, dtype=np.float32)
        out[ok] = self.v[r[ok], c[ok]]
        return out


def smooth(a: np.ndarray, r: int = 1) -> np.ndarray:
    """Mean over a (2r+1) square, ignoring gaps (NaN stays NaN)."""
    ok = np.isfinite(a)
    v = np.where(ok, a, 0).astype(np.float64)
    tot = np.zeros_like(v)
    cnt = np.zeros_like(v)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            tot += _shift(_shift(v, dy, 0, False), dx, 1, False)
            cnt += _shift(_shift(ok.astype(np.float64), dy, 0, False), dx, 1, False)
    out = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    out[~ok] = np.nan
    return out.astype(np.float32)


def _shift(a: np.ndarray, k: int, axis: int, wrap: bool) -> np.ndarray:
    """a moved by k cells along axis; without wrap the edge row or column is repeated (no change there)."""
    if wrap:
        return np.roll(a, k, axis)
    pad = [(0, 0), (0, 0)]
    pad[axis] = (max(k, 0), max(-k, 0))
    p = np.pad(a, pad, mode="edge")
    sl = [slice(None), slice(None)]
    sl[axis] = slice(max(-k, 0), p.shape[axis] - max(k, 0))
    return p[tuple(sl)]


def edges(t: np.ndarray, lat: np.ndarray, dlat_deg: float, dlon_deg: float, per_km: float = EDGE_C_PER_KM,
          wrap_lon: bool = False) -> np.ndarray:
    """Cells where the smoothed temperature changes by at least per_km degrees per kilometre."""
    s = smooth(t, 1)
    gy = np.abs(_shift(s, -1, 0, False) - _shift(s, 1, 0, False)) / (2 * abs(dlat_deg) * 111.2)
    km_lon = np.maximum(np.cos(np.radians(lat)), 0.05)[:, None] * abs(dlon_deg) * 111.2
    gx = np.abs(_shift(s, -1, 1, wrap_lon) - _shift(s, 1, 1, wrap_lon)) / (2 * km_lon)
    with np.errstate(invalid="ignore"):
        g = np.hypot(gx, gy)
        e = g >= per_km
    e[~np.isfinite(g)] = False
    # Thin the line: keep a cell only where it is the strongest of its neighbours across the edge.
    gg = np.where(np.isfinite(g), g, 0)
    peak_y = (gg >= _shift(gg, 1, 0, False)) & (gg >= _shift(gg, -1, 0, False))
    peak_x = (gg >= _shift(gg, 1, 1, wrap_lon)) & (gg >= _shift(gg, -1, 1, wrap_lon))
    return e & (peak_y | peak_x)


def depth_class(depth_m: np.ndarray) -> np.ndarray:
    """Index of the deepest level the point is below (0 = shallower than the first), -1 on land or no data."""
    d = np.asarray(depth_m, dtype=np.float32)
    k = np.searchsorted(np.array(DEPTH_LEVELS, dtype=np.float32), d, side="right")
    k = k.astype(np.int16)
    k[~(np.isfinite(d) & (d > 0))] = -1
    return k


def depth_lines(depth_m: np.ndarray) -> np.ndarray:
    """RGBA lines where the depth class changes between a pixel and its right or lower neighbour."""
    k = depth_class(depth_m)
    rgba = np.zeros(k.shape + (4,), dtype=np.uint8)
    right = np.zeros(k.shape, bool)
    down = np.zeros(k.shape, bool)
    right[:, :-1] = (k[:, :-1] != k[:, 1:]) & (k[:, :-1] >= 0) & (k[:, 1:] >= 0)
    down[:-1] = (k[:-1] != k[1:]) & (k[:-1] >= 0) & (k[1:] >= 0)
    line = right | down
    deeper = np.maximum(k, np.maximum(np.pad(k[:, 1:], ((0, 0), (0, 1)), constant_values=-1), np.pad(k[1:], ((0, 1), (0, 0)), constant_values=-1)))
    for i, c in enumerate(DEPTH_RGBA, start=1):
        rgba[line & (deeper == i)] = c
    return rgba


# --- Drawing ------------------------------------------------------------------------------------------------


def draw(sample, colour, max_zoom: int, quality: int = 72, keep=None) -> dict[str, bytes]:
    """Every tile 0..max_zoom: sample(lon, lat) -> values, colour(values) -> RGBA. keep(z, x, y) may skip tiles."""
    out: dict[str, bytes] = {}
    for z in range(max_zoom + 1):
        n = 2 ** z
        for x in range(n):
            for y in range(n):
                if keep is not None and not keep(z, x, y):
                    continue
                lon, lat = maptiles.pixel_lonlat(z, x, y)
                v = sample(lon, lat)
                if not np.isfinite(v).any():
                    continue
                rgba = colour(v)
                if not rgba[..., 3].any():
                    continue
                out[f"{z}/{x}/{y}"] = maptiles.encode_webp(rgba, quality)
        log.info("zoom %d: %d tiles so far", z, len(out))
    return out


def tile_box(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    n = 2 ** z
    west, east = x / n * 360 - 180, (x + 1) / n * 360 - 180
    north = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    south = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 1) / n))))
    return south, west, north, east


def coarse_mask(g: Grid, test, cell_deg: float = 1.0):
    """keep(z, x, y) for draw(): True when any 1-degree cell inside the tile passes test(values)."""
    la = np.arange(-89.5, 90, cell_deg)
    lo = np.arange(-179.5, 180, cell_deg)
    lo2, la2 = np.meshgrid(lo, la)
    # Several samples per cell so a narrow shelf is not missed.
    hit = np.zeros(lo2.shape, bool)
    for dy in (-0.4, 0, 0.4):
        for dx in (-0.4, 0, 0.4):
            hit |= test(g.at(lo2 + dx, la2 + dy))

    def keep(z: int, x: int, y: int) -> bool:
        s, w, n, e = tile_box(z, x, y)
        r0, r1 = int(max(0, math.floor(s + 90))), int(min(179, math.floor(n + 90)))
        c0, c1 = int(max(0, math.floor(w + 180))), int(min(359, math.floor(e + 180 - 1e-9)))
        return bool(hit[r0 : r1 + 1, c0 : c1 + 1].any())

    return keep


# --- Sources ------------------------------------------------------------------------------------------------


def sea_temperature(day: dt.datetime) -> tuple[np.ndarray, np.ndarray, np.ndarray, dt.datetime]:
    import copernicusmarine

    from .ocean import DATASET_ID

    user, password = os.environ.get("WB_CMEMS_USERNAME"), os.environ.get("WB_CMEMS_PASSWORD")
    if not user or not password:
        raise SystemExit("WB_CMEMS_USERNAME and WB_CMEMS_PASSWORD are not set")
    t = day.replace(hour=12, minute=0, second=0, microsecond=0)
    ds = copernicusmarine.open_dataset(
        dataset_id=DATASET_ID, start_datetime=(t - dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S"),
        end_datetime=(t + dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S"), username=user, password=password,
        variables=["thetao"],
    )
    lat_name = "latitude" if "latitude" in ds.coords else "lat"
    lon_name = "longitude" if "longitude" in ds.coords else "lon"
    da = ds["thetao"].isel(time=0)
    if "depth" in da.dims:
        da = da.isel(depth=0)
    da = da.transpose(lat_name, lon_name)
    return np.asarray(da.values, dtype=np.float32), ds[lat_name].values, ds[lon_name].values, t


def chlorophyll_cmems() -> tuple[np.ndarray, np.ndarray, np.ndarray, dt.datetime]:
    """The newest day of Copernicus Marine's gap-free 4 km chlorophyll."""
    import copernicusmarine

    user, password = os.environ.get("WB_CMEMS_USERNAME"), os.environ.get("WB_CMEMS_PASSWORD")
    if not user or not password:
        raise RuntimeError("WB_CMEMS_USERNAME and WB_CMEMS_PASSWORD are not set")
    now = dt.datetime.now(dt.timezone.utc)
    ds = copernicusmarine.open_dataset(
        dataset_id=CHL_CMEMS, variables=["CHL"], username=user, password=password,
        start_datetime=(now - dt.timedelta(days=10)).strftime("%Y-%m-%dT00:00:00"), end_datetime=now.strftime("%Y-%m-%dT23:59:59"),
    )
    lat_name = "latitude" if "latitude" in ds.coords else "lat"
    lon_name = "longitude" if "longitude" in ds.coords else "lon"
    da = ds["CHL"].isel(time=-1).transpose(lat_name, lon_name)
    t = dt.datetime.fromtimestamp(int(da["time"].values.astype("datetime64[s]").astype(np.int64)), dt.timezone.utc)
    v = np.asarray(da.values, dtype=np.float32)
    v[(v <= 0) | (v > 200)] = np.nan
    return v, ds[lat_name].values, ds[lon_name].values, t


def chlorophyll_erddap(work: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dt.datetime, str]:
    """The newest weekly VIIRS chlorophyll composite, every second cell (about 8 km), as netCDF 3 from ERDDAP."""
    from scipy.io import netcdf_file

    work.mkdir(parents=True, exist_ok=True)
    last_err = None
    for ds_id in CHL_DATASETS:
        url = f"{ERDDAP}/{ds_id}.nc?chlor_a%5B(last)%5D%5B0%5D%5B(89.75):2:(-89.75)%5D%5B(-179.98):2:(179.98)%5D"
        path = work / f"{ds_id}.nc"
        try:
            log.info("downloading %s", url)
            req = urllib.request.Request(url, headers={"User-Agent": "WeatherBridge-weather-job (+https://www.lorjova.com/weatherbridge/)"})
            with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            with netcdf_file(path, "r", mmap=False) as nc:
                v = np.array(nc.variables["chlor_a"][:], dtype=np.float32).squeeze()
                fill = getattr(nc.variables["chlor_a"], "_FillValue", None)
                lat = np.array(nc.variables["latitude"][:], dtype=np.float64)
                lon = np.array(nc.variables["longitude"][:], dtype=np.float64)
                tt = float(np.array(nc.variables["time"][:]).ravel()[-1])
            if fill is not None:
                v[v == np.float32(fill)] = np.nan
            v[(v <= 0) | (v > 200)] = np.nan
            return v, lat, lon, dt.datetime.fromtimestamp(tt, dt.timezone.utc), ds_id
        except Exception as e:  # try the next dataset
            log.warning("%s: %s", ds_id, e)
            last_err = e
    raise RuntimeError(f"no chlorophyll dataset could be read: {last_err}")


def chlorophyll(work: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dt.datetime, str, str]:
    """(values, lat, lon, time, source, credit): Copernicus first, NOAA ERDDAP if that fails."""
    try:
        v, lat, lon, t = chlorophyll_cmems()
        return v, lat, lon, t, CHL_CMEMS, CREDITS["chlorophyll"]
    except Exception as e:  # noqa: BLE001 - fall back to NOAA
        log.warning("Copernicus chlorophyll: %s; trying NOAA ERDDAP", e)
    v, lat, lon, t, ds_id = chlorophyll_erddap(work)
    return v, lat, lon, t, ds_id, CREDITS["chlorophyll-noaa"]


# --- Layers -------------------------------------------------------------------------------------------------


def build_seatemp(t: np.ndarray, lat: np.ndarray, lon: np.ndarray, when: dt.datetime, max_zoom: int = SST_ZOOM) -> bytes:
    lat = np.asarray(lat, dtype=np.float64)
    temp = Grid(t, lat, lon)
    e = edges(t, lat, float(lat[1] - lat[0]), float(lon[1] - lon[0]), wrap_lon=temp.wraps)
    edge = Grid(e.astype(np.float32), lat, lon)
    tiles = draw(lambda lo, la: np.stack([temp.at(lo, la), edge.at(lo, la)]), lambda v: sst_colour(v[0], v[1] > 0.5), max_zoom)
    return maptiles.pack("seatemp", when.strftime("%Y-%m-%dT%H:%MZ"), tiles, 0, max_zoom, CREDITS["seatemp"])


def build_chlorophyll(c: np.ndarray, lat: np.ndarray, lon: np.ndarray, when: dt.datetime, max_zoom: int = CHL_ZOOM,
                      credit: str = CREDITS["chlorophyll"]) -> bytes:
    g = Grid(c, lat, lon)
    tiles = draw(g.at, chl_colour, max_zoom)
    return maptiles.pack("chlorophyll", when.strftime("%Y-%m-%dT%H:%MZ"), tiles, 0, max_zoom, credit)


def build_depth(z: np.ndarray, lat: np.ndarray, lon: np.ndarray, max_zoom: int = DEPTH_ZOOM) -> bytes:
    g = Grid(-np.asarray(z, dtype=np.float32), lat, lon)  # metres below sea level, negative on land
    keep = coarse_mask(g, lambda d: np.isfinite(d) & (d > 0) & (d < DEPTH_LEVELS[-1] * 1.2))
    tiles = draw(g.at, depth_lines, max_zoom, quality=80, keep=keep)
    return maptiles.pack("depth", DEPTH_TIME.strftime("%Y-%m-%dT%H:%MZ"), tiles, 0, max_zoom, CREDITS["depth"])


def main(argv: list[str] | None = None) -> int:
    from . import publish

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layer", choices=("seatemp", "chlorophyll", "depth"))
    ap.add_argument("--out", type=Path, default=Path("build/seamap"))
    ap.add_argument("--source", help="depth: a downloaded ETOPO 2022 60s surface .nc")
    ap.add_argument("--max-zoom", type=int, help="testing: draw fewer zoom levels")
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--force", action="store_true", help="upload even if this frame is already live")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    kw = {"max_zoom": a.max_zoom} if a.max_zoom is not None else {}
    if a.layer == "seatemp":
        today = dt.datetime.now(dt.timezone.utc)
        when = today.replace(hour=12, minute=0, second=0, microsecond=0)
        if a.publish and not a.force and publish.sky_frame_live("seatemp", when):
            log.info("seatemp %s is already live", when)
            return 0
        t, lat, lon, when = sea_temperature(today)
        data = build_seatemp(t, lat, lon, when, **kw)
    elif a.layer == "chlorophyll":
        c, lat, lon, when, ds_id, credit = chlorophyll(a.out / "work")
        when = when.replace(minute=0, second=0, microsecond=0)
        log.info("chlorophyll from %s, %s", ds_id, when)
        if a.publish and not a.force and publish.sky_frame_live("chlorophyll", when):
            log.info("chlorophyll %s is already live", when)
            return 0
        data = build_chlorophyll(c, lat, lon, when, credit=credit, **kw)
    else:
        when = DEPTH_TIME
        if a.publish and not a.force and publish.sky_frame_live("depth", when):
            log.info("depth map is already live")
            return 0
        from .elevation import ETOPO_URL, read_etopo

        src = Path(a.source) if a.source else a.out / "etopo.nc"
        if not src.exists():
            download_etopo(ETOPO_URL, src)
        z, lat, lon = read_etopo(src)
        data = build_depth(z, lat, lon, **kw)
    (a.out / f"{a.layer}.wbpk").write_bytes(data)
    log.info("%s %s: %.1f MB in %.0fs", a.layer, when, len(data) / 1e6, time.time() - t0)
    if a.publish:
        publish.upload_sky(a.layer, when, data)
    return 0


# NOAA's THREDDS server is often busy (503/504); the same file is also served as a plain file.
ETOPO_MIRROR = ("https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/60s/"
                "60s_surface_elev_netcdf/ETOPO_2022_v1_60s_N90W180_surface.nc")


def download_etopo(url: str, dest: Path, tries: int = 3, wait_s: float = 60) -> None:
    """Download ETOPO 2022, trying the THREDDS link then the plain file link, a few rounds with waits."""
    last: Exception | None = None
    for attempt in range(tries):
        for u in (url, ETOPO_MIRROR):
            try:
                log.info("downloading %s", u)
                tmp = dest.with_suffix(".part")
                urllib.request.urlretrieve(u, tmp)
                tmp.replace(dest)
                return
            except Exception as e:  # noqa: BLE001 - any network failure: try the next link
                log.warning("download failed (%s): %s", u, e)
                last = e
        if attempt + 1 < tries:
            time.sleep(wait_s * (attempt + 1))
    raise RuntimeError(f"ETOPO 2022 download failed after {tries} rounds") from last


if __name__ == "__main__":
    raise SystemExit(main())
