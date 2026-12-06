# WeatherBridge weather data jobs

GitHub Actions jobs that build WeatherBridge's forecast data from free sources and upload it to
api.lorjova.com/weatherbridge. The API code lives in the lorjova repository
(backend/docs/WEATHERBRIDGE_WEATHER.md).

## Forecast (`weather-data`, 4 times a day)

NOAA GFS 0.25 degree is the base. Rain, rain chance, cloud and wind are a mix of three models
(`wbwx/blend.py`), matched by valid time:

| Model | Share | Used for |
| --- | --- | --- |
| ECMWF IFS 0.25 open data | 45% | rain, cloud, wind, gusts |
| DWD ICON Global 13 km | 30% | rain, cloud, wind |
| NOAA GFS 0.25 | 25% | rain, cloud, wind, gusts, and everything else |
| ECMWF ENS (50 members) | | rain chance: 60% share of wet members (scaled from its 3 h steps to 1 h), 40% the three models' wet neighbourhood |

A model that cannot be downloaded drops out and the others' shares grow, so the job still publishes
GFS alone if both extra sources fail. The run's manifest lists the sources used.

GFS and GFS-Wave go to 15 days (hourly to 5 days, then 3-hourly), for the app's 14-day Pro forecast. The mix
and the ensemble rain chance cover the first 8.5 days (`MIX_MAX_H`); after that GFS goes on alone. The gfs
dataset also keeps each model's own wind speed and rain before the mix (`wind_speed_gfs|ecmwf|icon`,
`precip_gfs|ecmwf|icon`) for the app's model compare. Up to 3 missing GFS files in a run are left as gaps.

`python -m wbwx.blend check --lat 8.48 --lon 76.95` prints every model at one place (also the
`blend-check` workflow, on pull requests and by hand).

## Rain clouds now (`rain-now`, every 10 minutes)

`wbwx/rainnow.py` reads Himawari-9 band 13 cloud-top temperatures over India (66-100 E, 0-37 N, 0.04 degree)
and uploads one small map (about 370 KB). The API's `/v1/rain-now` uses it to say whether tall rain clouds are
over a place now, so the app does not show "raining" from the forecast alone. JMA Himawari via NOAA open data.

## Sea map layers (`sea-map`, daily; Pro)

`wbwx/seamap.py` draws three map layers as packed web map tiles, uploaded like the satellite layer:
`seatemp` (Copernicus Marine sea temperature with warm/cold edges drawn as white lines, zoom 0-5),
`chlorophyll` (Copernicus Marine gap-free daily water colour, NOAA CoastWatch VIIRS weekly as fallback, zoom 0-5) and `depth` (depth lines at 10 to 1000 m
from NOAA ETOPO 2022, zoom 0-6, built once by hand; not for navigation).

Waves: NOAA GFS-Wave. Also in this repo: ocean currents and sea temperature (Copernicus Marine),
tides (EOT20), ground heights (NOAA ETOPO 2022), places (GeoNames), satellite clouds (GOES,
Himawari) and radar (MRMS, OPERA).

## Credits

- NOAA/NCEP GFS and GFS-Wave: US government work, public domain.
- ECMWF open data (IFS and ENS): CC BY 4.0. "Contains modified ECMWF open data, copyright ECMWF."
- DWD ICON: Deutscher Wetterdienst open data under GeoNutzV. "Source: Deutscher Wetterdienst (DWD), modified."
- Water colour: E.U. Copernicus Marine Service Information (global ocean colour, gap-free L4 chlorophyll). Fallback: NOAA STAR and the CoastWatch program (VIIRS chlorophyll-a), NASA/NOAA open data policy.
- Depth lines: NOAA ETOPO 2022, public domain (includes GEBCO).
