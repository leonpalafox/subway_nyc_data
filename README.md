# NYC Subway OD Data Downloader and Map

This project downloads MTA Subway Origin-Destination Ridership Estimate data from
data.ny.gov, converts it into a cleaner station-to-station schema, and builds an
interactive Folium map.

The source data is aggregated MTA ridership estimate data. It is not
passenger-level trip data.

## Current Outputs

Generated data files:

- `data/nyc_subway_od/smoke.csv` - one-hour sample for Monday, January 2026, hour 08.
- `data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_mta_only.parquet` - full Monday January 2026 day, all 24 hourly buckets.
- `data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_sample_300k_mta_only.parquet` - 300,000-row stratified sample from the full-day file.
- `data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_sample_300k_with_tract_demographics.parquet` - 300,000-row stratified sample with origin and destination tract demographics.
- `data/nyc_subway_od/station_borough_demographics_2024_acs5.csv` - unique station complexes with borough-level ACS demographics.
- `data/nyc_subway_od/station_tract_demographics_2024_acs5.csv` - unique station complexes with Census tract-level ACS demographics.

Generated maps:

- `maps/nyc_subway_od_map.html` - recreated full-day interactive map.
- `maps/nyc_subway_od_map_full_day.html` - same full-day map saved under an explicit filename.

The full-day file currently contains `1,372,264` rows across hours `0` through
`23`. The 300k sample preserves the full-day hourly distribution.

## Data Fields

The transformed output keeps MTA-provided fields and direct formatting columns:

- `source_year`
- `source_month`
- `source_day_of_week`
- `source_hour_of_day`
- `start_station`
- `end_station`
- `time_of_departure`
- `lat_long_start_station`
- `lat_long_end_station`
- `start_station_complex_id`
- `end_station_complex_id`
- `start_latitude`
- `start_longitude`
- `end_latitude`
- `end_longitude`
- `estimated_average_ridership`

## Station Demographics

NYC boroughs map to New York State county geographies:

- Bronx: Bronx County, FIPS `36005`
- Brooklyn: Kings County, FIPS `36047`
- Manhattan: New York County, FIPS `36061`
- Queens: Queens County, FIPS `36081`
- Staten Island: Richmond County, FIPS `36085`

`scripts/station_borough_demographics.py` extracts unique station complexes from
an OD file, assigns each station to a borough using Census county boundary KML,
pulls 2024 ACS 5-year Data Profile values for the five NYC counties, and writes
a station-level table.

Build the station demographics table:

```bash
uv run python scripts/station_borough_demographics.py \
  --input data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_mta_only.parquet \
  --output data/nyc_subway_od/station_borough_demographics_2024_acs5.csv \
  --insecure-skip-tls-verify
```

The TLS flag is only needed if the local Python environment cannot validate the
Census HTTPS certificate chain.

The station table includes:

- Station identity and coordinates: `station_complex_id`, `station`, `latitude`, `longitude`
- Borough/county fields: `borough`, `county_geoid`, `county_name`, `state_fips`, `county_fips`
- ACS metadata: `census_acs_year`, `census_dataset`
- Borough-level demographics: `population_total`, `median_age`, `pct_hispanic_latino`,
  `pct_non_hispanic_white`, `pct_non_hispanic_black`, `pct_non_hispanic_asian`,
  `pct_non_hispanic_two_or_more`, `median_household_income`,
  `pct_people_below_poverty`, `pct_bachelors_or_higher`

These demographics are borough-level attributes copied onto each station in that
borough. They are useful as broad context, but they are not local station-area
demographics.

For more local features, build the Census tract table:

```bash
uv run python scripts/station_tract_demographics.py \
  --input data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_mta_only.parquet \
  --output data/nyc_subway_od/station_tract_demographics_2024_acs5.csv \
  --insecure-skip-tls-verify
```

The tract table attaches each station to the Census tract containing the station
coordinate, then joins tract-level ACS values. The current output maps `424`
station complexes to `376` distinct Census tracts with no missing tract matches.

The tract file has the same demographic measures as the borough file, but uses
tract fields such as `tract_geoid`, `tract_fips`, `tract_name`, and
`tract_label`. Census tracts are still an approximation: a station may serve
riders from adjacent tracts, so a buffer or walkshed-weighted tract join would be
better for catchment-area modeling.

Important limitations:

- Rows are aggregate OD estimates, not individual riders.
- `time_of_departure` is the representative timestamp from the MTA dataset for
  the year, month, day-of-week, and hour bucket.
- The project does not synthesize demographics, passenger identities, or exact
  passenger-level trips.

## Setup

Install dependencies with `uv`:

```bash
uv sync
```

The command-line downloader is exposed as:

```bash
uv run download-subway-data --help
```

## Download Data

Download one hour:

```bash
uv run download-subway-data \
  --year 2026 \
  --month 1 \
  --day-of-week Monday \
  --hour 8 \
  --output data/nyc_subway_od/smoke.csv
```

Download a full day by omitting `--hour`:

```bash
uv run download-subway-data \
  --year 2026 \
  --month 1 \
  --day-of-week Monday \
  --output data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_mta_only.parquet
```

If Python `requests` cannot validate the local certificate chain for
`data.ny.gov`, use the explicit escape hatch:

```bash
uv run download-subway-data \
  --year 2026 \
  --month 1 \
  --day-of-week Monday \
  --insecure-skip-tls-verify \
  --output data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_mta_only.parquet
```

That flag disables TLS certificate verification for Socrata requests. Prefer a
proper local CA fix when possible.

## Create The 300k Sample

The current 300k file was sampled from the full-day parquet with a fixed seed and
hour-stratified allocation:

```bash
uv run python - <<'PY'
from pathlib import Path
import numpy as np
import pandas as pd

source = Path("data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_mta_only.parquet")
output = Path("data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_sample_300k_mta_only.parquet")
rows_target = 300_000
seed = 42

df = pd.read_parquet(source)
counts = df["source_hour_of_day"].value_counts().sort_index()
raw_alloc = counts / counts.sum() * rows_target
alloc = pd.Series(np.floor(raw_alloc).astype(int), index=raw_alloc.index)

remainder = rows_target - int(alloc.sum())
for hour in (raw_alloc - alloc).sort_values(ascending=False).index[:remainder]:
    alloc.loc[hour] += 1

sampled = []
for hour, n in alloc.items():
    group = df[df["source_hour_of_day"] == hour]
    sampled.append(group.sample(n=int(n), random_state=seed + int(hour)))

sample = (
    pd.concat(sampled, ignore_index=True)
    .sample(frac=1, random_state=seed)
    .reset_index(drop=True)
)
sample.to_parquet(output, index=False)
print(f"Wrote {len(sample):,} rows to {output}")
PY
```

Create the enriched 300k sample with tract demographics joined to both origin and
destination stations:

```bash
uv run python scripts/create_sample_with_demographics.py \
  --input data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_mta_only.parquet \
  --demographics data/nyc_subway_od/station_tract_demographics_2024_acs5.csv \
  --output data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_sample_300k_with_tract_demographics.parquet \
  --rows 300000 \
  --seed 42
```

The enriched sample keeps the original OD columns and adds prefixed demographic
features for each side of the trip, such as `start_borough`,
`start_tract_geoid`, `start_median_household_income`, `end_borough`,
`end_tract_geoid`, and `end_median_household_income`.

## Build Maps

Build the full-day map:

```bash
uv run python scripts/map_subway_od.py \
  --input data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_mta_only.parquet \
  --output maps/nyc_subway_od_map_full_day.html \
  --top-flows 500
```

Build a lighter map from the 300k sample:

```bash
uv run python scripts/map_subway_od.py \
  --input data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_sample_300k_mta_only.parquet \
  --output maps/nyc_subway_od_map_sample_300k.html \
  --top-flows 500
```

`--top-flows` controls how many OD lines are drawn for each timestamp. Station
bubbles are aggregated from all rows that remain after filtering.

## Other Scripts

- `base_script.py` - CLI downloader and transformer.
- `scripts/map_subway_od.py` - Folium map generator with station bubbles and a
  timestamped OD-flow layer.
- `scripts/station_borough_demographics.py` - station table builder with borough-level ACS demographics.
- `scripts/station_tract_demographics.py` - station table builder with tract-level ACS demographics.
- `scripts/create_sample_with_demographics.py` - hour-stratified OD sampler that joins station demographics to origin and destination stations.
- `scripts/plot_five_days.py` - hourly ridership plotting helper.

## Sources

- MTA Subway Origin-Destination Ridership Estimate datasets on data.ny.gov.
- U.S. Census Bureau ACS 5-year Data Profiles API.
- U.S. Census Bureau 2024 Cartographic Boundary Files, county KML.
