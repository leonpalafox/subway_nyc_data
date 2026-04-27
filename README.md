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
- `scripts/plot_five_days.py` - hourly ridership plotting helper.

