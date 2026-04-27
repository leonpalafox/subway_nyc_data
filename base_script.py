"""
NYC Subway Origin-Destination dataset builder

Goal
-----
Create an MTA-only dataset with rows like:

    start_station
    end_station
    time_of_departure
    lat_long_start_station
    lat_long_end_station
    estimated_average_ridership

Data source
-----------
MTA Subway Origin-Destination Ridership Estimate datasets on data.ny.gov.
These are aggregated estimates, not individual passenger records.

The public MTA OD dataset gives:
- year
- month
- day_of_week
- hour_of_day
- timestamp, a representative datetime from the first full week of the month
- origin station complex id/name/lat/lon
- destination station complex id/name/lat/lon
- estimated average ridership

Important limitation
--------------------
The source does NOT include:
- individual riders
- rider demographics
- exact trip-level arrival time
- exact passenger-level departure time

Therefore this script does NOT create synthetic demographics and does NOT invent rider rows.
It only returns MTA-provided fields plus simple formatting columns such as lat/lon strings.

Install
-------
uv sync

Examples
--------
# Aggregate OD rows for Mondays in March 2026
uv run download-subway-data --year 2026 --month 3 --day-of-week Monday

# Limit to one hour
uv run download-subway-data --year 2026 --month 3 --day-of-week Monday --hour 8

# Output CSV instead of parquet
uv run download-subway-data --year 2026 --month 3 --day-of-week Monday --output trips.csv

# Override the Socrata dataset id manually if MTA publishes a new yearly dataset
uv run download-subway-data --year 2027 --month 1 --day-of-week Monday --dataset-id abcd-1234
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import requests


# Known MTA Subway Origin-Destination Ridership Estimate Socrata dataset IDs.
# Use --dataset-id if a newer year is not listed yet.
DATASET_IDS_BY_YEAR: dict[int, str] = {
    2022: "nqnz-e9z9",
    2023: "uhf3-t34z",
    2024: "jsu2-fbtj",
    2025: "y2qv-fytt",
    2026: "28vm-gjqr",
}

SODA_BASE_URL = "https://data.ny.gov/resource/{dataset_id}.json"
DEFAULT_PAGE_SIZE = 50_000
DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_SLEEP_SECONDS = 0.1
DEFAULT_OUTPUT_DIR = Path("data/nyc_subway_od")

DAY_NAMES = {
    "monday": "Monday",
    "tuesday": "Tuesday",
    "wednesday": "Wednesday",
    "thursday": "Thursday",
    "friday": "Friday",
    "saturday": "Saturday",
    "sunday": "Sunday",
}

SOCRATA_FIELDS = [
    "year",
    "month",
    "day_of_week",
    "hour_of_day",
    "timestamp",
    "origin_station_complex_id",
    "origin_station_complex_name",
    "origin_latitude",
    "origin_longitude",
    "destination_station_complex_id",
    "destination_station_complex_name",
    "destination_latitude",
    "destination_longitude",
    "estimated_average_ridership",
]

NUMERIC_COLUMNS = [
    "year",
    "month",
    "hour_of_day",
    "origin_station_complex_id",
    "origin_latitude",
    "origin_longitude",
    "destination_station_complex_id",
    "destination_latitude",
    "destination_longitude",
    "estimated_average_ridership",
]

OUTPUT_COLUMNS = [
    "source_year",
    "source_month",
    "source_day_of_week",
    "source_hour_of_day",
    "start_station",
    "end_station",
    "time_of_departure",
    "lat_long_start_station",
    "lat_long_end_station",
    "start_station_complex_id",
    "end_station_complex_id",
    "start_latitude",
    "start_longitude",
    "end_latitude",
    "end_longitude",
    "estimated_average_ridership",
]


def parse_month(value: str) -> int:
    month = int(value)
    if not 1 <= month <= 12:
        raise argparse.ArgumentTypeError("month must be between 1 and 12")
    return month


def parse_hour(value: str) -> int:
    hour = int(value)
    if not 0 <= hour <= 23:
        raise argparse.ArgumentTypeError("hour must be between 0 and 23")
    return hour


def parse_positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def parse_positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def normalize_day(day: str) -> str:
    key = day.strip().lower()
    if key not in DAY_NAMES:
        valid = ", ".join(DAY_NAMES.values())
        raise ValueError(f"Invalid day_of_week={day!r}. Use one of: {valid}")
    return DAY_NAMES[key]


def dataset_id_for_year(year: int, override: Optional[str] = None) -> str:
    if override:
        return override
    try:
        return DATASET_IDS_BY_YEAR[year]
    except KeyError as exc:
        known = ", ".join(str(y) for y in sorted(DATASET_IDS_BY_YEAR))
        raise ValueError(
            f"No built-in MTA OD dataset id for year {year}. Known years: {known}. "
            "Pass --dataset-id with the data.ny.gov Socrata id for that year."
        ) from exc


def build_where(year: int, month: int, day_of_week: str, hour: Optional[int]) -> str:
    clauses = [
        f"year = {year}",
        f"month = {month}",
        f"day_of_week = '{day_of_week}'",
    ]
    if hour is not None:
        clauses.append(f"hour_of_day = {hour}")
    return " AND ".join(clauses)


def fetch_socrata_page(
    dataset_id: str,
    where: str,
    limit: int,
    offset: int,
    app_token: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    verify_ssl: bool = True,
) -> list[dict]:
    url = SODA_BASE_URL.format(dataset_id=dataset_id)
    headers = {}
    if app_token:
        headers["X-App-Token"] = app_token

    params = {
        "$select": ",".join(SOCRATA_FIELDS),
        "$where": where,
        "$limit": limit,
        "$offset": offset,
        "$order": "hour_of_day, origin_station_complex_id, destination_station_complex_id",
    }

    response = requests.get(url, params=params, headers=headers, timeout=timeout, verify=verify_ssl)
    response.raise_for_status()
    return response.json()


def fetch_od_data(
    year: int,
    month: int,
    day_of_week: str,
    hour: Optional[int] = None,
    dataset_id_override: Optional[str] = None,
    app_token: Optional[str] = None,
    page_size: int = DEFAULT_PAGE_SIZE,
    sleep_seconds: float = DEFAULT_SLEEP_SECONDS,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    verify_ssl: bool = True,
) -> pd.DataFrame:
    """Fetch one year-month-day_of_week slice from the MTA OD dataset."""
    dataset_id = dataset_id_for_year(year, dataset_id_override)
    where = build_where(year, month, day_of_week, hour)

    all_rows: list[dict] = []
    offset = 0

    while True:
        rows = fetch_socrata_page(
            dataset_id=dataset_id,
            where=where,
            limit=page_size,
            offset=offset,
            app_token=app_token,
            timeout=timeout,
            verify_ssl=verify_ssl,
        )
        if not rows:
            break

        all_rows.extend(rows)
        print(f"Fetched {len(all_rows):,} rows...")

        if len(rows) < page_size:
            break

        offset += page_size
        time.sleep(sleep_seconds)

    return pd.DataFrame(all_rows)


def parse_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def transform_to_requested_schema(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    df = parse_numeric_columns(df.copy())

    # Source timestamp is representative of the year/month/day/hour bucket.
    # It is not an observed individual rider departure time.
    df["time_of_departure"] = pd.to_datetime(df["timestamp"], errors="coerce")

    out = pd.DataFrame(
        {
            "source_year": df["year"].astype("Int64"),
            "source_month": df["month"].astype("Int64"),
            "source_day_of_week": df["day_of_week"],
            "source_hour_of_day": df["hour_of_day"].astype("Int64"),
            "start_station": df["origin_station_complex_name"],
            "end_station": df["destination_station_complex_name"],
            "time_of_departure": df["time_of_departure"],
            "lat_long_start_station": df["origin_latitude"].astype(str) + "," + df["origin_longitude"].astype(str),
            "lat_long_end_station": df["destination_latitude"].astype(str) + "," + df["destination_longitude"].astype(str),
            "start_station_complex_id": df["origin_station_complex_id"].astype("Int64"),
            "end_station_complex_id": df["destination_station_complex_id"].astype("Int64"),
            "start_latitude": df["origin_latitude"],
            "start_longitude": df["origin_longitude"],
            "end_latitude": df["destination_latitude"],
            "end_longitude": df["destination_longitude"],
            "estimated_average_ridership": df["estimated_average_ridership"],
        }
    )

    return out[OUTPUT_COLUMNS]


# Removed synthetic-rider generation on purpose.
# This script only keeps MTA-provided or directly reformatted MTA fields.


def default_output_path(year: int, month: int, day_of_week: str, hour: Optional[int]) -> Path:
    hour_part = f"_hour{hour:02d}" if hour is not None else ""
    filename = f"nyc_subway_od_{year}_{month:02d}_{day_of_week.lower()}{hour_part}_mta_only.parquet"
    return DEFAULT_OUTPUT_DIR / filename


def write_output(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()

    if suffix == ".parquet":
        df.to_parquet(output_path, index=False)
    elif suffix == ".csv":
        df.to_csv(output_path, index=False)
    else:
        raise ValueError("Output path must end in .parquet or .csv")

    print(f"Wrote {len(df):,} rows to {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build NYC subway OD trip dataset from MTA Open Data.")
    parser.add_argument("--year", type=int, required=True, help="Year, e.g. 2026")
    parser.add_argument("--month", type=parse_month, required=True, help="Month number, 1-12")
    parser.add_argument("--day-of-week", required=True, help="Monday, Tuesday, ..., Sunday")
    parser.add_argument("--hour", type=parse_hour, help="Optional hour, 0-23")
    parser.add_argument("--dataset-id", help="Optional Socrata dataset id override, e.g. 28vm-gjqr")
    parser.add_argument("--app-token", help="Optional Socrata app token for higher rate limits")
    parser.add_argument("--page-size", type=parse_positive_int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument("--timeout", type=parse_positive_float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument(
        "--insecure-skip-tls-verify",
        action="store_true",
        help="Disable TLS certificate verification for Socrata requests",
    )
    parser.add_argument("--output", help="Output .parquet or .csv path")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        day_of_week = normalize_day(args.day_of_week)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        raw = fetch_od_data(
            year=args.year,
            month=args.month,
            day_of_week=day_of_week,
            hour=args.hour,
            dataset_id_override=args.dataset_id,
            app_token=args.app_token,
            page_size=args.page_size,
            timeout=args.timeout,
            verify_ssl=not args.insecure_skip_tls_verify,
        )
    except (requests.RequestException, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    output = transform_to_requested_schema(raw)

    if output.empty:
        print("No rows returned. Check whether that year/month has been published by MTA.")
        return

    if args.output:
        output_path = Path(args.output)
    else:
        output_path = default_output_path(args.year, args.month, day_of_week, args.hour)

    write_output(output, output_path)


if __name__ == "__main__":
    main()
