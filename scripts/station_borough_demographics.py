"""Attach ACS borough demographics to NYC subway station complexes."""

from __future__ import annotations

import argparse
import io
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests


DEFAULT_INPUT = Path("data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_mta_only.parquet")
DEFAULT_OUTPUT = Path("data/nyc_subway_od/station_borough_demographics_2024_acs5.csv")
DEFAULT_ACS_YEAR = 2024
DEFAULT_TIMEOUT_SECONDS = 30
DEFAULT_BOUNDARY_CACHE = Path("data/census_boundaries/cb_2024_us_county_500k.zip")
COUNTY_BOUNDARY_URL = "https://www2.census.gov/geo/tiger/GENZ2024/kml/cb_2024_us_county_500k.zip"
KML_NS = {"kml": "http://www.opengis.net/kml/2.2"}

NYC_COUNTY_TO_BOROUGH = {
    "005": "Bronx",
    "047": "Brooklyn",
    "061": "Manhattan",
    "081": "Queens",
    "085": "Staten Island",
}

ACS_PROFILE_VARIABLES = {
    "population_total": "DP05_0001E",
    "median_age": "DP05_0018E",
    "pct_hispanic_latino": "DP05_0090PE",
    "pct_non_hispanic_white": "DP05_0096PE",
    "pct_non_hispanic_black": "DP05_0097PE",
    "pct_non_hispanic_asian": "DP05_0099PE",
    "pct_non_hispanic_two_or_more": "DP05_0102PE",
    "median_household_income": "DP03_0062E",
    "pct_people_below_poverty": "DP03_0128PE",
    "pct_bachelors_or_higher": "DP02_0068PE",
}

REQUIRED_COLUMNS = [
    "start_station_complex_id",
    "start_station",
    "start_latitude",
    "start_longitude",
    "end_station_complex_id",
    "end_station",
    "end_latitude",
    "end_longitude",
]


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


def read_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, usecols=REQUIRED_COLUMNS)
    if suffix == ".parquet":
        return pd.read_parquet(path, columns=REQUIRED_COLUMNS)
    raise ValueError(f"Unsupported input file type: {path}. Use .csv or .parquet")


def extract_stations(df: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing required columns: {', '.join(missing)}")

    starts = df[
        ["start_station_complex_id", "start_station", "start_latitude", "start_longitude"]
    ].rename(
        columns={
            "start_station_complex_id": "station_complex_id",
            "start_station": "station",
            "start_latitude": "latitude",
            "start_longitude": "longitude",
        }
    )
    ends = df[["end_station_complex_id", "end_station", "end_latitude", "end_longitude"]].rename(
        columns={
            "end_station_complex_id": "station_complex_id",
            "end_station": "station",
            "end_latitude": "latitude",
            "end_longitude": "longitude",
        }
    )

    stations = pd.concat([starts, ends], ignore_index=True)
    for column in ["station_complex_id", "latitude", "longitude"]:
        stations[column] = pd.to_numeric(stations[column], errors="coerce")

    stations = stations.dropna(subset=["station_complex_id", "station", "latitude", "longitude"])
    stations["station_complex_id"] = stations["station_complex_id"].astype("Int64")
    return (
        stations.drop_duplicates()
        .sort_values(["station_complex_id", "station"])
        .groupby("station_complex_id", as_index=False)
        .first()
    )


def request_json(url: str, params: dict[str, Any], timeout: float, verify_ssl: bool) -> Any:
    response = requests.get(url, params=params, timeout=timeout, verify=verify_ssl)
    response.raise_for_status()
    return response.json()


def fetch_borough_demographics(acs_year: int, timeout: float, verify_ssl: bool) -> pd.DataFrame:
    url = f"https://api.census.gov/data/{acs_year}/acs/acs5/profile"
    variable_codes = list(ACS_PROFILE_VARIABLES.values())
    rows = request_json(
        url,
        params={
            "get": ",".join(["NAME", *variable_codes]),
            "for": "county:*",
            "in": "state:36",
        },
        timeout=timeout,
        verify_ssl=verify_ssl,
    )

    header, records = rows[0], rows[1:]
    demographics = pd.DataFrame(records, columns=header)
    demographics = demographics[demographics["county"].isin(NYC_COUNTY_TO_BOROUGH)].copy()
    demographics["borough"] = demographics["county"].map(NYC_COUNTY_TO_BOROUGH)
    demographics["county_geoid"] = demographics["state"] + demographics["county"]
    demographics = demographics.rename(columns={v: k for k, v in ACS_PROFILE_VARIABLES.items()})
    demographics = demographics.rename(columns={"NAME": "county_name", "state": "state_fips", "county": "county_fips"})

    for column in ACS_PROFILE_VARIABLES:
        demographics[column] = pd.to_numeric(demographics[column], errors="coerce")

    demographics["census_acs_year"] = acs_year
    demographics["census_dataset"] = f"{acs_year} ACS 5-year Data Profiles"
    return demographics[
        [
            "county_geoid",
            "state_fips",
            "county_fips",
            "county_name",
            "borough",
            "census_acs_year",
            "census_dataset",
            *ACS_PROFILE_VARIABLES.keys(),
        ]
    ]


def download_county_boundaries(
    boundary_cache: Path,
    timeout: float,
    verify_ssl: bool,
) -> Path:
    if boundary_cache.exists():
        return boundary_cache

    boundary_cache.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(COUNTY_BOUNDARY_URL, timeout=timeout, verify=verify_ssl)
    response.raise_for_status()
    boundary_cache.write_bytes(response.content)
    return boundary_cache


def parse_coordinate_ring(value: str) -> list[tuple[float, float]]:
    ring = []
    for coordinate in value.split():
        lon, lat, *_ = coordinate.split(",")
        ring.append((float(lon), float(lat)))
    return ring


def point_in_ring(longitude: float, latitude: float, ring: list[tuple[float, float]]) -> bool:
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        intersects = (yi > latitude) != (yj > latitude) and longitude < (
            (xj - xi) * (latitude - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def point_in_polygon(longitude: float, latitude: float, polygon: dict[str, Any]) -> bool:
    if not point_in_ring(longitude, latitude, polygon["outer"]):
        return False
    return not any(point_in_ring(longitude, latitude, hole) for hole in polygon["holes"])


def load_nyc_county_boundaries(
    boundary_cache: Path,
    timeout: float,
    verify_ssl: bool,
) -> list[dict[str, Any]]:
    zip_path = download_county_boundaries(boundary_cache, timeout, verify_ssl)
    nyc_geoids = {f"36{county_fips}" for county_fips in NYC_COUNTY_TO_BOROUGH}

    with zipfile.ZipFile(zip_path) as archive:
        kml_name = next(name for name in archive.namelist() if name.endswith(".kml"))
        kml_bytes = archive.read(kml_name)

    root = ET.parse(io.BytesIO(kml_bytes)).getroot()
    counties = []
    for placemark in root.findall(".//kml:Placemark", KML_NS):
        values = {
            item.attrib.get("name"): item.text
            for item in placemark.findall(".//kml:SimpleData", KML_NS)
        }
        geoid = values.get("GEOID")
        if geoid not in nyc_geoids:
            continue

        polygons = []
        for polygon in placemark.findall(".//kml:Polygon", KML_NS):
            outer_text = polygon.findtext(".//kml:outerBoundaryIs/kml:LinearRing/kml:coordinates", namespaces=KML_NS)
            if not outer_text:
                continue
            holes = [
                parse_coordinate_ring(inner.text or "")
                for inner in polygon.findall(".//kml:innerBoundaryIs/kml:LinearRing/kml:coordinates", KML_NS)
                if inner.text
            ]
            polygons.append({"outer": parse_coordinate_ring(outer_text), "holes": holes})

        counties.append(
            {
                "county_geoid": geoid,
                "state_fips": values.get("STATEFP"),
                "county_fips": values.get("COUNTYFP"),
                "county_name": values.get("NAMELSAD"),
                "borough": NYC_COUNTY_TO_BOROUGH.get(values.get("COUNTYFP", "")),
                "polygons": polygons,
            }
        )

    return counties


def attach_counties(
    stations: pd.DataFrame,
    boundary_cache: Path,
    timeout: float,
    verify_ssl: bool,
) -> pd.DataFrame:
    counties = load_nyc_county_boundaries(boundary_cache, timeout, verify_ssl)
    rows = []
    for station in stations.itertuples(index=False):
        longitude = float(station.longitude)
        latitude = float(station.latitude)
        matched_county = None
        for county in counties:
            if any(point_in_polygon(longitude, latitude, polygon) for polygon in county["polygons"]):
                matched_county = {key: county[key] for key in ["county_geoid", "county_name", "state_fips", "county_fips", "borough"]}
                break

        if matched_county is None:
            matched_county = {
                "county_geoid": None,
                "county_name": None,
                "state_fips": None,
                "county_fips": None,
                "borough": None,
            }
        rows.append({**station._asdict(), **matched_county})

    return pd.DataFrame(rows)


def build_station_demographics(
    input_path: Path,
    acs_year: int,
    boundary_cache: Path,
    timeout: float,
    verify_ssl: bool,
) -> pd.DataFrame:
    od_data = read_dataset(input_path)
    stations = extract_stations(od_data)
    stations_with_counties = attach_counties(stations, boundary_cache, timeout, verify_ssl)
    borough_demographics = fetch_borough_demographics(acs_year, timeout, verify_ssl)

    output = stations_with_counties.merge(
        borough_demographics.drop(columns=["state_fips", "county_fips", "county_name", "borough"]),
        how="left",
        on="county_geoid",
    )
    return output.sort_values(["borough", "station"]).reset_index(drop=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a station table with ACS borough demographics.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input OD .csv or .parquet file")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output .csv file")
    parser.add_argument("--acs-year", type=parse_positive_int, default=DEFAULT_ACS_YEAR)
    parser.add_argument(
        "--boundary-cache",
        type=Path,
        default=DEFAULT_BOUNDARY_CACHE,
        help="Cached Census county boundary KML zip",
    )
    parser.add_argument("--timeout", type=parse_positive_float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument(
        "--insecure-skip-tls-verify",
        action="store_true",
        help="Disable TLS certificate verification for Census API and boundary requests",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.output.suffix.lower() != ".csv":
        parser.error("--output must end in .csv")

    try:
        station_demographics = build_station_demographics(
            input_path=args.input,
            acs_year=args.acs_year,
            boundary_cache=args.boundary_cache,
            timeout=args.timeout,
            verify_ssl=not args.insecure_skip_tls_verify,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        station_demographics.to_csv(args.output, index=False)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(f"Wrote {len(station_demographics):,} station rows to {args.output}")


if __name__ == "__main__":
    main()
