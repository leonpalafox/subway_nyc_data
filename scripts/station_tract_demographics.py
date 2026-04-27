"""Attach ACS census-tract demographics to NYC subway station complexes."""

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

from station_borough_demographics import (
    ACS_PROFILE_VARIABLES,
    KML_NS,
    NYC_COUNTY_TO_BOROUGH,
    extract_stations,
    parse_coordinate_ring,
    parse_positive_float,
    parse_positive_int,
    point_in_polygon,
    read_dataset,
    request_json,
)


DEFAULT_INPUT = Path("data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_mta_only.parquet")
DEFAULT_OUTPUT = Path("data/nyc_subway_od/station_tract_demographics_2024_acs5.csv")
DEFAULT_ACS_YEAR = 2024
DEFAULT_TIMEOUT_SECONDS = 30
DEFAULT_BOUNDARY_CACHE = Path("data/census_boundaries/cb_2024_36_tract_500k.zip")
TRACT_BOUNDARY_URL = "https://www2.census.gov/geo/tiger/GENZ2024/kml/cb_2024_36_tract_500k.zip"
CENSUS_NULL_VALUES = {-666666666, -888888888, -999999999}


def download_tract_boundaries(boundary_cache: Path, timeout: float, verify_ssl: bool) -> Path:
    if boundary_cache.exists():
        return boundary_cache

    boundary_cache.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(TRACT_BOUNDARY_URL, timeout=timeout, verify=verify_ssl)
    response.raise_for_status()
    boundary_cache.write_bytes(response.content)
    return boundary_cache


def load_nyc_tract_boundaries(
    boundary_cache: Path,
    timeout: float,
    verify_ssl: bool,
) -> list[dict[str, Any]]:
    zip_path = download_tract_boundaries(boundary_cache, timeout, verify_ssl)
    nyc_counties = set(NYC_COUNTY_TO_BOROUGH)

    with zipfile.ZipFile(zip_path) as archive:
        kml_name = next(name for name in archive.namelist() if name.endswith(".kml"))
        kml_bytes = archive.read(kml_name)

    root = ET.parse(io.BytesIO(kml_bytes)).getroot()
    tracts = []
    for placemark in root.findall(".//kml:Placemark", KML_NS):
        values = {
            item.attrib.get("name"): item.text
            for item in placemark.findall(".//kml:SimpleData", KML_NS)
        }
        county_fips = values.get("COUNTYFP")
        if county_fips not in nyc_counties:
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

        tracts.append(
            {
                "tract_geoid": values.get("GEOID"),
                "state_fips": values.get("STATEFP"),
                "county_fips": county_fips,
                "tract_fips": values.get("TRACTCE"),
                "tract_name": values.get("NAMELSAD"),
                "borough": NYC_COUNTY_TO_BOROUGH[county_fips],
                "polygons": polygons,
            }
        )

    return tracts


def attach_tracts(stations: pd.DataFrame, tracts: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for station in stations.itertuples(index=False):
        longitude = float(station.longitude)
        latitude = float(station.latitude)
        matched_tract = None
        for tract in tracts:
            if any(point_in_polygon(longitude, latitude, polygon) for polygon in tract["polygons"]):
                matched_tract = {
                    key: tract[key]
                    for key in ["tract_geoid", "state_fips", "county_fips", "tract_fips", "tract_name", "borough"]
                }
                break

        if matched_tract is None:
            matched_tract = {
                "tract_geoid": None,
                "state_fips": None,
                "county_fips": None,
                "tract_fips": None,
                "tract_name": None,
                "borough": None,
            }
        rows.append({**station._asdict(), **matched_tract})

    return pd.DataFrame(rows)


def fetch_tract_demographics(acs_year: int, timeout: float, verify_ssl: bool) -> pd.DataFrame:
    url = f"https://api.census.gov/data/{acs_year}/acs/acs5/profile"
    variable_codes = list(ACS_PROFILE_VARIABLES.values())
    frames = []

    for county_fips in NYC_COUNTY_TO_BOROUGH:
        rows = request_json(
            url,
            params={
                "get": ",".join(["NAME", *variable_codes]),
                "for": "tract:*",
                "in": f"state:36 county:{county_fips}",
            },
            timeout=timeout,
            verify_ssl=verify_ssl,
        )
        header, records = rows[0], rows[1:]
        frames.append(pd.DataFrame(records, columns=header))

    demographics = pd.concat(frames, ignore_index=True)
    demographics["tract_geoid"] = demographics["state"] + demographics["county"] + demographics["tract"]
    demographics["borough"] = demographics["county"].map(NYC_COUNTY_TO_BOROUGH)
    demographics = demographics.rename(columns={v: k for k, v in ACS_PROFILE_VARIABLES.items()})
    demographics = demographics.rename(
        columns={"NAME": "tract_label", "state": "state_fips", "county": "county_fips", "tract": "tract_fips"}
    )

    for column in ACS_PROFILE_VARIABLES:
        demographics[column] = pd.to_numeric(demographics[column], errors="coerce")
        demographics.loc[demographics[column].isin(CENSUS_NULL_VALUES), column] = pd.NA

    demographics["census_acs_year"] = acs_year
    demographics["census_dataset"] = f"{acs_year} ACS 5-year Data Profiles"
    return demographics[
        [
            "tract_geoid",
            "state_fips",
            "county_fips",
            "tract_fips",
            "tract_label",
            "borough",
            "census_acs_year",
            "census_dataset",
            *ACS_PROFILE_VARIABLES.keys(),
        ]
    ]


def build_station_tract_demographics(
    input_path: Path,
    acs_year: int,
    boundary_cache: Path,
    timeout: float,
    verify_ssl: bool,
) -> pd.DataFrame:
    stations = extract_stations(read_dataset(input_path))
    tracts = load_nyc_tract_boundaries(boundary_cache, timeout, verify_ssl)
    stations_with_tracts = attach_tracts(stations, tracts)
    tract_demographics = fetch_tract_demographics(acs_year, timeout, verify_ssl)

    output = stations_with_tracts.merge(
        tract_demographics.drop(columns=["state_fips", "county_fips", "tract_fips", "borough"]),
        how="left",
        on="tract_geoid",
    )
    return output.sort_values(["borough", "station"]).reset_index(drop=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a station table with ACS census-tract demographics.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input OD .csv or .parquet file")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output .csv file")
    parser.add_argument("--acs-year", type=parse_positive_int, default=DEFAULT_ACS_YEAR)
    parser.add_argument(
        "--boundary-cache",
        type=Path,
        default=DEFAULT_BOUNDARY_CACHE,
        help="Cached Census tract boundary KML zip",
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
        station_demographics = build_station_tract_demographics(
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
