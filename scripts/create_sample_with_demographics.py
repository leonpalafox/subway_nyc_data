"""Create a stratified OD sample enriched with station demographics."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT = Path("data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_mta_only.parquet")
DEFAULT_DEMOGRAPHICS = Path("data/nyc_subway_od/station_tract_demographics_2024_acs5.csv")
DEFAULT_OUTPUT = Path(
    "data/nyc_subway_od/nyc_subway_od_2026_01_monday_full_day_sample_300k_with_tract_demographics.parquet"
)
DEFAULT_ROWS = 300_000
DEFAULT_SEED = 42

DEMOGRAPHIC_COLUMNS = [
    "station_complex_id",
    "borough",
    "tract_geoid",
    "state_fips",
    "county_fips",
    "tract_fips",
    "tract_name",
    "tract_label",
    "census_acs_year",
    "census_dataset",
    "population_total",
    "median_age",
    "pct_hispanic_latino",
    "pct_non_hispanic_white",
    "pct_non_hispanic_black",
    "pct_non_hispanic_asian",
    "pct_non_hispanic_two_or_more",
    "median_household_income",
    "pct_people_below_poverty",
    "pct_bachelors_or_higher",
]


def parse_positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def stratified_sample_by_hour(df: pd.DataFrame, rows: int, seed: int) -> pd.DataFrame:
    if rows > len(df):
        raise ValueError(f"Cannot sample {rows:,} rows from a {len(df):,}-row dataset without replacement.")

    counts = df["source_hour_of_day"].value_counts().sort_index()
    raw_alloc = counts / counts.sum() * rows
    allocation = pd.Series(np.floor(raw_alloc).astype(int), index=raw_alloc.index)

    remainder = rows - int(allocation.sum())
    if remainder:
        for hour in (raw_alloc - allocation).sort_values(ascending=False).index[:remainder]:
            allocation.loc[hour] += 1

    sampled = []
    for hour, n_rows in allocation.items():
        group = df[df["source_hour_of_day"] == hour]
        sampled.append(group.sample(n=int(n_rows), random_state=seed + int(hour)))

    return (
        pd.concat(sampled, ignore_index=True)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )


def prefixed_demographics(demographics: pd.DataFrame, prefix: str) -> pd.DataFrame:
    work = demographics[DEMOGRAPHIC_COLUMNS].copy()
    return work.rename(
        columns={
            column: f"{prefix}_{column}"
            for column in work.columns
            if column != "station_complex_id"
        }
    )


def enrich_sample(sample: pd.DataFrame, demographics: pd.DataFrame) -> pd.DataFrame:
    start_demographics = prefixed_demographics(demographics, "start")
    end_demographics = prefixed_demographics(demographics, "end")

    enriched = sample.merge(
        start_demographics,
        how="left",
        left_on="start_station_complex_id",
        right_on="station_complex_id",
        validate="many_to_one",
    ).drop(columns=["station_complex_id"])

    enriched = enriched.merge(
        end_demographics,
        how="left",
        left_on="end_station_complex_id",
        right_on="station_complex_id",
        validate="many_to_one",
    ).drop(columns=["station_complex_id"])

    return enriched


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a 300k OD sample with station demographic features.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Full-day OD .parquet input")
    parser.add_argument("--demographics", type=Path, default=DEFAULT_DEMOGRAPHICS, help="Station demographics .csv input")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output .parquet file")
    parser.add_argument("--rows", type=parse_positive_int, default=DEFAULT_ROWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    od_data = pd.read_parquet(args.input)
    demographics = pd.read_csv(args.demographics)

    sample = stratified_sample_by_hour(od_data, args.rows, args.seed)
    enriched = enrich_sample(sample, demographics)

    missing_start = enriched["start_tract_geoid"].isna().sum()
    missing_end = enriched["end_tract_geoid"].isna().sum()
    if missing_start or missing_end:
        raise ValueError(
            f"Missing demographics after join: start={missing_start:,}, end={missing_end:,}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_parquet(args.output, index=False)
    print(f"Wrote {len(enriched):,} rows and {len(enriched.columns):,} columns to {args.output}")


if __name__ == "__main__":
    main()
