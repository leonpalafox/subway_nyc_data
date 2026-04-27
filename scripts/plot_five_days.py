"""Plot five weekday slices from the NYC subway OD dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from base_script import (  # noqa: E402
    DEFAULT_PAGE_SIZE,
    DEFAULT_TIMEOUT_SECONDS,
    OUTPUT_COLUMNS,
    SODA_BASE_URL,
    dataset_id_for_year,
    parse_month,
    parse_positive_float,
    parse_positive_int,
)

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
PLOT_DIR = Path("plots")


def parse_hour(value: str) -> int:
    hour = int(value)
    if not 0 <= hour <= 23:
        raise argparse.ArgumentTypeError("hour must be between 0 and 23")
    return hour


def read_dataset(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported input file type: {path}")


def read_cached_inputs(input_file: Path | None, input_dir: Path | None) -> pd.DataFrame:
    if input_file:
        if not input_file.exists():
            raise FileNotFoundError(f"Input file does not exist: {input_file}")
        return read_dataset(input_file)

    if not input_dir:
        raise ValueError("No cached input path was provided.")
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    files = sorted([*input_dir.glob("*.csv"), *input_dir.glob("*.parquet")])
    if not files:
        raise FileNotFoundError(f"No .csv or .parquet files found in {input_dir}")

    return pd.concat([read_dataset(path) for path in files], ignore_index=True)


def fetch_live_hourly_summary(
    year: int,
    month: int,
    hour_start: int,
    hour_end: int,
    dataset_id: str | None,
    app_token: str | None,
    page_size: int,
    timeout: float,
) -> pd.DataFrame:
    resolved_dataset_id = dataset_id_for_year(year, dataset_id)
    url = SODA_BASE_URL.format(dataset_id=resolved_dataset_id)
    quoted_days = ",".join(f"'{day}'" for day in WEEKDAYS)
    headers = {"X-App-Token": app_token} if app_token else {}
    params = {
        "$select": "day_of_week,hour_of_day,sum(estimated_average_ridership)",
        "$where": (
            f"year = {year} AND month = {month} "
            f"AND day_of_week in({quoted_days}) "
            f"AND hour_of_day between {hour_start} and {hour_end}"
        ),
        "$group": "day_of_week,hour_of_day",
        "$order": "day_of_week,hour_of_day",
        "$limit": page_size,
    }

    print("Fetching live Monday-Friday hourly summary...", flush=True)
    response = requests.get(url, params=params, headers=headers, timeout=timeout)
    response.raise_for_status()
    rows = response.json()
    if not rows:
        return pd.DataFrame(
            columns=["source_day_of_week", "source_hour_of_day", "estimated_average_ridership"]
        )

    summary = pd.DataFrame(rows).rename(
        columns={
            "day_of_week": "source_day_of_week",
            "hour_of_day": "source_hour_of_day",
            "sum_estimated_average_ridership": "estimated_average_ridership",
        }
    )
    summary["source_hour_of_day"] = pd.to_numeric(summary["source_hour_of_day"], errors="coerce")
    summary["estimated_average_ridership"] = pd.to_numeric(
        summary["estimated_average_ridership"],
        errors="coerce",
    ).fillna(0)
    return summary


def filter_for_plot(df: pd.DataFrame, year: int, month: int, hour_start: int, hour_end: int) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    missing = [column for column in OUTPUT_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing required columns: {', '.join(missing)}")

    work = df.copy()
    work["source_year"] = pd.to_numeric(work["source_year"], errors="coerce")
    work["source_month"] = pd.to_numeric(work["source_month"], errors="coerce")
    work["source_hour_of_day"] = pd.to_numeric(work["source_hour_of_day"], errors="coerce")
    work["estimated_average_ridership"] = pd.to_numeric(
        work["estimated_average_ridership"],
        errors="coerce",
    ).fillna(0)

    return work[
        (work["source_year"] == year)
        & (work["source_month"] == month)
        & (work["source_day_of_week"].isin(WEEKDAYS))
        & (work["source_hour_of_day"].between(hour_start, hour_end))
    ]


def aggregate_hourly(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["source_day_of_week", "source_hour_of_day"], as_index=False)["estimated_average_ridership"]
        .sum()
        .sort_values(["source_day_of_week", "source_hour_of_day"])
    )


def plot_hourly_ridership(summary: pd.DataFrame, output_path: Path, year: int, month: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(11, 6))
    for day in WEEKDAYS:
        day_rows = summary[summary["source_day_of_week"] == day]
        if day_rows.empty:
            continue
        plt.plot(
            day_rows["source_hour_of_day"],
            day_rows["estimated_average_ridership"],
            marker="o",
            linewidth=2,
            label=day,
        )

    plt.title(f"NYC Subway Estimated OD Ridership by Hour, {year}-{month:02d}")
    plt.xlabel("Hour of day")
    plt.ylabel("Summed estimated average ridership")
    plt.xticks(sorted(summary["source_hour_of_day"].dropna().unique()))
    plt.grid(True, alpha=0.25)
    plt.legend(title="Day")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot Monday-Friday hourly NYC subway OD ridership.")
    parser.add_argument("--year", type=int, required=True, help="Year, e.g. 2026")
    parser.add_argument("--month", type=parse_month, required=True, help="Month number, 1-12")
    parser.add_argument("--hour-start", type=parse_hour, default=0, help="First hour to include, 0-23")
    parser.add_argument("--hour-end", type=parse_hour, default=23, help="Last hour to include, 0-23")
    parser.add_argument("--output", type=Path, help="Output PNG path")
    parser.add_argument("--dataset-id", help="Optional Socrata dataset id override")
    parser.add_argument("--app-token", help="Optional Socrata app token for higher rate limits")
    parser.add_argument("--page-size", type=parse_positive_int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument("--timeout", type=parse_positive_float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--input-dir", type=Path, help="Read cached .csv/.parquet files instead of live fetching")
    parser.add_argument("--input-file", type=Path, help="Read one cached .csv/.parquet file instead of live fetching")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.hour_start > args.hour_end:
        parser.error("--hour-start must be less than or equal to --hour-end")
    if args.input_dir and args.input_file:
        parser.error("Use either --input-dir or --input-file, not both")

    try:
        if args.input_dir or args.input_file:
            data = read_cached_inputs(args.input_file, args.input_dir)
            filtered = filter_for_plot(data, args.year, args.month, args.hour_start, args.hour_end)
            if filtered.empty:
                raise ValueError("No rows available for the requested Monday-Friday range.")
            summary = aggregate_hourly(filtered)
        else:
            summary = fetch_live_hourly_summary(
                year=args.year,
                month=args.month,
                hour_start=args.hour_start,
                hour_end=args.hour_end,
                dataset_id=args.dataset_id,
                app_token=args.app_token,
                page_size=args.page_size,
                timeout=args.timeout,
            )
            if summary.empty:
                raise ValueError("No rows available for the requested Monday-Friday range.")

        output_path = args.output or PLOT_DIR / f"five_day_hourly_ridership_{args.year}_{args.month:02d}.png"
        plot_hourly_ridership(summary, output_path, args.year, args.month)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(f"Wrote plot to {output_path}")


if __name__ == "__main__":
    main()
