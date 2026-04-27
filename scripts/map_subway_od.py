"""Create an interactive Folium map from NYC subway OD ridership data."""

from __future__ import annotations

import argparse
import html
import math
import sys
from pathlib import Path

import folium
import pandas as pd
from folium.template import Template
from folium.plugins import Fullscreen, MiniMap, TimestampedGeoJson

MAP_DIR = Path("maps")
DEFAULT_INPUT = Path("data/nyc_subway_od/smoke.csv")
DEFAULT_OUTPUT = MAP_DIR / "nyc_subway_od_map.html"
REQUIRED_COLUMNS = [
    "source_year",
    "source_month",
    "source_day_of_week",
    "source_hour_of_day",
    "time_of_departure",
    "start_station",
    "end_station",
    "start_station_complex_id",
    "end_station_complex_id",
    "start_latitude",
    "start_longitude",
    "end_latitude",
    "end_longitude",
    "estimated_average_ridership",
]


class TimeSliderGeoJson(TimestampedGeoJson):
    """TimestampedGeoJson with the time control variable added correctly."""

    _template = Template(
        """
        {% macro script(this, kwargs) %}
            L.Control.TimeDimensionCustom = L.Control.TimeDimension.extend({
                _getDisplayDateFormat: function(date){
                    var newdate = new moment(date);
                    return newdate.format("{{this.date_options}}");
                }
            });
            {{this._parent.get_name()}}.timeDimension = L.timeDimension(
                {
                    period: {{ this.period|tojson }},
                }
            );
            var timeDimensionControl = new L.Control.TimeDimensionCustom(
                {{ this.options|tojavascript }}
            );
            {{this._parent.get_name()}}.addControl(timeDimensionControl);

            var geoJsonLayer = L.geoJson({{this.data}}, {
                    pointToLayer: function (feature, latLng) {
                        if (feature.properties.icon == 'marker') {
                            if(feature.properties.iconstyle){
                                return new L.Marker(latLng, {
                                    icon: L.icon(feature.properties.iconstyle)});
                            }
                            return new L.Marker(latLng);
                        }
                        if (feature.properties.icon == 'circle') {
                            if (feature.properties.iconstyle) {
                                return new L.circleMarker(latLng, feature.properties.iconstyle)
                                };
                            return new L.circleMarker(latLng);
                        }
                        return new L.Marker(latLng);
                    },
                    style: function (feature) {
                        return feature.properties.style;
                    },
                    onEachFeature: function(feature, layer) {
                        if (feature.properties.popup) {
                        layer.bindPopup(feature.properties.popup);
                        }
                        if (feature.properties.tooltip) {
                        layer.bindTooltip(feature.properties.tooltip);
                        }
                    }
                })

            var {{this.get_name()}} = L.timeDimension.layer.geoJson(
                geoJsonLayer,
                {
                    updateTimeDimension: true,
                    addlastPoint: {{ this.add_last_point|tojson }},
                    duration: {{ this.duration }},
                }
            ).addTo({{this._parent.get_name()}});
        {% endmacro %}
        """
    )


def parse_non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be zero or greater")
    return parsed


def parse_non_negative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be zero or greater")
    return parsed


def read_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported input file type: {path}. Use .csv or .parquet")


def prepare_data(df: pd.DataFrame, min_ridership: float) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing required columns: {', '.join(missing)}")

    work = df.copy()
    numeric_columns = [
        "source_year",
        "source_month",
        "source_hour_of_day",
        "start_station_complex_id",
        "end_station_complex_id",
        "start_latitude",
        "start_longitude",
        "end_latitude",
        "end_longitude",
        "estimated_average_ridership",
    ]
    for column in numeric_columns:
        work[column] = pd.to_numeric(work[column], errors="coerce")

    work["time_of_departure"] = pd.to_datetime(work["time_of_departure"], errors="coerce")
    work = work.dropna(
        subset=[
            "time_of_departure",
            "start_latitude",
            "start_longitude",
            "end_latitude",
            "end_longitude",
            "estimated_average_ridership",
        ]
    )
    work = work[work["estimated_average_ridership"] >= min_ridership]
    return work


def select_top_flows_by_time(df: pd.DataFrame, top_flows: int) -> pd.DataFrame:
    if top_flows == 0:
        return df.iloc[0:0].copy()

    selected = [
        group.nlargest(top_flows, "estimated_average_ridership")
        for _, group in df.groupby("time_of_departure", sort=True)
    ]
    if not selected:
        return df.iloc[0:0].copy()

    return pd.concat(selected, ignore_index=True).sort_values(
        ["time_of_departure", "estimated_average_ridership"], ascending=[True, False]
    )


def aggregate_stations(df: pd.DataFrame) -> pd.DataFrame:
    starts = df[
        [
            "start_station_complex_id",
            "start_station",
            "start_latitude",
            "start_longitude",
            "estimated_average_ridership",
        ]
    ].rename(
        columns={
            "start_station_complex_id": "station_complex_id",
            "start_station": "station",
            "start_latitude": "latitude",
            "start_longitude": "longitude",
        }
    )
    ends = df[
        [
            "end_station_complex_id",
            "end_station",
            "end_latitude",
            "end_longitude",
            "estimated_average_ridership",
        ]
    ].rename(
        columns={
            "end_station_complex_id": "station_complex_id",
            "end_station": "station",
            "end_latitude": "latitude",
            "end_longitude": "longitude",
        }
    )

    combined = pd.concat([starts, ends], ignore_index=True)
    return (
        combined.groupby(["station_complex_id", "station", "latitude", "longitude"], as_index=False)[
            "estimated_average_ridership"
        ]
        .sum()
        .rename(columns={"estimated_average_ridership": "total_ridership"})
        .sort_values("total_ridership", ascending=False)
    )


def scale_value(value: float, minimum: float, maximum: float, low: float, high: float) -> float:
    if maximum <= minimum:
        return (low + high) / 2
    ratio = (value - minimum) / (maximum - minimum)
    return low + (ratio * (high - low))


def popup_table(rows: list[tuple[str, object]]) -> folium.Popup:
    table_rows = "\n".join(
        f"<tr><th>{html.escape(label)}</th><td>{html.escape(format_value(value))}</td></tr>" for label, value in rows
    )
    markup = f"""
    <table style="border-collapse:collapse; font-size:13px;">
      {table_rows}
    </table>
    """
    return folium.Popup(markup, max_width=360)


def format_value(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, float):
        if value.is_integer():
            return f"{value:,.0f}"
        return f"{value:,.4f}"
    return str(value)


def flow_popup(row: object, ridership: float) -> str:
    table_rows = "\n".join(
        f"<tr><th>{html.escape(label)}</th><td>{html.escape(format_value(value))}</td></tr>"
        for label, value in [
            ("Origin", row.start_station),
            ("Destination", row.end_station),
            ("Time", row.time_of_departure),
            ("Year", row.source_year),
            ("Month", row.source_month),
            ("Day", row.source_day_of_week),
            ("Hour", row.source_hour_of_day),
            ("Estimated ridership", ridership),
        ]
    )
    return f"""
    <table style="border-collapse:collapse; font-size:13px;">
      {table_rows}
    </table>
    """


def make_timed_flow_geojson(flows: pd.DataFrame) -> dict:
    if flows.empty:
        return {"type": "FeatureCollection", "features": []}

    flow_min = float(flows["estimated_average_ridership"].min())
    flow_max = float(flows["estimated_average_ridership"].max())
    features = []

    for row in flows.itertuples(index=False):
        ridership = float(row.estimated_average_ridership)
        timestamp = row.time_of_departure.isoformat()
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [float(row.start_longitude), float(row.start_latitude)],
                        [float(row.end_longitude), float(row.end_latitude)],
                    ],
                },
                "properties": {
                    "times": [timestamp, timestamp],
                    "style": {
                        "color": "#dc2626",
                        "weight": scale_value(ridership, flow_min, flow_max, 1.0, 7.0),
                        "opacity": scale_value(ridership, flow_min, flow_max, 0.22, 0.78),
                    },
                    "tooltip": f"{row.start_station} -> {row.end_station}: {ridership:,.1f}",
                    "popup": flow_popup(row, ridership),
                },
            }
        )

    return {"type": "FeatureCollection", "features": features}


def infer_time_period(df: pd.DataFrame) -> str:
    times = df["time_of_departure"].drop_duplicates().sort_values()
    if len(times) < 2:
        return "PT1H"

    smallest_delta = times.diff().dropna().min()
    if smallest_delta <= pd.Timedelta(minutes=1):
        return "PT1M"
    if smallest_delta <= pd.Timedelta(hours=1):
        return "PT1H"
    if smallest_delta <= pd.Timedelta(days=1):
        return "P1D"
    return "P1M"


def make_map(df: pd.DataFrame, top_flows: int) -> folium.Map:
    stations = aggregate_stations(df)
    if stations.empty:
        raise ValueError("No station coordinates are available after filtering.")

    all_lats = pd.concat([df["start_latitude"], df["end_latitude"]])
    all_lons = pd.concat([df["start_longitude"], df["end_longitude"]])
    center = [float(all_lats.mean()), float(all_lons.mean())]
    subway_map = folium.Map(location=center, zoom_start=11, tiles="cartodbpositron", control_scale=True)

    station_layer = folium.FeatureGroup(name="Station ridership bubbles", show=True)
    station_min = float(stations["total_ridership"].min())
    station_max = float(stations["total_ridership"].max())

    for row in stations.itertuples(index=False):
        radius = math.sqrt(scale_value(float(row.total_ridership), station_min, station_max, 20, 900))
        tooltip = f"{row.station}: {row.total_ridership:,.1f}"
        folium.CircleMarker(
            location=[row.latitude, row.longitude],
            radius=radius,
            color="#075985",
            fill=True,
            fill_color="#0ea5e9",
            fill_opacity=0.62,
            weight=1,
            tooltip=tooltip,
            popup=popup_table(
                [
                    ("Station", row.station),
                    ("Complex ID", row.station_complex_id),
                    ("Latitude", row.latitude),
                    ("Longitude", row.longitude),
                    ("Total ridership", row.total_ridership),
                ]
            ),
        ).add_to(station_layer)

    station_layer.add_to(subway_map)

    flows = select_top_flows_by_time(df, top_flows)
    if not flows.empty:
        period = infer_time_period(flows)
        TimeSliderGeoJson(
            make_timed_flow_geojson(flows),
            period=period,
            duration=period,
            transition_time=250,
            auto_play=False,
            loop=False,
            add_last_point=False,
            date_options="YYYY-MM-DD HH:mm",
            time_slider_drag_update=True,
            speed_slider=False,
        ).add_to(subway_map)

    bounds = [
        [float(all_lats.min()), float(all_lons.min())],
        [float(all_lats.max()), float(all_lons.max())],
    ]
    subway_map.fit_bounds(bounds, padding=(24, 24))
    MiniMap(toggle_display=True, minimized=True).add_to(subway_map)
    Fullscreen(position="topright").add_to(subway_map)
    folium.LayerControl(collapsed=False).add_to(subway_map)
    return subway_map


def write_map(subway_map: folium.Map, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subway_map.save(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create an interactive NYC subway OD ridership map.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input .csv or .parquet file")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output .html file")
    parser.add_argument(
        "--top-flows",
        type=parse_non_negative_int,
        default=500,
        help="Number of top OD flows to draw for each timestamp",
    )
    parser.add_argument(
        "--min-ridership",
        type=parse_non_negative_float,
        default=0.0,
        help="Minimum estimated ridership for OD rows included in the map",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.output.suffix.lower() != ".html":
        parser.error("--output must end in .html")

    try:
        data = read_dataset(args.input)
        if data.empty:
            raise ValueError("Input data is empty.")

        prepared = prepare_data(data, args.min_ridership)
        if prepared.empty:
            raise ValueError("No rows remain after applying filters.")

        subway_map = make_map(prepared, args.top_flows)
        write_map(subway_map, args.output)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(f"Wrote interactive map to {args.output}")


if __name__ == "__main__":
    main()
