"""Calculate geodesic distance from each unit representative point to city center.

Inputs:
- 01_units_merged.gpkg
- 03_city_centers_osm_final.csv

This script keeps all residential units and does not run any downstream analysis.
"""

from __future__ import annotations
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[0]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()

import os
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from pyproj import Geod


OUTPUT_DIR = Path(str(_STUDY_ROOT / 'outputs/city_distance_workflow'))
UNITS_GPKG = OUTPUT_DIR / "01_units_merged.gpkg"
CENTERS_CSV = OUTPUT_DIR / "03_city_centers_osm_final.csv"
DISTANCE_GPKG = OUTPUT_DIR / "07_units_with_relative_distance.gpkg"
QUALITY_CHECK_CSV = OUTPUT_DIR / "distance_quality_check.csv"
DISTANCE_GPKG_V2 = OUTPUT_DIR / "07_units_with_relative_distance_v2.gpkg"
QUALITY_CHECK_CSV_V2 = OUTPUT_DIR / "distance_quality_check_v2.csv"

UNITS_LAYER = "units_merged"
DISTANCE_LAYER = "units_with_relative_distance"
GEOD = Geod(ellps="WGS84")

OUTPUT_FIELDS = [
    "FID",
    "unit_uid",
    "type",
    "city_uid",
    "NDVI",
    "kNDVI",
    "LST",
    "pop_sum",
    "dist_center_m",
    "dist_center_km",
    "dist_p95_km",
    "rel_dist_p95",
    "center_status",
]


def configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def atomic_csv_write(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def atomic_gpkg_write(frame: gpd.GeoDataFrame, path: Path, layer: str) -> None:
    temporary = path.with_name(path.stem + ".tmp.gpkg")
    if temporary.exists():
        temporary.unlink()
    pyogrio.write_dataframe(
        frame,
        temporary,
        layer=layer,
        driver="GPKG",
        layer_options={"FID": "gpkg_fid_out"},
    )
    os.replace(temporary, path)


def load_inputs() -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    if not UNITS_GPKG.exists():
        raise FileNotFoundError(f"Missing units input: {UNITS_GPKG}")
    if not CENTERS_CSV.exists():
        raise FileNotFoundError(f"Missing city center input: {CENTERS_CSV}")

    units = gpd.read_file(UNITS_GPKG, layer=UNITS_LAYER)
    centers = pd.read_csv(CENTERS_CSV, encoding="utf-8-sig")
    if units.crs is None:
        raise RuntimeError("Units CRS is missing; cannot calculate WGS84 geodesic distance.")
    if units.crs.to_epsg() != 4326:
        log(f"Converting units CRS {units.crs} -> EPSG:4326")
        units = units.to_crs("EPSG:4326")

    required_unit_fields = ["FID", "unit_uid", "type", "city_uid", "NDVI", "kNDVI", "pop_sum"]
    missing_units = [column for column in required_unit_fields if column not in units.columns]
    if missing_units:
        raise KeyError(f"Units missing required fields: {missing_units}")
    if "LST" not in units.columns:
        if "LST_avg" not in units.columns:
            raise KeyError("Units contain neither LST nor LST_avg; cannot output requested LST field.")
        units["LST"] = units["LST_avg"]

    required_center_fields = ["city_uid", "center_lon", "center_lat", "center_status"]
    missing_centers = [column for column in required_center_fields if column not in centers.columns]
    if missing_centers:
        raise KeyError(f"Final center CSV missing required fields: {missing_centers}")
    if centers["city_uid"].duplicated().any():
        examples = centers.loc[centers["city_uid"].duplicated(False), "city_uid"].head(10).tolist()
        raise RuntimeError(f"City center table has duplicate city_uid values: {examples}")

    return units, centers


def attach_centers(units: gpd.GeoDataFrame, centers: pd.DataFrame) -> gpd.GeoDataFrame:
    center_cols = ["city_uid", "center_lon", "center_lat", "center_status"]
    joined = units.merge(centers[center_cols], on="city_uid", how="left", validate="many_to_one")
    joined["center_status"] = joined["center_status"].fillna("unmatched")

    matched_status = joined["center_status"].isin(["matched_by_osm", "matched_by_manual"])
    has_coords = joined["center_lon"].notna() & joined["center_lat"].notna()
    bad_matched = joined.loc[matched_status & ~has_coords, "city_uid"].dropna().unique()
    if len(bad_matched):
        raise RuntimeError(f"Matched cities are missing center coordinates: {bad_matched[:10].tolist()}")

    joined.loc[~matched_status, ["center_lon", "center_lat"]] = np.nan
    return gpd.GeoDataFrame(joined, geometry=units.geometry.name, crs=units.crs)


def calculate_distances(units: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    log("Calculating representative_point() for all unit geometries")
    valid_geometry = units.geometry.notna() & ~units.geometry.is_empty
    points = units.geometry.representative_point()

    units["dist_center_m"] = np.nan
    units["dist_center_km"] = np.nan
    units["dist_p95_km"] = np.nan
    units["rel_dist_p95"] = np.nan

    valid_center = units["center_status"].isin(["matched_by_osm", "matched_by_manual"])
    valid = valid_geometry & valid_center
    log(f"Calculating WGS84 geodesic distances for {int(valid.sum())} records with centers")
    if valid.any():
        _, _, distance_m = GEOD.inv(
            points.loc[valid].x.to_numpy(),
            points.loc[valid].y.to_numpy(),
            units.loc[valid, "center_lon"].astype(float).to_numpy(),
            units.loc[valid, "center_lat"].astype(float).to_numpy(),
        )
        units.loc[valid, "dist_center_m"] = distance_m
        units.loc[valid, "dist_center_km"] = distance_m / 1000.0

    p95 = units.loc[valid].groupby("city_uid")["dist_center_km"].quantile(0.95)
    units["dist_p95_km"] = units["city_uid"].map(p95)
    positive_p95 = units["dist_p95_km"].notna() & (units["dist_p95_km"] > 0)
    rel_valid = units["dist_center_km"].notna() & positive_p95
    units.loc[rel_valid, "rel_dist_p95"] = (
        units.loc[rel_valid, "dist_center_km"] / units.loc[rel_valid, "dist_p95_km"]
    ).clip(0, 1)
    zero_p95 = units["dist_center_km"].notna() & units["dist_p95_km"].eq(0)
    units.loc[zero_p95, "rel_dist_p95"] = 0.0

    unmatched = ~units["center_status"].isin(["matched_by_osm", "matched_by_manual"])
    units.loc[unmatched, ["dist_center_m", "dist_center_km", "dist_p95_km", "rel_dist_p95"]] = np.nan
    units.loc[unmatched, "center_status"] = "unmatched"
    return units


def build_quality_check(units: gpd.GeoDataFrame) -> pd.DataFrame:
    has_center = units["center_status"].isin(["matched_by_osm", "matched_by_manual"])
    summary = {
        "record_type": "summary",
        "total_records": len(units),
        "records_with_center": int(has_center.sum()),
        "records_without_center": int((~has_center).sum()),
        "matched_by_osm_count": int((units["center_status"] == "matched_by_osm").sum()),
        "matched_by_manual_count": int((units["center_status"] == "matched_by_manual").sum()),
        "unmatched_count": int((units["center_status"] == "unmatched").sum()),
        "rel_dist_p95_valid_count": int(units["rel_dist_p95"].notna().sum()),
        "uv_count": int((units["type"] == "UV").sum()),
        "rq_count": int((units["type"] == "RQ").sum()),
        "city_uid": pd.NA,
        "province_std": pd.NA,
        "city_name_std": pd.NA,
        "center_status": pd.NA,
        "city_unit_count": pd.NA,
        "city_valid_unit_count": pd.NA,
        "city_missing_center_unit_count": pd.NA,
        "dist_p95_km": pd.NA,
    }

    city = (
        units.groupby("city_uid", dropna=False)
        .agg(
            province_std=("province_std", "first"),
            city_name_std=("city_name_std", "first"),
            center_status=("center_status", "first"),
            city_unit_count=("unit_uid", "size"),
            city_valid_unit_count=("dist_center_km", "count"),
            dist_p95_km=("dist_p95_km", "first"),
        )
        .reset_index()
    )
    city["city_missing_center_unit_count"] = city["city_unit_count"] - city["city_valid_unit_count"]
    for key in (
        "total_records",
        "records_with_center",
        "records_without_center",
        "matched_by_osm_count",
        "matched_by_manual_count",
        "unmatched_count",
        "rel_dist_p95_valid_count",
        "uv_count",
        "rq_count",
    ):
        city[key] = summary[key]
    city["record_type"] = "city"

    columns = list(summary.keys())
    return pd.concat([pd.DataFrame([summary]), city[columns]], ignore_index=True)


def write_outputs(
    units: gpd.GeoDataFrame,
    distance_gpkg: Path = DISTANCE_GPKG,
    quality_check_csv: Path = QUALITY_CHECK_CSV,
) -> None:
    output = units[OUTPUT_FIELDS + [units.geometry.name]].copy()
    log(f"Writing distance GeoPackage: {distance_gpkg}")
    atomic_gpkg_write(output, distance_gpkg, DISTANCE_LAYER)
    quality = build_quality_check(units)
    atomic_csv_write(quality, quality_check_csv)


def main() -> None:
    configure_console()
    version = sys.argv[1] if len(sys.argv) > 1 else ""
    if version == "--v2":
        distance_gpkg = DISTANCE_GPKG_V2
        quality_check_csv = QUALITY_CHECK_CSV_V2
    else:
        distance_gpkg = DISTANCE_GPKG
        quality_check_csv = QUALITY_CHECK_CSV

    log("Loading units and final city centers")
    units, centers = load_inputs()
    print("\n===== distance input check =====")
    print(f"unit records: {len(units)}")
    print(f"unit CRS: {units.crs}")
    print(f"center status counts: {centers['center_status'].value_counts(dropna=False).to_dict()}")

    units = attach_centers(units, centers)
    units = calculate_distances(units)
    write_outputs(units, distance_gpkg, quality_check_csv)

    has_center = units["center_status"].isin(["matched_by_osm", "matched_by_manual"])
    print("\n===== distance result check =====")
    print(f"total records: {len(units)}")
    print(f"records with center: {int(has_center.sum())}")
    print(f"records without center: {int((~has_center).sum())}")
    print(f"matched_by_osm records: {int((units['center_status'] == 'matched_by_osm').sum())}")
    print(f"matched_by_manual records: {int((units['center_status'] == 'matched_by_manual').sum())}")
    print(f"unmatched records: {int((units['center_status'] == 'unmatched').sum())}")
    print(f"rel_dist_p95 valid records: {int(units['rel_dist_p95'].notna().sum())}")
    print(f"UV count: {int((units['type'] == 'UV').sum())}")
    print(f"RQ count: {int((units['type'] == 'RQ').sum())}")
    print(f"unique cities with valid distances: {int(units.loc[units['dist_center_km'].notna(), 'city_uid'].nunique())}")
    print(f"distance output: {distance_gpkg}")
    print(f"quality check: {quality_check_csv}")
    print("No downstream analysis was run.")


if __name__ == "__main__":
    main()
