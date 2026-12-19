from __future__ import annotations
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[3]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()

import hashlib
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = (_STUDY_ROOT / '.')
OUT_DIR = (_STUDY_ROOT / '配图/1/c')
UV_GPKG = ROOT / "Outputs" / "city_distance_workflow" / "01_units_merged.gpkg"
SURROUNDINGS_CSV = ROOT / "Files" / "UV_surrondings.csv"

PLOT_DATA = OUT_DIR / "Figure1b_plot_data.csv"
SAMPLE_AUDIT = OUT_DIR / "Figure1b_sample_audit.csv"
DUPLICATE_AUDIT = OUT_DIR / "Figure1b_duplicate_geometry_audit.csv"

METRICS = [
    ("ImperviousFraction", "Built-up fraction", "proportion"),
    ("kNDVI", "kNDVI", "index"),
    ("LST_avg", "Land surface temperature", "deg C"),
    ("NTL_avg_rad", "Night-time light", "nW cm-2 sr-1"),
]

GPKG_FIELDS = {
    "Impervious": "ImperviousFraction",
    "kNDVI": "kNDVI",
    "LST_avg": "LST_avg",
    "NTL_avg_ra": "NTL_avg_rad",
}


def _geometry_hash(blob: bytes | None) -> str:
    if blob is None:
        raise ValueError("UV geometry is missing; exact-geometry deduplication is impossible")
    return hashlib.sha256(blob).hexdigest()


def load_uv() -> tuple[pd.DataFrame, pd.DataFrame, int]:
    query = (
        "SELECT FID, city_name_std, province_std, Impervious, kNDVI, "
        "LST_avg, NTL_avg_ra, geom FROM units_merged WHERE type = 'UV'"
    )
    with sqlite3.connect(UV_GPKG) as connection:
        uv = pd.read_sql_query(query, connection)

    uv = uv.rename(columns=GPKG_FIELDS)
    for field, _, _ in METRICS:
        uv[field] = pd.to_numeric(uv[field], errors="coerce")
    uv["FID"] = pd.to_numeric(uv["FID"], errors="coerce")
    uv["geometry_hash"] = uv["geom"].map(_geometry_hash)

    duplicate_groups = uv.loc[uv.duplicated("geometry_hash", keep=False)].copy()
    check_cols = ["province_std", "city_name_std"] + [field for field, _, _ in METRICS]
    conflicts = duplicate_groups.groupby("geometry_hash")[check_cols].nunique(dropna=False)
    if not conflicts.empty and conflicts.gt(1).any(axis=1).any():
        raise ValueError("Exact duplicate UV geometries contain conflicting attributes")

    duplicate_audit = (
        duplicate_groups.groupby("province_std", dropna=False)
        .agg(
            duplicate_geometry_groups=("geometry_hash", "nunique"),
            duplicate_rows=("geometry_hash", "size"),
        )
        .reset_index()
    )
    duplicate_audit["rows_removed"] = (
        duplicate_audit["duplicate_rows"] - duplicate_audit["duplicate_geometry_groups"]
    )
    duplicate_audit = duplicate_audit.sort_values(
        ["rows_removed", "province_std"], ascending=[False, True]
    )

    raw_n = len(uv)
    uv = (
        uv.sort_values(["geometry_hash", "FID"], kind="stable")
        .drop_duplicates("geometry_hash", keep="first")
        .rename(columns={"city_name_std": "city_name"})
        .drop(columns=["geom"])
        .reset_index(drop=True)
    )
    return uv, duplicate_audit, raw_n


def load_surroundings() -> tuple[pd.DataFrame, int]:
    fields = [field for field, _, _ in METRICS]
    usecols = ["FID", "type", "city_name"] + fields
    raw = pd.read_csv(SURROUNDINGS_CSV, usecols=usecols)
    raw = raw.loc[raw["type"].eq("UV_surrondings")].copy()
    for field in fields:
        raw[field] = pd.to_numeric(raw[field], errors="coerce")
    surroundings = raw.groupby(
        ["city_name", "FID"], as_index=False, dropna=False
    )[fields].mean(numeric_only=True)
    return surroundings, len(raw)


def city_cluster_bootstrap_se(
    frame: pd.DataFrame, field: str, rng: np.random.Generator, n_boot: int = 2000
) -> tuple[float, int]:
    valid = frame[["city_name", field]].dropna()
    city_stats = valid.groupby("city_name")[field].agg(["sum", "count"]).to_numpy()
    n_city = len(city_stats)
    draw = rng.integers(0, n_city, size=(n_boot, n_city))
    values = city_stats[draw, 0].sum(axis=1) / city_stats[draw, 1].sum(axis=1)
    return float(values.std(ddof=1)), n_city


def build_plot_data(uv: pd.DataFrame, surroundings: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for order, (field, label, unit) in enumerate(METRICS, start=1):
        uv_values = uv[field].dropna().to_numpy(dtype=float)
        surroundings_values = surroundings[field].dropna().to_numpy(dtype=float)
        if len(uv_values) < 2 or len(surroundings_values) < 2:
            raise ValueError(f"Insufficient valid observations for {field}")

        uv_mean = float(uv_values.mean())
        surroundings_mean = float(surroundings_values.mean())
        center = (uv_mean + surroundings_mean) / 2
        scale = float(
            np.sqrt((uv_values.var(ddof=1) + surroundings_values.var(ddof=1)) / 2)
        )

        rng = np.random.default_rng(20260717 + order - 1)
        uv_se, uv_city_n = city_cluster_bootstrap_se(uv, field, rng)
        surroundings_se, surroundings_city_n = city_cluster_bootstrap_se(
            surroundings, field, rng
        )

        for group, mean, se, n, city_n, marker in [
            (
                "Other urban areas",
                surroundings_mean,
                surroundings_se,
                len(surroundings_values),
                surroundings_city_n,
                "open_circle",
            ),
            (
                "Urban villages",
                uv_mean,
                uv_se,
                len(uv_values),
                uv_city_n,
                "filled_circle",
            ),
        ]:
            z_value = (mean - center) / scale
            z_se = se / scale
            rows.append(
                {
                    "plot_order": order,
                    "metric": label,
                    "source_field": field,
                    "group": group,
                    "marker": marker,
                    "raw_mean": mean,
                    "raw_unit": unit,
                    "standardized_value_z": z_value,
                    "ci95_low_z": z_value - 1.96 * z_se,
                    "ci95_high_z": z_value + 1.96 * z_se,
                    "n_fids": n,
                    "n_cities": city_n,
                    "standardization_method": (
                        "balanced Z-score: midpoint of group means; equal-group pooled SD"
                    ),
                    "ci_method": "city-cluster bootstrap (2,000 resamples)",
                }
            )
    return pd.DataFrame(rows)


def write_sample_audit(
    uv: pd.DataFrame,
    surroundings: pd.DataFrame,
    uv_raw_n: int,
    surroundings_raw_n: int,
) -> None:
    rows: list[dict[str, object]] = []
    for group, frame, raw_n, duplicates_removed in [
        ("Urban villages", uv, uv_raw_n, uv_raw_n - len(uv)),
        ("Other urban areas", surroundings, surroundings_raw_n, surroundings_raw_n - len(surroundings)),
    ]:
        for field, label, _ in METRICS:
            rows.append(
                {
                    "group": group,
                    "metric": label,
                    "source_field": field,
                    "raw_rows": raw_n,
                    "rows_after_spatial_deduplication": len(frame),
                    "exact_duplicate_geometry_rows_removed": duplicates_removed,
                    "valid_metric_rows": int(frame[field].notna().sum()),
                    "excluded_missing_metric": int(frame[field].isna().sum()),
                    "cities_with_valid_metric": int(
                        frame.loc[frame[field].notna(), "city_name"].nunique()
                    ),
                }
            )
    pd.DataFrame(rows).to_csv(SAMPLE_AUDIT, index=False)


def build() -> pd.DataFrame:
    uv, duplicate_audit, uv_raw_n = load_uv()
    surroundings, surroundings_raw_n = load_surroundings()
    plot_data = build_plot_data(uv, surroundings)
    plot_data.to_csv(PLOT_DATA, index=False)
    duplicate_audit.to_csv(DUPLICATE_AUDIT, index=False)
    write_sample_audit(uv, surroundings, uv_raw_n, surroundings_raw_n)
    return plot_data


if __name__ == "__main__":
    result = build()
    lst = result.loc[
        result["metric"].eq("Land surface temperature"),
        ["group", "raw_mean", "n_fids", "n_cities"],
    ]
    print(lst.to_string(index=False))
