"""City-paired distance-gradient greenness summaries.

This stage generates statistical tables only. It does not run hypothesis tests
or create plots.
"""

from __future__ import annotations
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[3]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_DIR = Path(str(_STUDY_ROOT / 'outputs/city_distance_workflow'))
INPUT_CSV = OUTPUT_DIR / "08_analysis_distance_gradient_v2.csv"

CITY_BIN_TYPE_CSV = OUTPUT_DIR / "09_city_bin_type_greenness.csv"
PAIRED_DIFF_CSV = OUTPUT_DIR / "10_city_bin_paired_greenness_difference.csv"
BIN_SUMMARY_CSV = OUTPUT_DIR / "11_distance_bin_greenness_summary.csv"
BOOTSTRAP_CSV = OUTPUT_DIR / "12_distance_bin_greenness_bootstrap.csv"
PAIRING_CHECK_CSV = OUTPUT_DIR / "13_distance_bin_pairing_check.csv"
CITIES_WITHOUT_UV_CSV = OUTPUT_DIR / "14_cities_without_UV_pairs.csv"

RANDOM_STATE = 2026
BOOTSTRAP_N = 1000
BIN_LABELS = [
    "0-0.1",
    "0.1-0.2",
    "0.2-0.3",
    "0.3-0.4",
    "0.4-0.5",
    "0.5-0.6",
    "0.6-0.7",
    "0.7-0.8",
    "0.8-0.9",
    "0.9-1.0",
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


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    value_num = pd.to_numeric(values, errors="coerce")
    weight_num = pd.to_numeric(weights, errors="coerce")
    ok = value_num.notna() & weight_num.notna() & (weight_num > 0)
    if not ok.any():
        return np.nan
    denominator = float(weight_num.loc[ok].sum())
    if denominator <= 0:
        return np.nan
    return float((value_num.loc[ok] * weight_num.loc[ok]).sum() / denominator)


def positive_population_sum(weights: pd.Series) -> float:
    weight_num = pd.to_numeric(weights, errors="coerce")
    ok = weight_num.notna() & (weight_num > 0)
    if not ok.any():
        return 0.0
    return float(weight_num.loc[ok].sum())


def standard_error(values: pd.Series) -> float:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    count = len(clean)
    if count <= 1:
        return np.nan
    return float(clean.std(ddof=1) / np.sqrt(count))


def load_analysis() -> pd.DataFrame:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Missing input: {INPUT_CSV}")
    columns = [
        "unit_uid",
        "type",
        "city_uid",
        "city_name_std",
        "dist_bin",
        "dist_bin_mid",
        "NDVI",
        "kNDVI",
        "pop_sum",
        "rel_dist_p95",
        "distance_valid",
        "center_status",
    ]
    frame = pd.read_csv(INPUT_CSV, encoding="utf-8-sig", usecols=columns, low_memory=False)
    for column in ("NDVI", "kNDVI", "pop_sum", "rel_dist_p95", "dist_bin_mid"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["distance_valid"] = pd.to_numeric(frame["distance_valid"], errors="coerce").fillna(0).astype(int)
    return frame


def analysis_sample(frame: pd.DataFrame) -> pd.DataFrame:
    sample = frame[frame["distance_valid"].eq(1) & frame["type"].isin(["UV", "RQ"])].copy()
    sample = sample[sample["dist_bin"].isin(BIN_LABELS)].copy()
    return sample


def build_city_bin_type(sample: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    grouped = sample.groupby(["city_uid", "dist_bin", "dist_bin_mid", "type"], dropna=False, sort=False)
    for (city_uid, dist_bin, dist_bin_mid, unit_type), group in grouped:
        rows.append(
            {
                "city_uid": city_uid,
                "dist_bin": dist_bin,
                "dist_bin_mid": dist_bin_mid,
                "type": unit_type,
                "unit_count": int(len(group)),
                "pop_sum_total": positive_population_sum(group["pop_sum"]),
                "NDVI_mean_unweighted": float(group["NDVI"].mean()) if group["NDVI"].notna().any() else np.nan,
                "kNDVI_mean_unweighted": float(group["kNDVI"].mean()) if group["kNDVI"].notna().any() else np.nan,
                "NDVI_mean_popweighted": weighted_mean(group["NDVI"], group["pop_sum"]),
                "kNDVI_mean_popweighted": weighted_mean(group["kNDVI"], group["pop_sum"]),
            }
        )
    result = pd.DataFrame(rows)
    return result.sort_values(["city_uid", "dist_bin_mid", "type"], kind="stable").reset_index(drop=True)


def value_lookup(frame: pd.DataFrame, value_column: str) -> pd.DataFrame:
    return (
        frame.pivot_table(
            index=["city_uid", "dist_bin", "dist_bin_mid"],
            columns="type",
            values=value_column,
            aggfunc="first",
            dropna=False,
        )
        .rename(columns={"UV": f"UV_{value_column}", "RQ": f"RQ_{value_column}"})
        .reset_index()
    )


def build_paired_difference(city_bin_type: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    keys = ["city_uid", "dist_bin", "dist_bin_mid"]
    pairs = sample[keys].drop_duplicates().copy()
    for value_column in [
        "unit_count",
        "pop_sum_total",
        "NDVI_mean_unweighted",
        "kNDVI_mean_unweighted",
        "NDVI_mean_popweighted",
        "kNDVI_mean_popweighted",
    ]:
        pairs = pairs.merge(value_lookup(city_bin_type, value_column), on=keys, how="left", validate="one_to_one")

    pairs = pairs.rename(
        columns={
            "UV_unit_count": "UV_unit_count",
            "RQ_unit_count": "RQ_unit_count",
            "UV_pop_sum_total": "UV_pop_sum",
            "RQ_pop_sum_total": "RQ_pop_sum",
            "UV_NDVI_mean_unweighted": "NDVI_UV_unweighted",
            "RQ_NDVI_mean_unweighted": "NDVI_RQ_unweighted",
            "UV_kNDVI_mean_unweighted": "kNDVI_UV_unweighted",
            "RQ_kNDVI_mean_unweighted": "kNDVI_RQ_unweighted",
            "UV_NDVI_mean_popweighted": "NDVI_UV_popweighted",
            "RQ_NDVI_mean_popweighted": "NDVI_RQ_popweighted",
            "UV_kNDVI_mean_popweighted": "kNDVI_UV_popweighted",
            "RQ_kNDVI_mean_popweighted": "kNDVI_RQ_popweighted",
        }
    )
    for count_column in ("UV_unit_count", "RQ_unit_count"):
        if count_column not in pairs.columns:
            pairs[count_column] = 0
        pairs[count_column] = pairs[count_column].fillna(0).astype(int)
    for pop_column in ("UV_pop_sum", "RQ_pop_sum"):
        if pop_column not in pairs.columns:
            pairs[pop_column] = np.nan

    has_both = pairs["UV_unit_count"].ge(1) & pairs["RQ_unit_count"].ge(1)
    pairs["delta_NDVI_unweighted"] = np.where(
        has_both,
        pairs["NDVI_UV_unweighted"] - pairs["NDVI_RQ_unweighted"],
        np.nan,
    )
    pairs["delta_kNDVI_unweighted"] = np.where(
        has_both,
        pairs["kNDVI_UV_unweighted"] - pairs["kNDVI_RQ_unweighted"],
        np.nan,
    )
    pairs["delta_NDVI_popweighted"] = np.where(
        has_both,
        pairs["NDVI_UV_popweighted"] - pairs["NDVI_RQ_popweighted"],
        np.nan,
    )
    pairs["delta_kNDVI_popweighted"] = np.where(
        has_both,
        pairs["kNDVI_UV_popweighted"] - pairs["kNDVI_RQ_popweighted"],
        np.nan,
    )
    pairs["paired_valid_1"] = np.where(has_both, 1, 0)
    pairs["paired_valid_5"] = np.where(pairs["UV_unit_count"].ge(5) & pairs["RQ_unit_count"].ge(5), 1, 0)
    pairs["paired_valid_10"] = np.where(pairs["UV_unit_count"].ge(10) & pairs["RQ_unit_count"].ge(10), 1, 0)

    columns = [
        "city_uid",
        "dist_bin",
        "dist_bin_mid",
        "UV_unit_count",
        "RQ_unit_count",
        "UV_pop_sum",
        "RQ_pop_sum",
        "NDVI_UV_unweighted",
        "NDVI_RQ_unweighted",
        "kNDVI_UV_unweighted",
        "kNDVI_RQ_unweighted",
        "NDVI_UV_popweighted",
        "NDVI_RQ_popweighted",
        "kNDVI_UV_popweighted",
        "kNDVI_RQ_popweighted",
        "delta_NDVI_unweighted",
        "delta_kNDVI_unweighted",
        "delta_NDVI_popweighted",
        "delta_kNDVI_popweighted",
        "paired_valid_1",
        "paired_valid_5",
        "paired_valid_10",
    ]
    return pairs[columns].sort_values(["city_uid", "dist_bin_mid"], kind="stable").reset_index(drop=True)


def delta_stats(values: pd.Series) -> dict[str, float | int]:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    count = len(clean)
    if count == 0:
        return {
            "paired_city_count": 0,
            "mean": np.nan,
            "median": np.nan,
            "sd": np.nan,
            "se": np.nan,
            "p25": np.nan,
            "p75": np.nan,
        }
    return {
        "paired_city_count": int(count),
        "mean": float(clean.mean()),
        "median": float(clean.median()),
        "sd": float(clean.std(ddof=1)) if count > 1 else np.nan,
        "se": standard_error(clean),
        "p25": float(clean.quantile(0.25)),
        "p75": float(clean.quantile(0.75)),
    }


def build_distance_bin_summary(paired: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    thresholds = {
        "paired_valid_1": "paired_valid_1",
        "paired_valid_5": "paired_valid_5",
        "paired_valid_10": "paired_valid_10",
    }
    for threshold_label, threshold_column in thresholds.items():
        for label in BIN_LABELS:
            part = paired[(paired[threshold_column].eq(1)) & paired["dist_bin"].eq(label)].copy()
            ndvi = delta_stats(part["delta_NDVI_popweighted"])
            kndvi = delta_stats(part["delta_kNDVI_popweighted"])
            rows.append(
                {
                    "threshold": threshold_label,
                    "dist_bin": label,
                    "dist_bin_mid": float(part["dist_bin_mid"].dropna().iloc[0]) if part["dist_bin_mid"].notna().any() else bin_mid(label),
                    "paired_city_count": ndvi["paired_city_count"],
                    "mean_delta_NDVI": ndvi["mean"],
                    "median_delta_NDVI": ndvi["median"],
                    "sd_delta_NDVI": ndvi["sd"],
                    "se_delta_NDVI": ndvi["se"],
                    "p25_delta_NDVI": ndvi["p25"],
                    "p75_delta_NDVI": ndvi["p75"],
                    "mean_delta_kNDVI": kndvi["mean"],
                    "median_delta_kNDVI": kndvi["median"],
                    "sd_delta_kNDVI": kndvi["sd"],
                    "se_delta_kNDVI": kndvi["se"],
                    "p25_delta_kNDVI": kndvi["p25"],
                    "p75_delta_kNDVI": kndvi["p75"],
                }
            )
    return pd.DataFrame(rows)


def bin_mid(label: str) -> float:
    left, right = label.split("-")
    return (float(left) + float(right)) / 2


def bootstrap_mean(values: pd.Series, rng: np.random.Generator) -> tuple[int, float, float, float]:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    count = len(clean)
    if count == 0:
        return 0, np.nan, np.nan, np.nan
    samples = rng.choice(clean, size=(BOOTSTRAP_N, count), replace=True)
    means = samples.mean(axis=1)
    return count, float(means.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def build_bootstrap(paired: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    rows: list[dict[str, object]] = []
    valid = paired[paired["paired_valid_5"].eq(1)].copy()
    for label in BIN_LABELS:
        part = valid[valid["dist_bin"].eq(label)]
        for metric, column in (
            ("NDVI", "delta_NDVI_popweighted"),
            ("kNDVI", "delta_kNDVI_popweighted"),
        ):
            count, boot_mean, lower, upper = bootstrap_mean(part[column], rng)
            rows.append(
                {
                    "threshold": "paired_valid_5",
                    "metric": metric,
                    "dist_bin": label,
                    "dist_bin_mid": float(part["dist_bin_mid"].dropna().iloc[0]) if part["dist_bin_mid"].notna().any() else bin_mid(label),
                    "paired_city_count": count,
                    "bootstrap_iterations": BOOTSTRAP_N,
                    "random_state": RANDOM_STATE,
                    "bootstrap_mean": boot_mean,
                    "ci_lower_95": lower,
                    "ci_upper_95": upper,
                }
            )
    return pd.DataFrame(rows)


def build_pairing_check(sample: pd.DataFrame, paired: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for label in BIN_LABELS:
        part = sample[sample["dist_bin"].eq(label)]
        pair_part = paired[paired["dist_bin"].eq(label)]
        uv = part[part["type"].eq("UV")]
        rq = part[part["type"].eq("RQ")]
        rel_equal_1 = part["rel_dist_p95"].eq(1)
        rows.append(
            {
                "dist_bin": label,
                "dist_bin_mid": bin_mid(label),
                "total_city_count": int(part["city_uid"].nunique(dropna=True)),
                "paired_city_count_1": int(pair_part["paired_valid_1"].sum()),
                "paired_city_count_5": int(pair_part["paired_valid_5"].sum()),
                "paired_city_count_10": int(pair_part["paired_valid_10"].sum()),
                "UV_unit_count": int(len(uv)),
                "RQ_unit_count": int(len(rq)),
                "UV_population": positive_population_sum(uv["pop_sum"]),
                "RQ_population": positive_population_sum(rq["pop_sum"]),
                "rel_dist_equal_1_count": int(rel_equal_1.sum()),
                "rel_dist_equal_1_share": float(rel_equal_1.mean()) if len(part) else np.nan,
                "rel_dist_equal_1_UV_count": int(uv["rel_dist_p95"].eq(1).sum()),
                "rel_dist_equal_1_RQ_count": int(rq["rel_dist_p95"].eq(1).sum()),
                "rel_dist_equal_1_UV_share": float(uv["rel_dist_p95"].eq(1).mean()) if len(uv) else np.nan,
                "rel_dist_equal_1_RQ_share": float(rq["rel_dist_p95"].eq(1).mean()) if len(rq) else np.nan,
                "paired_valid_5_at_least_30_cities": bool(pair_part["paired_valid_5"].sum() >= 30),
            }
        )
    return pd.DataFrame(rows)


def build_cities_without_uv(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[frame["type"].isin(["UV", "RQ"])].copy()
    city = (
        frame.groupby(["city_uid", "city_name_std"], dropna=False)
        .agg(
            RQ_count=("type", lambda s: int((s == "RQ").sum())),
            UV_count=("type", lambda s: int((s == "UV").sum())),
            center_status=("center_status", "first"),
        )
        .reset_index()
    )
    result = city[(city["RQ_count"] > 0) & (city["UV_count"] == 0)].copy()
    return result[["city_uid", "city_name_std", "RQ_count", "UV_count", "center_status"]].sort_values(
        ["RQ_count", "city_uid"], ascending=[False, True], kind="stable"
    )


def quality_checks(city_bin_type: pd.DataFrame, paired: pd.DataFrame, pairing_check: pd.DataFrame) -> dict[str, object]:
    paired_delta = paired[
        paired[
            [
                "delta_NDVI_unweighted",
                "delta_kNDVI_unweighted",
                "delta_NDVI_popweighted",
                "delta_kNDVI_popweighted",
            ]
        ]
        .notna()
        .any(axis=1)
    ]
    delta_without_both = int(((paired_delta["UV_unit_count"] < 1) | (paired_delta["RQ_unit_count"] < 1)).sum())
    numeric = city_bin_type.select_dtypes(include=[np.number]).join(
        paired.select_dtypes(include=[np.number]), how="outer", rsuffix="_paired"
    )
    infinite_count = int(np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).sum())
    zero_weight_groups = int(
        city_bin_type[
            city_bin_type["pop_sum_total"].le(0)
            & (
                city_bin_type["NDVI_mean_popweighted"].isna()
                | city_bin_type["kNDVI_mean_popweighted"].isna()
            )
        ].shape[0]
    )
    return {
        "paired_city_count_by_bin": pairing_check[
            ["dist_bin", "paired_city_count_1", "paired_city_count_5", "paired_city_count_10"]
        ].to_dict("records"),
        "delta_without_uv_or_rq_errors": delta_without_both,
        "infinite_value_count": infinite_count,
        "population_weight_zero_denominator_groups": zero_weight_groups,
        "rel_dist_equal_1_by_type": pairing_check[
            [
                "dist_bin",
                "rel_dist_equal_1_UV_count",
                "rel_dist_equal_1_UV_share",
                "rel_dist_equal_1_RQ_count",
                "rel_dist_equal_1_RQ_share",
            ]
        ].to_dict("records"),
        "paired_valid_5_bins_below_30_cities": pairing_check.loc[
            ~pairing_check["paired_valid_5_at_least_30_cities"], "dist_bin"
        ].tolist(),
    }


def main() -> None:
    configure_console()
    log("Loading v2 analysis table")
    frame = load_analysis()
    sample = analysis_sample(frame)
    log(f"Analysis sample rows after filters: {len(sample)}")

    city_bin_type = build_city_bin_type(sample)
    paired = build_paired_difference(city_bin_type, sample)
    bin_summary = build_distance_bin_summary(paired)
    bootstrap = build_bootstrap(paired)
    pairing_check = build_pairing_check(sample, paired)
    cities_without_uv = build_cities_without_uv(frame)
    checks = quality_checks(city_bin_type, paired, pairing_check)

    atomic_csv_write(city_bin_type, CITY_BIN_TYPE_CSV)
    atomic_csv_write(paired, PAIRED_DIFF_CSV)
    atomic_csv_write(bin_summary, BIN_SUMMARY_CSV)
    atomic_csv_write(bootstrap, BOOTSTRAP_CSV)
    atomic_csv_write(pairing_check, PAIRING_CHECK_CSV)
    atomic_csv_write(cities_without_uv, CITIES_WITHOUT_UV_CSV)

    print("\n===== city-paired greenness gradient check =====")
    print(f"input rows: {len(frame)}")
    print(f"filtered sample rows: {len(sample)}")
    print(f"city-bin-type rows: {len(city_bin_type)}")
    print(f"paired city-bin rows: {len(paired)}")
    print(f"paired_valid_1 rows: {int(paired['paired_valid_1'].sum())}")
    print(f"paired_valid_5 rows: {int(paired['paired_valid_5'].sum())}")
    print(f"paired_valid_10 rows: {int(paired['paired_valid_10'].sum())}")
    print(f"cities without UV pairs: {len(cities_without_uv)}")
    print(f"quality checks: {checks}")
    print(f"\nOutput: {CITY_BIN_TYPE_CSV}")
    print(f"Output: {PAIRED_DIFF_CSV}")
    print(f"Output: {BIN_SUMMARY_CSV}")
    print(f"Output: {BOOTSTRAP_CSV}")
    print(f"Output: {PAIRING_CHECK_CSV}")
    print(f"Output: {CITIES_WITHOUT_UV_CSV}")
    print("No significance tests or plots were run.")


if __name__ == "__main__":
    main()
