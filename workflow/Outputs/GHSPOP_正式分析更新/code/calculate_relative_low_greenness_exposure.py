"""Calculate relative low-greenness exposure for urban-village populations.

Main estimand:
- City-specific benchmark: unweighted median kNDVI of same-city RQ units.
- UV exposure: UV kNDVI below the same-city benchmark.
- Severe UV exposure: UV kNDVI below the same-city unweighted RQ Q25.

The same city thresholds are also applied to RQ units to quantify exposure-rate
differences and risk ratios between UV and RQ populations.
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


ROOT = (_STUDY_ROOT / 'Outputs/GHSPOP_正式分析更新/code')
INPUT_CSV = ROOT / "Outputs" / "green_heat_analysis_data_package" / "00_base_data" / "08_analysis_distance_gradient_v2.csv"
OUT_DIR = ROOT / "Outputs" / "green_heat_analysis_data_package" / "08_relative_inequality_metrics"

SUMMARY_CSV = OUT_DIR / "relative_low_greenness_exposure_national_summary.csv"
SENSITIVITY_CSV = OUT_DIR / "relative_low_greenness_exposure_sensitivity.csv"
CITY_BASELINES_CSV = OUT_DIR / "relative_low_greenness_exposure_city_baselines.csv"
REPORT_TXT = OUT_DIR / "relative_low_greenness_exposure_report.txt"

METRIC = "kNDVI"
MAIN_BENCHMARK = "RQ_median"
SEVERE_BENCHMARK = "RQ_Q25"
SENSITIVITY_QUANTILES = [0.10, 0.20, 0.25, 0.30, 0.40, 0.50]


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


def atomic_text_write(text: str, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def exposure_stats(
    frame: pd.DataFrame,
    baselines: pd.DataFrame,
    threshold_col: str,
    label: str,
) -> dict[str, float | int | str]:
    values = frame[["type", "city_uid", METRIC, "pop_sum"]].merge(
        baselines[["city_uid", threshold_col]],
        on="city_uid",
        how="inner",
        validate="many_to_one",
    )
    values = values[
        values[METRIC].notna()
        & values["pop_sum"].gt(0)
        & values[threshold_col].notna()
        & values["type"].isin(["UV", "RQ"])
    ].copy()
    values["exposed"] = values[METRIC] < values[threshold_col]
    values["signed_deficit"] = values[threshold_col] - values[METRIC]
    values["positive_deficit"] = values["signed_deficit"].clip(lower=0)

    row: dict[str, float | int | str] = {
        "threshold_label": label,
        "threshold_field": threshold_col,
        "metric": METRIC,
        "threshold_definition": "same-city unweighted RQ kNDVI " + label,
    }

    shares: dict[str, float] = {}
    for typ in ["UV", "RQ"]:
        sub = values[values["type"].eq(typ)]
        total_pop = float(sub["pop_sum"].sum())
        exposed = sub[sub["exposed"]]
        exposed_pop = float(exposed["pop_sum"].sum())
        share = exposed_pop / total_pop if total_pop > 0 else np.nan
        shares[typ] = share

        row[f"{typ}_eligible_units"] = int(len(sub))
        row[f"{typ}_eligible_cities"] = int(sub["city_uid"].nunique())
        row[f"{typ}_eligible_population"] = total_pop
        row[f"{typ}_exposed_units"] = int(len(exposed))
        row[f"{typ}_exposed_population"] = exposed_pop
        row[f"{typ}_exposure_share"] = share
        row[f"{typ}_mean_signed_deficit_popweighted"] = weighted_mean(sub["signed_deficit"], sub["pop_sum"])
        row[f"{typ}_mean_positive_deficit_popweighted"] = weighted_mean(sub["positive_deficit"], sub["pop_sum"])
        row[f"{typ}_exposed_mean_positive_deficit_popweighted"] = weighted_mean(
            exposed["positive_deficit"], exposed["pop_sum"]
        )

    row["UV_minus_RQ_exposure_share"] = shares["UV"] - shares["RQ"]
    row["UV_to_RQ_exposure_risk_ratio"] = shares["UV"] / shares["RQ"] if shares["RQ"] > 0 else np.nan
    return row


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    valid = values.notna() & weights.notna() & weights.gt(0)
    if not valid.any():
        return np.nan
    return float((values[valid] * weights[valid]).sum() / weights[valid].sum())


def build_city_baselines(df: pd.DataFrame) -> pd.DataFrame:
    rq = df[df["type"].eq("RQ") & df["city_uid"].notna() & df[METRIC].notna()].copy()
    uv = df[df["type"].eq("UV") & df["city_uid"].notna() & df[METRIC].notna() & df["pop_sum"].gt(0)].copy()

    quantiles = rq.groupby("city_uid")[METRIC].quantile(SENSITIVITY_QUANTILES).unstack()
    quantiles = quantiles.rename(columns={q: f"RQ_Q{int(round(q * 100)):02d}" for q in SENSITIVITY_QUANTILES})
    stats = rq.groupby("city_uid").agg(
        city_name_std=("city_name_std", "first"),
        province_std=("province_std", "first"),
        p_region4=("p_region4", "first"),
        City_Tier=("City_Tier", "first"),
        RQ_valid_units=(METRIC, "count"),
        RQ_mean=(METRIC, "mean"),
        RQ_median=(METRIC, "median"),
        RQ_sd=(METRIC, "std"),
        RQ_population_positive=("pop_sum", lambda x: float(pd.to_numeric(x, errors="coerce").clip(lower=0).sum())),
    )
    uv_stats = uv.groupby("city_uid").agg(
        UV_valid_positive_pop_units=(METRIC, "count"),
        UV_valid_positive_population=("pop_sum", "sum"),
    )
    out = stats.join(quantiles, how="left").join(uv_stats, how="left").reset_index()
    out["UV_valid_positive_pop_units"] = out["UV_valid_positive_pop_units"].fillna(0).astype(int)
    out["UV_valid_positive_population"] = out["UV_valid_positive_population"].fillna(0.0)
    out["RQ_mean_minus_median"] = out["RQ_mean"] - out["RQ_median"]
    out["RQ_abs_mean_minus_median"] = out["RQ_mean_minus_median"].abs()
    out["has_valid_city_benchmark"] = out["RQ_median"].notna().astype(int)
    out["has_valid_UV_population"] = out["UV_valid_positive_population"].gt(0).astype(int)
    return out


def build_report(summary: pd.DataFrame, city_baselines: pd.DataFrame, df: pd.DataFrame) -> str:
    main = summary[summary["threshold_field"].eq(MAIN_BENCHMARK)].iloc[0]
    severe = summary[summary["threshold_field"].eq(SEVERE_BENCHMARK)].iloc[0]
    rq_shape = city_baselines[city_baselines["has_valid_UV_population"].eq(1)]

    lines = [
        "Relative low-greenness exposure report",
        "",
        "Input",
        f"- {INPUT_CSV}",
        "",
        "Definition",
        "- City benchmark: unweighted median kNDVI of same-city RQ units.",
        "- Main exposure: unit kNDVI below the same-city RQ median.",
        "- Severe exposure: unit kNDVI below the same-city RQ Q25.",
        "- Population denominator: units with valid city benchmark, valid kNDVI, and positive pop_sum.",
        "- Inequality contrast: the same city thresholds are applied to UV and RQ units.",
        "",
        "Main national results",
        f"- Below local typical RQ level: UV exposed population = {main['UV_exposed_population'] / 1e6:.6f} million; "
        f"UV exposure share = {main['UV_exposure_share'] * 100:.6f}%; "
        f"RQ exposure share = {main['RQ_exposure_share'] * 100:.6f}%; "
        f"UV-RQ share difference = {main['UV_minus_RQ_exposure_share'] * 100:.6f} percentage points; "
        f"risk ratio = {main['UV_to_RQ_exposure_risk_ratio']:.6f}.",
        f"- Below local RQ Q25: UV exposed population = {severe['UV_exposed_population'] / 1e6:.6f} million; "
        f"UV exposure share = {severe['UV_exposure_share'] * 100:.6f}%; "
        f"RQ exposure share = {severe['RQ_exposure_share'] * 100:.6f}%; "
        f"UV-RQ share difference = {severe['UV_minus_RQ_exposure_share'] * 100:.6f} percentage points; "
        f"risk ratio = {severe['UV_to_RQ_exposure_risk_ratio']:.6f}.",
        "",
        "Continuous deficit",
        f"- Main-threshold UV population-weighted signed deficit to RQ median = "
        f"{main['UV_mean_signed_deficit_popweighted']:.9f} kNDVI.",
        f"- Main-threshold UV population-weighted positive deficit to RQ median = "
        f"{main['UV_mean_positive_deficit_popweighted']:.9f} kNDVI.",
        "",
        "Input counts",
        f"- Source rows: {len(df)}.",
        f"- Source UV rows: {int(df['type'].eq('UV').sum())}; source RQ rows: {int(df['type'].eq('RQ').sum())}.",
        f"- Cities with RQ kNDVI benchmark and positive UV kNDVI population: {int(rq_shape['city_uid'].nunique())}.",
        f"- RQ mean-median absolute difference across these cities: median = "
        f"{rq_shape['RQ_abs_mean_minus_median'].median():.9f}; mean = {rq_shape['RQ_abs_mean_minus_median'].mean():.9f}.",
        "",
        "Outputs",
        f"- {SUMMARY_CSV}",
        f"- {SENSITIVITY_CSV}",
        f"- {CITY_BASELINES_CSV}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    configure_console()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log(f"Reading {INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV)
    for col in [METRIC, "pop_sum"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["city_uid"] = df["city_uid"].astype("string")

    log("Building city-specific RQ kNDVI baselines")
    city_baselines = build_city_baselines(df)
    valid_city_baselines = city_baselines[
        city_baselines["has_valid_city_benchmark"].eq(1)
        & city_baselines["has_valid_UV_population"].eq(1)
    ].copy()

    threshold_specs = [
        ("RQ_mean", "mean"),
        ("RQ_median", "median"),
        ("RQ_Q10", "Q10"),
        ("RQ_Q20", "Q20"),
        ("RQ_Q25", "Q25"),
        ("RQ_Q30", "Q30"),
        ("RQ_Q40", "Q40"),
        ("RQ_Q50", "Q50"),
    ]
    rows = [
        exposure_stats(df, valid_city_baselines, threshold_col, label)
        for threshold_col, label in threshold_specs
        if threshold_col in valid_city_baselines.columns
    ]
    summary = pd.DataFrame(rows)

    main_summary = summary[summary["threshold_field"].isin([MAIN_BENCHMARK, SEVERE_BENCHMARK])].copy()
    sensitivity = summary.copy()

    log("Writing outputs")
    atomic_csv_write(main_summary, SUMMARY_CSV)
    atomic_csv_write(sensitivity, SENSITIVITY_CSV)
    atomic_csv_write(city_baselines, CITY_BASELINES_CSV)
    atomic_text_write(build_report(summary, city_baselines, df), REPORT_TXT)

    main = main_summary[main_summary["threshold_field"].eq(MAIN_BENCHMARK)].iloc[0]
    severe = main_summary[main_summary["threshold_field"].eq(SEVERE_BENCHMARK)].iloc[0]
    print("\nMain results")
    print(
        f"Median benchmark: UV exposed={main['UV_exposed_population'] / 1e6:.3f} million, "
        f"UV share={main['UV_exposure_share'] * 100:.2f}%, "
        f"RQ share={main['RQ_exposure_share'] * 100:.2f}%, "
        f"risk ratio={main['UV_to_RQ_exposure_risk_ratio']:.2f}"
    )
    print(
        f"Q25 threshold: UV exposed={severe['UV_exposed_population'] / 1e6:.3f} million, "
        f"UV share={severe['UV_exposure_share'] * 100:.2f}%, "
        f"RQ share={severe['RQ_exposure_share'] * 100:.2f}%, "
        f"risk ratio={severe['UV_to_RQ_exposure_risk_ratio']:.2f}"
    )


if __name__ == "__main__":
    main()
