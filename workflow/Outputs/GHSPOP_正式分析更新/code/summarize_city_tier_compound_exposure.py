from __future__ import annotations
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[3]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = (_STUDY_ROOT / 'Outputs/GHSPOP_正式分析更新/code')
PACKAGE = ROOT / "Outputs" / "figures_2_4_deduplicated_rerun"
PERCENTILE_CSV = (
    PACKAGE
    / "03_figure4_joint_exposure"
    / "a"
    / "data"
    / "population_weighted_joint_exposure_unit_percentiles.csv"
)
MASTER_CSV = (
    PACKAGE
    / "00_master_data"
    / "08_analysis_distance_gradient_v2_exact_geometry_deduplicated.csv"
)
DEFAULT_OUT_DIR = PACKAGE / "03_figure4_joint_exposure" / "city_tier"
COMMON_OUT_DIR = PACKAGE / "03_figure4_joint_exposure" / "city_tier_common_cities"

TIER_ORDER = ["Tier 1", "New Tier 1", "Tier 2", "Tier 3", "Tier 4", "Tier 5"]
TIER_CN = {
    "Tier 1": "一线",
    "New Tier 1": "新一线",
    "Tier 2": "二线",
    "Tier 3": "三线",
    "Tier 4": "四线",
    "Tier 5": "五线",
}
EXPOSURES = {
    "low_green_high_heat": {
        "label_cn": "低绿度+高温",
        "definition": "green_pct < 50 and heat_pct >= 50",
    },
    "severe_compound_burden": {
        "label_cn": "严重复合负担",
        "definition": "green_pct < 25 and heat_pct >= 75",
    },
}


def load_analysis_data() -> pd.DataFrame:
    unit = pd.read_csv(PERCENTILE_CSV, low_memory=False)
    tier = pd.read_csv(MASTER_CSV, usecols=["unit_uid", "City_Tier"], low_memory=False)
    if tier["unit_uid"].duplicated().any():
        raise ValueError("unit_uid is not unique in the calibrated master data")
    data = unit.merge(tier, on="unit_uid", how="left", validate="one_to_one")
    valid = (
        data["type"].isin(["UV", "RQ"])
        & data["City_Tier"].isin(TIER_ORDER)
        & pd.to_numeric(data["pop_sum"], errors="coerce").gt(0)
        & pd.to_numeric(data["green_pct"], errors="coerce").notna()
        & pd.to_numeric(data["heat_pct"], errors="coerce").notna()
    )
    data = data.loc[valid].copy()
    data["pop_sum"] = pd.to_numeric(data["pop_sum"], errors="raise")
    data["green_pct"] = pd.to_numeric(data["green_pct"], errors="raise")
    data["heat_pct"] = pd.to_numeric(data["heat_pct"], errors="raise")
    data["low_green_high_heat"] = data["green_pct"].lt(50) & data["heat_pct"].ge(50)
    data["severe_compound_burden"] = data["green_pct"].lt(25) & data["heat_pct"].ge(75)
    return data


def build_city_cohort(data: pd.DataFrame) -> pd.DataFrame:
    coverage = (
        data.groupby(["City_Tier", "city_uid", "city_name_std", "type"], observed=True)
        .size()
        .unstack("type", fill_value=0)
        .reset_index()
    )
    for group in ["UV", "RQ"]:
        if group not in coverage:
            coverage[group] = 0
    coverage["has_valid_uv"] = coverage["UV"].gt(0)
    coverage["has_valid_rq"] = coverage["RQ"].gt(0)
    coverage["included_common_city"] = coverage["has_valid_uv"] & coverage["has_valid_rq"]
    coverage["tier_order"] = coverage["City_Tier"].map(
        {tier: index for index, tier in enumerate(TIER_ORDER, start=1)}
    )
    coverage["city_tier_cn"] = coverage["City_Tier"].map(TIER_CN)
    return coverage[
        [
            "tier_order",
            "City_Tier",
            "city_tier_cn",
            "city_uid",
            "city_name_std",
            "UV",
            "RQ",
            "has_valid_uv",
            "has_valid_rq",
            "included_common_city",
        ]
    ].sort_values(["tier_order", "city_uid"], kind="stable")


def restrict_to_common_cities(data: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    keys = cohort.loc[cohort["included_common_city"], ["City_Tier", "city_uid"]]
    return data.merge(keys, on=["City_Tier", "city_uid"], how="inner", validate="many_to_one")


def summarize_long(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for exposure_id, meta in EXPOSURES.items():
        for tier_order, tier in enumerate(TIER_ORDER, start=1):
            for group in ["UV", "RQ"]:
                part = data.loc[data["City_Tier"].eq(tier) & data["type"].eq(group)]
                exposed = part.loc[part[exposure_id]]
                total_population = float(part["pop_sum"].sum())
                exposed_population = float(exposed["pop_sum"].sum())
                rows.append(
                    {
                        "exposure_id": exposure_id,
                        "exposure_label_cn": meta["label_cn"],
                        "definition": meta["definition"],
                        "tier_order": tier_order,
                        "city_tier": tier,
                        "city_tier_cn": TIER_CN[tier],
                        "group": group,
                        "valid_cities": int(part["city_uid"].nunique()),
                        "valid_units": int(len(part)),
                        "total_population": total_population,
                        "exposed_units": int(exposed.shape[0]),
                        "exposed_population": exposed_population,
                        "population_exposed_pct": 100.0 * exposed_population / total_population,
                    }
                )
    result = pd.DataFrame(rows)
    if (result["exposed_population"] > result["total_population"]).any():
        raise AssertionError("exposed population exceeds the valid population denominator")
    return result


def summarize_wide(long: pd.DataFrame) -> pd.DataFrame:
    index_cols = [
        "exposure_id",
        "exposure_label_cn",
        "definition",
        "tier_order",
        "city_tier",
        "city_tier_cn",
    ]
    wide = long.pivot(index=index_cols, columns="group").reset_index()
    wide.columns = [
        "_".join(str(part) for part in col if str(part)) if isinstance(col, tuple) else str(col)
        for col in wide.columns
    ]
    wide["uv_minus_rq_percentage_points"] = (
        wide["population_exposed_pct_UV"] - wide["population_exposed_pct_RQ"]
    )
    wide["risk_ratio_uv_over_rq"] = (
        wide["population_exposed_pct_UV"] / wide["population_exposed_pct_RQ"]
    )
    ordered = [
        *index_cols,
        "valid_cities_UV",
        "valid_cities_RQ",
        "valid_units_UV",
        "valid_units_RQ",
        "total_population_UV",
        "total_population_RQ",
        "exposed_units_UV",
        "exposed_units_RQ",
        "exposed_population_UV",
        "exposed_population_RQ",
        "population_exposed_pct_UV",
        "population_exposed_pct_RQ",
        "uv_minus_rq_percentage_points",
        "risk_ratio_uv_over_rq",
    ]
    return wide[ordered].sort_values(["exposure_id", "tier_order"], kind="stable")


def build_audit(
    data: pd.DataFrame,
    long: pd.DataFrame,
    cohort: pd.DataFrame,
    common_cities: bool,
) -> dict[str, object]:
    cohort_by_tier = []
    for tier in TIER_ORDER:
        part = cohort.loc[cohort["City_Tier"].eq(tier)]
        cohort_by_tier.append(
            {
                "city_tier": tier,
                "city_tier_cn": TIER_CN[tier],
                "valid_uv_cities_before_common_filter": int(part["has_valid_uv"].sum()),
                "valid_rq_cities_before_common_filter": int(part["has_valid_rq"].sum()),
                "common_cities": int(part["included_common_city"].sum()),
            }
        )
    return {
        "source_percentile_file": PERCENTILE_CSV.relative_to(ROOT).as_posix(),
        "source_master_file": MASTER_CSV.relative_to(ROOT).as_posix(),
        "valid_six_tier_units": int(len(data)),
        "valid_six_tier_cities": int(data["city_uid"].nunique()),
        "valid_six_tier_population": float(data["pop_sum"].sum()),
        "tiers": TIER_ORDER,
        "cohort_mode": "common_cities" if common_cities else "group_specific_valid_cities",
        "cohort_definition": (
            "Within each city tier, retain only cities that have at least one valid UV unit and "
            "at least one valid RQ unit after the population and percentile completeness filters."
            if common_cities
            else "UV and RQ use their respective valid-city sets."
        ),
        "cohort_by_tier": cohort_by_tier,
        "population_denominator": (
            "Within each city tier and group, sum of pop_sum for units with positive population "
            "and non-missing city-specific RQ-based green and heat percentiles."
        ),
        "reconciliation": {
            exposure_id: {
                group: float(
                    long.loc[
                        long["exposure_id"].eq(exposure_id) & long["group"].eq(group),
                        "exposed_population",
                    ].sum()
                    / long.loc[
                        long["exposure_id"].eq(exposure_id) & long["group"].eq(group),
                        "total_population",
                    ].sum()
                    * 100.0
                )
                for group in ["UV", "RQ"]
            }
            for exposure_id in EXPOSURES
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--common-cities", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = COMMON_OUT_DIR if args.common_cities else DEFAULT_OUT_DIR
    prefix = (
        "city_tier_common_city_compound_population_exposure"
        if args.common_cities
        else "city_tier_compound_population_exposure"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_analysis_data()
    cohort = build_city_cohort(data)
    if args.common_cities:
        data = restrict_to_common_cities(data, cohort)
    long = summarize_long(data)
    wide = summarize_wide(long)
    audit = build_audit(data, long, cohort, args.common_cities)

    long.to_csv(out_dir / f"{prefix}_long.csv", index=False)
    wide.to_csv(out_dir / f"{prefix}_summary.csv", index=False)
    cohort.to_csv(out_dir / f"{prefix}_city_cohort.csv", index=False)
    (out_dir / f"{prefix}_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    workbook_payload = {
        "summary": wide.replace({np.nan: None}).to_dict(orient="records"),
        "detail": long.replace({np.nan: None}).to_dict(orient="records"),
        "cohort": cohort.replace({np.nan: None}).to_dict(orient="records"),
        "audit": audit,
    }
    (out_dir / f"{prefix}_payload.json").write_text(
        json.dumps(workbook_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(wide[[
        "exposure_label_cn",
        "city_tier_cn",
        "population_exposed_pct_UV",
        "population_exposed_pct_RQ",
        "uv_minus_rq_percentage_points",
        "risk_ratio_uv_over_rq",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
