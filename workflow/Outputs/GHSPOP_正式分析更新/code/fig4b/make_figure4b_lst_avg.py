"""Figure 4b companion: intra-urban variation in the UV-RQ LST_avg gap.

This workflow keeps the established heat definition:
Delta LST_avg = LST_avg_UV_popweighted - LST_avg_RQ_popweighted.

Population weights are applied only when calculating LST_avg within each
city x distance bin x type group. National summaries and confidence intervals
then use equal-weighted city-level Delta LST_avg values.
"""

from __future__ import annotations
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[4]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((_STUDY_ROOT / 'Outputs/GHSPOP_正式分析更新/code/fig4b') / ".matplotlib"))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(str(_STUDY_ROOT / ''))
SOURCE_DIR = ROOT / "Outputs" / "city_distance_workflow"
OUT_DIR = ROOT / "fig4b"
PAPER_READY_DIR = ROOT / "Outputs" / "paper_analysis_ready" / "03_national_distance_gradient"

ANALYSIS_CSV = SOURCE_DIR / "08_analysis_distance_gradient_v2.csv"
LEGACY_CITY_BIN_DELTA_CSV = SOURCE_DIR / "31_city_bin_paired_LST_difference.csv"

METRIC = "LST_avg"
DELTA_FIELD = "delta_LST_avg_popweighted"
MEAN_DELTA_FIELD = "mean_delta_LST_avg"
MEDIAN_DELTA_FIELD = "median_delta_LST_avg"
MAIN_THRESHOLD = "LST_avg_valid_5"

CITY_BIN_CSV = OUT_DIR / "Figure4b_city_bin_delta_LST_avg_popweighted.csv"
PLOT_DATA_CSV = OUT_DIR / "Figure4b_delta_LST_avg_distance_gradient_plot_data.csv"
MISSING_CITY_BINS_CSV = OUT_DIR / "Figure4b_missing_city_distance_bins_LST_avg.csv"
AUDIT_MD = OUT_DIR / "Figure4b_population_weighted_LST_avg_audit.md"
FIGURE_BASE = OUT_DIR / "Figure4b_delta_LST_avg_distance_gradient"
PAPER_READY_CSV = PAPER_READY_DIR / "03_national_LST_avg_gradient.csv"

BOOTSTRAP_N = 5000
RANDOM_STATE = 42

BIN_LABELS = [
    "[0.0, 0.1)",
    "[0.1, 0.2)",
    "[0.2, 0.3)",
    "[0.3, 0.4)",
    "[0.4, 0.5)",
    "[0.5, 0.6)",
    "[0.6, 0.7)",
    "[0.7, 0.8)",
    "[0.8, 0.9)",
    "[0.9, 1.0)",
    ">=P95",
]
LEGACY_BIN_LABELS = [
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
BIN_MIDS = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0]
BIN_ORDER = {label: i for i, label in enumerate(BIN_LABELS)}
P95_X = 1.13

ZONE_BY_ORDER = {
    0: "Urban core",
    1: "Urban core",
    2: "Urban core",
    3: "Intermediate urban zone",
    4: "Intermediate urban zone",
    5: "Intermediate urban zone",
    6: "Intermediate urban zone",
    7: "Urban periphery",
    8: "Urban periphery",
    9: "Urban periphery",
    10: "Outermost periphery",
}

MAIN_COLOR = "#A45A2A"
CI_COLOR = "#D7A476"
AXIS_COLOR = "#222222"
TEXT_COLOR = "#333333"
ANNOTATION_COLOR = "#777777"


def configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def atomic_csv_write(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    try:
        os.replace(temporary, path)
        return path
    except PermissionError:
        for suffix in ["_updated", "_updated2", "_updated3"]:
            fallback = path.with_name(f"{path.stem}{suffix}{path.suffix}")
            fallback_tmp = fallback.with_suffix(fallback.suffix + ".tmp")
            if temporary.exists():
                os.replace(temporary, fallback_tmp)
            else:
                frame.to_csv(fallback_tmp, index=False, encoding="utf-8-sig")
            try:
                os.replace(fallback_tmp, fallback)
                print(f"Output locked, wrote updated file instead: {fallback}")
                return fallback
            except PermissionError:
                continue
        raise


def weighted_mean(values: pd.Series, weights: pd.Series) -> tuple[float, float, int]:
    value_num = pd.to_numeric(values, errors="coerce")
    weight_num = pd.to_numeric(weights, errors="coerce")
    ok = value_num.notna() & np.isfinite(value_num) & weight_num.notna() & np.isfinite(weight_num) & weight_num.gt(0)
    if not ok.any():
        return np.nan, 0.0, 0
    denominator = float(weight_num.loc[ok].sum())
    if denominator <= 0:
        return np.nan, denominator, int(ok.sum())
    weighted = float((value_num.loc[ok] * weight_num.loc[ok]).sum() / denominator)
    return weighted, denominator, int(ok.sum())


def assign_requested_bins(rel_dist: pd.Series) -> pd.DataFrame:
    rel = pd.to_numeric(rel_dist, errors="coerce")
    labels = pd.Series(pd.NA, index=rel.index, dtype="string")
    orders = pd.Series(np.nan, index=rel.index, dtype="float64")
    mids = pd.Series(np.nan, index=rel.index, dtype="float64")

    exact_p95 = np.isclose(rel, 1.0, atol=1e-12, rtol=0.0)
    labels.loc[exact_p95] = ">=P95"
    orders.loc[exact_p95] = BIN_ORDER[">=P95"]
    mids.loc[exact_p95] = 1.0

    inside = rel.ge(0.0) & rel.lt(1.0) & ~exact_p95
    idx = np.floor(rel.loc[inside].to_numpy(float) * 10).astype(int)
    idx = np.clip(idx, 0, 9)
    labels.loc[inside] = [BIN_LABELS[i] for i in idx]
    orders.loc[inside] = idx
    mids.loc[inside] = [BIN_MIDS[i] for i in idx]

    zones = orders.map(lambda order: ZONE_BY_ORDER.get(int(order), pd.NA) if pd.notna(order) else pd.NA)
    return pd.DataFrame(
        {
            "distance_bin": labels,
            "bin_order": orders,
            "distance_bin_mid": mids,
            "zone": zones.astype("string"),
        }
    )


def x_for_bin(row: pd.Series) -> float:
    if str(row["distance_bin"]) == ">=P95":
        return P95_X
    return float(row["distance_bin_mid"])


def load_analysis() -> pd.DataFrame:
    required = [
        "unit_uid",
        "type",
        "city_uid",
        "city_name_std",
        "LST",
        METRIC,
        "pop_sum",
        "rel_dist_p95",
        "distance_valid",
        "dist_bin",
    ]
    frame = pd.read_csv(ANALYSIS_CSV, encoding="utf-8-sig", usecols=required, low_memory=False)
    for column in ["LST", METRIC, "pop_sum", "rel_dist_p95", "distance_valid"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["type"] = frame["type"].astype("string")
    frame["city_uid"] = frame["city_uid"].astype("string")
    return frame


def analysis_sample(analysis: pd.DataFrame) -> pd.DataFrame:
    sample = analysis[
        analysis["distance_valid"].eq(1)
        & analysis["city_uid"].notna()
        & analysis["type"].isin(["UV", "RQ"])
        & analysis["rel_dist_p95"].notna()
    ].copy()
    bins = assign_requested_bins(sample["rel_dist_p95"])
    sample = pd.concat([sample.reset_index(drop=True), bins.reset_index(drop=True)], axis=1)
    return sample[sample["distance_bin"].notna()].copy()


def build_city_bin_table(sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["city_uid", "distance_bin", "bin_order", "distance_bin_mid", "zone", "type"]
    for (city_uid, distance_bin, bin_order, distance_mid, zone, unit_type), group in sample.groupby(group_cols, dropna=False, sort=False):
        mean, population_weight, valid_weighted_count = weighted_mean(group[METRIC], group["pop_sum"])
        values = pd.to_numeric(group[METRIC], errors="coerce").dropna()
        rows.append(
            {
                "city_uid": city_uid,
                "distance_bin": distance_bin,
                "bin_order": int(bin_order),
                "distance_bin_mid": float(distance_mid),
                "zone": zone,
                "type": unit_type,
                "unit_count": int(len(group)),
                f"{METRIC}_valid_count": int(values.shape[0]),
                f"{METRIC}_weighted_valid_count": valid_weighted_count,
                "population_weight": population_weight,
                f"{METRIC}_popweighted": mean,
                f"{METRIC}_median": float(values.median()) if len(values) else np.nan,
            }
        )

    city_type = pd.DataFrame(rows)
    keys = ["city_uid", "distance_bin", "bin_order", "distance_bin_mid", "zone"]
    pairs = sample[keys].drop_duplicates().copy()
    values_to_widen = [
        "unit_count",
        f"{METRIC}_valid_count",
        f"{METRIC}_weighted_valid_count",
        "population_weight",
        f"{METRIC}_popweighted",
        f"{METRIC}_median",
    ]
    for value in values_to_widen:
        wide = (
            city_type.pivot_table(index=keys, columns="type", values=value, aggfunc="first", dropna=False)
            .rename(columns={"UV": f"UV_{value}", "RQ": f"RQ_{value}"})
            .reset_index()
        )
        pairs = pairs.merge(wide, on=keys, how="left", validate="one_to_one")

    for col in [f"UV_unit_count", f"RQ_unit_count", f"UV_{METRIC}_valid_count", f"RQ_{METRIC}_valid_count"]:
        pairs[col] = pd.to_numeric(pairs.get(col, 0), errors="coerce").fillna(0).astype(int)

    pairs["n_units"] = pairs["UV_unit_count"] + pairs["RQ_unit_count"]
    uv_valid = pairs[f"UV_{METRIC}_valid_count"]
    rq_valid = pairs[f"RQ_{METRIC}_valid_count"]
    pairs[f"{METRIC}_valid_1"] = np.where(uv_valid.ge(1) & rq_valid.ge(1), 1, 0)
    pairs[f"{METRIC}_valid_5"] = np.where(uv_valid.ge(5) & rq_valid.ge(5), 1, 0)
    pairs[f"{METRIC}_valid_10"] = np.where(uv_valid.ge(10) & rq_valid.ge(10), 1, 0)
    pairs[DELTA_FIELD] = np.where(
        pairs[f"{METRIC}_valid_1"].eq(1),
        pairs[f"UV_{METRIC}_popweighted"] - pairs[f"RQ_{METRIC}_popweighted"],
        np.nan,
    )
    pairs[MEDIAN_DELTA_FIELD] = np.where(
        pairs[f"{METRIC}_valid_1"].eq(1),
        pairs[f"UV_{METRIC}_median"] - pairs[f"RQ_{METRIC}_median"],
        np.nan,
    )
    pairs[MEAN_DELTA_FIELD] = pairs[DELTA_FIELD]
    pairs["delta_field"] = DELTA_FIELD
    pairs["population_weighting_stage"] = "city_x_distance_bin_x_type"
    pairs["second_population_weighting"] = "none"

    ordered = [
        "city_uid",
        "distance_bin",
        "bin_order",
        "zone",
        MEAN_DELTA_FIELD,
        MEDIAN_DELTA_FIELD,
        "n_units",
        "distance_bin_mid",
        "UV_unit_count",
        "RQ_unit_count",
        f"UV_{METRIC}_valid_count",
        f"RQ_{METRIC}_valid_count",
        f"UV_{METRIC}_weighted_valid_count",
        f"RQ_{METRIC}_weighted_valid_count",
        "UV_population_weight",
        "RQ_population_weight",
        f"UV_{METRIC}_popweighted",
        f"RQ_{METRIC}_popweighted",
        DELTA_FIELD,
        f"UV_{METRIC}_median",
        f"RQ_{METRIC}_median",
        f"{METRIC}_valid_1",
        f"{METRIC}_valid_5",
        f"{METRIC}_valid_10",
        "delta_field",
        "population_weighting_stage",
        "second_population_weighting",
    ]
    return pairs[ordered].sort_values(["city_uid", "bin_order"], kind="stable").reset_index(drop=True)


def build_pooled_unit_qc(sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label in BIN_LABELS:
        part = sample[sample["distance_bin"].eq(label)].copy()
        uv = part[part["type"].eq("UV")]
        rq = part[part["type"].eq("RQ")]
        uv_mean, uv_pop, uv_valid = weighted_mean(uv[METRIC], uv["pop_sum"])
        rq_mean, rq_pop, rq_valid = weighted_mean(rq[METRIC], rq["pop_sum"])
        rows.append(
            {
                "distance_bin": label,
                "pooled_unit_mean_delta_LST_avg_QC_only": uv_mean - rq_mean if pd.notna(uv_mean) and pd.notna(rq_mean) else np.nan,
                "pooled_UV_LST_avg_popweighted_QC_only": uv_mean,
                "pooled_RQ_LST_avg_popweighted_QC_only": rq_mean,
                "pooled_UV_population_weight_QC_only": uv_pop,
                "pooled_RQ_population_weight_QC_only": rq_pop,
                "pooled_UV_weighted_valid_count_QC_only": uv_valid,
                "pooled_RQ_weighted_valid_count_QC_only": rq_valid,
                "pooled_UV_unit_count_QC_only": int(len(uv)),
                "pooled_RQ_unit_count_QC_only": int(len(rq)),
            }
        )
    return pd.DataFrame(rows)


def city_bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    if values.size == 0:
        return np.nan, np.nan
    draws = rng.choice(values, size=(BOOTSTRAP_N, values.size), replace=True)
    means = draws.mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def build_national_summary(city_bin: pd.DataFrame, pooled_qc: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for label, mid in zip(BIN_LABELS, BIN_MIDS):
        part = city_bin[
            city_bin["distance_bin"].eq(label)
            & city_bin[MAIN_THRESHOLD].eq(1)
            & city_bin[MEAN_DELTA_FIELD].notna()
        ].copy()
        values = pd.to_numeric(part[MEAN_DELTA_FIELD], errors="coerce").dropna().to_numpy(float)
        lower, upper = city_bootstrap_ci(values, rng)
        qc_row = pooled_qc[pooled_qc["distance_bin"].eq(label)].iloc[0].to_dict()
        rows.append(
            {
                "distance_bin": label,
                "bin_order": BIN_ORDER[label],
                "zone": ZONE_BY_ORDER[BIN_ORDER[label]],
                "national_city_balanced_mean": float(values.mean()) if values.size else np.nan,
                "ci95_lower": lower,
                "ci95_upper": upper,
                "n_cities": int(values.size),
                "total_n_units": int(part["n_units"].sum()) if len(part) else 0,
                "distance_bin_mid": mid,
                "median_delta_LST_avg_city_level": float(np.median(values)) if values.size else np.nan,
                "bootstrap_iterations": BOOTSTRAP_N,
                "random_seed": RANDOM_STATE,
                "bootstrap_unit": "city_uid",
                "national_aggregation": "city_equal_mean_after_city_bin_estimation",
                "delta_field": DELTA_FIELD,
                "threshold": MAIN_THRESHOLD,
                **qc_row,
            }
        )
    return pd.DataFrame(rows)


def validate_legacy_delta_definition(analysis: pd.DataFrame) -> dict[str, object]:
    legacy = pd.read_csv(LEGACY_CITY_BIN_DELTA_CSV, encoding="utf-8-sig", low_memory=False)
    required = [
        "city_uid",
        "dist_bin",
        "UV_LST_avg_popweighted",
        "RQ_LST_avg_popweighted",
        "delta_LST_avg_popweighted",
        "LST_avg_valid_5",
    ]
    missing = [col for col in required if col not in legacy.columns]
    if missing:
        raise RuntimeError(f"Legacy city-bin LST table is missing required fields: {missing}")

    legacy_valid = legacy[legacy[DELTA_FIELD].notna()].copy()
    component_delta = legacy_valid["UV_LST_avg_popweighted"] - legacy_valid["RQ_LST_avg_popweighted"]
    component_diff = (legacy_valid[DELTA_FIELD] - component_delta).abs()
    max_component_diff = float(component_diff.max()) if len(component_diff) else 0.0
    if max_component_diff > 1e-10:
        raise RuntimeError(f"Existing {DELTA_FIELD} is not UV-RQ; max component mismatch={max_component_diff:.3g}")

    if "LST" in analysis.columns:
        identity = (analysis["LST"].eq(analysis[METRIC])) | (analysis["LST"].isna() & analysis[METRIC].isna())
        lst_identity = bool(identity.all())
        max_lst_identity_diff = float((analysis["LST"] - analysis[METRIC]).abs().max(skipna=True))
    else:
        lst_identity = False
        max_lst_identity_diff = np.nan

    sample = analysis[
        analysis["distance_valid"].eq(1)
        & analysis["city_uid"].notna()
        & analysis["type"].isin(["UV", "RQ"])
        & analysis["dist_bin"].isin(LEGACY_BIN_LABELS)
    ].copy()
    rows = []
    for (city_uid, dist_bin, unit_type), group in sample.groupby(["city_uid", "dist_bin", "type"], dropna=False, sort=False):
        mean, _, _ = weighted_mean(group[METRIC], group["pop_sum"])
        rows.append({"city_uid": city_uid, "dist_bin": dist_bin, "type": unit_type, "LST_avg_popweighted_recomputed": mean})
    city_type = pd.DataFrame(rows)
    wide = (
        city_type.pivot_table(index=["city_uid", "dist_bin"], columns="type", values="LST_avg_popweighted_recomputed", aggfunc="first")
        .rename(columns={"UV": "UV_recomputed", "RQ": "RQ_recomputed"})
        .reset_index()
    )
    wide["delta_recomputed"] = wide["UV_recomputed"] - wide["RQ_recomputed"]
    merged = legacy_valid.merge(wide, on=["city_uid", "dist_bin"], how="inner", validate="one_to_one")
    recompute_diff = (merged[DELTA_FIELD] - merged["delta_recomputed"]).abs()
    max_recompute_diff = float(recompute_diff.max()) if len(recompute_diff) else np.nan
    if not len(merged) or max_recompute_diff > 1e-10:
        raise RuntimeError(f"Cannot reproduce legacy {DELTA_FIELD} from LST_avg and pop_sum; max mismatch={max_recompute_diff}")

    rel_one_in_legacy_outer = int(
        analysis[
            analysis["distance_valid"].eq(1)
            & np.isclose(analysis["rel_dist_p95"], 1.0, atol=1e-12, rtol=0.0)
            & analysis["dist_bin"].astype("string").eq("0.9-1.0")
        ].shape[0]
    )

    return {
        "legacy_delta_field": DELTA_FIELD,
        "legacy_nonmissing_delta_rows": int(len(legacy_valid)),
        "max_component_diff": max_component_diff,
        "max_recomputed_diff": max_recompute_diff,
        "LST_equals_LST_avg": lst_identity,
        "max_LST_vs_LST_avg_diff": max_lst_identity_diff,
        "rel_dist_equal_1_rows_in_legacy_0.9_1.0": rel_one_in_legacy_outer,
    }


def build_missing_city_bins(city_bin: pd.DataFrame) -> pd.DataFrame:
    used = city_bin[city_bin[MAIN_THRESHOLD].eq(1) & city_bin[MEAN_DELTA_FIELD].notna()].copy()
    city_ids = sorted(used["city_uid"].dropna().unique().tolist())
    rows = []
    for city_uid in city_ids:
        present = set(used.loc[used["city_uid"].eq(city_uid), "distance_bin"].astype(str))
        missing = [label for label in BIN_LABELS if label not in present]
        if missing:
            rows.append(
                {
                    "city_uid": city_uid,
                    "n_present_bins": len(present),
                    "n_missing_bins": len(missing),
                    "missing_distance_bins": "; ".join(missing),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["city_uid", "n_present_bins", "n_missing_bins", "missing_distance_bins"])
    return pd.DataFrame(rows).sort_values(["n_missing_bins", "city_uid"], ascending=[False, True], kind="stable").reset_index(drop=True)


def format_float(value: object, digits: int = 6) -> str:
    if pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def write_audit_report(
    checks: dict[str, object],
    sample: pd.DataFrame,
    city_bin: pd.DataFrame,
    plot_data: pd.DataFrame,
    missing_city_bins: pd.DataFrame,
    actual_paths: dict[str, Path],
) -> None:
    p95_sample = sample[np.isclose(sample["rel_dist_p95"], 1.0, atol=1e-12, rtol=0.0)]
    bin09_sample = sample[sample["rel_dist_p95"].ge(0.9) & sample["rel_dist_p95"].lt(1.0)]
    used_city_bin = city_bin[city_bin[MAIN_THRESHOLD].eq(1) & city_bin[MEAN_DELTA_FIELD].notna()].copy()
    all_cities = sorted(used_city_bin["city_uid"].dropna().unique().tolist())
    complete_cities = len(all_cities) - len(missing_city_bins)
    split_fail = sample[sample["distance_bin"].eq("[0.9, 1.0)") & np.isclose(sample["rel_dist_p95"], 1.0, atol=1e-12, rtol=0.0)]

    lines = [
        "# Figure 4b population-weighted LST_avg audit",
        "",
        "## Population-weighting QC",
        f"- Final Delta LST_avg field: `{DELTA_FIELD}` / `{MEAN_DELTA_FIELD}`.",
        "- Source fields: unit-level `LST_avg` and positive `pop_sum` weights.",
        "- Formula reused from the preceding heat analysis: `sum(LST_avg * pop_sum) / sum(pop_sum)` within each `city_uid x distance_bin x type`, then `UV - RQ`.",
        "- Population weighting is applied only in the city-bin type summary; the national mean is a city-equal mean of city-bin deltas.",
        "- Double population weighting: no.",
        "- Direct pooled residential-unit aggregation used for the main figure: no. Pooled-unit estimates are output only as QC contrast.",
        f"- Legacy delta component check max absolute difference: {checks['max_component_diff']:.3g}.",
        f"- Legacy recomputation from `LST_avg` and `pop_sum` max absolute difference: {checks['max_recomputed_diff']:.3g}.",
        f"- `LST` equals `LST_avg`: {checks['LST_equals_LST_avg']}; max absolute difference: {checks['max_LST_vs_LST_avg_diff']:.3g}.",
        f"- Legacy `0.9-1.0` rows with `rel_dist_p95 == 1`: {checks['rel_dist_equal_1_rows_in_legacy_0.9_1.0']}. These are split into `>=P95` for this output.",
        "",
        "## Bin-count QC",
        f"- `rel_dist_p95 == 1` unit count: {len(p95_sample)}; city count: {p95_sample['city_uid'].nunique(dropna=True)}.",
        f"- `[0.9, 1.0)` unit count after strict split: {len(bin09_sample)}; city count: {bin09_sample['city_uid'].nunique(dropna=True)}.",
        f"- Strict separation of `[0.9, 1.0)` and `>=P95`: {'PASS' if len(split_fail) == 0 else 'FAIL'}.",
        "",
        "## National plot-ready QC",
        "| distance_bin | zone | n_cities | total_n_units | city-balanced mean | 95% CI | pooled-unit mean QC |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in plot_data.itertuples(index=False):
        lines.append(
            "| "
            f"{row.distance_bin} | {row.zone} | {row.n_cities} | {row.total_n_units} | "
            f"{format_float(row.national_city_balanced_mean)} | "
            f"[{format_float(row.ci95_lower)}, {format_float(row.ci95_upper)}] | "
            f"{format_float(row.pooled_unit_mean_delta_LST_avg_QC_only)} |"
        )

    lines.extend(
        [
            "",
            "## Missing City-Bin QC",
            f"- Cities contributing at least one plot bin: {len(all_cities)}.",
            f"- Cities with missing plot bins: {len(missing_city_bins)}.",
            f"- Cities with all 11 plot bins under `{MAIN_THRESHOLD}`: {complete_cities}.",
            f"- Full missing-bin table: `{actual_paths['missing_city_bins']}`.",
            "",
            "First missing-bin rows:",
            missing_city_bins.head(25).to_string(index=False) if len(missing_city_bins) else "None.",
            "",
            "## Method flags",
            "- CI display uses independent thin uncapped vertical lines as a third visual layer; no CI ribbon, block, caps, or smoothing is used.",
            "- Bootstrap unit: city.",
            f"- Bootstrap iterations: {BOOTSTRAP_N}.",
            f"- Random seed: {RANDOM_STATE}.",
            "- Figure y-range is set from the 95% CI range with padding; it is not forced to include zero.",
            "- Caption note needed: `Delta LST_avg > 0 indicates higher temperature in UVs than in RQs`.",
            "",
            "## Output files",
            f"- City-level table: `{actual_paths['city_bin']}`.",
            f"- National plot-ready table: `{actual_paths['plot_data']}`.",
            f"- Paper-ready CSV copy: `{actual_paths['paper_ready']}`.",
            f"- Missing city-bin table: `{actual_paths['missing_city_bins']}`.",
        ]
    )
    AUDIT_MD.write_text("\n".join(lines), encoding="utf-8")

    print("\n===== Figure 4b LST_avg QC before plotting =====")
    print(f"Delta field: {MEAN_DELTA_FIELD} derived from {DELTA_FIELD}.")
    print("Population weighting: LST_avg with positive pop_sum inside city x distance_bin x type.")
    print("Double population weighting: no.")
    print("Main national aggregation: city first, national second; cities are equal-weighted within each bin.")
    print(
        plot_data[
            [
                "distance_bin",
                "zone",
                "n_cities",
                "total_n_units",
                "national_city_balanced_mean",
                "ci95_lower",
                "ci95_upper",
                "pooled_unit_mean_delta_LST_avg_QC_only",
            ]
        ].to_string(index=False)
    )
    print(f"rel_dist_p95 == 1 units/cities: {len(p95_sample)}/{p95_sample['city_uid'].nunique(dropna=True)}")
    print(f"[0.9, 1.0) units/cities: {len(bin09_sample)}/{bin09_sample['city_uid'].nunique(dropna=True)}")
    print(f"Cities with missing bins: {len(missing_city_bins)}; full table: {actual_paths['missing_city_bins']}")


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.0,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.grid": False,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
        }
    )


def y_limits(plot_data: pd.DataFrame) -> tuple[float, float]:
    values = np.r_[plot_data["ci95_lower"].to_numpy(float), plot_data["ci95_upper"].to_numpy(float)]
    ymin = float(np.nanmin(values))
    ymax = float(np.nanmax(values))
    span = ymax - ymin
    if span <= 0:
        span = 0.1
    pad = span * 0.16
    return ymin - pad, ymax + pad


def add_zone_bracket(ax: plt.Axes, start: float, end: float, label: str, y_ax: float) -> None:
    transform = ax.get_xaxis_transform()
    bracket_lw = 0.30
    tick_half_height = 0.010
    ax.plot([start, end], [y_ax, y_ax], transform=transform, color=ANNOTATION_COLOR, lw=bracket_lw, clip_on=False)
    ax.plot([start, start], [y_ax - tick_half_height, y_ax + tick_half_height], transform=transform, color=ANNOTATION_COLOR, lw=bracket_lw, clip_on=False)
    ax.plot([end, end], [y_ax - tick_half_height, y_ax + tick_half_height], transform=transform, color=ANNOTATION_COLOR, lw=bracket_lw, clip_on=False)
    ax.text((start + end) / 2, y_ax - 0.032, label, transform=transform, ha="center", va="top", fontsize=5.0, color=TEXT_COLOR, clip_on=False)


def plot_figure(plot_data: pd.DataFrame) -> None:
    configure_style()
    data = plot_data.sort_values("bin_order", kind="stable").copy()
    data["x"] = data.apply(x_for_bin, axis=1)

    fig, ax = plt.subplots(figsize=(5.25, 3.45), constrained_layout=False)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.91, bottom=0.245)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ymin, ymax = y_limits(data)
    for row in data.itertuples(index=False):
        ax.vlines(
            row.x,
            row.ci95_lower,
            row.ci95_upper,
            color=CI_COLOR,
            linewidth=0.42,
            alpha=0.35,
            zorder=1,
        )

    normal = data[data["bin_order"].lt(10)].copy()
    tail = data[data["bin_order"].eq(10)].copy()
    ax.plot(
        normal["x"],
        normal["national_city_balanced_mean"],
        color=MAIN_COLOR,
        lw=0.78,
        marker="o",
        markersize=2.6,
        markerfacecolor=MAIN_COLOR,
        markeredgecolor=MAIN_COLOR,
        markeredgewidth=0,
        zorder=3,
    )
    ax.scatter(
        tail["x"],
        tail["national_city_balanced_mean"],
        s=10,
        color=MAIN_COLOR,
        edgecolors="none",
        zorder=3,
    )

    ax.set_xlim(-0.015, 1.19)
    ax.set_ylim(ymin, ymax)
    ax.text(-0.105, 1.035, "b", transform=ax.transAxes, ha="left", va="top", fontsize=8.0, fontweight="bold", color=AXIS_COLOR)
    ax.set_ylabel("ΔLST (UV − RQ, °C)", fontsize=7.8, color=AXIS_COLOR)
    ax.set_xlabel("Relative distance to city centre", fontsize=7.8, color=AXIS_COLOR, labelpad=24)

    xticks = [round(x, 1) for x in np.arange(0.0, 1.0, 0.1)] + [1.0, P95_X]
    xticklabels = ["0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0", "≥P95"]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, fontsize=6.5)
    ax.tick_params(axis="x", pad=2, colors=AXIS_COLOR)
    ax.tick_params(axis="y", labelsize=7.0, colors=AXIS_COLOR)

    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(AXIS_COLOR)
        ax.spines[spine].set_linewidth(0.7)
    ax.grid(False)

    add_zone_bracket(ax, 0.0, 0.3, "Urban core", -0.105)
    add_zone_bracket(ax, 0.3, 0.7, "Intermediate urban zone", -0.105)
    add_zone_bracket(ax, 0.7, 1.0, "Urban periphery", -0.105)

    fig.savefig(FIGURE_BASE.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(FIGURE_BASE.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(FIGURE_BASE.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(FIGURE_BASE.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_console()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_READY_DIR.mkdir(parents=True, exist_ok=True)
    analysis = load_analysis()
    checks = validate_legacy_delta_definition(analysis)
    sample = analysis_sample(analysis)
    city_bin = build_city_bin_table(sample)
    pooled_qc = build_pooled_unit_qc(sample)
    plot_data = build_national_summary(city_bin, pooled_qc)
    missing_city_bins = build_missing_city_bins(city_bin)

    actual_paths = {
        "city_bin": atomic_csv_write(city_bin, CITY_BIN_CSV),
        "plot_data": atomic_csv_write(plot_data, PLOT_DATA_CSV),
        "paper_ready": atomic_csv_write(plot_data, PAPER_READY_CSV),
        "missing_city_bins": atomic_csv_write(missing_city_bins, MISSING_CITY_BINS_CSV),
    }
    write_audit_report(checks, sample, city_bin, plot_data, missing_city_bins, actual_paths)
    plot_figure(plot_data)

    print("\nFigure 4b LST_avg companion completed.")
    print(f"City-level table: {actual_paths['city_bin']}")
    print(f"National plot-ready table: {actual_paths['plot_data']}")
    print(f"Paper-ready CSV: {actual_paths['paper_ready']}")
    print(f"Missing city-bin QC: {actual_paths['missing_city_bins']}")
    print(f"Audit: {AUDIT_MD}")
    print(f"Figure: {FIGURE_BASE.with_suffix('.png')}")


if __name__ == "__main__":
    main()
