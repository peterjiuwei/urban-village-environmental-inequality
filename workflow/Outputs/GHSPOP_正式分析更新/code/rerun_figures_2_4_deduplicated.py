from __future__ import annotations
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[3]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()

import hashlib
import importlib.util
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = (_STUDY_ROOT / 'Outputs/GHSPOP_正式分析更新/code')
PACKAGE = ROOT / "Outputs" / "figures_2_4_deduplicated_rerun"
MASTER_DIR = PACKAGE / "00_master_data"
FIG2_DIR = PACKAGE / "01_figure2_greenness"
FIG3_DIR = PACKAGE / "02_figure3_heat"
FIG4_DIR = PACKAGE / "03_figure4_joint_exposure"
AUDIT_DIR = PACKAGE / "04_audit"

SOURCE_GPKG = ROOT / "Outputs" / "city_distance_workflow" / "01_units_merged.gpkg"
SOURCE_ANALYSIS = ROOT / "Outputs" / "city_distance_workflow" / "08_analysis_distance_gradient_v2.csv"
SOURCE_CITY = ROOT / "Outputs" / "city_distance_workflow" / "49_city_level_environmental_difference.csv"
MASTER_CSV = MASTER_DIR / "08_analysis_distance_gradient_v2_exact_geometry_deduplicated.csv"
CITY_CSV = MASTER_DIR / "49_city_level_environmental_difference_recomputed.csv"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def ensure_dirs() -> None:
    for directory in [MASTER_DIR, FIG2_DIR, FIG3_DIR, FIG4_DIR, AUDIT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    for base in [FIG2_DIR, FIG3_DIR]:
        for panel in "abcde":
            (base / panel).mkdir(exist_ok=True)
    for panel in "ab":
        (FIG4_DIR / panel).mkdir(exist_ok=True)


def build_master() -> tuple[pd.DataFrame, pd.DataFrame]:
    query = (
        "SELECT unit_uid, FID, type, province_std, city_name_std, "
        "LST_avg, kNDVI, pop_sum, geom FROM units_merged"
    )
    with sqlite3.connect(SOURCE_GPKG) as connection:
        spatial = pd.read_sql_query(query, connection)
    spatial["FID_num"] = pd.to_numeric(spatial["FID"], errors="coerce")
    spatial["geometry_hash"] = spatial["geom"].map(
        lambda value: hashlib.sha256(value).hexdigest() if value is not None else None
    )

    uv = spatial.loc[spatial["type"].eq("UV")].copy()
    rq = spatial.loc[spatial["type"].eq("RQ")].copy()
    duplicated = uv.loc[uv.duplicated("geometry_hash", keep=False)].copy()
    conflict_cols = ["province_std", "city_name_std", "LST_avg", "kNDVI", "pop_sum"]
    conflicts = duplicated.groupby("geometry_hash")[conflict_cols].nunique(dropna=False)
    if not conflicts.empty and conflicts.gt(1).any(axis=1).any():
        raise RuntimeError("Exact duplicate UV geometries contain conflicting analysis attributes")

    canonical_uv = (
        uv.sort_values(["geometry_hash", "FID_num"], kind="stable")
        .drop_duplicates("geometry_hash", keep="first")
    )
    canonical_ids = set(canonical_uv["unit_uid"].astype(str))

    analysis = pd.read_csv(SOURCE_ANALYSIS, low_memory=False)
    analysis["unit_uid"] = analysis["unit_uid"].astype(str)
    keep = ~(
        analysis["type"].eq("UV") & ~analysis["unit_uid"].isin(canonical_ids)
    )
    master = analysis.loc[keep].copy()
    master.to_csv(MASTER_CSV, index=False, encoding="utf-8-sig")

    province_audit = (
        duplicated.groupby("province_std", dropna=False)
        .agg(
            duplicate_geometry_groups=("geometry_hash", "nunique"),
            duplicate_rows=("geometry_hash", "size"),
        )
        .reset_index()
    )
    province_audit["rows_removed"] = (
        province_audit["duplicate_rows"] - province_audit["duplicate_geometry_groups"]
    )
    province_audit = province_audit.sort_values("rows_removed", ascending=False)
    province_audit.to_csv(AUDIT_DIR / "exact_geometry_duplicates_by_province.csv", index=False)

    overview = pd.DataFrame(
        [
            {"item": "source_rows", "value": len(analysis)},
            {"item": "source_UV_rows", "value": len(uv)},
            {"item": "source_RQ_rows", "value": len(rq)},
            {"item": "canonical_UV_geometries", "value": len(canonical_uv)},
            {"item": "exact_duplicate_UV_rows_removed", "value": len(uv) - len(canonical_uv)},
            {"item": "deduplicated_master_rows", "value": len(master)},
        ]
    )
    overview.to_csv(AUDIT_DIR / "master_data_audit.csv", index=False)
    return master, overview


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce")
    weights = pd.to_numeric(weights, errors="coerce")
    valid = values.notna() & weights.gt(0)
    if not valid.any():
        return np.nan
    return float(np.average(values.loc[valid], weights=weights.loc[valid]))


def build_city_table(master: pd.DataFrame) -> pd.DataFrame:
    old = pd.read_csv(SOURCE_CITY, low_memory=False)
    attribute_cols = [
        column
        for column in [
            "city_uid",
            "province_std",
            "city_name_std",
            "city_label",
            "p_region4",
            "p_region4_display",
            "p_7",
            "City_Tier",
            "City_Tier_fill_source",
        ]
        if column in old.columns
    ]
    attrs = old[attribute_cols].drop_duplicates("city_uid")
    result = attrs.copy()

    for metric in ["kNDVI", "LST_avg"]:
        rows = []
        for (city_uid, unit_type), group in master.groupby(["city_uid", "type"], dropna=False):
            values = pd.to_numeric(group[metric], errors="coerce")
            weights = pd.to_numeric(group["pop_sum"], errors="coerce")
            rows.append(
                {
                    "city_uid": city_uid,
                    "type": unit_type,
                    "valid_count": int(values.notna().sum()),
                    "weighted_mean": weighted_mean(values, weights),
                    "unweighted_mean": float(values.mean()) if values.notna().any() else np.nan,
                }
            )
        summary = pd.DataFrame(rows)
        for field in ["valid_count", "weighted_mean", "unweighted_mean"]:
            wide = summary.pivot(index="city_uid", columns="type", values=field)
            for unit_type in ["UV", "RQ"]:
                result = result.merge(
                    wide.get(unit_type, pd.Series(dtype=float)).rename(
                        f"{metric}_{unit_type}_{field}"
                    ),
                    left_on="city_uid",
                    right_index=True,
                    how="left",
                )
        result[f"delta_{metric}_popweighted"] = (
            result[f"{metric}_UV_weighted_mean"] - result[f"{metric}_RQ_weighted_mean"]
        )
        result[f"delta_{metric}_unweighted"] = (
            result[f"{metric}_UV_unweighted_mean"] - result[f"{metric}_RQ_unweighted_mean"]
        )
        for threshold in [1, 5, 10]:
            result[f"{metric}_paired_valid_{threshold}"] = (
                result[f"{metric}_UV_valid_count"].fillna(0).ge(threshold)
                & result[f"{metric}_RQ_valid_count"].fillna(0).ge(threshold)
            ).astype(int)
    result.to_csv(CITY_CSV, index=False, encoding="utf-8-sig")
    return result


def weighted_quantile(values: pd.Series, weights: pd.Series, q: float) -> float:
    values_array = values.to_numpy(float)
    weights_array = weights.to_numpy(float)
    order = np.argsort(values_array)
    values_array = values_array[order]
    weights_array = weights_array[order]
    cutoff = q * weights_array.sum()
    return float(values_array[np.searchsorted(np.cumsum(weights_array), cutoff, side="left")])


def weighting_stats(master: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rq = master.loc[
        master["type"].eq("RQ")
        & master["city_uid"].notna()
        & pd.to_numeric(master[metric], errors="coerce").notna()
        & pd.to_numeric(master["pop_sum"], errors="coerce").gt(0),
        ["city_uid", metric, "pop_sum"],
    ].copy()
    rq[metric] = pd.to_numeric(rq[metric], errors="coerce")
    rq["pop_sum"] = pd.to_numeric(rq["pop_sum"], errors="coerce")
    rq_reference = (
        rq.groupby("city_uid", sort=False)
        .apply(lambda x: np.average(x[metric], weights=x["pop_sum"]), include_groups=False)
        .rename("RQ")
        .reset_index()
    )

    uv = master.loc[master["type"].eq("UV"), ["unit_uid", "city_uid", metric, "pop_sum"]].copy()
    uv[metric] = pd.to_numeric(uv[metric], errors="coerce")
    uv["pop_sum"] = pd.to_numeric(uv["pop_sum"], errors="coerce")
    eligible = uv.loc[
        uv["city_uid"].notna() & uv[metric].notna() & uv["pop_sum"].gt(0)
    ].merge(rq_reference, on="city_uid", how="inner")
    frame = pd.DataFrame(
        {"UV": eligible[metric], "RQ": eligible["RQ"], "weight": eligible["pop_sum"]}
    )
    rows = []
    for weighting in ["Unweighted", "Population-weighted"]:
        for group in ["UV", "RQ"]:
            values = frame[group]
            if weighting == "Unweighted":
                q1, mean, q3 = values.quantile(0.25), values.mean(), values.quantile(0.75)
                weight_sum = np.nan
            else:
                q1 = weighted_quantile(values, frame["weight"], 0.25)
                mean = np.average(values, weights=frame["weight"])
                q3 = weighted_quantile(values, frame["weight"], 0.75)
                weight_sum = frame["weight"].sum()
            rows.append(
                {
                    "weighting": weighting,
                    "group": group,
                    "n_total": len(uv),
                    "n_valid": len(frame),
                    "n_excluded_missing_or_non_positive_weight": len(uv) - len(frame),
                    "weight_sum": weight_sum,
                    "q1": float(q1),
                    "mean": float(mean),
                    "q3": float(q3),
                }
            )
    stats = pd.DataFrame(rows)
    deltas = {}
    for weighting in stats["weighting"].unique():
        part = stats.loc[stats["weighting"].eq(weighting)].set_index("group")
        deltas[weighting] = part.loc["UV", "mean"] - part.loc["RQ", "mean"]
    stats["delta_mean_uv_minus_rq"] = stats["weighting"].map(deltas)
    audit = pd.DataFrame(
        [
            {"stage": "deduplicated_UV_rows", "n": len(uv)},
            {"stage": f"UV_rows_with_valid_{metric}_positive_population_and_RQ_reference", "n": len(frame)},
            {"stage": "RQ_cities_with_valid_reference", "n": rq_reference["city_uid"].nunique()},
        ]
    )
    return stats, audit


def run_weighting_panels(master: pd.DataFrame) -> None:
    sys.path.insert(0, str(ROOT / "fig2a"))
    green = load_module("rerun_kndvi_weighting", ROOT / "fig2a" / "make_kndvi_weighting_comparison.py")
    heat = load_module("rerun_lst_weighting", ROOT / "fig2a" / "make_lst_avg_weighting_comparison.py")
    for module, metric, directory, stem in [
        (green, "kNDVI", FIG2_DIR / "a", "Figure2a_kNDVI_weighting_comparison"),
        (heat, "LST_avg", FIG3_DIR / "a", "Figure3a_LST_avg_weighting_comparison"),
    ]:
        stats, audit = weighting_stats(master, metric)
        module.FIG_BASE = directory / stem
        module.PLOT_DATA_FILE = directory / f"{stem}_plot_data.csv"
        module.REPORT_FILE = directory / f"{stem}_report.md"
        stats.to_csv(module.PLOT_DATA_FILE, index=False)
        audit.to_csv(directory / f"{stem}_audit.csv", index=False)
        module.draw(stats)
        lines = [
            f"# {stem} report",
            "",
            "Source: exact-geometry-deduplicated common master data.",
            f"Metric-specific cohort: valid {metric}, positive UV population, city identity, and valid same-city RQ reference.",
            "Exact duplicate UV geometries were collapsed before analysis.",
            "",
            "```csv",
            stats.to_csv(index=False).strip(),
            "```",
        ]
        module.REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_city_panels() -> None:
    sys.path.insert(0, str(ROOT / "fig2b"))
    sys.path.insert(0, str(ROOT / "fig2c"))
    panel_b = load_module("rerun_city_panel", ROOT / "fig2b" / "make_figure2b.py")
    panel_c = load_module("rerun_region_panel", ROOT / "fig2c" / "make_figure2c.py")
    for metric, base_dir, figure_no in [("kNDVI", FIG2_DIR, "Figure2"), ("LST_avg", FIG3_DIR, "Figure3")]:
        spec_b = panel_b.METRIC_SPECS[metric]
        plot, fields = panel_b.load_city_data(CITY_CSV, spec_b, MASTER_CSV)
        stats = panel_b.tier_stats(plot)
        stem_b = f"{figure_no}b_city_level_{metric}_difference"
        panel_b.draw(plot, stats, spec_b, base_dir / "b" / stem_b)
        plot.to_csv(base_dir / "b" / f"{stem_b}_plot_data.csv", index=False)
        stats.to_csv(base_dir / "b" / f"{stem_b}_tier_summary.csv", index=False)
        panel_b.write_report(
            CITY_CSV,
            MASTER_CSV,
            plot,
            stats,
            spec_b,
            fields,
            base_dir / "b" / f"{stem_b}_report.md",
        )

        spec_c = panel_c.METRIC_SPECS[metric]
        city_plot, fields_c = panel_c.load_city_data(CITY_CSV, spec_c)
        cell = panel_c.summarize_cells(city_plot, spec_c)
        stem_c = f"{figure_no}c_city_tier_region_{metric}_heatmap"
        panel_c.draw_heatmap(cell, spec_c, base_dir / "c" / stem_c)
        city_plot.to_csv(base_dir / "c" / f"{stem_c}_city_plot_data.csv", index=False)
        cell.to_csv(base_dir / "c" / f"{stem_c}_cell_summary.csv", index=False)
        panel_c.write_report(
            CITY_CSV,
            city_plot,
            cell,
            spec_c,
            fields_c,
            base_dir / "c" / f"{stem_c}_report.md",
        )


def run_distance_panels() -> None:
    sys.path.insert(0, str(ROOT / "fig4b"))
    sys.path.insert(0, str(ROOT / "fig4c"))
    green_d = load_module("rerun_green_distance", ROOT / "fig4b" / "make_figure4b.py")
    heat_d = load_module("rerun_heat_distance", ROOT / "fig4b" / "make_figure4b_lst_avg.py")
    distance_outputs = {}
    for module, base_dir, figure_no, key in [
        (green_d, FIG2_DIR, "Figure2", "green"),
        (heat_d, FIG3_DIR, "Figure3", "heat"),
    ]:
        module.ANALYSIS_CSV = MASTER_CSV
        analysis = module.load_analysis()
        sample = module.analysis_sample(analysis)
        city_bin = module.build_city_bin_table(sample)
        pooled = module.build_pooled_unit_qc(sample)
        plot_data = module.build_national_summary(city_bin, pooled)
        directory = base_dir / "d"
        stem = f"{figure_no}d_distance_gradient"
        city_path = directory / f"{stem}_city_bin.csv"
        plot_path = directory / f"{stem}_plot_data.csv"
        city_bin.to_csv(city_path, index=False)
        plot_data.to_csv(plot_path, index=False)
        module.FIGURE_BASE = directory / stem
        module.plot_figure(plot_data)
        distance_outputs[key] = (module, city_path, city_bin)

    green_e = load_module("rerun_green_heatmap", ROOT / "fig4c" / "make_figure4c.py")
    green_e.CITY_BIN_SOURCE_CSV = distance_outputs["green"][1]
    green_e.OUT_DIR = FIG2_DIR / "e"
    green_e.CITY_LEVEL_CSV = green_e.OUT_DIR / "Figure2e_city_level.csv"
    green_e.TIER_LEVEL_CSV = green_e.OUT_DIR / "Figure2e_heatmap_plot_data.csv"
    green_e.INTERACTION_CSV = green_e.OUT_DIR / "Figure2e_interaction_test.csv"
    green_e.INTERACTION_TXT = green_e.OUT_DIR / "Figure2e_interaction_test.txt"
    green_e.FIGURE_BASE = green_e.OUT_DIR / "Figure2e_city_tier_distance_heatmap"
    green_e.PANEL_LABEL = "e"
    green_e.DISPLAY_BIN_ORDER = green_e.DISPLAY_BIN_ORDER[:-1]
    green_e.PALETTE = ["#F3FAF0", "#D7EED0", "#A7D09D", "#74AA76", "#4F8A59"]
    green_e.PLOT_VALUE_MULTIPLIER = -1.0
    green_e.COLOR_VMIN = 0.0
    green_e.COLOR_VMAX = 0.12
    green_e.COLORBAR_LABEL = "City-balanced mean ΔkNDVI\n(RQ - UV)"
    green_e.COLORBAR_TICKS = [0.00, 0.03, 0.06, 0.09, 0.12]
    city_green = green_e.load_city_level()
    tier_green = green_e.build_tier_level(city_green)
    interaction_green, text_green = green_e.run_interaction_test(city_green)
    city_green.to_csv(green_e.CITY_LEVEL_CSV, index=False)
    tier_green.to_csv(green_e.TIER_LEVEL_CSV, index=False)
    interaction_green.to_csv(green_e.INTERACTION_CSV, index=False)
    green_e.INTERACTION_TXT.write_text(text_green, encoding="utf-8")
    green_e.plot_heatmap(tier_green, interaction_green)

    heat_e = load_module(
        "rerun_heat_heatmap", ROOT / "fig4c" / "make_figure4c_LST_avg_muted_teal_preview.py"
    )
    heat_e.CITY_BIN_SOURCE_CSV = distance_outputs["heat"][1]
    heat_e.OUT_DIR = FIG3_DIR / "e"
    heat_e.CITY_LEVEL_CSV = heat_e.OUT_DIR / "Figure3e_city_level.csv"
    heat_e.TIER_LEVEL_CSV = heat_e.OUT_DIR / "Figure3e_heatmap_plot_data.csv"
    heat_e.INTERACTION_CSV = heat_e.OUT_DIR / "Figure3e_interaction_test.csv"
    heat_e.INTERACTION_TXT = heat_e.OUT_DIR / "Figure3e_interaction_test.txt"
    heat_e.FIGURE_BASE = heat_e.OUT_DIR / "Figure3e_city_tier_distance_heatmap"
    heat_e.PANEL_LABEL = "e"
    heat_e.DISPLAY_BIN_ORDER = heat_e.DISPLAY_BIN_ORDER[:-1]
    heat_e.REFERENCE_HEAT_PALETTE = ["#FFF5F7", "#F7DDE3", "#EDB9C4", "#DD8899", "#C65D73", "#9F3F52"]
    city_heat = heat_e.load_city_level()
    tier_heat = heat_e.build_tier_level(city_heat)
    interaction_heat, text_heat = heat_e.run_interaction_test(city_heat)
    city_heat.to_csv(heat_e.CITY_LEVEL_CSV, index=False)
    tier_heat.to_csv(heat_e.TIER_LEVEL_CSV, index=False)
    interaction_heat.to_csv(heat_e.INTERACTION_CSV, index=False)
    heat_e.INTERACTION_TXT.write_text(text_heat, encoding="utf-8")
    heat_e.plot_heatmap(tier_heat, interaction_heat)


def run_joint_exposure(master: pd.DataFrame) -> None:
    figure_a = load_module("rerun_joint_exposure", ROOT / "make_population_weighted_joint_exposure.py")
    figure_a.INPUT_FILE = MASTER_CSV
    figure_a.OUTPUT_DIR = FIG4_DIR / "a" / "data"
    figure_a.FIGURE4A_DIR = FIG4_DIR / "a"
    figure_a.FIGURE4A_STEM = figure_a.FIGURE4A_DIR / "Figure4a_population_weighted_joint_exposure"
    figure_a.main()

    figure_b = load_module("rerun_compound_gap", ROOT / "make_figure_b_compound_exposure_dumbbell.py")
    figure_b.INPUT_FILE = MASTER_CSV
    figure_b.OUTPUT_DIR = FIG4_DIR / "b"
    figure_b.OUT_STEM = figure_b.OUTPUT_DIR / "Figure4b_compound_exposure_gap"
    figure_b.main()


def write_manifest() -> None:
    files = [path for path in PACKAGE.rglob("*") if path.is_file()]
    manifest = pd.DataFrame(
        {
            "relative_path": [path.relative_to(PACKAGE).as_posix() for path in files],
            "size_bytes": [path.stat().st_size for path in files],
            "extension": [path.suffix.lower() for path in files],
        }
    ).sort_values("relative_path")
    manifest.to_csv(PACKAGE / "file_manifest.csv", index=False)
    readme = [
        "# Figures 2-4 exact-geometry-deduplicated rerun",
        "",
        "All panels in this package use one common master table derived from the current spatial-unit database.",
        "UV records with exactly identical geometries and identical analysis attributes were collapsed to one canonical unit (minimum FID).",
        "RQ records contained no exact geometry duplicates.",
        "Original figure folders were not overwritten by this rerun package.",
        "",
        "## Structure",
        "",
        "- `00_master_data`: common deduplicated unit table and recomputed city-level table.",
        "- `01_figure2_greenness`: panels a-e and their plot-ready data.",
        "- `02_figure3_heat`: panels a-e and their plot-ready data.",
        "- `03_figure4_joint_exposure`: joint-exposure panels and source tables.",
        "- `04_audit`: duplicate and master-data audit tables.",
        "- `file_manifest.csv`: complete package inventory.",
    ]
    (PACKAGE / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    master, _ = build_master()
    build_city_table(master)
    run_weighting_panels(master)
    run_city_panels()
    run_distance_panels()
    run_joint_exposure(master)
    write_manifest()
    print(f"Completed rerun package: {PACKAGE}")


if __name__ == "__main__":
    main()
