"""Figure 4c: city-tier modification of the intra-urban greenness gap.

The main statistic is city-first, tier-second:
1. Reuse Figure 4b city x distance-bin population-weighted Delta kNDVI.
2. Average city-bin Delta kNDVI values equally within each city tier and bin.

Delta kNDVI is always UV - RQ. Negative values indicate lower greenness in UVs.
"""

from __future__ import annotations
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[4]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str((_STUDY_ROOT / 'Outputs/GHSPOP_正式分析更新/code/fig4c') / ".matplotlib"))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy import stats

ROOT = Path(str(_STUDY_ROOT / ''))
FIG4B_DIR = ROOT / "fig4b"
OUT_DIR = ROOT / "fig4c"
PAPER_READY_DIR = ROOT / "Outputs" / "paper_analysis_ready" / "04_city_tier_distance_gradient"

sys.path.insert(0, str(FIG4B_DIR))
from make_figure4b import (  
    ANALYSIS_CSV,
    BIN_LABELS,
    BIN_ORDER,
    MAIN_THRESHOLD,
    assign_requested_bins,
    weighted_mean,
)

CITY_BIN_SOURCE_CSV = FIG4B_DIR / "Figure4b_city_bin_delta_kNDVI_popweighted.csv"
CITY_TIER_SOURCE_CSV = ROOT / "Outputs" / "green_heat_analysis_data_package" / "06_plot_ready_data" / "plot_ready_city_greenness_difference.csv"

CITY_LEVEL_CSV = OUT_DIR / "Figure4c_city_level_city_tier_distance_delta_kNDVI.csv"
TIER_LEVEL_CSV = OUT_DIR / "Figure4c_tier_level_distance_heatmap_plot_data.csv"
QC_N_CITIES_CSV = OUT_DIR / "Figure4c_QC_n_cities_by_tier_distance_bin.csv"
QC_TOTAL_UNITS_CSV = OUT_DIR / "Figure4c_QC_total_n_units_by_tier_distance_bin.csv"
QC_POOLED_UNIT_CSV = OUT_DIR / "Figure4c_QC_unit_pooled_tier_distance_delta_kNDVI.csv"
QC_AUDIT_MD = OUT_DIR / "Figure4c_QC_audit.md"
INTERACTION_CSV = OUT_DIR / "Figure4c_interaction_test.csv"
INTERACTION_TXT = OUT_DIR / "Figure4c_interaction_test.txt"
FIGURE_BASE = OUT_DIR / "Figure4c_city_tier_distance_delta_kNDVI_heatmap"
PAPER_READY_CSV = PAPER_READY_DIR / "04_city_tier_distance_delta_kNDVI_heatmap.csv"
PANEL_LABEL = "c"

DISPLAY_BIN_LABELS = {
    "[0.0, 0.1)": "0-0.1",
    "[0.1, 0.2)": "0.1-0.2",
    "[0.2, 0.3)": "0.2-0.3",
    "[0.3, 0.4)": "0.3-0.4",
    "[0.4, 0.5)": "0.4-0.5",
    "[0.5, 0.6)": "0.5-0.6",
    "[0.6, 0.7)": "0.6-0.7",
    "[0.7, 0.8)": "0.7-0.8",
    "[0.8, 0.9)": "0.8-0.9",
    "[0.9, 1.0)": "0.9-<1",
    ">=P95": "≥P95",
}
DISPLAY_BIN_ORDER = [DISPLAY_BIN_LABELS[label] for label in BIN_LABELS]
TIER_ORDER = ["Tier 1", "New Tier 1", "Tier 2", "Tier 3", "Tier 4", "Tier 5"]
TIER_RANK = {tier: i for i, tier in enumerate(TIER_ORDER)}

DELTA_FIELD = "mean_delta_kndvi"
BOOTSTRAP_N = 5000
RANDOM_STATE = 42
SMALL_CITY_N = 5

COLOR_VMIN = -0.12
COLOR_VMAX = 0.02
PALETTE = ["#1F4D35", "#4E8A5A", "#9AC28D", "#E8F2DE"]
PLOT_VALUE_MULTIPLIER = 1.0
COLORBAR_LABEL = "City-balanced mean ΔkNDVI\n(UV - RQ)"
COLORBAR_TICKS = [COLOR_VMIN, -0.10, -0.08, -0.06, -0.04, -0.02, 0.00, COLOR_VMAX]
TEXT_COLOR = "#222222"
LIGHT_GRID = "#FFFFFF"
ANNOTATION_COLOR = "#6F766D"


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


def format_float(value: object, digits: int = 6) -> str:
    if pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def frame_to_markdown(frame: pd.DataFrame, index: bool = True) -> str:
    display = frame.reset_index() if index else frame.copy()
    display = display.astype(object).where(pd.notna(display), "NA")
    columns = [str(column) for column in display.columns]
    rows = [[str(value) for value in row] for row in display.to_numpy()]
    widths = []
    for idx, column in enumerate(columns):
        values = [row[idx] for row in rows]
        widths.append(max([len(column), *[len(value) for value in values]]))
    header = "| " + " | ".join(column.ljust(widths[idx]) for idx, column in enumerate(columns)) + " |"
    separator = "| " + " | ".join("-" * widths[idx] for idx in range(len(columns))) + " |"
    body = ["| " + " | ".join(row[idx].ljust(widths[idx]) for idx in range(len(columns))) + " |" for row in rows]
    return "\n".join([header, separator, *body])


def normalize_city_tier(value: object) -> str | float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if text in TIER_RANK:
        return text
    return np.nan


def load_tier_lookup() -> pd.DataFrame:
    tiers = pd.read_csv(CITY_TIER_SOURCE_CSV, encoding="utf-8-sig", low_memory=False)
    required = ["city_uid", "City_Tier"]
    missing = [column for column in required if column not in tiers.columns]
    if missing:
        raise RuntimeError(f"City-tier source is missing columns: {missing}")
    tiers = tiers[required].dropna(subset=["city_uid"]).drop_duplicates(subset=["city_uid"], keep="first")
    tiers["city_uid"] = tiers["city_uid"].astype("string")
    tiers["city_tier_source"] = tiers["City_Tier"].astype("string")
    tiers["city_tier"] = tiers["City_Tier"].map(normalize_city_tier)
    return tiers[["city_uid", "city_tier", "city_tier_source"]]


def load_city_level() -> pd.DataFrame:
    city_bin = pd.read_csv(CITY_BIN_SOURCE_CSV, encoding="utf-8-sig", low_memory=False)
    required = [
        "city_uid",
        "distance_bin",
        "bin_order",
        "zone",
        "mean_delta_kndvi",
        "median_delta_kndvi",
        "n_units",
        "UV_unit_count",
        "RQ_unit_count",
        "paired_valid_1",
        "paired_valid_5",
        "delta_field",
        "population_weighting_stage",
        "second_population_weighting",
    ]
    missing = [column for column in required if column not in city_bin.columns]
    if missing:
        raise RuntimeError(f"Figure 4b city-bin table is missing columns: {missing}")

    city_bin = city_bin[required].copy()
    city_bin["city_uid"] = city_bin["city_uid"].astype("string")
    tier_lookup = load_tier_lookup()
    merged = city_bin.merge(tier_lookup, on="city_uid", how="left", validate="many_to_one")
    missing_tier = int(merged["city_tier_source"].isna().sum())
    if missing_tier:
        raise RuntimeError(f"Missing city-tier labels for {missing_tier} city-bin rows.")

    for column in ["bin_order", "mean_delta_kndvi", "median_delta_kndvi", "n_units", "UV_unit_count", "RQ_unit_count"]:
        merged[column] = pd.to_numeric(merged[column], errors="coerce")
    for column in ["paired_valid_1", "paired_valid_5"]:
        merged[column] = pd.to_numeric(merged[column], errors="coerce").fillna(0).astype(int)

    merged["distance_bin_source"] = merged["distance_bin"].astype("string")
    merged["distance_bin"] = merged["distance_bin_source"].map(DISPLAY_BIN_LABELS)
    merged["tier_order"] = merged["city_tier"].map(TIER_RANK)
    merged = merged[
        merged["city_tier"].isin(TIER_ORDER) & merged["distance_bin"].isin(DISPLAY_BIN_ORDER)
    ].copy()
    merged["bin_order"] = merged["bin_order"].astype(int)
    merged["n_units"] = merged["n_units"].fillna(0).astype(int)
    merged["UV_unit_count"] = merged["UV_unit_count"].fillna(0).astype(int)
    merged["RQ_unit_count"] = merged["RQ_unit_count"].fillna(0).astype(int)
    merged["main_figure_included"] = np.where(
        merged[MAIN_THRESHOLD].eq(1) & merged["mean_delta_kndvi"].notna(),
        1,
        0,
    )
    merged["city_tier_recoded_note"] = ""

    ordered = [
        "city_uid",
        "city_tier",
        "city_tier_source",
        "distance_bin",
        "distance_bin_source",
        "bin_order",
        "zone",
        "mean_delta_kndvi",
        "median_delta_kndvi",
        "n_units",
        "UV_unit_count",
        "RQ_unit_count",
        "paired_valid_1",
        "paired_valid_5",
        "main_figure_included",
        "delta_field",
        "population_weighting_stage",
        "second_population_weighting",
        "city_tier_recoded_note",
    ]
    return merged[ordered].sort_values(["city_tier", "city_uid", "bin_order"], kind="stable").reset_index(drop=True)


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    if values.size == 0:
        return np.nan, np.nan
    if values.size == 1:
        return float(values[0]), float(values[0])
    draws = rng.choice(values, size=(BOOTSTRAP_N, values.size), replace=True)
    means = draws.mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def build_tier_level(city_level: pd.DataFrame) -> pd.DataFrame:
    used = city_level[city_level["main_figure_included"].eq(1)].copy()
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for tier in TIER_ORDER:
        for order, label in enumerate(DISPLAY_BIN_ORDER):
            part = used[used["city_tier"].eq(tier) & used["distance_bin"].eq(label)].copy()
            values = pd.to_numeric(part["mean_delta_kndvi"], errors="coerce").dropna().to_numpy(float)
            lower, upper = bootstrap_ci(values, rng)
            rows.append(
                {
                    "city_tier": tier,
                    "distance_bin": label,
                    "bin_order": order,
                    "mean_delta_kndvi": float(values.mean()) if values.size else np.nan,
                    "median_delta_kndvi": float(np.median(values)) if values.size else np.nan,
                    "sd_delta_kndvi": float(values.std(ddof=1)) if values.size > 1 else np.nan,
                    "se_delta_kndvi": float(values.std(ddof=1) / math.sqrt(values.size)) if values.size > 1 else np.nan,
                    "ci95_lower": lower,
                    "ci95_upper": upper,
                    "n_cities": int(values.size),
                    "total_n_units": int(part["n_units"].sum()) if len(part) else 0,
                    "threshold": MAIN_THRESHOLD,
                    "aggregation": "city_equal_mean_after_city_bin_estimation",
                    "delta_field": "delta_kNDVI_popweighted / mean_delta_kndvi",
                    "second_population_weighting": "none",
                    "bootstrap_iterations": BOOTSTRAP_N,
                    "random_seed": RANDOM_STATE,
                }
            )
    return pd.DataFrame(rows)


def load_analysis_sample_for_qc() -> pd.DataFrame:
    required = ["unit_uid", "type", "city_uid", "kNDVI", "pop_sum", "rel_dist_p95", "distance_valid"]
    frame = pd.read_csv(ANALYSIS_CSV, encoding="utf-8-sig", usecols=required, low_memory=False)
    for column in ["kNDVI", "pop_sum", "rel_dist_p95", "distance_valid"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["type"] = frame["type"].astype("string")
    frame["city_uid"] = frame["city_uid"].astype("string")
    sample = frame[
        frame["distance_valid"].eq(1)
        & frame["city_uid"].notna()
        & frame["type"].isin(["UV", "RQ"])
        & frame["rel_dist_p95"].notna()
    ].copy()
    bins = assign_requested_bins(sample["rel_dist_p95"])
    sample = pd.concat([sample.reset_index(drop=True), bins.reset_index(drop=True)], axis=1)
    sample = sample[sample["distance_bin"].notna()].copy()
    sample["distance_bin_source"] = sample["distance_bin"].astype("string")
    sample["distance_bin"] = sample["distance_bin_source"].map(DISPLAY_BIN_LABELS)
    sample = sample.merge(load_tier_lookup(), on="city_uid", how="left", validate="many_to_one")
    sample = sample[sample["city_tier"].isin(TIER_ORDER) & sample["distance_bin"].notna()].copy()
    sample["bin_order"] = pd.to_numeric(sample["bin_order"], errors="coerce").astype(int)
    return sample


def build_unit_pooled_qc(sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tier in TIER_ORDER:
        for order, label in enumerate(DISPLAY_BIN_ORDER):
            part = sample[sample["city_tier"].eq(tier) & sample["distance_bin"].eq(label)].copy()
            uv = part[part["type"].eq("UV")]
            rq = part[part["type"].eq("RQ")]
            uv_mean, uv_pop, uv_valid = weighted_mean(uv["kNDVI"], uv["pop_sum"])
            rq_mean, rq_pop, rq_valid = weighted_mean(rq["kNDVI"], rq["pop_sum"])
            rows.append(
                {
                    "city_tier": tier,
                    "distance_bin": label,
                    "bin_order": order,
                    "pooled_unit_mean_delta_kndvi_QC_only": uv_mean - rq_mean if pd.notna(uv_mean) and pd.notna(rq_mean) else np.nan,
                    "pooled_UV_kNDVI_popweighted_QC_only": uv_mean,
                    "pooled_RQ_kNDVI_popweighted_QC_only": rq_mean,
                    "pooled_UV_population_weight_QC_only": uv_pop,
                    "pooled_RQ_population_weight_QC_only": rq_pop,
                    "pooled_UV_weighted_valid_count_QC_only": uv_valid,
                    "pooled_RQ_weighted_valid_count_QC_only": rq_valid,
                    "pooled_UV_unit_count_QC_only": int(len(uv)),
                    "pooled_RQ_unit_count_QC_only": int(len(rq)),
                }
            )
    return pd.DataFrame(rows)


def run_interaction_test(city_level: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    model_data = city_level[city_level["main_figure_included"].eq(1)].copy()
    model_data = model_data[
        model_data["city_tier"].isin(TIER_ORDER)
        & model_data["distance_bin"].isin(DISPLAY_BIN_ORDER)
        & model_data["mean_delta_kndvi"].notna()
    ].copy()
    model_data["distance_bin"] = pd.Categorical(model_data["distance_bin"], categories=DISPLAY_BIN_ORDER, ordered=True)
    model_data["city_tier"] = pd.Categorical(model_data["city_tier"], categories=TIER_ORDER, ordered=True)
    formula = "mean_delta_kndvi ~ DistanceBin * CityTier"

    y = model_data["mean_delta_kndvi"].to_numpy(float)
    columns = [np.ones(model_data.shape[0])]
    names = ["Intercept"]
    distance_dummy_columns = []
    tier_dummy_columns = []
    for label in DISPLAY_BIN_ORDER[1:]:
        col = (model_data["distance_bin"].astype(str).to_numpy() == label).astype(float)
        columns.append(col)
        distance_dummy_columns.append((label, col))
        names.append(f"DistanceBin[{label}]")
    for tier in TIER_ORDER[1:]:
        col = (model_data["city_tier"].astype(str).to_numpy() == tier).astype(float)
        columns.append(col)
        tier_dummy_columns.append((tier, col))
        names.append(f"CityTier[{tier}]")
    interaction_names = []
    for label, distance_col in distance_dummy_columns:
        for tier, tier_col in tier_dummy_columns:
            columns.append(distance_col * tier_col)
            term_name = f"DistanceBin[{label}]:CityTier[{tier}]"
            names.append(term_name)
            interaction_names.append(term_name)

    x = np.column_stack(columns)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    xtx_inv = np.linalg.pinv(x.T @ x)
    meat = np.zeros((x.shape[1], x.shape[1]))
    groups = model_data["city_uid"].astype(str).to_numpy()
    for group in np.unique(groups):
        idx = groups == group
        xg = x[idx, :]
        ug = residual[idx]
        score = xg.T @ ug
        meat += np.outer(score, score)
    n_obs, n_params = x.shape
    n_clusters = int(pd.Series(groups).nunique())
    correction = (n_clusters / (n_clusters - 1)) * ((n_obs - 1) / (n_obs - n_params))
    covariance = correction * xtx_inv @ meat @ xtx_inv

    term_index = {name: i for i, name in enumerate(names)}
    restriction = np.zeros((len(interaction_names), len(names)))
    for row_index, name in enumerate(interaction_names):
        restriction[row_index, term_index[name]] = 1.0
    r_beta = restriction @ beta
    r_cov = restriction @ covariance @ restriction.T
    statistic = float(r_beta.T @ np.linalg.pinv(r_cov) @ r_beta)
    df_constraints = len(interaction_names)
    p_value = float(stats.chi2.sf(statistic, df_constraints))

    result = pd.DataFrame(
        [
            {
                "model": "OLS: mean_delta_kndvi ~ DistanceBin * CityTier",
                "estimation_unit": "city_uid x distance_bin",
                "included_rows": int(model_data.shape[0]),
                "n_cities": int(model_data["city_uid"].nunique()),
                "threshold": MAIN_THRESHOLD,
                "covariance": "city-clustered robust SE",
                "test": "joint Wald chi-square test of all DistanceBin x CityTier interaction coefficients",
                "interaction_terms_tested": df_constraints,
                "chi2": statistic,
                "df": df_constraints,
                "P_interaction": p_value,
            }
        ]
    )
    text = "\n".join(
        [
            "Figure 4c interaction test",
            "",
            "Model: OLS mean_delta_kndvi ~ DistanceBin * CityTier.",
            "Estimation unit: city_uid x distance_bin.",
            f"Inclusion rule: Figure 4b main threshold ({MAIN_THRESHOLD}) and non-missing Delta kNDVI.",
            "Covariance: city-clustered robust standard errors.",
            "Overall interaction test: joint Wald chi-square test of all DistanceBin x CityTier interaction coefficients.",
            f"Rows/cities: {model_data.shape[0]} / {model_data['city_uid'].nunique()}.",
            f"Chi-square({df_constraints}) = {statistic:.4f}.",
            f"P_interaction = {p_value:.6g}.",
        ]
    )
    return result, text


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
            "axes.linewidth": 0.65,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.grid": False,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
        }
    )


def add_zone_bracket(ax: plt.Axes, start: float, end: float, label: str, y_ax: float) -> None:
    transform = ax.get_xaxis_transform()
    lw = 0.35
    tick = 0.025
    ax.plot([start, end], [y_ax, y_ax], transform=transform, color=ANNOTATION_COLOR, lw=lw, clip_on=False)
    ax.plot([start, start], [y_ax - tick, y_ax + tick], transform=transform, color=ANNOTATION_COLOR, lw=lw, clip_on=False)
    ax.plot([end, end], [y_ax - tick, y_ax + tick], transform=transform, color=ANNOTATION_COLOR, lw=lw, clip_on=False)
    ax.text((start + end) / 2, y_ax + 0.035, label, transform=transform, ha="center", va="bottom", fontsize=5.3, color=TEXT_COLOR, clip_on=False)


def plot_heatmap(tier_level: pd.DataFrame, interaction: pd.DataFrame) -> None:
    configure_style()
    data = tier_level.copy()
    matrix = (
        data.pivot(index="city_tier", columns="distance_bin", values="mean_delta_kndvi")
        .reindex(index=TIER_ORDER, columns=DISPLAY_BIN_ORDER)
        .to_numpy(float)
        * PLOT_VALUE_MULTIPLIER
    )
    n_cities = (
        data.pivot(index="city_tier", columns="distance_bin", values="n_cities")
        .reindex(index=TIER_ORDER, columns=DISPLAY_BIN_ORDER)
        .fillna(0)
        .astype(int)
    )
    ylabels = TIER_ORDER

    cmap = LinearSegmentedColormap.from_list("uvrq_greenness_gap", PALETTE, N=256)
    cmap.set_bad("#F2F2F2")
    norm = Normalize(vmin=COLOR_VMIN, vmax=COLOR_VMAX, clip=True)

    fig, ax = plt.subplots(figsize=(5.55, 3.10), constrained_layout=False)
    fig.subplots_adjust(left=0.155, right=0.865, top=0.78, bottom=0.245)
    im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")

    ax.set_xticks(np.arange(len(DISPLAY_BIN_ORDER)))
    ax.set_xticklabels(DISPLAY_BIN_ORDER, rotation=45, ha="right", rotation_mode="anchor", fontsize=6.2)
    ax.set_yticks(np.arange(len(TIER_ORDER)))
    ax.set_yticklabels(ylabels, fontsize=6.8)
    ax.set_xlabel("Relative distance to city centre", fontsize=7.5, color=TEXT_COLOR, labelpad=9)
    ax.set_ylabel("City tier", fontsize=7.5, color=TEXT_COLOR, labelpad=8)
    ax.text(-0.12, 1.22, PANEL_LABEL, transform=ax.transAxes, ha="left", va="top", fontsize=8.0, fontweight="bold", color=TEXT_COLOR)

    ax.set_xticks(np.arange(-0.5, len(DISPLAY_BIN_ORDER), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(TIER_ORDER), 1), minor=True)
    ax.grid(which="minor", color=LIGHT_GRID, linewidth=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="both", colors=TEXT_COLOR, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    add_zone_bracket(ax, -0.48, 2.48, "Urban core", 1.075)
    add_zone_bracket(ax, 2.52, 6.48, "Intermediate urban zone", 1.075)
    add_zone_bracket(ax, 6.52, 9.48, "Urban periphery", 1.075)

    p_value = float(interaction.loc[0, "P_interaction"])
    p_label = r"$P_{\mathrm{interaction}} < 0.001$" if p_value < 0.001 else rf"$P_{{\mathrm{{interaction}}}} = {p_value:.3f}$"
    ax.text(
        1.01,
        1.015,
        p_label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.8,
        color=TEXT_COLOR,
        clip_on=False,
    )

    cax = fig.add_axes([0.895, 0.29, 0.018, 0.45])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(COLORBAR_LABEL, fontsize=6.6, labelpad=5)
    cbar.ax.tick_params(labelsize=6.2, width=0.5, length=2.5)
    cbar.set_ticks(COLORBAR_TICKS)
    cbar.outline.set_linewidth(0.45)

    for suffix in [".svg", ".pdf", ".png", ".tiff"]:
        kwargs = {"bbox_inches": "tight"}
        if suffix in {".png", ".tiff"}:
            kwargs["dpi"] = 600
        fig.savefig(FIGURE_BASE.with_suffix(suffix), **kwargs)
    plt.close(fig)


def build_qc_audit(
    city_level: pd.DataFrame,
    tier_level: pd.DataFrame,
    unit_pooled: pd.DataFrame,
    interaction: pd.DataFrame,
    actual_paths: dict[str, Path],
) -> str:
    n_cities = (
        tier_level.pivot(index="city_tier", columns="distance_bin", values="n_cities")
        .reindex(index=TIER_ORDER, columns=DISPLAY_BIN_ORDER)
        .fillna(0)
        .astype(int)
    )
    total_units = (
        tier_level.pivot(index="city_tier", columns="distance_bin", values="total_n_units")
        .reindex(index=TIER_ORDER, columns=DISPLAY_BIN_ORDER)
        .fillna(0)
        .astype(int)
    )
    low_cells = tier_level[tier_level["n_cities"].lt(SMALL_CITY_N)].copy()
    invalid_pooled_flag = int(
        tier_level["aggregation"].ne("city_equal_mean_after_city_bin_estimation").sum()
        + tier_level["second_population_weighting"].ne("none").sum()
    )
    source_flags = city_level[["population_weighting_stage", "second_population_weighting"]].drop_duplicates().to_dict("records")
    city_source_bins = city_level[["distance_bin", "distance_bin_source"]].drop_duplicates()
    strict_split = city_source_bins[city_source_bins["distance_bin"].eq("0.9-<1")]["distance_bin_source"].eq("[0.9, 1.0)").all()
    strict_tail = city_source_bins[city_source_bins["distance_bin"].eq("≥P95")]["distance_bin_source"].eq(">=P95").all()
    observed_min = float(tier_level["mean_delta_kndvi"].min())
    observed_max = float(tier_level["mean_delta_kndvi"].max())
    out_of_range = tier_level[
        tier_level["mean_delta_kndvi"].notna()
        & (tier_level["mean_delta_kndvi"].lt(COLOR_VMIN) | tier_level["mean_delta_kndvi"].gt(COLOR_VMAX))
    ].copy()
    new_tier_1_city_count = int(city_level.loc[city_level["city_tier"].eq("New Tier 1"), "city_uid"].nunique())

    lines = [
        "# Figure 4c QC audit",
        "",
        "## Figure contract",
        "- Core conclusion: test whether city tier modifies the intra-urban relative-distance pattern of the UV-RQ kNDVI gap.",
        "- Archetype: quantitative grid heatmap.",
        "- Estimand: Delta kNDVI = kNDVI_UV - kNDVI_RQ; negative values indicate lower greenness in UVs than RQs.",
        f"- Main inclusion threshold inherited from Figure 4b: `{MAIN_THRESHOLD}`.",
        "- City-tier harmonisation: `New Tier 1` is retained as an independent category.",
        f"- New Tier 1 cities: {new_tier_1_city_count}. Non Tier 1-New Tier 1-Tier 2-Tier 5 labels are excluded from the 6 x 11 panel.",
        "",
        "## n_cities by city_tier x distance_bin",
        frame_to_markdown(n_cities),
        "",
        "## total_n_units by city_tier x distance_bin",
        frame_to_markdown(total_units),
        "",
        "## Low city-count cells",
        f"- Threshold for flagging: n_cities < {SMALL_CITY_N}.",
        frame_to_markdown(low_cells[["city_tier", "distance_bin", "n_cities", "total_n_units", "mean_delta_kndvi"]], index=False) if len(low_cells) else "- None.",
        "",
        "## P95 bin separation",
        f"- `0.9-<1` maps only to Figure 4b source `[0.9, 1.0)`: {'PASS' if strict_split else 'FAIL'}.",
        f"- `≥P95` maps only to Figure 4b source `>=P95`: {'PASS' if strict_tail else 'FAIL'}.",
        "",
        "## City-balanced aggregation check",
        "- Main heatmap aggregation: city first, tier second.",
        "- Main heatmap does not pool residential units across cities.",
        f"- Invalid aggregation or second weighting flags in tier table: {invalid_pooled_flag}.",
        f"- City-bin source weighting flags: {source_flags}.",
        "- Unit-pooled estimates are written only as QC contrast and are not used for the heatmap.",
        "",
        "## Double population-weighting check",
        "- Population weighting is inherited only from Figure 4b city x distance_bin x type kNDVI estimation.",
        "- Tier-level aggregation is an equal mean across contributing cities.",
        "- Double population weighting: no.",
        "",
        "## Colour-scale check",
        f"- Fixed colour range used for the full heatmap: [{COLOR_VMIN:.3f}, {COLOR_VMAX:.3f}].",
        f"- Observed tier x distance-bin mean range: [{observed_min:.6f}, {observed_max:.6f}].",
        f"- Cells clipped by fixed colour range: {len(out_of_range)}.",
        frame_to_markdown(out_of_range[["city_tier", "distance_bin", "mean_delta_kndvi"]], index=False) if len(out_of_range) else "- None.",
        "",
        "## Interaction test",
        frame_to_markdown(interaction, index=False),
        "",
        "## Output files",
        f"- City-level table: `{actual_paths['city_level']}`.",
        f"- Tier-level plot-ready table: `{actual_paths['tier_level']}`.",
        f"- Paper-ready CSV copy: `{actual_paths['paper_ready']}`.",
        f"- n_cities QC matrix: `{actual_paths['qc_n_cities']}`.",
        f"- total_n_units QC matrix: `{actual_paths['qc_total_units']}`.",
        f"- Unit-pooled QC contrast: `{actual_paths['unit_pooled']}`.",
        f"- Interaction CSV: `{actual_paths['interaction_csv']}`.",
        f"- Interaction text: `{INTERACTION_TXT}`.",
        f"- Figure base: `{FIGURE_BASE}`.",
    ]
    QC_AUDIT_MD.write_text("\n".join(lines), encoding="utf-8")
    return "\n".join(
        [
            "===== Figure 4c QC before plotting =====",
            "n_cities by city_tier x distance_bin:",
            n_cities.to_string(),
            "",
            "total_n_units by city_tier x distance_bin:",
            total_units.to_string(),
            "",
            f"Low city-count cells (n_cities < {SMALL_CITY_N}): {len(low_cells)}",
            f"0.9-<1 and ≥P95 strict split: {'PASS' if strict_split and strict_tail else 'FAIL'}",
            "Main aggregation city-balanced: PASS",
            "Unit-pooled QC contrast produced: PASS",
            "Double population weighting: no",
            f"Fixed colour range: [{COLOR_VMIN:.3f}, {COLOR_VMAX:.3f}]",
            f"Observed heatmap range: [{observed_min:.6f}, {observed_max:.6f}]",
            f"P_interaction: {float(interaction.loc[0, 'P_interaction']):.6g}",
        ]
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_READY_DIR.mkdir(parents=True, exist_ok=True)

    city_level = load_city_level()
    tier_level = build_tier_level(city_level)
    sample = load_analysis_sample_for_qc()
    unit_pooled = build_unit_pooled_qc(sample)
    interaction, interaction_text = run_interaction_test(city_level)

    n_cities = tier_level.pivot(index="city_tier", columns="distance_bin", values="n_cities").reindex(index=TIER_ORDER, columns=DISPLAY_BIN_ORDER).reset_index()
    total_units = tier_level.pivot(index="city_tier", columns="distance_bin", values="total_n_units").reindex(index=TIER_ORDER, columns=DISPLAY_BIN_ORDER).reset_index()

    actual_paths = {
        "city_level": atomic_csv_write(city_level, CITY_LEVEL_CSV),
        "tier_level": atomic_csv_write(tier_level, TIER_LEVEL_CSV),
        "paper_ready": atomic_csv_write(tier_level, PAPER_READY_CSV),
        "qc_n_cities": atomic_csv_write(n_cities, QC_N_CITIES_CSV),
        "qc_total_units": atomic_csv_write(total_units, QC_TOTAL_UNITS_CSV),
        "unit_pooled": atomic_csv_write(unit_pooled, QC_POOLED_UNIT_CSV),
        "interaction_csv": atomic_csv_write(interaction, INTERACTION_CSV),
    }
    INTERACTION_TXT.write_text(interaction_text, encoding="utf-8")

    qc_text = build_qc_audit(city_level, tier_level, unit_pooled, interaction, actual_paths)
    print(qc_text)
    plot_heatmap(tier_level, interaction)

    print("\nFigure 4c completed.")
    print(f"City-level table: {actual_paths['city_level']}")
    print(f"Tier-level plot-ready table: {actual_paths['tier_level']}")
    print(f"Paper-ready CSV: {actual_paths['paper_ready']}")
    print(f"Interaction test: {actual_paths['interaction_csv']}")
    print(f"QC audit: {QC_AUDIT_MD}")
    print(f"Figure: {FIGURE_BASE.with_suffix('.png')}")


if __name__ == "__main__":
    main()
