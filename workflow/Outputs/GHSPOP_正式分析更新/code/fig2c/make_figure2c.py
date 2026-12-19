from __future__ import annotations
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[4]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = (_STUDY_ROOT / 'Outputs/GHSPOP_正式分析更新/code')
OUT_DIR = (_STUDY_ROOT / 'Outputs/GHSPOP_正式分析更新/code/fig2c')
MPL_CONFIG_DIR = OUT_DIR / ".matplotlib"
MPL_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm


DEFAULT_SOURCE = (
    ROOT
    / "Outputs"
    / "city_distance_workflow"
    / "49_city_level_environmental_difference.csv"
)

FIELD_CANDIDATES = {
    "city": ["city_name_std", "city_label", "city", "City", "city_name", "城市"],
    "city_uid": ["city_uid", "city_id", "City_ID", "FID"],
    "tier": ["City_Tier", "city_tier", "tier", "Tier", "城市等级"],
    "region": [
        "p_region4_display",
        "macro_region",
        "macroregion",
        "region4",
        "p_region4",
        "Region",
        "region",
        "城市区位",
    ],
}

TIER_ORDER = ["Tier 1", "New Tier 1", "Tier 2", "Tier 3", "Tier 4", "Tier 5"]
TIER_LABELS = ["Tier 1", "New\nTier 1", "Tier 2", "Tier 3", "Tier 4", "Tier 5"]
REGION_ORDER = ["East", "Central", "West", "Northeast"]

UV_PINK = "#E9A7C4"
UV_PINK_DARK = "#C85C94"
RQ_BLUE = "#8FB6D2"
RQ_BLUE_LIGHT = "#E6F0F5"
ZERO_NEUTRAL = "#FBFAF8"
NA_COLOR = "#E3E3E3"
TEXT_MUTED = "#8A8A8A"
MINUS_SIGN = "\N{MINUS SIGN}"
DEGREE_SIGN = "\N{DEGREE SIGN}"
HMT_PATTERN = re.compile(
    r"hong\s*kong|hongkong|macao|macau|taiwan|香港|澳门|澳門|台湾|台灣|港澳台",
    flags=re.IGNORECASE,
)

METRIC_SPECS = {
    "kNDVI": {
        "delta": [
            "delta_kNDVI_popweighted",
            "delta_kNDVI",
            "delta_kndvi",
            "kNDVI_delta",
            "kndvi_delta",
            "UV_minus_RQ_kNDVI",
        ],
        "uv": [
            "kNDVI_UV_popweighted",
            "kNDVI_UV",
            "kndvi_uv",
            "UV_kNDVI",
            "mean_UV_kNDVI",
            "kNDVI_UV_mean",
        ],
        "rq": [
            "kNDVI_RQ_popweighted",
            "kNDVI_RQ",
            "kndvi_rq",
            "RQ_kNDVI",
            "mean_RQ_kNDVI",
            "kNDVI_RQ_mean",
        ],
        "valid": ["kNDVI_paired_valid_5", "paired_valid_5", "kndvi_paired_valid_5"],
        "delta_name": "delta_kNDVI",
        "value_column": "delta_kNDVI_RQ_minus_UV",
        "mean_column": "mean_delta_kNDVI",
        "quantity_label": "kNDVI",
        "formula_label": f"RQ {MINUS_SIGN} UV",
        "source_formula_label": f"UV {MINUS_SIGN} RQ",
        "source_multiplier": -1.0,
        "colorbar_label": rf"$\Delta$kNDVI (RQ {MINUS_SIGN} UV)",
        "report_title": "Figure 2c city tier x macro-region heatmap report",
        "core_message": "Population-weighted greenness deficits vary jointly across urban hierarchy and macro-region.",
        "default_output_prefix": "Figure2c_city_tier_region_greenness_deficit_heatmap",
        "uv_side": "positive",
    },
    "LST_avg": {
        "delta": [
            "delta_LST_avg_popweighted",
            "delta_LST_avg",
            "delta_lst_avg",
            "LST_avg_delta",
            "UV_minus_RQ_LST_avg",
        ],
        "uv": [
            "LST_avg_UV_popweighted",
            "LST_avg_UV",
            "lst_avg_uv",
            "UV_LST_avg",
            "mean_UV_LST",
            "LST_avg_UV_mean",
        ],
        "rq": [
            "LST_avg_RQ_popweighted",
            "LST_avg_RQ",
            "lst_avg_rq",
            "RQ_LST_avg",
            "mean_RQ_LST",
            "LST_avg_RQ_mean",
        ],
        "valid": ["LST_avg_paired_valid_5", "paired_valid_5", "lst_avg_paired_valid_5"],
        "delta_name": "delta_LST_avg",
        "value_column": "delta_LST_avg_popweighted",
        "mean_column": "mean_delta_LST_avg",
        "quantity_label": f"LST_avg ({DEGREE_SIGN}C)",
        "formula_label": f"UV {MINUS_SIGN} RQ",
        "source_formula_label": f"UV {MINUS_SIGN} RQ",
        "source_multiplier": 1.0,
        "colorbar_label": rf"$\Delta$LST ({DEGREE_SIGN}C, UV {MINUS_SIGN} RQ)",
        "report_title": "LST_avg city tier x macro-region heatmap report",
        "core_message": "Population-weighted heat excess varies jointly across urban hierarchy and macro-region.",
        "default_output_prefix": "Figure2c_city_tier_region_LST_avg_heat_excess_heatmap",
        "uv_side": "positive",
    },
}

REGION_ALIASES = {
    "east": "East",
    "eastern": "East",
    "easternchina": "East",
    "huadong": "East",
    "华东": "East",
    "东部": "East",
    "central": "Central",
    "centralchina": "Central",
    "huazhong": "Central",
    "中部": "Central",
    "west": "West",
    "western": "West",
    "westernchina": "West",
    "xibu": "West",
    "西部": "West",
    "northeast": "Northeast",
    "northeastern": "Northeast",
    "northeasternchina": "Northeast",
    "dongbei": "Northeast",
    "东北": "Northeast",
}


def find_field(columns: list[str], candidates: list[str], required: bool = True) -> str | None:
    exact = {col.lower(): col for col in columns}
    for candidate in candidates:
        if candidate.lower() in exact:
            return exact[candidate.lower()]

    normalized = {re.sub(r"[^a-z0-9]+", "", col.lower()): col for col in columns}
    for candidate in candidates:
        key = re.sub(r"[^a-z0-9]+", "", candidate.lower())
        if key in normalized:
            return normalized[key]

    if required:
        raise KeyError(f"Could not identify any of these fields: {candidates}")
    return None


def normalize_tier(value: object) -> str:
    raw = str(value).strip()
    compact = re.sub(r"[\s_\-]+", " ", raw.lower()).strip()
    if "new" in compact and "1" in compact:
        return "New Tier 1"
    match = re.search(r"([1-5])", compact)
    if match:
        return f"Tier {match.group(1)}"
    raise ValueError(f"Unrecognized city tier value: {raw!r}")


def normalize_region(value: object) -> str:
    raw = str(value).strip()
    compact = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", raw.lower())
    if compact in REGION_ALIASES:
        return REGION_ALIASES[compact]
    for key, region in REGION_ALIASES.items():
        if key and key in compact:
            return region
    return raw


def is_hong_kong_macao_taiwan(values: pd.Series) -> bool:
    for value in values:
        if pd.isna(value):
            continue
        raw = str(value)
        compact = re.sub(r"[\s_\-]+", "", raw)
        if HMT_PATTERN.search(raw) or HMT_PATTERN.search(compact):
            return True
    return False


def load_city_data(source: Path, metric_spec: dict[str, object]) -> tuple[pd.DataFrame, dict[str, str]]:
    df = pd.read_csv(source)
    columns = df.columns.tolist()

    field_map: dict[str, str] = {
        "city": find_field(columns, FIELD_CANDIDATES["city"]) or "",
        "city_uid": find_field(columns, FIELD_CANDIDATES["city_uid"], required=False) or "",
        "city_tier": find_field(columns, FIELD_CANDIDATES["tier"]) or "",
        "region": find_field(columns, FIELD_CANDIDATES["region"]) or "",
    }
    valid_field = find_field(columns, metric_spec["valid"], required=False)
    if valid_field:
        field_map["main_analysis_filter"] = valid_field

    delta_field = find_field(columns, metric_spec["delta"], required=False)
    uv_field = find_field(columns, metric_spec["uv"], required=False)
    rq_field = find_field(columns, metric_spec["rq"], required=False)
    value_column = str(metric_spec["value_column"])
    source_multiplier = float(metric_spec["source_multiplier"])
    formula_label = str(metric_spec["formula_label"])
    source_formula_label = str(metric_spec["source_formula_label"])

    if delta_field:
        source_delta = pd.to_numeric(df[delta_field], errors="coerce")
        delta = source_delta * source_multiplier
        field_map[value_column] = delta_field
        if source_multiplier == 1.0:
            delta_definition = f"{delta_field} ({source_formula_label})"
        else:
            delta_definition = (
                f"{source_multiplier:g} x {delta_field} "
                f"({source_formula_label}) = {formula_label}"
            )
    elif uv_field and rq_field:
        uv_values = pd.to_numeric(df[uv_field], errors="coerce")
        rq_values = pd.to_numeric(df[rq_field], errors="coerce")
        if source_multiplier == 1.0:
            delta = uv_values - rq_values
        else:
            delta = rq_values - uv_values
        field_map[f"{value_column}_UV"] = uv_field
        field_map[f"{value_column}_RQ"] = rq_field
        delta_definition = f"{formula_label} from {uv_field} and {rq_field}"
    else:
        raise KeyError(
            f"Could not identify population-weighted {metric_spec['delta_name']} or both UV/RQ fields."
        )

    plot = pd.DataFrame(
        {
            "city_uid": df[field_map["city_uid"]] if field_map["city_uid"] else np.arange(len(df)),
            "city": df[field_map["city"]],
            "city_tier_raw": df[field_map["city_tier"]],
            "region_raw": df[field_map["region"]],
            value_column: delta,
        }
    )

    hmt_columns = ["city_uid", "city", "city_tier_raw", "region_raw"]
    hmt_mask = plot[hmt_columns].apply(is_hong_kong_macao_taiwan, axis=1)
    excluded_hmt_source_rows = int(hmt_mask.sum())
    plot = plot.loc[~hmt_mask].copy()

    plot["city_tier"] = plot["city_tier_raw"].map(normalize_tier)
    plot["region"] = plot["region_raw"].map(normalize_region)

    if valid_field:
        plot["main_analysis_filter"] = pd.to_numeric(df[valid_field], errors="coerce").eq(1)
    else:
        plot["main_analysis_filter"] = True

    plot["delta_definition"] = delta_definition
    plot["source_rows_before_filter"] = len(df)
    plot["excluded_hmt_source_rows"] = excluded_hmt_source_rows
    plot["requested_region"] = plot["region"].isin(REGION_ORDER)
    plot = plot.loc[
        plot["main_analysis_filter"]
        & plot[value_column].notna()
        & plot["requested_region"]
    ].copy()
    plot["city_tier"] = pd.Categorical(plot["city_tier"], categories=TIER_ORDER, ordered=True)
    plot["region"] = pd.Categorical(plot["region"], categories=REGION_ORDER, ordered=True)
    return plot.sort_values(["region", "city_tier", "city"]).reset_index(drop=True), field_map


def summarize_cells(plot: pd.DataFrame, metric_spec: dict[str, object]) -> pd.DataFrame:
    value_column = str(metric_spec["value_column"])
    mean_column = str(metric_spec["mean_column"])
    grouped = (
        plot.groupby(["region", "city_tier"], observed=False)[value_column]
        .agg(**{mean_column: "mean", "n_cities": "size"})
        .reset_index()
    )
    full_index = pd.MultiIndex.from_product(
        [REGION_ORDER, TIER_ORDER], names=["region", "city_tier"]
    )
    summary = (
        grouped.set_index(["region", "city_tier"])
        .reindex(full_index)
        .reset_index()
    )
    summary["n_cities"] = summary["n_cities"].fillna(0).astype(int)
    return summary


def draw_heatmap(summary: pd.DataFrame, metric_spec: dict[str, object], fig_base: Path) -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.0,
            "ytick.major.size": 2.0,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )

    matrix = (
        summary.pivot(index="region", columns="city_tier", values=str(metric_spec["mean_column"]))
        .reindex(index=REGION_ORDER, columns=TIER_ORDER)
        .to_numpy(dtype=float)
    )
    counts = (
        summary.pivot(index="region", columns="city_tier", values="n_cities")
        .reindex(index=REGION_ORDER, columns=TIER_ORDER)
        .to_numpy(dtype=int)
    )

    max_abs = float(np.nanmax(np.abs(matrix)))
    max_abs = max(max_abs, 0.001)
    colors = [
        UV_PINK_DARK,
        UV_PINK,
        "#F2D7E3",
        ZERO_NEUTRAL,
        RQ_BLUE_LIGHT,
        RQ_BLUE,
    ]
    if metric_spec["uv_side"] == "positive":
        colors = [
            RQ_BLUE,
            RQ_BLUE_LIGHT,
            ZERO_NEUTRAL,
            "#F2D7E3",
            UV_PINK,
            UV_PINK_DARK,
        ]
    cmap = LinearSegmentedColormap.from_list(
        "uv_rq_diverging",
        colors,
        N=256,
    )
    cmap.set_bad(NA_COLOR)
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)

    fig, ax = plt.subplots(figsize=(3.35, 2.08), dpi=600)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    masked = np.ma.masked_invalid(matrix)
    image = ax.imshow(masked, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(np.arange(len(TIER_ORDER)))
    ax.set_xticklabels(TIER_LABELS)
    ax.set_yticks(np.arange(len(REGION_ORDER)))
    ax.set_yticklabels(REGION_ORDER)
    ax.set_xlabel("City tier", labelpad=5)
    ax.set_ylabel("Region", labelpad=5)

    ax.set_xticks(np.arange(-0.5, len(TIER_ORDER), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(REGION_ORDER), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.55)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="both", colors="#555555", pad=2)

    for spine in ax.spines.values():
        spine.set_visible(False)

    for y in range(len(REGION_ORDER)):
        for x in range(len(TIER_ORDER)):
            value = matrix[y, x]
            n = counts[y, x]
            if np.isnan(value) or n == 0:
                ax.text(
                    x,
                    y,
                    "NA",
                    ha="center",
                    va="center",
                    fontsize=5.6,
                    color=TEXT_MUTED,
                )
                continue

    cbar = fig.colorbar(image, ax=ax, fraction=0.028, pad=0.045, aspect=28)
    cbar.set_label(str(metric_spec["colorbar_label"]), labelpad=7, fontsize=6.2)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=5.8, width=0.4, length=1.8, colors="#555555", pad=1.5)

    ax.text(
        -0.18,
        1.06,
        "c",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.2,
        fontweight="bold",
        color="black",
    )

    fig.savefig(f"{fig_base}.png", dpi=600, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(f"{fig_base}.pdf", bbox_inches="tight", pad_inches=0.025)
    fig.savefig(f"{fig_base}.svg", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def write_report(
    source: Path,
    plot: pd.DataFrame,
    summary: pd.DataFrame,
    metric_spec: dict[str, object],
    field_map: dict[str, str],
    report_file: Path,
) -> None:
    before = int(plot["source_rows_before_filter"].iloc[0]) if len(plot) else 0
    excluded_hmt = int(plot["excluded_hmt_source_rows"].iloc[0]) if len(plot) else 0
    included = int(len(plot))
    delta_definition = str(plot["delta_definition"].iloc[0]) if len(plot) else "not available"
    field_rows = "\n".join(f"- `{key}`: `{value}`" for key, value in field_map.items() if value)
    value_column = str(metric_spec["value_column"])
    mean_column = str(metric_spec["mean_column"])
    delta_name = str(metric_spec["delta_name"])
    quantity_label = str(metric_spec["quantity_label"])
    formula_label = str(metric_spec["formula_label"])

    cell_rows = "\n".join(
        (
            f"| {row.region} | {row.city_tier} | "
            f"{'NA' if pd.isna(getattr(row, mean_column)) else f'{getattr(row, mean_column):.6f}'} | "
            f"{int(row.n_cities)} |"
        )
        for row in summary.itertuples(index=False)
    )

    text = f"""# {metric_spec['report_title']}

## Data file read

- `{source.relative_to(ROOT).as_posix()}`

## Fields used

{field_rows}

## Statistical definition

- Analysis unit: one city is one observation.
- City-level value: population-weighted `{delta_name} = {formula_label}`.
- Field implementation: `{delta_definition}`.
- Cell value: mean city-level population-weighted `{delta_name}` within each city tier x region group.
- Hong Kong, Macao, and Taiwan records were excluded before city-tier and macro-region grouping.
- Main-analysis filter: cities were retained when the metric-specific paired-valid field equalled 1 when this field was available.
- Displayed regions: East, Central, West, Northeast. Other or unclassified regions were not shown because the target panel specifies the four macro-regions.
- Main panel labels only missing cells as `NA`; exact cell means and sample sizes are retained in the CSV/report rather than printed inside the heatmap.
- Source data were not modified.

## Data accounting

- Source rows: {before}
- Hong Kong, Macao, and Taiwan source rows excluded before analysis: {excluded_hmt}
- Cities included in displayed four-region heatmap: {included}
- Cities with `{delta_name} < 0`: {int((plot[value_column] < 0).sum())} / {included}
- Cities with `{delta_name} > 0`: {int((plot[value_column] > 0).sum())} / {included}

## Cell statistics

| Region | City tier | Mean {quantity_label} delta | n |
|---|---|---:|---:|
{cell_rows}

Core message: {metric_spec['core_message']}
"""
    report_file.write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw Figure 2c-style city tier x macro-region heatmap."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_SOURCE, help="City-level data file.")
    parser.add_argument("--metric", choices=sorted(METRIC_SPECS), default="kNDVI")
    parser.add_argument(
        "--output-prefix",
        default=None,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    source = args.input.resolve()
    metric_spec = METRIC_SPECS[args.metric]
    plot, field_map = load_city_data(source, metric_spec)
    summary = summarize_cells(plot, metric_spec)

    output_prefix = args.output_prefix or str(metric_spec["default_output_prefix"])
    city_file = OUT_DIR / f"{output_prefix}_city_plot_data.csv"
    cell_file = OUT_DIR / f"{output_prefix}_cell_summary.csv"
    report_file = OUT_DIR / f"{output_prefix}_report.md"
    fig_base = OUT_DIR / output_prefix

    plot.to_csv(city_file, index=False, encoding="utf-8-sig")
    summary.to_csv(cell_file, index=False, encoding="utf-8-sig")
    write_report(source, plot, summary, metric_spec, field_map, report_file)
    draw_heatmap(summary, metric_spec, fig_base)


if __name__ == "__main__":
    main()
