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
OUT_DIR = (_STUDY_ROOT / 'Outputs/GHSPOP_正式分析更新/code/fig2b')
MPL_CONFIG_DIR = OUT_DIR / ".matplotlib"
MPL_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


DEFAULT_SOURCE = (
    ROOT
    / "Outputs"
    / "city_distance_workflow"
    / "49_city_level_environmental_difference.csv"
)
DEFAULT_TIER_SOURCE = (
    ROOT
    / "Outputs"
    / "city_distance_workflow"
    / "08_analysis_distance_gradient_v2.csv"
)

BASE_FIELD_CANDIDATES = {
    "city": [
        "city_name_std",
        "city_label",
        "city",
        "City",
        "city_name",
        "城市",
    ],
    "city_uid": ["city_uid", "city_id", "City_ID", "FID"],
    "province": ["province_std", "province", "Province", "省份"],
    "tier": [
        "City_Tier",
        "city_tier",
        "tier",
        "Tier",
        "城市等级",
    ],
}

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
            "kNDVI_UV",
            "kndvi_uv",
            "UV_kNDVI",
            "kNDVI_UV_mean",
            "kNDVI_UV_popweighted",
        ],
        "rq": [
            "kNDVI_RQ",
            "kndvi_rq",
            "RQ_kNDVI",
            "kNDVI_RQ_mean",
            "kNDVI_RQ_popweighted",
        ],
        "valid": ["kNDVI_paired_valid_5", "paired_valid_5", "kndvi_paired_valid_5"],
        "delta_name": "delta_kNDVI",
        "delta_formula": "kNDVI_RQ - kNDVI_UV",
        "delta_multiplier": -1.0,
        "delta_symbol": "\u0394kNDVI",
        "direction": ">",
        "ylabel": r"Greenness deficit, $\Delta$kNDVI",
        "direction_meaning": "Positive delta means surrounding residential quarters have higher greenness than urban villages.",
        "default_output_prefix": "Figure2b_city_level_greenness_deficit",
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
            "LST_avg_UV",
            "lst_avg_uv",
            "UV_LST_avg",
            "LST_avg_UV_mean",
            "LST_avg_UV_popweighted",
        ],
        "rq": [
            "LST_avg_RQ",
            "lst_avg_rq",
            "RQ_LST_avg",
            "LST_avg_RQ_mean",
            "LST_avg_RQ_popweighted",
        ],
        "valid": ["LST_avg_paired_valid_5", "paired_valid_5", "lst_avg_paired_valid_5"],
        "delta_name": "delta_LST_avg",
        "delta_formula": "LST_avg_UV - LST_avg_RQ",
        "delta_symbol": "\u0394LST",
        "direction": ">",
        "ylabel": "Land surface temperature (\u00b0C)",
        "direction_meaning": "Positive delta means urban villages have higher land surface temperature than surrounding residential quarters.",
        "default_output_prefix": "Figure2b_city_level_LST_avg_difference",
    },
}

TIER_ORDER = ["Tier 1", "New Tier 1", "Tier 2", "Tier 3", "Tier 4", "Tier 5"]
TIER_DISPLAY = {
    "Tier 1": "Tier 1",
    "New Tier 1": "New\nTier 1",
    "Tier 2": "Tier 2",
    "Tier 3": "Tier 3",
    "Tier 4": "Tier 4",
    "Tier 5": "Tier 5",
}

TIER_COLORS = {
    "Tier 1": "#D8489F",
    "New Tier 1": "#E47EB9",
    "Tier 2": "#E6ACBC",
    "Tier 3": "#E0E077",
    "Tier 4": "#B6D98A",
    "Tier 5": "#75C97C",
}
ZERO_COLOR = "#9A9A9A"
TEXT_COLOR = "#222222"
EXCLUDED_TIER_TOKENS = ("港澳台", "hong kong", "macao", "macau", "taiwan")
HMT_TOKENS = ("香港", "澳门", "澳門", "台湾", "臺灣", "hongkong", "hong kong", "macao", "macau", "taiwan")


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


def normalize_tier(value: object) -> str | None:
    if pd.isna(value):
        return None
    raw = str(value).strip()
    if not raw:
        return None
    compact = re.sub(r"[\s_\-]+", " ", raw.lower())
    compact = compact.replace("tier", "tier").strip()

    if any(token in compact for token in EXCLUDED_TIER_TOKENS):
        return None
    if "new" in compact and "1" in compact:
        return "New Tier 1"
    if "新" in raw and ("1" in raw or "一" in raw):
        return "New Tier 1"
    chinese_tiers = {
        "一线": "Tier 1",
        "二线": "Tier 2",
        "三线": "Tier 3",
        "四线": "Tier 4",
        "五线": "Tier 5",
    }
    for token, tier in chinese_tiers.items():
        if token in raw:
            return tier
    match = re.search(r"([1-5])", compact)
    if match:
        return f"Tier {match.group(1)}"
    return None


def is_hmt_record(*values: object) -> bool:
    text = " ".join("" if pd.isna(value) else str(value) for value in values).lower()
    return any(token in text for token in HMT_TOKENS)


def load_tier_lookup(tier_source: Path) -> tuple[dict[str, str], dict[str, str]]:
    header = pd.read_csv(tier_source, nrows=0)
    columns = header.columns.tolist()
    city_uid_field = find_field(columns, BASE_FIELD_CANDIDATES["city_uid"])
    tier_field = find_field(columns, BASE_FIELD_CANDIDATES["tier"])

    tier_df = pd.read_csv(tier_source, usecols=[city_uid_field, tier_field])
    tier_df[city_uid_field] = tier_df[city_uid_field].astype(str)
    tier_df["_is_hmt"] = tier_df.apply(
        lambda row: is_hmt_record(row[city_uid_field], row[tier_field]), axis=1
    )
    tier_df["_tier_norm"] = tier_df[tier_field].map(normalize_tier)
    tier_df = tier_df.loc[~tier_df["_is_hmt"] & tier_df["_tier_norm"].isin(TIER_ORDER)].copy()

    lookup = (
        tier_df.groupby(city_uid_field)["_tier_norm"]
        .agg(lambda values: values.value_counts().index[0])
        .to_dict()
    )
    fields = {
        "city_tier_source_file": tier_source.relative_to(ROOT).as_posix(),
        "city_tier_source_key": city_uid_field,
        "city_tier_source_field": tier_field,
    }
    return lookup, fields


def load_city_data(
    source: Path,
    metric_spec: dict[str, object],
    tier_source: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    df = pd.read_csv(source)
    columns = df.columns.tolist()

    field_map: dict[str, str] = {
        "city": find_field(columns, BASE_FIELD_CANDIDATES["city"]),
        "city_uid": find_field(columns, BASE_FIELD_CANDIDATES["city_uid"], required=False)
        or "",
        "city_tier": find_field(columns, BASE_FIELD_CANDIDATES["tier"]),
    }

    valid_field = find_field(columns, metric_spec["valid"], required=False)
    if valid_field:
        field_map["main_analysis_filter"] = valid_field

    delta_field = find_field(columns, metric_spec["delta"], required=False)
    uv_field = find_field(columns, metric_spec["uv"], required=False)
    rq_field = find_field(columns, metric_spec["rq"], required=False)
    delta_multiplier = float(metric_spec.get("delta_multiplier", 1.0))

    if delta_field:
        source_delta = pd.to_numeric(df[delta_field], errors="coerce")
        delta = source_delta * delta_multiplier
        field_map[str(metric_spec["delta_name"])] = delta_field
        if delta_multiplier == -1.0:
            delta_definition = f"{delta_field} multiplied by -1; source field is UV - RQ, plotted delta is RQ - UV"
        else:
            delta_definition = f"{delta_field} (UV - RQ)"
    elif uv_field and rq_field:
        uv_values = pd.to_numeric(df[uv_field], errors="coerce")
        rq_values = pd.to_numeric(df[rq_field], errors="coerce")
        if delta_multiplier == -1.0:
            delta = rq_values - uv_values
            delta_definition = f"{rq_field} - {uv_field}"
        else:
            delta = uv_values - rq_values
            delta_definition = f"{uv_field} - {rq_field}"
        field_map[f"{metric_spec['delta_name']}_UV"] = uv_field
        field_map[f"{metric_spec['delta_name']}_RQ"] = rq_field
    else:
        raise KeyError(
            f"Could not identify {metric_spec['delta_name']}, and could not find both UV and RQ fields."
        )

    plot = pd.DataFrame(
        {
            "city_uid": df[field_map["city_uid"]] if field_map["city_uid"] else np.arange(len(df)),
            "city": df[field_map["city"]],
            "city_tier_raw": df[field_map["city_tier"]],
            "delta_value": delta,
        }
    )
    if tier_source:
        tier_lookup, tier_source_fields = load_tier_lookup(tier_source)
        field_map.update(tier_source_fields)
        plot["city_tier"] = plot["city_uid"].astype(str).map(tier_lookup)
        plot["city_tier"] = plot["city_tier"].combine_first(plot["city_tier_raw"].map(normalize_tier))
    else:
        plot["city_tier"] = plot["city_tier_raw"].map(normalize_tier)
    plot["is_hmt"] = plot.apply(
        lambda row: is_hmt_record(row["city_uid"], row["city"], row["city_tier_raw"]), axis=1
    )

    if valid_field:
        valid = pd.to_numeric(df[valid_field], errors="coerce").eq(1)
        plot["main_analysis_filter"] = valid
    else:
        plot["main_analysis_filter"] = True

    before = len(plot)
    non_six_tier_excluded = int((~plot["city_tier"].isin(TIER_ORDER)).sum())
    hmt_excluded = int(plot["is_hmt"].sum())
    plot = plot.loc[
        plot["main_analysis_filter"]
        & plot["delta_value"].notna()
        & plot["city_tier"].isin(TIER_ORDER)
        & ~plot["is_hmt"]
    ].copy()
    plot["delta_definition"] = delta_definition
    plot["source_rows_before_filter"] = before
    plot["non_six_tier_excluded"] = non_six_tier_excluded
    plot["hmt_excluded"] = hmt_excluded
    plot["metric"] = metric_spec["delta_name"]

    plot["city_tier"] = pd.Categorical(plot["city_tier"], categories=TIER_ORDER, ordered=True)
    plot = plot.sort_values(["city_tier", "delta_value", "city"]).reset_index(drop=True)
    return plot, field_map


def tier_stats(plot: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tier, group in plot.groupby("city_tier", observed=True):
        values = group["delta_value"]
        rows.append(
            {
                "city_tier": str(tier),
                "n_cities": int(values.shape[0]),
                "n_negative_delta": int((values < 0).sum()),
                "percent_negative_delta": float((values < 0).mean() * 100),
                "mean": float(values.mean()),
                "p10": float(values.quantile(0.10)),
                "q1": float(values.quantile(0.25)),
                "q3": float(values.quantile(0.75)),
                "p90": float(values.quantile(0.90)),
                "min": float(values.min()),
                "max": float(values.max()),
            }
        )
    return pd.DataFrame(rows)


def annotate_summary(ax: plt.Axes, plot: pd.DataFrame, metric_spec: dict[str, object]) -> None:
    total = int(plot.shape[0])
    direction = str(metric_spec["direction"])
    if direction == ">":
        count = int((plot["delta_value"] > 0).sum())
    else:
        count = int((plot["delta_value"] < 0).sum())
    pct = count / total * 100
    text = f"{pct:.1f}% of cities had {metric_spec['delta_symbol']} {direction} 0"
    ax.text(
        0.985,
        0.965,
        text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.5,
        color=TEXT_COLOR,
        linespacing=1.28,
    )


def draw(
    plot: pd.DataFrame,
    stats: pd.DataFrame,
    metric_spec: dict[str, object],
    fig_base: Path,
) -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.linewidth": 0.55,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.0,
            "ytick.major.size": 2.0,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )

    tiers = TIER_ORDER
    summary = stats.set_index("city_tier").reindex(tiers)
    x_positions = np.arange(1, len(tiers) + 1)

    fig, ax = plt.subplots(figsize=(3.28, 1.92), dpi=600)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for x, tier in zip(x_positions, tiers, strict=True):
        color = TIER_COLORS[tier]
        row = summary.loc[tier]
        ax.vlines(
            x,
            row["p10"],
            row["p90"],
            color=color,
            linewidth=0.78,
            alpha=0.36,
            zorder=1.6,
        )
        ax.vlines(
            x,
            row["q1"],
            row["q3"],
            color=color,
            linewidth=1.75,
            alpha=0.82,
            zorder=2,
        )
        ax.scatter(
            x,
            row["mean"],
            s=42,
            color=color,
            edgecolors="none",
            linewidth=0,
            zorder=3,
        )

    ax.axhline(0, color=ZERO_COLOR, linewidth=0.72, linestyle=(0, (4, 3)), zorder=1.2)

    plotted_low = float(np.nanmin([summary["p10"].min(), summary["q1"].min(), summary["mean"].min()]))
    plotted_high = float(np.nanmax([summary["p90"].max(), summary["q3"].max(), summary["mean"].max()]))
    ymin = min(plotted_low, 0.0)
    ymax = max(plotted_high, 0.0)
    span = ymax - ymin
    ax.set_ylim(ymin - span * 0.16, ymax + span * 0.24)
    ax.set_xlim(0.55, len(tiers) + 0.45)

    ax.set_xticks(x_positions)
    ax.set_xticklabels([TIER_DISPLAY.get(tier, tier) for tier in tiers])
    ax.set_xlabel("")
    ax.set_ylabel(metric_spec["ylabel"], labelpad=3)

    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune=None))
    ax.set_axisbelow(True)
    ax.grid(False)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#707070")
        spine.set_linewidth(0.55)
    ax.tick_params(axis="both", colors="#666666", pad=2)
    ax.yaxis.label.set_color("#222222")

    annotate_summary(ax, plot, metric_spec)

    ax.text(
        -0.12,
        1.04,
        "b",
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
    tier_source: Path | None,
    plot: pd.DataFrame,
    stats: pd.DataFrame,
    metric_spec: dict[str, object],
    field_map: dict[str, str],
    report_file: Path,
) -> None:
    total = int(plot.shape[0])
    negative = int((plot["delta_value"] < 0).sum())
    positive = int((plot["delta_value"] > 0).sum())
    direction = str(metric_spec["direction"])
    prevalence_count = positive if direction == ">" else negative
    prevalence_pct = prevalence_count / total * 100
    tier_rows = "\n".join(
        f"| {row.city_tier} | {int(row.n_cities)} | {row.mean:.6f} | {row.p10:.6f} | {row.q1:.6f} | {row.q3:.6f} | {row.p90:.6f} | {int(row.n_negative_delta)} | {row.percent_negative_delta:.1f}% |"
        for row in stats.itertuples(index=False)
    )
    field_rows = "\n".join(f"- `{key}`: `{value}`" for key, value in field_map.items() if value)
    delta_definition = str(plot["delta_definition"].iloc[0])
    before = int(plot["source_rows_before_filter"].iloc[0])
    excluded = before - total
    non_six_tier_excluded = int(plot["non_six_tier_excluded"].iloc[0])
    hmt_excluded = int(plot["hmt_excluded"].iloc[0])
    source_rows = [f"- `{source.relative_to(ROOT).as_posix()}`"]
    if tier_source:
        source_rows.append(f"- `{tier_source.relative_to(ROOT).as_posix()}`")
    source_text = "\n".join(source_rows)

    text = f"""# Figure 2b {metric_spec['delta_name']} report

## Data file read

{source_text}

## Fields used

{field_rows}

## Statistical definition

- Analysis unit: one city is one observation.
- City-level delta: `{metric_spec['delta_name']} = {metric_spec['delta_formula']}`.
- Field implementation: `{delta_definition}`.
- {metric_spec['direction_meaning']}
- Main-analysis filter: cities were retained when UV and RQ each had at least five valid records for the plotted metric when the filter field was available.
- City tier source: latest city-tier assignments were taken from the 08 table when available, joined by `city_uid`; the 49 table tier was used only as fallback.
- Tier inclusion: only Tier 1, New Tier 1, Tier 2, Tier 3, Tier 4, Tier 5 were retained. Hong Kong, Macao, Taiwan, and any non-six-tier records were excluded from plotting and statistics.
- Source data were not modified.
- Individual city points and conventional box shapes were omitted from the main panel.
- Points indicate group means; primary vertical ranges indicate the interquartile range (Q1-Q3); thin background ranges indicate P10-P90.

## Results

- Source rows: {before}
- Cities included: {total}
- Cities excluded by six-tier filtering, explicit Hong Kong/Macao/Taiwan filtering, missing delta, or main-analysis filter: {excluded}
- Cities flagged as Hong Kong/Macao/Taiwan before metric filtering: {hmt_excluded}
- Cities outside the six retained tiers before metric filtering: {non_six_tier_excluded}
- Cities with `{metric_spec['delta_name']} < 0`: {negative} / {total}
- Cities with `{metric_spec['delta_name']} > 0`: {positive} / {total}
- Figure annotation count: {prevalence_count} / {total} ({prevalence_pct:.1f}%) cities had {metric_spec['delta_symbol']} {direction} 0

| City tier | n | Mean {metric_spec['delta_name']} | P10 | Q1 | Q3 | P90 | delta < 0 | Percent delta < 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{tier_rows}

Core message: City-level plotted differences vary across urban hierarchy.
"""
    report_file.write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw Figure 2b-style city-level UV-RQ difference by city tier."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_SOURCE, help="City-level data file.")
    parser.add_argument(
        "--tier-source",
        type=Path,
        default=DEFAULT_TIER_SOURCE,
        help="Latest city-tier source; joined by city_uid before six-tier filtering.",
    )
    parser.add_argument("--metric", choices=sorted(METRIC_SPECS), default="kNDVI")
    parser.add_argument("--output-prefix", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    source = args.input.resolve()
    tier_source = args.tier_source.resolve() if args.tier_source else None
    metric_spec = METRIC_SPECS[args.metric]
    output_prefix = args.output_prefix or metric_spec["default_output_prefix"]
    plot, field_map = load_city_data(source, metric_spec, tier_source)
    stats = tier_stats(plot)

    plot_file = OUT_DIR / f"{output_prefix}_plot_data.csv"
    stats_file = OUT_DIR / f"{output_prefix}_tier_summary.csv"
    report_file = OUT_DIR / f"{output_prefix}_report.md"
    fig_base = OUT_DIR / output_prefix

    plot.to_csv(plot_file, index=False, encoding="utf-8-sig")
    stats.to_csv(stats_file, index=False, encoding="utf-8-sig")
    write_report(source, tier_source, plot, stats, metric_spec, field_map, report_file)
    draw(plot, stats, metric_spec, fig_base)


if __name__ == "__main__":
    main()
