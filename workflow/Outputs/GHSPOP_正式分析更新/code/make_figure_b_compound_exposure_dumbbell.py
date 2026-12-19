from __future__ import annotations
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[3]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()

import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = (_STUDY_ROOT / 'Outputs/GHSPOP_正式分析更新/code')
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "Outputs" / ".matplotlib_cache"))

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects


INPUT_FILE = (
    ROOT
    / "Outputs"
    / "green_heat_analysis_data_package"
    / "00_base_data"
    / "08_analysis_distance_gradient_v2.csv"
)
OUTPUT_DIR = ROOT / "Outputs" / "figure_b_uv_rq_disparity_gap"
OUT_STEM = OUTPUT_DIR / "figure_b_uv_rq_disparity_gap"

GROUP_ORDER = ["RQ", "UV"]
GROUP_LABELS = {
    "RQ": "Residential quarters",
    "UV": "Urban villages",
}
UV_COLOR = "#B45A37"
RQ_COLOR = "#8B8B8B"
LINE_COLOR = "#D8B7AA"
GRID_COLOR = "#EAE0DC"
TEXT_COLOR = "#303030"

JOINT_TYPE_ORDER = [
    "High green–Low heat",
    "High green–High heat",
    "Low green–Low heat",
    "Low green–High heat",
]
JOINT_TYPE_COLORS = {
    "Low green–High heat": "#E6CABE",
    "Low green–Low heat": "#F8F3E6",
    "High green–High heat": "#E3F3ED",
    "High green–Low heat": "#BCD1BB",
}
JOINT_TYPE_TEXT = {
    "Low green–High heat": "#8B574A",
    "Low green–Low heat": "#6F6964",
    "High green–High heat": "#577F88",
    "High green–Low heat": "#526F52",
}

EXPOSURE_DEFINITIONS = [
    {
        "exposure_id": "low_green_high_heat",
        "label": "Low green + High heat",
        "definition": "green_pct < 50 and heat_pct >= 50",
        "mask": lambda d: (d["green_pct"] < 50) & (d["heat_pct"] >= 50),
    },
    {
        "exposure_id": "severe_compound_burden",
        "label": "Severe compound burden",
        "definition": "green_pct < 25 and heat_pct >= 75",
        "mask": lambda d: (d["green_pct"] < 25) & (d["heat_pct"] >= 75),
    },
]


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3.0,
            "ytick.major.size": 0,
            "legend.frameon": False,
        }
    )


def empirical_percentile(values: pd.Series, reference: pd.Series) -> np.ndarray:
    ref_values = reference.to_numpy(dtype=float)
    ref = np.sort(ref_values[np.isfinite(ref_values)])
    if ref.size == 0:
        return np.full(values.shape[0], np.nan)
    vals = values.to_numpy(dtype=float)
    out = np.full(vals.shape[0], np.nan)
    valid = np.isfinite(vals)
    ranks = np.searchsorted(ref, vals[valid], side="right")
    out[valid] = ranks / ref.size * 100.0
    return out


def add_city_relative_percentiles(data: pd.DataFrame) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for _, city in data.groupby("city_uid", sort=False):
        out = city.copy()
        rq = city.loc[city["type"].eq("RQ")]
        out["green_pct"] = empirical_percentile(out["kNDVI"], rq["kNDVI"])
        out["heat_pct"] = empirical_percentile(out["LST"], rq["LST"])
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def load_analysis_data() -> tuple[pd.DataFrame, dict[str, int | float | str]]:
    columns = ["unit_uid", "type", "city_uid", "city_name_std", "kNDVI", "LST", "pop_sum"]
    raw = pd.read_csv(INPUT_FILE, usecols=columns)
    before_rows = len(raw)
    for col in ["kNDVI", "LST", "pop_sum"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    raw = raw.loc[raw["type"].isin(["UV", "RQ"]) & raw["city_uid"].notna()].copy()
    with_pct = add_city_relative_percentiles(raw)
    valid = with_pct.loc[
        with_pct["pop_sum"].gt(0)
        & with_pct["green_pct"].notna()
        & with_pct["heat_pct"].notna()
        & np.isfinite(with_pct["green_pct"])
        & np.isfinite(with_pct["heat_pct"])
    ].copy()
    audit = {
        "input_file": str(INPUT_FILE.relative_to(ROOT)),
        "input_rows": int(before_rows),
        "rows_with_uv_rq_and_city": int(len(raw)),
        "retained_rows": int(len(valid)),
        "excluded_rows_after_type_city_filter": int(len(raw) - len(valid)),
        "retained_cities": int(valid["city_uid"].nunique()),
        "retained_population": float(valid["pop_sum"].sum()),
    }
    return valid, audit


def summarize_exposure(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for exposure in EXPOSURE_DEFINITIONS:
        mask = exposure["mask"](data)
        for group in GROUP_ORDER:
            group_data = data.loc[data["type"].eq(group)].copy()
            group_exposed = mask & data["type"].eq(group)
            total_pop = float(group_data["pop_sum"].sum())
            exposed_pop = float(data.loc[group_exposed, "pop_sum"].sum())
            exposed_rate = exposed_pop / total_pop * 100.0 if total_pop > 0 else np.nan
            rows.append(
                {
                    "exposure_id": exposure["exposure_id"],
                    "exposure_label": exposure["label"],
                    "definition": exposure["definition"],
                    "group": group,
                    "group_label": GROUP_LABELS[group],
                    "total_population": total_pop,
                    "exposed_population": exposed_pop,
                    "population_exposed_pct": exposed_rate,
                    "total_valid_units": int(len(group_data)),
                    "exposed_units": int(group_exposed.sum()),
                }
            )

    summary = pd.DataFrame.from_records(rows)
    contrasts = []
    for exposure in EXPOSURE_DEFINITIONS:
        subset = summary.loc[summary["exposure_id"].eq(exposure["exposure_id"])]
        uv_rate = float(subset.loc[subset["group"].eq("UV"), "population_exposed_pct"].iloc[0])
        rq_rate = float(subset.loc[subset["group"].eq("RQ"), "population_exposed_pct"].iloc[0])
        contrasts.append(
            {
                "exposure_id": exposure["exposure_id"],
                "uv_minus_rq_percentage_points": uv_rate - rq_rate,
                "risk_ratio_uv_over_rq": uv_rate / rq_rate if rq_rate > 0 else np.nan,
            }
        )
    return summary.merge(pd.DataFrame.from_records(contrasts), on="exposure_id", how="left")


def summarize_joint_composition(data: pd.DataFrame) -> pd.DataFrame:
    category_masks = {
        "Low green–High heat": (data["green_pct"] < 50) & (data["heat_pct"] >= 50),
        "Low green–Low heat": (data["green_pct"] < 50) & (data["heat_pct"] < 50),
        "High green–High heat": (data["green_pct"] >= 50) & (data["heat_pct"] >= 50),
        "High green–Low heat": (data["green_pct"] >= 50) & (data["heat_pct"] < 50),
    }
    rows: list[dict[str, float | int | str]] = []
    for group in ["UV", "RQ"]:
        group_data = data.loc[data["type"].eq(group)]
        total_pop = float(group_data["pop_sum"].sum())
        for category in JOINT_TYPE_ORDER:
            mask = category_masks[category] & data["type"].eq(group)
            pop = float(data.loc[mask, "pop_sum"].sum())
            rows.append(
                {
                    "group": group,
                    "group_label": GROUP_LABELS[group],
                    "joint_type": category,
                    "population": pop,
                    "population_share_pct": pop / total_pop * 100.0 if total_pop > 0 else np.nan,
                    "unit_count": int(mask.sum()),
                    "total_population": total_pop,
                    "total_valid_units": int(len(group_data)),
                }
            )
    return pd.DataFrame.from_records(rows)


def compact_population(value: float) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.0f}k"
    return f"{value:.0f}"


def draw_figure(summary: pd.DataFrame, composition: pd.DataFrame) -> plt.Figure:
    row_order = [item["exposure_id"] for item in EXPOSURE_DEFINITIONS]
    y_positions = {row_order[0]: 0.64, row_order[1]: 0.34}
    label_lookup = {
        "low_green_high_heat": "Low green +\nHigh heat",
        "severe_compound_burden": "Severe\ncompound burden",
    }

    fig, ax = plt.subplots(figsize=(3.5, 9.625), constrained_layout=False)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.08, top=0.95)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.text(
        0.055,
        0.965,
        "b",
        ha="left",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color="#111111",
    )
    ax.text(
        0.14,
        0.905,
        "UV–RQ disparity in\nadverse green–heat exposure",
        ha="left",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color=TEXT_COLOR,
        linespacing=1.12,
    )

    x_label = 0.24
    x_rq = 0.35
    x_uv = 0.65
    x_stats = 0.82
    line_start = x_rq + 0.04
    line_end = x_uv - 0.04
    row_styles = {
        "low_green_high_heat": {
            "line_width": 1.8,
            "line_alpha": 0.95,
            "rq_size": 58,
            "uv_size": 80,
            "label_size": 7.1,
            "metric_size": 6.8,
            "weight": "bold",
        },
        "severe_compound_burden": {
            "line_width": 1.3,
            "line_alpha": 0.66,
            "rq_size": 44,
            "uv_size": 58,
            "label_size": 6.5,
            "metric_size": 6.3,
            "weight": "normal",
        },
    }

    ax.text(x_rq, 0.765, "Residential\nquarters", ha="center", va="bottom", fontsize=6.4, color=RQ_COLOR)
    ax.text(x_uv, 0.765, "Urban\nvillages", ha="center", va="bottom", fontsize=6.4, color=UV_COLOR)
    ax.plot([x_rq, x_rq], [0.745, 0.755], color="#C9C2BD", linewidth=0.7)
    ax.plot([x_uv, x_uv], [0.745, 0.755], color="#C9C2BD", linewidth=0.7)
    ax.plot([0.08, 0.93], [0.505, 0.505], color="#EEE8E3", linewidth=0.7)

    for exposure_id in row_order:
        row = summary.loc[summary["exposure_id"].eq(exposure_id)]
        rq = row.loc[row["group"].eq("RQ")].iloc[0]
        uv = row.loc[row["group"].eq("UV")].iloc[0]
        y = y_positions[exposure_id]
        rq_rate = float(rq["population_exposed_pct"])
        uv_rate = float(uv["population_exposed_pct"])
        style = row_styles[exposure_id]

        ax.text(
            x_label,
            y,
            label_lookup[exposure_id],
            ha="right",
            va="center",
            fontsize=style["label_size"],
            fontweight=style["weight"],
            color=TEXT_COLOR,
            linespacing=1.1,
        )
        ax.annotate(
            "",
            xy=(line_end, y),
            xytext=(line_start, y),
            arrowprops={
                "arrowstyle": "-|>",
                "mutation_scale": 7.5 if exposure_id == "low_green_high_heat" else 6.0,
                "linewidth": style["line_width"],
                "color": LINE_COLOR,
                "alpha": style["line_alpha"],
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=1,
        )
        ax.scatter(x_rq, y, s=style["rq_size"], facecolor=RQ_COLOR, edgecolor="white", linewidth=0.8, zorder=3)
        ax.scatter(x_uv, y, s=style["uv_size"], facecolor=UV_COLOR, edgecolor="white", linewidth=0.8, zorder=4)
        ax.text(
            x_rq,
            y + 0.055,
            f"{rq_rate:.1f}%",
            ha="center",
            va="bottom",
            fontsize=style["metric_size"],
            color=RQ_COLOR,
            fontweight=style["weight"],
        )
        ax.text(
            x_uv,
            y + 0.055,
            f"{uv_rate:.1f}%",
            ha="center",
            va="bottom",
            fontsize=style["metric_size"],
            color=UV_COLOR,
            fontweight=style["weight"],
        )
        ax.text(
            x_stats,
            y,
            f"Δ {float(uv['uv_minus_rq_percentage_points']):+.1f} pp\nRR {float(uv['risk_ratio_uv_over_rq']):.2f}",
            ha="left",
            va="center",
            fontsize=style["metric_size"],
            fontweight=style["weight"],
            color=TEXT_COLOR,
            linespacing=1.18,
        )
    return fig


def write_audit(
    audit: dict[str, int | float | str], summary: pd.DataFrame, composition: pd.DataFrame
) -> None:
    compact = summary.loc[
        summary["group"].eq("UV"),
        [
            "exposure_label",
            "population_exposed_pct",
            "uv_minus_rq_percentage_points",
            "risk_ratio_uv_over_rq",
        ],
    ]
    composition_compact = composition[
        ["group", "joint_type", "population_share_pct", "population"]
    ]
    lines = [
        "Figure b UV-RQ adverse exposure disparity gap QA",
        "",
        f"Input file: {audit['input_file']}",
        f"Input rows: {audit['input_rows']}",
        f"Rows after UV/RQ and city filter: {audit['rows_with_uv_rq_and_city']}",
        f"Retained rows for exposure calculation: {audit['retained_rows']}",
        f"Excluded rows after type/city filtering because pop_sum <= 0 or percentiles were missing: {audit['excluded_rows_after_type_city_filter']}",
        f"Retained cities: {audit['retained_cities']}",
        f"Retained population: {audit['retained_population']:.3f}",
        "",
        "Percentile method: unweighted empirical position of each unit within its city-specific RQ unit distribution; side='right' ties are counted as not greater than the unit value.",
        "Definitions: Low green + High heat = green_pct < 50 and heat_pct >= 50; Severe compound burden = green_pct < 25 and heat_pct >= 75.",
        "Rates: exposed population divided by each group's valid, classifiable population.",
        "Contrasts: percentage-point difference is UV minus RQ; risk ratio is UV exposure rate divided by RQ exposure rate.",
        "Visual encoding: two fixed-column horizontal gap rows compare RQ and UV exposure rates without a continuous x-axis scale or grid.",
        "",
        "Joint exposure composition:",
        composition_compact.to_string(index=False),
        "",
        "UV-RQ adverse exposure gaps:",
        compact.to_string(index=False),
    ]
    (OUTPUT_DIR / "figure_b_uv_rq_disparity_gap_QA.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data, audit = load_analysis_data()
    summary = summarize_exposure(data)
    composition = summarize_joint_composition(data)
    summary.to_csv(OUTPUT_DIR / "figure_b_compound_exposure_summary.csv", index=False)
    composition.to_csv(OUTPUT_DIR / "figure_b_joint_exposure_composition.csv", index=False)

    fig = draw_figure(summary, composition)
    fig.savefig(f"{OUT_STEM}.svg", bbox_inches="tight")
    fig.savefig(f"{OUT_STEM}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT_STEM}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{OUT_STEM}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)
    write_audit(audit, summary, composition)


if __name__ == "__main__":
    main()
