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
from matplotlib.colors import LinearSegmentedColormap, Normalize


INPUT_FILE = (
    ROOT
    / "Outputs"
    / "green_heat_analysis_data_package"
    / "00_base_data"
    / "08_analysis_distance_gradient_v2.csv"
)
OUTPUT_DIR = ROOT / "Outputs" / "population_weighted_joint_exposure"
FIGURE4A_DIR = ROOT / "Outputs" / "figure4a_population_weighted_joint_exposure"
FIGURE4A_STEM = FIGURE4A_DIR / "Figure4a_population_weighted_joint_exposure"

N_BINS = 25
EDGES = np.linspace(0.0, 100.0, N_BINS + 1)
COLOR_VMAX = 0.6
COLOR_TICKS = np.arange(0.0, COLOR_VMAX + 0.001, 0.1)
GROUP_ORDER = ["UV", "RQ"]
GROUP_TITLES = {
    "UV": "Urban villages",
    "RQ": "Residential quarters",
}
QUADRANT_COLORS = {
    "Low green / High heat": {
        "text": "#8B574A",
    },
    "Low green / Low heat": {
        "text": "#577F88",
    },
    "High green / High heat": {
        "text": "#8B7435",
    },
    "High green / Low heat": {
        "text": "#5B884E",
    },
}
QUADRANTS = [
    ("Low green / High heat", lambda d: (d["green_pct"] < 50) & (d["heat_pct"] >= 50)),
    ("High green / High heat", lambda d: (d["green_pct"] >= 50) & (d["heat_pct"] >= 50)),
    ("Low green / Low heat", lambda d: (d["green_pct"] < 50) & (d["heat_pct"] < 50)),
    ("High green / Low heat", lambda d: (d["green_pct"] >= 50) & (d["heat_pct"] < 50)),
    ("Severe compound burden", lambda d: (d["green_pct"] < 25) & (d["heat_pct"] > 75)),
]


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.linewidth": 0.7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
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
    raw = raw.loc[raw["type"].isin(GROUP_ORDER) & raw["city_uid"].notna()].copy()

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


def binned_population_table(data: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, float | int | str]] = []
    for group in GROUP_ORDER:
        subset = data.loc[data["type"].eq(group)].copy()
        total_pop = subset["pop_sum"].sum()
        hist, x_edges, y_edges = np.histogram2d(
            subset["green_pct"].to_numpy(dtype=float),
            subset["heat_pct"].to_numpy(dtype=float),
            bins=[EDGES, EDGES],
            weights=subset["pop_sum"].to_numpy(dtype=float),
        )
        for x_idx in range(N_BINS):
            for y_idx in range(N_BINS):
                pop = float(hist[x_idx, y_idx])
                records.append(
                    {
                        "group": group,
                        "group_label": GROUP_TITLES[group],
                        "x_bin": x_idx + 1,
                        "y_bin": y_idx + 1,
                        "green_pct_min": float(x_edges[x_idx]),
                        "green_pct_max": float(x_edges[x_idx + 1]),
                        "heat_pct_min": float(y_edges[y_idx]),
                        "heat_pct_max": float(y_edges[y_idx + 1]),
                        "green_pct_mid": float((x_edges[x_idx] + x_edges[x_idx + 1]) / 2),
                        "heat_pct_mid": float((y_edges[y_idx] + y_edges[y_idx + 1]) / 2),
                        "population": pop,
                        "population_share_pct": float(pop / total_pop * 100.0) if total_pop > 0 else np.nan,
                    }
                )
    return pd.DataFrame.from_records(records)


def quadrant_summary(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for group in GROUP_ORDER:
        subset = data.loc[data["type"].eq(group)].copy()
        total_pop = subset["pop_sum"].sum()
        for label, mask_fn in QUADRANTS:
            mask = mask_fn(subset)
            pop = float(subset.loc[mask, "pop_sum"].sum())
            rows.append(
                {
                    "group": group,
                    "group_label": GROUP_TITLES[group],
                    "zone": label,
                    "population": pop,
                    "population_share_pct": float(pop / total_pop * 100.0) if total_pop > 0 else np.nan,
                    "unit_count": int(mask.sum()),
                    "total_population": float(total_pop),
                    "total_valid_units": int(len(subset)),
                }
            )
    return pd.DataFrame.from_records(rows)


def matrix_for_group(bins: pd.DataFrame, group: str) -> np.ndarray:
    table = bins.loc[bins["group"].eq(group)].pivot(
        index="y_bin", columns="x_bin", values="population_share_pct"
    )
    return table.sort_index().sort_index(axis=1).to_numpy()


def fmt_pct(value: float) -> str:
    return f"{value:.1f}%"


def annotate_panel(ax: plt.Axes, summary: pd.DataFrame, group: str) -> None:
    group_summary = summary.loc[summary["group"].eq(group)].set_index("zone")
    share = float(group_summary.loc["Low green / High heat", "population_share_pct"])
    txt = ax.text(
        29,
        64,
        f"Low green + High heat\n{fmt_pct(share)}",
        ha="center",
        va="center",
        color=QUADRANT_COLORS["Low green / High heat"]["text"],
        fontweight="bold",
        fontsize=6.2,
        linespacing=1.12,
        zorder=5,
    )
    txt.set_path_effects(
        [path_effects.Stroke(linewidth=1.1, foreground="white", alpha=0.88), path_effects.Normal()]
    )


def draw_figure(bins: pd.DataFrame, summary: pd.DataFrame) -> plt.Figure:
    cmap = LinearSegmentedColormap.from_list(
        "figure4a_population_density_ivory_terracotta",
        ["#FCFAF5", "#F7F0E6", "#EBDCCD", "#D7BCA8", "#C0947D", "#A86F59", "#7C473C"],
    )
    norm = Normalize(vmin=0, vmax=COLOR_VMAX, clip=True)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.55),
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )

    mesh = None
    for ax, group in zip(axes, GROUP_ORDER, strict=True):
        matrix = matrix_for_group(bins, group)
        mesh = ax.pcolormesh(
            EDGES,
            EDGES,
            matrix,
            cmap=cmap,
            norm=norm,
            shading="flat",
            rasterized=True,
            zorder=1,
        )
        ax.axvline(50, color="#7A7A7A", linewidth=0.5, zorder=3)
        ax.axhline(50, color="#7A7A7A", linewidth=0.5, zorder=3)
        ax.plot([25, 25], [75, 100], color="#8E7F85", linewidth=0.5, linestyle=(0, (2.5, 2.2)), zorder=4)
        ax.plot([0, 25], [75, 75], color="#8E7F85", linewidth=0.5, linestyle=(0, (2.5, 2.2)), zorder=4)

        ax.set_title(GROUP_TITLES[group], fontsize=8.5, pad=5)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(False)
        annotate_panel(ax, summary, group)

    axes[0].set_ylabel("Surface temperature percentile relative to city-specific RQ (%)")
    for ax in axes:
        ax.set_xlabel("Greenness percentile relative to city-specific RQ (%)")

    fig.subplots_adjust(left=0.08, right=0.86, bottom=0.16, top=0.91, wspace=0.18)
    cax = fig.add_axes([0.892, 0.25, 0.016, 0.46])
    assert mesh is not None
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_ticks(COLOR_TICKS)
    cbar.set_ticklabels([f"{value:.1f}" for value in COLOR_TICKS])
    cbar.set_label("Population share (%)", rotation=90, labelpad=7)
    cbar.outline.set_linewidth(0.5)
    cbar.ax.tick_params(width=0.5, length=2.0, labelsize=6.0, pad=2)
    return fig


def write_audit(audit: dict[str, int | float | str], summary: pd.DataFrame) -> None:
    severe = summary.loc[summary["zone"].eq("Severe compound burden"), ["group", "population_share_pct"]]
    lghh = summary.loc[summary["zone"].eq("Low green / High heat"), ["group", "population_share_pct"]]
    lines = [
        "Population-weighted joint exposure figure QA",
        "",
        f"Input file: {audit['input_file']}",
        f"Input rows: {audit['input_rows']}",
        f"Rows after UV/RQ and city filter: {audit['rows_with_uv_rq_and_city']}",
        f"Retained rows for plotting: {audit['retained_rows']}",
        f"Excluded rows after type/city filtering because pop_sum <= 0 or percentiles were missing: {audit['excluded_rows_after_type_city_filter']}",
        f"Retained cities: {audit['retained_cities']}",
        f"Retained population: {audit['retained_population']:.3f}",
        "",
        "Percentile method: unweighted empirical position of each unit within its city-specific RQ unit distribution; side='right' ties are counted as not greater than the unit value.",
        "Binning: fixed 25 x 25 grid over 0-100 for both axes; each cell stores population share within the UV or RQ panel.",
        f"Color mapping: shared single warm ivory-beige-terracotta sequential population-density palette with fixed display range 0-{COLOR_VMAX:.1f}%; the heatmap color encodes population share only, not greenness or environmental quality. Values above the display range are clipped visually only, and exported tables retain untransformed population shares.",
        "Quadrants: Low green < 50, High green >= 50, Low heat < 50, High heat >= 50.",
        "Severe compound burden: green_pct < 25 and heat_pct > 75.",
        "",
        "Low green / High heat population share (%):",
        lghh.to_string(index=False),
        "",
        "Severe compound burden population share (%):",
        severe.to_string(index=False),
    ]
    (OUTPUT_DIR / "population_weighted_joint_exposure_QA.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    (FIGURE4A_DIR / "Figure4a_population_weighted_joint_exposure_QA.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE4A_DIR.mkdir(parents=True, exist_ok=True)

    data, audit = load_analysis_data()
    data.to_csv(OUTPUT_DIR / "population_weighted_joint_exposure_unit_percentiles.csv", index=False)

    bins = binned_population_table(data)
    summary = quadrant_summary(data)
    bins.to_csv(OUTPUT_DIR / "population_weighted_joint_exposure_binned_population_share.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "population_weighted_joint_exposure_quadrant_summary.csv", index=False)
    figure4a_bins = bins.rename(
        columns={
            "x_bin": "bin_x",
            "y_bin": "bin_y",
            "population_share_pct": "population_share",
        }
    )[["group", "bin_x", "bin_y", "population_share"]]
    figure4a_bins.to_csv(FIGURE4A_DIR / "Figure4a_binned_population_share.csv", index=False)

    fig = draw_figure(bins, summary)
    base = OUTPUT_DIR / "population_weighted_joint_exposure"
    fig.savefig(f"{base}.svg", bbox_inches="tight")
    fig.savefig(f"{base}.pdf", bbox_inches="tight")
    fig.savefig(f"{base}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{base}.tiff", dpi=600, bbox_inches="tight")
    fig.savefig(f"{FIGURE4A_STEM}.svg", bbox_inches="tight")
    fig.savefig(f"{FIGURE4A_STEM}.pdf", bbox_inches="tight")
    fig.savefig(f"{FIGURE4A_STEM}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{FIGURE4A_STEM}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)
    write_audit(audit, summary)


if __name__ == "__main__":
    main()
