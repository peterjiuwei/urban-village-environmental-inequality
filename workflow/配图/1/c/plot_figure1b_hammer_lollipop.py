from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[3]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", str((_STUDY_ROOT / '配图/1/c') / ".mplconfig"))

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from build_figure1b_source_data import build


OUT_DIR = (_STUDY_ROOT / '配图/1/c')
DATA_PATH = OUT_DIR / "Figure1b_plot_data.csv"
BASE = OUT_DIR / "Figure1b_anchored_difference"
DERIVED_PATH = OUT_DIR / "Figure1b_anchored_difference_data.csv"

REFERENCE_GROUP = "Other urban areas"
UV_GROUP = "Urban villages"
GROUP_ORDER = [REFERENCE_GROUP, UV_GROUP]
METRIC_LABELS = {
    "Built-up fraction": "Built-up fraction",
    "kNDVI": "Greenness (kNDVI)",
    "Land surface temperature": "Land surface\ntemperature",
    "Night-time light": "Nighttime light",
}

REFERENCE_COLOR = "#9FBEA7"
LINE_COLOR = "#C7D9CB"
ZERO_LINE_COLOR = "#A9BFAE"
UV_COLOR = "#FF8CC6"
TEXT_GREY = "#6F7F73"


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "savefig.bbox": "standard",
        }
    )


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    required = {
        "plot_order",
        "metric",
        "group",
        "standardized_value_z",
        "raw_mean",
        "raw_unit",
        "n_fids",
        "n_cities",
        "standardization_method",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if set(df["group"]) != set(GROUP_ORDER):
        raise ValueError(f"Unexpected groups: {sorted(df['group'].unique())}")
    counts = df.groupby("metric")["group"].nunique()
    if not (counts == 2).all():
        raise ValueError("Each metric must contain one reference row and one UV row")
    return df.sort_values(["plot_order", "group"]).reset_index(drop=True)


def signed_prefix(value: float) -> str:
    return "+" if value >= 0 else "-"


def format_difference(value: float, unit: str) -> str:
    sign = signed_prefix(value)
    magnitude = abs(value)
    if unit == "proportion":
        return f"{sign}{magnitude * 100:.1f} percentage points"
    if unit == "index":
        return f"{sign}{magnitude:.3f} kNDVI"
    if unit == "deg C":
        return f"{sign}{magnitude:.2f} " + "$^\\circ$C"
    if unit == "nW cm-2 sr-1":
        return f"{sign}{magnitude:.1f} nW cm$^{{-2}}$ sr$^{{-1}}$"
    return f"{sign}{magnitude:.2f} {unit}"


def format_mean(value: float, unit: str) -> str:
    if unit in {"proportion", "index"}:
        return f"{value:.3f}"
    return f"{value:.2f}"


def build_derived_data(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, subset in df.groupby("metric", sort=False):
        subset = subset.sort_values("plot_order")
        ref = subset[subset["group"] == REFERENCE_GROUP].iloc[0]
        uv = subset[subset["group"] == UV_GROUP].iloc[0]
        unit = str(uv["raw_unit"])
        raw_diff = float(uv["raw_mean"]) - float(ref["raw_mean"])
        standardized_difference = float(uv["standardized_value_z"]) - float(
            ref["standardized_value_z"]
        )
        rows.append(
            {
                "plot_order": int(uv["plot_order"]),
                "metric": metric,
                "reference_group": REFERENCE_GROUP,
                "urban_village_group": UV_GROUP,
                "standardized_difference": standardized_difference,
                "raw_difference": raw_diff,
                "raw_difference_label": format_difference(raw_diff, unit),
                "reference_mean": float(ref["raw_mean"]),
                "urban_village_mean": float(uv["raw_mean"]),
                "raw_unit": unit,
                "standardization_method": uv["standardization_method"],
                "reference_n_fids": int(ref["n_fids"]),
                "urban_village_n_fids": int(uv["n_fids"]),
                "reference_n_cities": int(ref["n_cities"]),
                "urban_village_n_cities": int(uv["n_cities"]),
            }
        )
    out = pd.DataFrame(rows).sort_values("plot_order").reset_index(drop=True)
    out.to_csv(DERIVED_PATH, index=False)
    return out


def draw(data: pd.DataFrame) -> plt.Figure:
    configure_matplotlib()
    metrics = data["metric"].tolist()
    y_base = np.arange(len(metrics))[::-1]
    metric_to_y = dict(zip(metrics, y_base))

    limit = float(np.ceil((data["standardized_difference"].abs().max() + 0.12) * 2) / 2)
    limit = max(limit, 1.5)

    fig = plt.figure(figsize=(4.70, 2.25), constrained_layout=False)
    ax = fig.add_axes([0.25, 0.29, 0.43, 0.46])
    ax_text = fig.add_axes([0.73, 0.29, 0.25, 0.46], sharey=ax)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax_text.set_facecolor("white")

    ax.axvline(0, color=ZERO_LINE_COLOR, lw=0.75, linestyle=(0, (3.2, 3.2)), zorder=0)

    for _, row in data.iterrows():
        y = metric_to_y[row["metric"]]
        diff = float(row["standardized_difference"])
        ax.plot([0, diff], [y, y], color=LINE_COLOR, lw=1.05, solid_capstyle="round", zorder=1)
        ax.scatter(
            0,
            y,
            s=28,
            marker="o",
            facecolor="white",
            edgecolor=REFERENCE_COLOR,
            linewidth=0.9,
            zorder=3,
        )
        ax.scatter(
            diff,
            y,
            s=32,
            marker="o",
            facecolor=UV_COLOR,
            edgecolor=UV_COLOR,
            linewidth=0.8,
            zorder=4,
        )
        ax_text.text(
            0.98,
            y + 0.13,
            row["raw_difference_label"],
            transform=ax_text.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=5.8,
            color="#222222",
            clip_on=False,
        )
        means = (
            f"Surroundings {format_mean(row['reference_mean'], row['raw_unit'])}; "
            f"UV {format_mean(row['urban_village_mean'], row['raw_unit'])}"
        )
        ax_text.text(
            0.98,
            y - 0.17,
            means,
            transform=ax_text.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=5.1,
            color=TEXT_GREY,
            clip_on=False,
        )

    ax.set_xlim(-limit, limit)
    ax.set_xticks(np.linspace(-limit, limit, 5))
    ax.set_xlabel("Standardized difference (urban villages − surroundings)", labelpad=6)
    ax.set_ylim(-0.55, len(metrics) - 0.45)
    ax.set_yticks([metric_to_y[m] for m in metrics])
    ax.set_yticklabels([METRIC_LABELS[m] for m in metrics], fontsize=7.3)
    ax.tick_params(axis="y", pad=7)
    ax.tick_params(axis="x", labelsize=6.8)

    ax.text(
        0.0,
        1.06,
        "← Urban villages lower\nthan surroundings",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.0,
        color=TEXT_GREY,
        linespacing=0.95,
        clip_on=False,
    )
    ax.text(
        1.0,
        1.06,
        "Urban villages higher\nthan surroundings →",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.0,
        color=TEXT_GREY,
        linespacing=0.95,
        clip_on=False,
    )

    ax_text.text(
        0.98,
        1.06,
        "Original-unit\ndifference",
        transform=ax_text.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.9,
        color="#222222",
        linespacing=0.95,
        clip_on=False,
    )

    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#222222")
        ax.spines[spine].set_linewidth(0.75)

    legend_handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=3.8,
            markerfacecolor="white",
            markeredgecolor=REFERENCE_COLOR,
            markeredgewidth=0.9,
            label="Urban village surroundings",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=4.0,
            markerfacecolor=UV_COLOR,
            markeredgecolor=UV_COLOR,
            markeredgewidth=0.8,
            label="Urban villages",
        ),
    ]
    ax_text.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.98, -0.08),
        ncol=1,
        handletextpad=0.35,
        labelspacing=0.38,
        borderaxespad=0,
        fontsize=5.0,
    )

    ax_text.set_xlim(0, 1)
    ax_text.set_ylim(ax.get_ylim())
    ax_text.axis("off")

    return fig


def write_notes(source: pd.DataFrame, derived: pd.DataFrame) -> None:
    audit = pd.read_csv(OUT_DIR / "Figure1b_sample_audit.csv")
    uv_lst = audit.loc[
        audit["group"].eq("Urban villages")
        & audit["metric"].eq("Land surface temperature")
    ].iloc[0]
    surroundings_lst = audit.loc[
        audit["group"].eq("Other urban areas")
        & audit["metric"].eq("Land surface temperature")
    ].iloc[0]
    lines = [
        "Figure 1b anchored horizontal difference plot QA notes",
        "",
        "Core conclusion: urban villages differ directionally from their paired surrounding reference areas across four environmental indicators.",
        "Archetype: quantitative grid, single-panel anchored horizontal difference plot.",
        "Source data: Figure1b_plot_data.csv.",
        "Derived data: Figure1b_anchored_difference_data.csv.",
        f"Rows used: {len(source)} of {len(source)}; no rows excluded.",
        "UV source: the current merged spatial-unit database; exact duplicate geometries with identical attributes were collapsed to one spatial unit before metric-specific missing-value filtering.",
        "Surroundings source: the current merged UV-surroundings table; duplicate FIDs are collapsed before metric-specific missing-value filtering.",
        (
            "UV spatial-unit audit: "
            f"raw rows={int(uv_lst['raw_rows'])}; "
            f"exact duplicate geometry rows removed={int(uv_lst['exact_duplicate_geometry_rows_removed'])}; "
            f"unique geometries retained={int(uv_lst['rows_after_spatial_deduplication'])}."
        ),
        (
            "LST sample audit: "
            f"UV valid={int(uv_lst['valid_metric_rows'])}, UV missing={int(uv_lst['excluded_missing_metric'])}; "
            f"surroundings valid={int(surroundings_lst['valid_metric_rows'])}, "
            f"surroundings missing={int(surroundings_lst['excluded_missing_metric'])}."
        ),
        "n definition: unique spatial geometries with a valid value for the displayed metric.",
        "Center statistic: arithmetic mean across unique spatial units.",
        "Interval in source data: city-cluster bootstrap 95% CI (2,000 resamples); intervals are not drawn in the anchored-difference panel.",
        "Standardized difference: Urban villages standardized_value_z minus reference standardized_value_z.",
        "Reference point: x = 0 for every indicator.",
        "No UV/reference ratios were used; original-unit values are text annotations only.",
        "No confidence intervals, significance stars, or p-values are plotted.",
        "Right-side annotations show UV minus reference in the original unit, with smaller grey text for the two group means.",
        "Export contract: widened single-panel canvas with a separated right annotation column; SVG/PDF keep editable text; PNG/TIFF rendered at 600 dpi.",
        "",
        "Derived values:",
    ]
    for _, row in derived.iterrows():
        lines.append(
            f"- {row['metric']}: standardized_difference={row['standardized_difference']:.3f}; "
            f"raw_difference={row['raw_difference_label']}"
        )
    BASE.with_suffix(".qa.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    build()
    source = load_data()
    derived = build_derived_data(source)
    fig = draw(derived)
    fig.savefig(BASE.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(BASE.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(BASE.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(BASE.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    write_notes(source, derived)


if __name__ == "__main__":
    main()
