from __future__ import annotations
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[3]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()

import itertools
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", str(_STUDY_ROOT / 'outputs/city_distance_workflow/_matplotlib_cache'))

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
import pandas as pd
from scipy import stats


SEED = 2026
BOOTSTRAP_N = 10000

ROOT = Path(str(_STUDY_ROOT / ''))
INPUT_ANALYSIS = ROOT / "outputs" / "city_distance_workflow" / "08_analysis_distance_gradient_v2.csv"
UV_SHP = ROOT / "Files" / "figure2" / "UV_Z_C_P.shp"
RQ_SHP = ROOT / "Files" / "figure2" / "RQ_Z_C_P.shp"
UV_SOURCE_CSV = ROOT / "Files" / "figure2" / "UV.csv"
RQ_SOURCE_CSV = ROOT / "Files" / "figure2" / "RQ.csv"
OUT_DIR = ROOT / "outputs" / "city_distance_workflow"
FIG_DIR = OUT_DIR / "figures"
LOG_PATH = OUT_DIR / "city_level_environmental_inequality_run.log"

METRICS = ["NDVI", "kNDVI", "LST_avg", "LST_day", "LST_night"]
THRESHOLDS = [1, 5, 10]
MAIN_THRESHOLD = 5

GREEN_METRICS = {"NDVI", "kNDVI"}
HEAT_METRICS = {"LST_avg", "LST_day", "LST_night"}

TIER_CANDIDATES = [
    "City_Tier",
    "CityTier",
    "city_tier",
    "CITY_TIER",
    "tier",
    "city_level",
    "city_tier_",
]

KNOWN_TIER_ORDER = [
    "Megacity",
    "Supercity",
    "Tier 1",
    "New Tier 1",
    "Tier 2",
    "Tier 3",
    "Tier 4",
    "Tier 5",
    "港澳台",
    "I",
    "II",
    "III",
    "IV",
    "V",
    "一线城市",
    "新一线城市",
    "二线城市",
    "三线城市",
    "四线城市",
    "五线城市",
    "Other",
    "其他城市",
]

TIER_VALUE_MAP = {
    "一线城市": "Tier 1",
    "新一线城市": "New Tier 1",
    "二线城市": "Tier 2",
    "三线城市": "Tier 3",
    "四线城市": "Tier 4",
    "五线城市": "Tier 5",
    "其他城市": "Other",
}

REGION_MAP = {
    "东部": "East",
    "中部": "Central",
    "西部": "West",
    "东北": "Northeast",
    "东北地区": "Northeast",
    "港澳/台": "Hong Kong/Macao/Taiwan",
    "其他/待定": "Other/Unclassified",
}
REGION_ORDER = ["East", "Central", "West", "Northeast", "Hong Kong/Macao/Taiwan", "Other/Unclassified"]
HMT_CITY_TIER = "港澳台"
HMT_PATTERN = r"Hong\s*Kong|HongKong|Macao|Macau|Taiwan|香港|澳门|澳門|台湾|臺灣|港澳/台"

TIER_COLORS = [
    "#456990",
    "#4C7C92",
    "#6B8F71",
    "#9AA36D",
    "#C2A15D",
    "#C27D5A",
    "#9A9A9A",
    "#8B8C89",
    "#B4B8AB",
]
REGION_COLORS = {
    "East": "#5B8E7D",
    "Central": "#A6A057",
    "West": "#C17C74",
    "Northeast": "#7A88A8",
    "Hong Kong/Macao/Taiwan": "#9A9A9A",
    "Other/Unclassified": "#9A9A9A",
}

CJK_FONT_PATH = next(
    (
        p
        for p in [
            str(_EXTERNAL_ROOT / 'msyh.ttc'),
            str(_EXTERNAL_ROOT / 'simhei.ttf'),
            str(_EXTERNAL_ROOT / 'simsun.ttc'),
        ]
        if Path(p).exists()
    ),
    None,
)
CJK_FONT = fm.FontProperties(fname=CJK_FONT_PATH) if CJK_FONT_PATH else None


@dataclass
class RunLog:
    lines: list[str]

    def add(self, message: str) -> None:
        self.lines.append(message)
        print(message)

    def write(self) -> None:
        LOG_PATH.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def read_csv_flexible(path: Path, **kwargs) -> pd.DataFrame:
    last_error: Exception | None = None
    for enc in ("utf-8", "utf-8-sig", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        f"Could not decode {path}: {last_error}",
    )


def normalize_fid(value) -> str | None:
    if pd.isna(value):
        return None
    try:
        f = float(value)
        if math.isfinite(f) and f.is_integer():
            return str(int(f))
    except Exception:
        pass
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text or None


def make_unit_key(type_value, fid_value) -> str | None:
    fid = normalize_fid(fid_value)
    typ = "" if pd.isna(type_value) else str(type_value).strip()
    if not fid or not typ:
        return None
    return f"{typ}_{fid}"


def ensure_required_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in analysis table: {missing}")


def read_dbf_schema(dbf_path: Path) -> tuple[int, int, int, list[dict]]:
    with dbf_path.open("rb") as f:
        header = f.read(32)
        n_records = struct.unpack("<I", header[4:8])[0]
        header_len = struct.unpack("<H", header[8:10])[0]
        record_len = struct.unpack("<H", header[10:12])[0]
        descriptor = f.read(header_len - 33)
    fields = []
    offset = 1
    for idx in range(0, len(descriptor), 32):
        desc = descriptor[idx : idx + 32]
        if not desc or desc[0] == 13:
            break
        name = desc[:11].split(b"\x00")[0].decode("ascii", "replace")
        field_type = chr(desc[11])
        length = desc[16]
        decimals = desc[17]
        fields.append(
            {
                "field_name": name,
                "field_type": field_type,
                "field_length": length,
                "field_decimals": decimals,
                "offset": offset,
            }
        )
        offset += length
    return n_records, header_len, record_len, fields


def decode_dbf_value(raw: bytes, field_type: str, encoding: str) -> object:
    raw = raw.strip()
    if raw == b"":
        return np.nan
    if field_type in {"N", "F"}:
        text = raw.decode("ascii", "ignore").strip()
        if text == "":
            return np.nan
        try:
            if "." in text:
                return float(text)
            return int(text)
        except ValueError:
            return text
    if field_type == "L":
        return raw[:1].upper() in {b"Y", b"T"}
    return raw.decode(encoding, "replace")


def read_dbf_selected(dbf_path: Path, selected_fields: list[str], encoding: str = "gbk") -> pd.DataFrame:
    n_records, header_len, record_len, fields = read_dbf_schema(dbf_path)
    field_map = {f["field_name"]: f for f in fields}
    selected = [field_map[name] for name in selected_fields if name in field_map]
    rows = []
    with dbf_path.open("rb") as f:
        f.seek(header_len)
        for _ in range(n_records):
            rec = f.read(record_len)
            if not rec or rec[:1] == b"*":
                continue
            row = {}
            for field in selected:
                off = int(field["offset"])
                length = int(field["field_length"])
                row[field["field_name"]] = decode_dbf_value(
                    rec[off : off + length],
                    str(field["field_type"]),
                    encoding,
                )
            rows.append(row)
    return pd.DataFrame(rows)


def audit_shapefile_tier_fields(log: RunLog) -> pd.DataFrame:
    audit_rows = []
    for shp in [UV_SHP, RQ_SHP]:
        dbf = shp.with_suffix(".dbf")
        cpg = shp.with_suffix(".cpg")
        encoding = cpg.read_text(encoding="ascii", errors="ignore").strip() if cpg.exists() else "gbk"
        if encoding.upper() == "GBK":
            encoding = "gbk"
        n_records, _, _, fields = read_dbf_schema(dbf)
        field_names = [f["field_name"] for f in fields]
        log.add(f"{shp.name} record_count={n_records}")
        log.add(f"{shp.name} fields={field_names}")
        candidates = [c for c in TIER_CANDIDATES if c in field_names]
        if not candidates:
            log.add(f"{shp.name} City_Tier candidate fields: none")
            continue
        for cand in candidates:
            values = read_dbf_selected(dbf, [cand], encoding=encoding)
            counts = values[cand].replace("", np.nan).value_counts(dropna=False)
            missing = int(values[cand].isna().sum() + (values[cand] == "").sum())
            unique_values = [str(v) for v in values[cand].dropna().unique()]
            log.add(f"{shp.name} tier_field={cand} missing={missing} unique_values={unique_values}")
            for val, count in counts.items():
                audit_rows.append(
                    {
                        "source_file": str(shp),
                        "field_name": cand,
                        "field_value": val,
                        "record_count": int(count),
                        "missing_count_in_source": missing,
                    }
                )
    audit = pd.DataFrame(audit_rows)
    if not audit.empty:
        audit.to_csv(OUT_DIR / "city_tier_source_field_audit.csv", index=False, encoding="utf-8-sig")
    return audit


def normalize_tier_value(value) -> object:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if not text:
        return np.nan
    return TIER_VALUE_MAP.get(text, text)


def load_dbf_city_tier_attributes(log: RunLog) -> pd.DataFrame:
    frames = []
    for shp, expected_type in [(UV_SHP, "UV"), (RQ_SHP, "RQ")]:
        dbf = shp.with_suffix(".dbf")
        cpg = shp.with_suffix(".cpg")
        encoding = cpg.read_text(encoding="ascii", errors="ignore").strip() if cpg.exists() else "gbk"
        if encoding.upper() == "GBK":
            encoding = "gbk"
        _, _, _, fields = read_dbf_schema(dbf)
        names = [f["field_name"] for f in fields]
        tier_fields = [c for c in TIER_CANDIDATES if c in names]
        if not tier_fields:
            continue
        tier_field = tier_fields[0]
        selected = [x for x in ["FID", "type", tier_field, "city_name"] if x in names]
        src = read_dbf_selected(dbf, selected, encoding=encoding)
        src = src[src["type"].astype(str).str.strip().eq(expected_type)].copy()
        src["unit_uid_norm"] = [make_unit_key(t, f) for t, f in zip(src["type"], src["FID"])]
        src["City_Tier_raw"] = src[tier_field].replace("", np.nan)
        src["City_Tier_source"] = src["City_Tier_raw"].map(normalize_tier_value)
        keep = ["unit_uid_norm", "City_Tier_source", "City_Tier_raw"]
        frames.append(src[keep])
        counts = src["City_Tier_source"].replace("", np.nan).value_counts(dropna=False)
        log.add(f"{shp.name} recovered tier field={tier_field} normalized_values={counts.to_dict()}")
    if not frames:
        return pd.DataFrame(columns=["unit_uid_norm", "City_Tier_source", "City_Tier_raw"])
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["unit_uid_norm"], keep="first")
    return out


def load_source_city_attributes(log: RunLog) -> pd.DataFrame:
    dbf_attrs = load_dbf_city_tier_attributes(log)
    frames = []
    for csv_path, expected_type in [(UV_SOURCE_CSV, "UV"), (RQ_SOURCE_CSV, "RQ")]:
        if not csv_path.exists():
            continue
        head = read_csv_flexible(csv_path, nrows=0)
        log.add(f"{csv_path.name} fields={list(head.columns)}")
        usecols = [c for c in ["FID", "type", "City_Tier", "name", "city_name"] if c in head.columns]
        if not {"FID", "type"}.issubset(usecols):
            continue
        src = read_csv_flexible(csv_path, usecols=usecols, low_memory=False)
        src = src[src["type"].astype(str).str.strip().eq(expected_type)].copy()
        src["unit_uid_norm"] = [make_unit_key(t, f) for t, f in zip(src["type"], src["FID"])]
        rename = {}
        if "City_Tier" in src.columns:
            rename["City_Tier"] = "City_Tier_source"
        if "name" in src.columns:
            rename["name"] = "city_name_source_en"
        if "city_name" in src.columns:
            rename["city_name"] = "city_name_source_raw"
        src = src.rename(columns=rename)
        keep = ["unit_uid_norm"] + [c for c in ["City_Tier_source", "city_name_source_en", "city_name_source_raw"] if c in src.columns]
        frames.append(src[keep])
        if "City_Tier_source" in src.columns:
            counts = src["City_Tier_source"].replace("", np.nan).value_counts(dropna=False)
            log.add(f"{csv_path.name} City_Tier missing={int(src['City_Tier_source'].isna().sum())}")
            log.add(f"{csv_path.name} City_Tier values={counts.to_dict()}")
    if not dbf_attrs.empty:
        return dbf_attrs
    if not frames:
        return pd.DataFrame(columns=["unit_uid_norm", "City_Tier_source", "City_Tier_raw"])
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["unit_uid_norm"], keep="first")
    return out[["unit_uid_norm", "City_Tier_source"]]


def unique_nonmissing(series: pd.Series) -> list:
    vals = series.dropna()
    vals = vals[vals.astype(str).str.strip() != ""]
    return list(pd.unique(vals))


def hong_kong_macao_taiwan_mask(frame: pd.DataFrame) -> pd.Series:
    mask = pd.Series(False, index=frame.index)
    for column in [
        "province_std",
        "city_name_std",
        "city_uid",
        "p_name1",
        "p_region4",
        "p_7",
        "city_name_source_en",
        "city_name_source_raw",
    ]:
        if column in frame.columns:
            mask |= frame[column].astype("string").str.contains(HMT_PATTERN, case=False, regex=True, na=False)
    return mask


def build_city_attributes(df: pd.DataFrame, log: RunLog) -> tuple[pd.DataFrame, bool, bool]:
    attrs = []
    tier_conflicts = []
    region_conflicts = []
    attribute_conflicts = []
    for city_uid, g in df.groupby("city_uid", dropna=False):
        row = {"city_uid": city_uid}
        for col in ["province_std", "city_name_std", "p_region4", "p_7", "City_Tier"]:
            if col not in g.columns:
                continue
            vals = unique_nonmissing(g[col])
            row[col] = vals[0] if len(vals) == 1 else (np.nan if len(vals) == 0 else np.nan)
            row[f"{col}_unique_count"] = len(vals)
            if len(vals) > 1:
                counts = g[col].dropna().astype(str).value_counts().to_dict()
                attribute_conflicts.append(
                    {
                        "city_uid": city_uid,
                        "city_name_std": unique_nonmissing(g.get("city_name_std", pd.Series(dtype=object)))[0]
                        if unique_nonmissing(g.get("city_name_std", pd.Series(dtype=object)))
                        else np.nan,
                        "attribute": col,
                        "values": "; ".join(map(str, vals)),
                        "value_counts": "; ".join(f"{k}:{v}" for k, v in counts.items()),
                    }
                )
                if col == "City_Tier":
                    tier_conflicts.append(attribute_conflicts[-1])
                if col == "p_region4":
                    region_conflicts.append(attribute_conflicts[-1])
        attrs.append(row)
    attr_df = pd.DataFrame(attrs)
    if "City_Tier" in attr_df.columns:
        attr_df["City_Tier_fill_source"] = np.where(attr_df["City_Tier"].notna(), "unit_match_city_unique", "missing")
    if attribute_conflicts:
        pd.DataFrame(attribute_conflicts).to_csv(
            OUT_DIR / "city_attribute_conflicts.csv", index=False, encoding="utf-8-sig"
        )
    pd.DataFrame(tier_conflicts).to_csv(OUT_DIR / "city_tier_conflicts.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(region_conflicts).to_csv(OUT_DIR / "macroregion_conflicts.csv", index=False, encoding="utf-8-sig")
    log.add(f"City_Tier conflict cities={len(tier_conflicts)}")
    log.add(f"p_region4 conflict cities={len(region_conflicts)}")
    tier_ok = "City_Tier" in attr_df.columns and attr_df["City_Tier"].notna().any() and len(tier_conflicts) == 0
    region_ok = "p_region4" in attr_df.columns and attr_df["p_region4"].notna().any() and len(region_conflicts) == 0
    return attr_df, tier_ok, region_ok


def population_weighted_mean(values: pd.Series, weights: pd.Series) -> tuple[float, float]:
    mask = values.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return np.nan, 0.0
    denom = float(weights[mask].sum())
    if denom <= 0:
        return np.nan, denom
    return float((values[mask] * weights[mask]).sum() / denom), denom


def city_type_summary(df: pd.DataFrame, attrs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (city_uid, typ), g in df.groupby(["city_uid", "type"], dropna=False):
        row = {"city_uid": city_uid, "type": typ}
        for metric in METRICS:
            values = pd.to_numeric(g[metric], errors="coerce")
            weights = pd.to_numeric(g["pop_sum"], errors="coerce")
            valid = values.notna()
            row[f"{metric}_valid_unit_count"] = int(valid.sum())
            row[f"{metric}_unweighted_mean"] = float(values[valid].mean()) if valid.any() else np.nan
            row[f"{metric}_median"] = float(values[valid].median()) if valid.any() else np.nan
            wmean, wsum = population_weighted_mean(values, weights)
            row[f"{metric}_population_weighted_mean"] = wmean
            row[f"{metric}_pop_sum_total"] = wsum
        rows.append(row)
    out = pd.DataFrame(rows)
    merge_cols = [
        c
        for c in ["city_uid", "province_std", "city_name_std", "p_region4", "p_7", "City_Tier", "City_Tier_fill_source"]
        if c in attrs.columns
    ]
    out = out.merge(attrs[merge_cols], on="city_uid", how="left")
    return out


def city_level_differences(summary: pd.DataFrame, attrs: pd.DataFrame) -> pd.DataFrame:
    cities = sorted(summary["city_uid"].dropna().unique())
    attr_cols = [
        c
        for c in ["city_uid", "province_std", "city_name_std", "p_region4", "p_7", "City_Tier", "City_Tier_fill_source"]
        if c in attrs.columns
    ]
    rows = []
    lookup = {(r["city_uid"], r["type"]): r for _, r in summary.iterrows()}
    for city_uid in cities:
        row = {"city_uid": city_uid}
        for metric in METRICS:
            uv = lookup.get((city_uid, "UV"))
            rq = lookup.get((city_uid, "RQ"))
            for typ, rec in [("UV", uv), ("RQ", rq)]:
                row[f"{metric}_{typ}_valid_count"] = (
                    int(rec[f"{metric}_valid_unit_count"]) if rec is not None and pd.notna(rec[f"{metric}_valid_unit_count"]) else 0
                )
                row[f"{metric}_{typ}_pop_sum"] = (
                    float(rec[f"{metric}_pop_sum_total"]) if rec is not None and pd.notna(rec[f"{metric}_pop_sum_total"]) else 0.0
                )
            for weight_label, source_col in [
                ("unweighted", "unweighted_mean"),
                ("popweighted", "population_weighted_mean"),
            ]:
                uv_val = uv[f"{metric}_{source_col}"] if uv is not None else np.nan
                rq_val = rq[f"{metric}_{source_col}"] if rq is not None else np.nan
                row[f"delta_{metric}_{weight_label}"] = uv_val - rq_val if pd.notna(uv_val) and pd.notna(rq_val) else np.nan
            uv_count = row[f"{metric}_UV_valid_count"]
            rq_count = row[f"{metric}_RQ_valid_count"]
            for threshold in THRESHOLDS:
                row[f"{metric}_paired_valid_{threshold}"] = int(uv_count >= threshold and rq_count >= threshold)
        rows.append(row)
    out = pd.DataFrame(rows)
    out = out.merge(attrs[attr_cols], on="city_uid", how="left")
    out["p_region4_display"] = out["p_region4"].map(REGION_MAP).fillna(out["p_region4"])
    out["city_label"] = out["city_name_std"]
    out["greenness_deficit"] = -out["delta_NDVI_popweighted"]
    out["heat_excess"] = out["delta_LST_avg_popweighted"]
    out["kNDVI_deficit"] = -out["delta_kNDVI_popweighted"]
    out["LST_day_excess"] = out["delta_LST_day_popweighted"]
    out["LST_night_excess"] = out["delta_LST_night_popweighted"]
    return out


def bootstrap_ci(values: np.ndarray, statistic: str, rng: np.random.Generator) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return np.nan, np.nan
    if n == 1:
        val = float(values[0] if statistic == "mean" else values[0])
        return val, val
    samples = rng.choice(values, size=(BOOTSTRAP_N, n), replace=True)
    if statistic == "mean":
        boots = samples.mean(axis=1)
    elif statistic == "share_negative":
        boots = (samples < 0).mean(axis=1)
    elif statistic == "share_positive":
        boots = (samples > 0).mean(axis=1)
    else:
        raise ValueError(statistic)
    return tuple(np.percentile(boots, [2.5, 97.5]).astype(float))


def summarize_prevalence(diff: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for threshold, metric in itertools.product(THRESHOLDS, METRICS):
        delta_col = f"delta_{metric}_popweighted"
        valid_col = f"{metric}_paired_valid_{threshold}"
        d = pd.to_numeric(diff.loc[diff[valid_col] == 1, delta_col], errors="coerce").dropna()
        values = d.to_numpy(dtype=float)
        n = len(values)
        disadvantage_positive = metric in HEAT_METRICS
        disadv = values > 0 if disadvantage_positive else values < 0
        count = int(disadv.sum()) if n else 0
        share = count / n if n else np.nan
        mean_ci = bootstrap_ci(values, "mean", rng)
        share_stat = "share_positive" if disadvantage_positive else "share_negative"
        share_ci = bootstrap_ci(values, share_stat, rng)
        p_value = stats.binomtest(count, n, p=0.5, alternative="two-sided").pvalue if n else np.nan
        rows.append(
            {
                "threshold": threshold,
                "indicator": metric,
                "paired_city_count": n,
                "mean_delta": float(np.mean(values)) if n else np.nan,
                "median_delta": float(np.median(values)) if n else np.nan,
                "sd_delta": float(np.std(values, ddof=1)) if n > 1 else np.nan,
                "se_delta": float(np.std(values, ddof=1) / math.sqrt(n)) if n > 1 else np.nan,
                "p25": float(np.percentile(values, 25)) if n else np.nan,
                "p75": float(np.percentile(values, 75)) if n else np.nan,
                "minimum": float(np.min(values)) if n else np.nan,
                "maximum": float(np.max(values)) if n else np.nan,
                "disadvantaged_city_count": count,
                "disadvantaged_city_share": share,
                "mean_delta_ci_lower": mean_ci[0],
                "mean_delta_ci_upper": mean_ci[1],
                "disadvantaged_share_ci_lower": share_ci[0],
                "disadvantaged_share_ci_upper": share_ci[1],
                "binomial_test_p_value": p_value,
                "disadvantaged_direction": "delta > 0" if disadvantage_positive else "delta < 0",
            }
        )
    return pd.DataFrame(rows)


def ordered_categories(values: pd.Series, known_order: list[str]) -> list[str]:
    present = [str(v) for v in values.dropna().unique() if str(v).strip()]
    ordered = [x for x in known_order if x in present]
    remainder = [x for x in present if x not in ordered]
    return ordered + remainder


def grouped_summary(diff: pd.DataFrame, group_col: str, group_order: list[str] | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    order = group_order or ordered_categories(diff[group_col], [])
    for threshold, metric in itertools.product(THRESHOLDS, METRICS):
        delta_col = f"delta_{metric}_popweighted"
        valid_col = f"{metric}_paired_valid_{threshold}"
        data = diff.loc[diff[valid_col] == 1, [group_col, delta_col]].copy()
        data = data.dropna(subset=[group_col, delta_col])
        for group in order:
            values = pd.to_numeric(data.loc[data[group_col].astype(str).eq(str(group)), delta_col], errors="coerce").dropna().to_numpy(float)
            ci = bootstrap_ci(values, "mean", rng)
            rows.append(
                {
                    group_col: group,
                    "threshold": threshold,
                    "indicator": metric,
                    "city_count": len(values),
                    "mean_delta": float(np.mean(values)) if len(values) else np.nan,
                    "median_delta": float(np.median(values)) if len(values) else np.nan,
                    "sd_delta": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
                    "p25": float(np.percentile(values, 25)) if len(values) else np.nan,
                    "p75": float(np.percentile(values, 75)) if len(values) else np.nan,
                    "bootstrap_ci_lower": ci[0],
                    "bootstrap_ci_upper": ci[1],
                }
            )
    return pd.DataFrame(rows)


def ols_hc3(y: np.ndarray, groups: list[str], order: list[str]) -> pd.DataFrame:
    keep = np.isfinite(y) & pd.Series(groups).notna().to_numpy()
    y = y[keep]
    groups = list(np.array(groups, dtype=object)[keep])
    present_order = [g for g in order if g in set(groups)]
    if len(y) < 3 or len(present_order) < 2:
        return pd.DataFrame()
    reference = present_order[0]
    x_cols = ["Intercept"] + [f"C(group)[T.{g}]" for g in present_order[1:]]
    X = np.ones((len(y), len(x_cols)))
    for j, g in enumerate(present_order[1:], start=1):
        X[:, j] = np.array([1.0 if x == g else 0.0 for x in groups])
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    residual = y - X @ beta
    hat = np.sum((X @ xtx_inv) * X, axis=1)
    denom = np.clip(1 - hat, 1e-12, None)
    meat = X.T @ ((residual / denom)[:, None] ** 2 * X)
    cov = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.clip(np.diag(cov), 0, np.inf))
    df_resid = max(len(y) - X.shape[1], 1)
    tcrit = stats.t.ppf(0.975, df_resid)
    tvals = beta / se
    pvals = 2 * stats.t.sf(np.abs(tvals), df_resid)
    return pd.DataFrame(
        {
            "term": x_cols,
            "reference_group": reference,
            "coefficient": beta,
            "standard_error": se,
            "ci_lower": beta - tcrit * se,
            "ci_upper": beta + tcrit * se,
            "p_value": pvals,
            "n": len(y),
            "df_resid": df_resid,
        }
    )


def model_tables(diff: pd.DataFrame, group_col: str, group_order: list[str]) -> tuple[pd.DataFrame, str]:
    rows = []
    text_blocks = []
    for threshold, metric in itertools.product(THRESHOLDS, METRICS):
        delta_col = f"delta_{metric}_popweighted"
        valid_col = f"{metric}_paired_valid_{threshold}"
        data = diff.loc[diff[valid_col] == 1, [group_col, delta_col]].dropna().copy()
        data[group_col] = data[group_col].astype(str)
        order = [g for g in group_order if g in set(data[group_col])]
        if len(order) < 2:
            continue
        model = ols_hc3(data[delta_col].to_numpy(float), data[group_col].tolist(), order)
        if model.empty:
            continue
        groups = [data.loc[data[group_col] == g, delta_col].to_numpy(float) for g in order if (data[group_col] == g).sum() > 0]
        if len(groups) >= 2 and all(len(x) > 0 for x in groups):
            kw_stat, kw_p = stats.kruskal(*groups)
        else:
            kw_stat, kw_p = np.nan, np.nan
        model.insert(0, "group_variable", group_col)
        model.insert(1, "threshold", threshold)
        model.insert(2, "indicator", metric)
        model["kruskal_wallis_statistic"] = kw_stat
        model["kruskal_wallis_p_value"] = kw_p
        rows.append(model)
        text_blocks.append(
            f"{group_col} | threshold={threshold} | indicator={metric} | n={len(data)} | "
            f"reference={order[0]} | Kruskal-Wallis H={kw_stat:.4g}, p={kw_p:.4g}"
        )
        for _, r in model.iterrows():
            text_blocks.append(
                f"  {r['term']}: beta={r['coefficient']:.6g}, HC3 SE={r['standard_error']:.6g}, "
                f"95% CI [{r['ci_lower']:.6g}, {r['ci_upper']:.6g}], p={r['p_value']:.6g}"
            )
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return out, "\n".join(text_blocks) + ("\n" if text_blocks else "")


def setup_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Microsoft YaHei", "SimHei", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7,
            "axes.unicode_minus": False,
        }
    )


def contains_cjk(text: str) -> bool:
    return any("\u3400" <= ch <= "\u9fff" for ch in str(text))


def value_ci_for_plot(values: pd.Series) -> tuple[float, float, float]:
    arr = pd.to_numeric(values, errors="coerce").dropna().to_numpy(float)
    mean = float(np.mean(arr)) if len(arr) else np.nan
    if len(arr) <= 1:
        return mean, mean, mean
    rng = np.random.default_rng(SEED)
    lo, hi = bootstrap_ci(arr, "mean", rng)
    return mean, lo, hi


def add_inset_bar(ax, data: pd.DataFrame, group_col: str, value_col: str, order: list[str], colors: dict[str, str], title: str, loc: str) -> None:
    if data.empty or group_col not in data.columns:
        return
    groups = [g for g in order if g in set(data[group_col].dropna().astype(str))]
    if not groups:
        return
    if loc == "upper_left":
        rect = [0.055, 0.61, 0.31, 0.31]
    elif loc == "upper_right":
        rect = [0.66, 0.61, 0.31, 0.31]
    elif loc == "lower_right":
        rect = [0.66, 0.12, 0.31, 0.31]
    else:
        rect = [0.055, 0.12, 0.31, 0.31]
    iax = ax.inset_axes(rect)
    def short_group_label(group: str) -> str:
        mapping = {
            "Tier 1": "T1",
            "New Tier 1": "New T1",
            "Tier 2": "T2",
            "Tier 3": "T3",
            "Tier 4": "T4",
            "Tier 5": "T5",
            "Northeast": "NE",
            "Hong Kong/Macao/Taiwan": "HK/MO/TW",
            "Other/Unclassified": "Other",
        }
        return mapping.get(str(group), str(group))

    means, lows, highs, labels = [], [], [], []
    for g in groups:
        vals = data.loc[data[group_col].astype(str).eq(str(g)), value_col]
        mean, lo, hi = value_ci_for_plot(vals)
        means.append(mean)
        lows.append(mean - lo if pd.notna(mean) and pd.notna(lo) else 0)
        highs.append(hi - mean if pd.notna(mean) and pd.notna(hi) else 0)
        labels.append(f"{short_group_label(g)}\nn={vals.notna().sum()}")
    x = np.arange(len(groups))
    iax.bar(x, means, color=[colors.get(g, "#A8A8A8") for g in groups], edgecolor="none", width=0.72)
    iax.errorbar(x, means, yerr=[lows, highs], fmt="none", ecolor="#333333", elinewidth=0.6, capsize=2, capthick=0.6)
    iax.axhline(0, color="#BDBDBD", linestyle=(0, (3, 2)), linewidth=0.6, zorder=0)
    iax.set_title(title, fontsize=7.5, pad=2)
    iax.set_xticks(x)
    iax.set_xticklabels(labels, fontsize=6.2)
    iax.tick_params(axis="y", labelsize=6.5, length=2)
    iax.tick_params(axis="x", length=0)
    for spine in iax.spines.values():
        spine.set_visible(True)
        spine.set_color("#D0D0D0")
        spine.set_linewidth(0.5)
    iax.set_facecolor((1, 1, 1, 0.94))


def choose_labels(plot_df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    selected = set(plot_df.nlargest(5, value_col)["city_uid"])
    selected.update(plot_df.nsmallest(3, value_col)["city_uid"])
    for key in ["Beijing", "Shanghai", "Guangzhou", "Shenzhen", "北京", "上海", "广州", "深圳"]:
        hit = plot_df[
            plot_df["city_label"].astype(str).str.contains(key, case=False, na=False)
            | plot_df["city_name_std"].astype(str).str.contains(key, case=False, na=False)
            | plot_df["city_uid"].astype(str).str.contains(key, case=False, na=False)
        ]
        if not hit.empty:
            selected.add(hit.iloc[0]["city_uid"])
    labelled = plot_df[plot_df["city_uid"].isin(selected)].copy()
    labelled = labelled.sort_values(value_col)
    if len(labelled) > 12:
        labelled = pd.concat([labelled.head(3), labelled.tail(7), labelled.iloc[[len(labelled) // 2, -2]]]).drop_duplicates("city_uid").head(12)
    return labelled


def draw_ranked_panel(
    ax,
    diff: pd.DataFrame,
    value_col: str,
    valid_metric: str,
    y_label: str,
    panel_label: str,
    tier_order: list[str],
    region_order: list[str],
    tier_color_map: dict[str, str],
    tier_ok: bool,
    region_ok: bool,
    statement_template: str,
) -> tuple[pd.DataFrame, list[str]]:
    valid_col = f"{valid_metric}_paired_valid_{MAIN_THRESHOLD}"
    plot_df = diff.loc[diff[valid_col] == 1].copy()
    plot_df = plot_df[np.isfinite(pd.to_numeric(plot_df[value_col], errors="coerce"))].copy()
    plot_df[value_col] = pd.to_numeric(plot_df[value_col], errors="coerce")
    plot_df = plot_df.sort_values(value_col, ascending=True).reset_index(drop=True)
    n = len(plot_df)
    plot_df["rank"] = np.arange(1, n + 1)
    plot_df["city_percentile_rank"] = 100 * (plot_df["rank"] - 1) / max(n - 1, 1)
    if tier_ok:
        colors = plot_df["City_Tier"].astype(str).map(tier_color_map).fillna("#A8A8A8")
    else:
        colors = "#8A8F98"
    width = 100 / max(n - 1, 1) * 0.94
    ax.bar(plot_df["city_percentile_rank"], plot_df[value_col], width=width, color=colors, edgecolor="none", align="center")
    ax.axhline(0, color="#BDBDBD", linestyle=(0, (3, 2)), linewidth=0.8, zorder=0)
    ax.set_xlim(-1, 101)
    finite = plot_df[value_col].to_numpy(float)
    ymin, ymax = float(np.nanmin(finite)), float(np.nanmax(finite))
    yrange = ymax - ymin if ymax > ymin else max(abs(ymax), 1.0)
    ax.set_ylim(ymin - yrange * 0.22, ymax + yrange * 0.42)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("City percentile rank")
    ax.set_ylabel(y_label)
    ax.grid(False)
    ax.text(-0.075, 1.035, panel_label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    disadvantage_share = (plot_df[value_col] > 0).mean() if n else np.nan
    ax.text(
        0.405,
        0.965,
        statement_template.format(share=disadvantage_share * 100, n=n),
        transform=ax.transAxes,
        fontsize=8,
        va="top",
        ha="left",
    )
    labelled = choose_labels(plot_df, value_col)
    labelled_names = []
    left_stack = 0
    right_stack = 0
    for idx, (_, r) in enumerate(labelled.iterrows()):
        label = str(r["city_label"] if pd.notna(r["city_label"]) else r["city_name_std"])
        labelled_names.append(label)
        sign = 1 if r[value_col] >= 0 else -1
        textcoords = "offset points"
        ha = "center"
        va = "bottom" if sign > 0 else "top"
        if r["city_percentile_rank"] > 90:
            offset_x = -28 - (right_stack % 2) * 10
            offset_y = sign * (13 + right_stack * 13)
            ha = "right"
            right_stack += 1
        elif r["city_percentile_rank"] < 10:
            offset_x = 7 + left_stack * 4.2
            offset_y = ymin + yrange * (0.055 + left_stack * 0.062)
            textcoords = "data"
            ha = "left"
            va = "center"
            left_stack += 1
        else:
            offset_x = -12 if r["city_percentile_rank"] > 70 else (12 if r["city_percentile_rank"] < 30 else 0)
            offset_y = sign * (12 + (idx % 3) * 7)
            ha = "right" if offset_x < 0 else ("left" if offset_x > 0 else "center")
        ax.annotate(
            label,
            xy=(r["city_percentile_rank"], r[value_col]),
            xytext=(offset_x, offset_y),
            textcoords=textcoords,
            fontsize=6.7,
            fontproperties=CJK_FONT if contains_cjk(label) and CJK_FONT is not None else None,
            ha=ha,
            va=va,
            clip_on=False,
            arrowprops={"arrowstyle": "-", "linewidth": 0.45, "color": "#666666", "shrinkA": 0, "shrinkB": 0},
        )
    if tier_ok:
        add_inset_bar(
            ax,
            plot_df.dropna(subset=["City_Tier"]),
            "City_Tier",
            value_col,
            tier_order,
            tier_color_map,
            "Average by city tier",
            "upper_left",
        )
        handles = [
            mpl.patches.Patch(color=tier_color_map[t], label=t)
            for t in tier_order
            if t in set(plot_df["City_Tier"].dropna().astype(str))
        ]
        if handles:
            ax.legend(handles=handles, title="City tier", title_fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    if region_ok:
        region_colors = {r: REGION_COLORS.get(r, "#A0A0A0") for r in region_order}
        add_inset_bar(
            ax,
            plot_df.dropna(subset=["p_region4_display"]),
            "p_region4_display",
            value_col,
            region_order,
            region_colors,
            "Average by macroregion",
            "lower_right" if ymax > 0 else "upper_right",
        )
    plot_df["labelled"] = plot_df["city_uid"].isin(labelled["city_uid"])
    return plot_df, labelled_names


def save_figure(fig: mpl.figure.Figure, base: Path) -> None:
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")


def make_ranked_figures(diff: pd.DataFrame, tier_ok: bool, region_ok: bool) -> tuple[dict[str, pd.DataFrame], dict[str, list[str]]]:
    setup_matplotlib()
    tier_order = ordered_categories(diff.get("City_Tier", pd.Series(dtype=object)), KNOWN_TIER_ORDER)
    tier_color_map = {tier: TIER_COLORS[i % len(TIER_COLORS)] for i, tier in enumerate(tier_order)}
    region_order = [r for r in REGION_ORDER if r in set(diff["p_region4_display"].dropna().astype(str))]
    region_order += [r for r in diff["p_region4_display"].dropna().astype(str).unique() if r not in region_order]
    specs = [
        ("55_city_ranked_greenness_deficit", "greenness_deficit", "NDVI", "Greenness deficit (RQ - UV)", "a", "{share:.1f}% of cities had lower NDVI in UVs\nn = {n}"),
        ("56_city_ranked_heat_excess", "heat_excess", "LST_avg", "Heat excess (UV - RQ, deg C)", "b", "{share:.1f}% of cities had higher LST in UVs\nn = {n}"),
        ("58_city_ranked_kNDVI_deficit", "kNDVI_deficit", "kNDVI", "kNDVI deficit (RQ - UV)", "a", "{share:.1f}% of cities had lower kNDVI in UVs\nn = {n}"),
        ("59_city_ranked_LST_day_excess", "LST_day_excess", "LST_day", "Daytime heat excess (UV - RQ, deg C)", "a", "{share:.1f}% of cities had higher daytime LST in UVs\nn = {n}"),
        ("60_city_ranked_LST_night_excess", "LST_night_excess", "LST_night", "Nighttime heat excess (UV - RQ, deg C)", "a", "{share:.1f}% of cities had higher nighttime LST in UVs\nn = {n}"),
    ]
    plotdata = {}
    labels = {}
    for base_name, value_col, valid_metric, y_label, panel, statement in specs:
        fig, ax = plt.subplots(figsize=(7.1, 3.1))
        pdf, labelled = draw_ranked_panel(
            ax,
            diff,
            value_col,
            valid_metric,
            y_label,
            panel,
            tier_order,
            region_order,
            tier_color_map,
            tier_ok,
            region_ok,
            statement,
        )
        fig.subplots_adjust(right=0.82, left=0.08, bottom=0.16, top=0.94)
        save_figure(fig, FIG_DIR / base_name)
        plt.close(fig)
        plotdata[value_col] = pdf
        labels[value_col] = labelled
        if base_name in {"55_city_ranked_greenness_deficit", "56_city_ranked_heat_excess"}:
            pdf.to_csv(FIG_DIR / f"{base_name}_plotdata.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 6.35))
    for ax, spec in zip(
        axes,
        [
            ("greenness_deficit", "NDVI", "Greenness deficit (RQ - UV)", "a", "{share:.1f}% of cities had lower NDVI in UVs\nn = {n}"),
            ("heat_excess", "LST_avg", "Heat excess (UV - RQ, deg C)", "b", "{share:.1f}% of cities had higher LST in UVs\nn = {n}"),
        ],
    ):
        draw_ranked_panel(ax, diff, spec[0], spec[1], spec[2], spec[3], tier_order, region_order, tier_color_map, tier_ok, region_ok, spec[4])
    fig.subplots_adjust(right=0.82, left=0.08, bottom=0.08, top=0.97, hspace=0.36)
    save_figure(fig, FIG_DIR / "57_city_ranked_environmental_disadvantage")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.25))
    for ax, spec in zip(
        axes,
        [
            ("greenness_deficit", "NDVI", "Greenness deficit (RQ - UV)", "a", "{share:.1f}% lower NDVI in UVs\nn = {n}"),
            ("heat_excess", "LST_avg", "Heat excess (UV - RQ, deg C)", "b", "{share:.1f}% higher LST in UVs\nn = {n}"),
        ],
    ):
        draw_ranked_panel(ax, diff, spec[0], spec[1], spec[2], spec[3], tier_order, region_order, tier_color_map, tier_ok, region_ok, spec[4])
    fig.subplots_adjust(right=0.88, left=0.07, bottom=0.17, top=0.93, wspace=0.42)
    fig.savefig(FIG_DIR / "57_city_ranked_environmental_disadvantage_horizontal.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIG_DIR / "57_city_ranked_environmental_disadvantage_horizontal.pdf", bbox_inches="tight")
    plt.close(fig)
    return plotdata, labels


def build_quality_check(df: pd.DataFrame, summary: pd.DataFrame, diff: pd.DataFrame, prevalence: pd.DataFrame, plotdata: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for metric in METRICS:
        for threshold in THRESHOLDS:
            rows.append(
                {
                    "check_item": f"{metric}_paired_valid_{threshold}_city_count",
                    "value": int(diff[f"{metric}_paired_valid_{threshold}"].sum()),
                    "status": "ok",
                    "detail": "City count with UV and RQ each meeting threshold.",
                }
            )
    type_presence = df.groupby("city_uid")["type"].agg(lambda s: ",".join(sorted(set(s.dropna().astype(str)))))
    rows.append(
        {
            "check_item": "cities_only_uv",
            "value": int((type_presence == "UV").sum()),
            "status": "ok" if int((type_presence == "UV").sum()) == 0 else "review",
            "detail": "Cities with UV records but no RQ records.",
        }
    )
    rows.append(
        {
            "check_item": "cities_only_rq",
            "value": int((type_presence == "RQ").sum()),
            "status": "ok" if int((type_presence == "RQ").sum()) == 0 else "review",
            "detail": "Cities with RQ records but no UV records.",
        }
    )
    zero_denoms = []
    for metric in METRICS:
        count = int(((summary[f"{metric}_valid_unit_count"] > 0) & (summary[f"{metric}_pop_sum_total"] <= 0)).sum())
        zero_denoms.append(count)
        rows.append({"check_item": f"{metric}_population_weight_denominator_zero", "value": count, "status": "ok" if count == 0 else "review", "detail": "City-type metric rows with valid values but no positive population weights."})
    numeric = diff.select_dtypes(include=[np.number])
    inf_count = int(np.isinf(numeric.to_numpy()).sum())
    rows.append({"check_item": "infinite_values_in_city_difference", "value": inf_count, "status": "ok" if inf_count == 0 else "review", "detail": "Infinite values in city-level difference table."})
    rows.append({"check_item": "cities_with_multiple_City_Tier", "value": int((diff.get("City_Tier_unique_count", pd.Series(dtype=float)) > 1).sum()) if "City_Tier_unique_count" in diff.columns else 0, "status": "ok", "detail": "Tracked through conflict output when present."})
    rows.append({"check_item": "cities_with_multiple_p_region4", "value": int((diff.get("p_region4_unique_count", pd.Series(dtype=float)) > 1).sum()) if "p_region4_unique_count" in diff.columns else 0, "status": "ok", "detail": "Tracked through macroregion_conflicts.csv."})
    rows.append({"check_item": "distance_valid_filter_applied", "value": "no", "status": "ok", "detail": f"Input rows retained: {len(df)}; distance_valid=0 rows retained: {int((df['distance_valid'] == 0).sum()) if 'distance_valid' in df.columns else 'NA'}."})
    if "p_region4" in df.columns:
        hk_mask = df["p_region4"].astype(str).isin(["港澳/台", "其他/待定"]) | df["city_uid"].astype(str).str.contains(
            "HongKong|Taiwan|Macao|Macau", case=False, regex=True, na=False
        )
    else:
        hk_mask = df["city_uid"].astype(str).str.contains("HongKong|Taiwan|Macao|Macau", case=False, regex=True, na=False)
    rows.append({"check_item": "hong_kong_taiwan_or_other_unclassified_records_retained", "value": int(hk_mask.sum()), "status": "ok", "detail": f"Cities retained: {int(df.loc[hk_mask, 'city_uid'].nunique())}."})
    no_center = df["distance_valid"].eq(0) if "distance_valid" in df.columns else pd.Series(False, index=df.index)
    rows.append({"check_item": "no_center_or_invalid_distance_records_retained", "value": int(no_center.sum()), "status": "ok", "detail": f"Cities retained: {int(df.loc[no_center, 'city_uid'].nunique())}."})
    for value_col, metric in [("greenness_deficit", "NDVI"), ("heat_excess", "LST_avg")]:
        n_plot = len(plotdata.get(value_col, pd.DataFrame()))
        n_valid = int(diff[f"{metric}_paired_valid_{MAIN_THRESHOLD}"].sum())
        rows.append({"check_item": f"{value_col}_plot_city_count_matches_paired_valid_5", "value": f"{n_plot}/{n_valid}", "status": "ok" if n_plot == n_valid else "review", "detail": "Sorting plot rows versus paired_valid_5 count."})
        p = plotdata.get(value_col, pd.DataFrame())
        duplicate_count = int(p["city_uid"].duplicated().sum()) if not p.empty else 0
        rows.append({"check_item": f"{value_col}_each_city_once", "value": duplicate_count, "status": "ok" if duplicate_count == 0 else "review", "detail": "Duplicate city_uid count in plot data."})
    for metric, value_col in [("NDVI", "greenness_deficit"), ("LST_avg", "heat_excess")]:
        p = plotdata.get(value_col, pd.DataFrame())
        if not p.empty:
            share_plot = float((p[value_col] > 0).mean())
            row = prevalence[(prevalence["threshold"] == MAIN_THRESHOLD) & (prevalence["indicator"] == metric)]
            share_summary = float(row["disadvantaged_city_share"].iloc[0]) if not row.empty else np.nan
            rows.append({"check_item": f"{metric}_disadvantage_share_matches_prevalence_summary", "value": f"{share_plot:.8f}/{share_summary:.8f}", "status": "ok" if abs(share_plot - share_summary) < 1e-10 else "review", "detail": "Plot disadvantage share versus table 50."})
    rows.append({"check_item": "existing_distance_gradient_outputs_modified", "value": "not modified by this script", "status": "ok", "detail": "The script only writes city-level files numbered 48-62 plus audit/log files."})
    return pd.DataFrame(rows)


def city_attribute_template(attrs: pd.DataFrame) -> pd.DataFrame:
    cols = ["city_uid", "province_std", "city_name_std"]
    present = attrs[[c for c in cols if c in attrs.columns]].copy()
    present["City_Tier"] = np.nan
    present["city_population"] = np.nan
    present["city_size_class"] = np.nan
    return present.drop_duplicates("city_uid")


def write_summary_text(
    diff: pd.DataFrame,
    prevalence: pd.DataFrame,
    tier_summary: pd.DataFrame | None,
    tier_models: pd.DataFrame | None,
    region_summary: pd.DataFrame | None,
    region_models: pd.DataFrame | None,
    labels: dict[str, list[str]],
    tier_ok: bool,
    region_ok: bool,
) -> str:
    lines = []
    def prev(metric: str, threshold: int = MAIN_THRESHOLD) -> pd.Series:
        return prevalence[(prevalence["indicator"] == metric) & (prevalence["threshold"] == threshold)].iloc[0]
    ndvi = prev("NDVI")
    kndvi = prev("kNDVI")
    lst = prev("LST_avg")
    day = prev("LST_day")
    night = prev("LST_night")
    lines.append("City-level environmental inequality summary")
    lines.append("")
    lines.append(f"NDVI paired cities (paired_valid_5): {int(ndvi['paired_city_count'])}.")
    lines.append(f"Cities where UV had lower NDVI than RQ: {int(ndvi['disadvantaged_city_count'])} ({ndvi['disadvantaged_city_share'] * 100:.1f}%).")
    lines.append(f"kNDVI consistency: {int(kndvi['disadvantaged_city_count'])}/{int(kndvi['paired_city_count'])} cities ({kndvi['disadvantaged_city_share'] * 100:.1f}%) show lower kNDVI in UVs.")
    lines.append(f"LST_avg paired cities (paired_valid_5): {int(lst['paired_city_count'])}.")
    lines.append(f"Cities where UV had higher LST_avg than RQ: {int(lst['disadvantaged_city_count'])} ({lst['disadvantaged_city_share'] * 100:.1f}%).")
    lines.append(f"Day/night consistency: LST_day {int(day['disadvantaged_city_count'])}/{int(day['paired_city_count'])} ({day['disadvantaged_city_share'] * 100:.1f}%); LST_night {int(night['disadvantaged_city_count'])}/{int(night['paired_city_count'])} ({night['disadvantaged_city_share'] * 100:.1f}%).")
    lines.append("")
    if tier_ok and tier_summary is not None and not tier_summary.empty:
        lines.append("Average greenness_deficit by City_Tier:")
        ts = tier_summary[(tier_summary["threshold"] == MAIN_THRESHOLD) & (tier_summary["indicator"] == "NDVI")].copy()
        for _, r in ts.iterrows():
            lines.append(f"  {r['City_Tier']}: {-r['mean_delta']:.6g} (n={int(r['city_count'])})")
        lines.append("Average heat_excess by City_Tier:")
        ts = tier_summary[(tier_summary["threshold"] == MAIN_THRESHOLD) & (tier_summary["indicator"] == "LST_avg")].copy()
        for _, r in ts.iterrows():
            lines.append(f"  {r['City_Tier']}: {r['mean_delta']:.6g} (n={int(r['city_count'])})")
        if tier_models is not None and not tier_models.empty:
            for metric in ["NDVI", "LST_avg"]:
                m = tier_models[(tier_models["threshold"] == MAIN_THRESHOLD) & (tier_models["indicator"] == metric)]
                if not m.empty:
                    kw = m.iloc[0]
                    lines.append(f"City_Tier model {metric}: reference={kw['reference_group']}; Kruskal-Wallis p={kw['kruskal_wallis_p_value']:.6g}.")
    else:
        lines.append("City_Tier analysis skipped because a unique usable City_Tier was not available for all city-level grouping needs.")
    lines.append("")
    if region_ok and region_summary is not None and not region_summary.empty:
        lines.append("Average greenness_deficit by p_region4:")
        rs = region_summary[(region_summary["threshold"] == MAIN_THRESHOLD) & (region_summary["indicator"] == "NDVI")].copy()
        for _, r in rs.iterrows():
            lines.append(f"  {r['p_region4_display']}: {-r['mean_delta']:.6g} (n={int(r['city_count'])})")
        lines.append("Average heat_excess by p_region4:")
        rs = region_summary[(region_summary["threshold"] == MAIN_THRESHOLD) & (region_summary["indicator"] == "LST_avg")].copy()
        for _, r in rs.iterrows():
            lines.append(f"  {r['p_region4_display']}: {r['mean_delta']:.6g} (n={int(r['city_count'])})")
        if region_models is not None and not region_models.empty:
            for metric in ["NDVI", "LST_avg"]:
                m = region_models[(region_models["threshold"] == MAIN_THRESHOLD) & (region_models["indicator"] == metric)]
                if not m.empty:
                    kw = m.iloc[0]
                    lines.append(f"p_region4 model {metric}: reference={kw['reference_group']}; Kruskal-Wallis p={kw['kruskal_wallis_p_value']:.6g}.")
    else:
        lines.append("Macroregion analysis skipped because p_region4 had conflicts or was unavailable.")
    lines.append("")
    for metric in METRICS:
        vals = []
        for threshold in THRESHOLDS:
            r = prevalence[(prevalence["indicator"] == metric) & (prevalence["threshold"] == threshold)].iloc[0]
            vals.append(f"paired_valid_{threshold}: n={int(r['paired_city_count'])}, share={r['disadvantaged_city_share'] * 100:.1f}%")
        lines.append(f"{metric} threshold sensitivity: " + "; ".join(vals))
    lines.append("")
    lines.append("Labelled cities in ranked greenness plot: " + "; ".join(labels.get("greenness_deficit", [])))
    lines.append("Labelled cities in ranked heat plot: " + "; ".join(labels.get("heat_excess", [])))
    lines.append("")
    lines.append("This summary reports city-scale UV-RQ differences only. It does not use distance gradients and does not provide mechanism interpretation.")
    text = "\n".join(lines) + "\n"
    (OUT_DIR / "62_city_level_environmental_inequality_summary.txt").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for stale in ["city_attributes_template.csv", "city_attribute_conflicts.csv"]:
        stale_path = OUT_DIR / stale
        if stale_path.exists():
            stale_path.unlink()
    log = RunLog([])
    log.add("Starting city-level environmental inequality analysis.")
    log.add(f"Input analysis table: {INPUT_ANALYSIS}")
    log.add(f"Output directory: {OUT_DIR}")
    log.add(f"Figure directory: {FIG_DIR}")
    audit_shapefile_tier_fields(log)
    df = read_csv_flexible(INPUT_ANALYSIS, low_memory=False)
    log.add(f"Analysis table rows={len(df)} columns={list(df.columns)}")
    required = ["FID", "unit_uid", "type", "city_uid", "province_std", "city_name_std", "p_region4", "p_7", "pop_sum", "distance_valid"] + METRICS
    ensure_required_columns(df, required)
    before_filter = len(df)
    df = df[df["city_uid"].notna() & df["type"].isin(["UV", "RQ"])].copy()
    log.add(f"Rows retained after valid city_uid and UV/RQ type filter={len(df)}; removed={before_filter - len(df)}")
    df["unit_uid_norm"] = [make_unit_key(t, f) for t, f in zip(df["type"], df["FID"])]
    source_attrs = load_source_city_attributes(log)
    if not source_attrs.empty and "City_Tier_source" in source_attrs.columns:
        df = df.merge(source_attrs, on="unit_uid_norm", how="left")
        df["City_Tier"] = df["City_Tier_source"].replace("", np.nan)
        if "City_Tier_raw" in df.columns:
            df["City_Tier_raw"] = df["City_Tier_raw"].replace("", np.nan)
        log.add(f"City_Tier recovered by unit_uid: nonmissing_records={int(df['City_Tier'].notna().sum())}, missing_records={int(df['City_Tier'].isna().sum())}")
    else:
        df["City_Tier"] = np.nan
        log.add("City_Tier not found in source CSV files; tier analysis will be skipped unless other source provides it.")
    hmt_mask = hong_kong_macao_taiwan_mask(df)
    df.loc[hmt_mask, "City_Tier"] = HMT_CITY_TIER
    log.add(f"Hong Kong/Macao/Taiwan records assigned to City_Tier={HMT_CITY_TIER}: {int(hmt_mask.sum())}")
    attrs, tier_ok, region_ok = build_city_attributes(df, log)
    if not tier_ok:
        city_attribute_template(attrs).to_csv(OUT_DIR / "city_attributes_template.csv", index=False, encoding="utf-8-sig")
        log.add("Wrote city_attributes_template.csv because City_Tier could not be used without conflicts/missingness.")
    summary = city_type_summary(df, attrs)
    summary.to_csv(OUT_DIR / "48_city_type_environment_summary.csv", index=False, encoding="utf-8-sig")
    diff = city_level_differences(summary, attrs)
    attr_unique_cols = [c for c in attrs.columns if c.endswith("_unique_count")]
    if attr_unique_cols:
        diff = diff.merge(attrs[["city_uid"] + attr_unique_cols], on="city_uid", how="left", suffixes=("", "_attr"))
    diff.to_csv(OUT_DIR / "49_city_level_environmental_difference.csv", index=False, encoding="utf-8-sig")
    prevalence = summarize_prevalence(diff)
    prevalence.to_csv(OUT_DIR / "50_city_level_prevalence_summary.csv", index=False, encoding="utf-8-sig")
    tier_summary = pd.DataFrame()
    tier_models = pd.DataFrame()
    tier_text = ""
    if tier_ok:
        tier_order = ordered_categories(diff["City_Tier"], KNOWN_TIER_ORDER)
        tier_summary = grouped_summary(diff.dropna(subset=["City_Tier"]), "City_Tier", tier_order)
        tier_summary.to_csv(OUT_DIR / "51_city_tier_environmental_difference_summary.csv", index=False, encoding="utf-8-sig")
        tier_models, tier_text = model_tables(diff.dropna(subset=["City_Tier"]), "City_Tier", tier_order)
        tier_models.to_csv(OUT_DIR / "52_city_tier_environmental_models.csv", index=False, encoding="utf-8-sig")
        (OUT_DIR / "52_city_tier_environmental_models.txt").write_text(tier_text, encoding="utf-8")
    else:
        pd.DataFrame().to_csv(OUT_DIR / "51_city_tier_environmental_difference_summary.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame().to_csv(OUT_DIR / "52_city_tier_environmental_models.csv", index=False, encoding="utf-8-sig")
        (OUT_DIR / "52_city_tier_environmental_models.txt").write_text("City_Tier models skipped.\n", encoding="utf-8")
    region_summary = pd.DataFrame()
    region_models = pd.DataFrame()
    region_text = ""
    if region_ok:
        region_order = [r for r in REGION_ORDER if r in set(diff["p_region4_display"].dropna().astype(str))]
        region_order += [r for r in diff["p_region4_display"].dropna().astype(str).unique() if r not in region_order]
        region_summary = grouped_summary(diff.dropna(subset=["p_region4_display"]), "p_region4_display", region_order)
        region_summary.to_csv(OUT_DIR / "53_macroregion_environmental_difference_summary.csv", index=False, encoding="utf-8-sig")
        region_models, region_text = model_tables(diff.dropna(subset=["p_region4_display"]), "p_region4_display", region_order)
        region_models.to_csv(OUT_DIR / "54_macroregion_environmental_models.csv", index=False, encoding="utf-8-sig")
        (OUT_DIR / "54_macroregion_environmental_models.txt").write_text(region_text, encoding="utf-8")
    else:
        pd.DataFrame().to_csv(OUT_DIR / "53_macroregion_environmental_difference_summary.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame().to_csv(OUT_DIR / "54_macroregion_environmental_models.csv", index=False, encoding="utf-8-sig")
        (OUT_DIR / "54_macroregion_environmental_models.txt").write_text("Macroregion models skipped because p_region4 conflicts or is unavailable.\n", encoding="utf-8")
    plotdata, labels = make_ranked_figures(diff, tier_ok, region_ok)
    quality = build_quality_check(df, summary, diff, prevalence, plotdata)
    quality.to_csv(OUT_DIR / "61_city_level_environmental_quality_check.csv", index=False, encoding="utf-8-sig")
    summary_text = write_summary_text(diff, prevalence, tier_summary, tier_models, region_summary, region_models, labels, tier_ok, region_ok)
    log.add("Completed analysis.")
    log.add(summary_text)
    log.write()


if __name__ == "__main__":
    main()
