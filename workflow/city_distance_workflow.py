"""UV/RQ 居住单元到所属城市 OSM 中心的距离计算工作流。"""

from __future__ import annotations
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[0]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()

import re
import shutil
import sys
import time
import unicodedata
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim
from pyproj import Geod





INPUT_DIR = Path(str(_STUDY_ROOT / 'Files/figure2'))
UV_SHP = INPUT_DIR / "UV.shp"
RQ_SHP = INPUT_DIR / "RQ.shp"
OUTPUT_DIR = Path(str(_STUDY_ROOT / 'outputs/city_distance_workflow'))

FID_FIELD = "FID"
PROVINCE_FIELD = "name"
CITY_FIELD = "city_name"


NOMINATIM_USER_AGENT = "UV-RQ-City-Center-Workflow/1.0 (academic geospatial research)"
NOMINATIM_TIMEOUT_SECONDS = 30
NOMINATIM_MIN_DELAY_SECONDS = 1.1
NOMINATIM_MAX_RETRIES = 3
NOMINATIM_ERROR_WAIT_SECONDS = 5.0


CHECK_MIN_DIST_KM = 50.0
CHECK_MEDIAN_DIST_KM = 75.0
CHECK_MAX_DIST_KM = 300.0
CHECK_MIN_UNIT_COUNT = 5
CHECK_ALL_UNITS_FAR_KM = 50.0


CENTER_CACHE_CSV = OUTPUT_DIR / "city_centers_osm.csv"
OUTPUT_FILES = {
    "merged": OUTPUT_DIR / "01_units_merged.gpkg",
    "city_list": OUTPUT_DIR / "02_city_list.csv",
    "centers_csv": OUTPUT_DIR / "03_city_centers_osm.csv",
    "centers_gpkg": OUTPUT_DIR / "04_city_centers_osm.gpkg",
    "unmatched": OUTPUT_DIR / "05_unmatched_cities.csv",
    "duplicates": OUTPUT_DIR / "06_duplicate_city_centers.csv",
    "summary": OUTPUT_DIR / "07_city_distance_summary.csv",
    "check": OUTPUT_DIR / "08_city_center_check.csv",
    "final_gpkg": OUTPUT_DIR / "09_units_with_relative_distance.gpkg",
    "final_csv": OUTPUT_DIR / "10_units_with_relative_distance.csv",
}

CENTER_COLUMNS = [
    "province_std", "city_name_std", "city_uid", "query_used", "center_lon",
    "center_lat", "display_name", "osm_id", "osm_type", "osm_category",
    "osm_feature_type", "importance", "center_source", "match_status",
]


def log(message: str) -> None:
    """打印带时间的进度。"""
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def configure_console() -> None:
    """Windows 中文终端兼容。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def atomic_csv_write(df: pd.DataFrame, path: Path) -> None:
    """先写临时文件再替换，降低中断导致缓存损坏的风险。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def remove_gpkg(path: Path) -> None:
    """重复运行时删除即将重建的 GeoPackage。"""
    if path.exists():
        path.unlink()


def clean_name(value: object) -> object:
    """统一名称：NFKC、删除控制/替换字符、合并全部空白。"""
    if pd.isna(value):
        return pd.NA
    text = unicodedata.normalize("NFKC", str(value))
    text = "".join(
        ch for ch in text
        if unicodedata.category(ch)[0] != "C" and ch != "\ufffd"
    )
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else pd.NA


def inspect_shapefile(path: Path, label: str) -> None:
    """打印正式运行前的数据结构检查。"""
    if not path.exists():
        raise FileNotFoundError(f"找不到 {label} Shapefile：{path}")
    prj = path.with_suffix(".prj")
    if not prj.exists() or not prj.read_text(encoding="utf-8", errors="ignore").strip():
        raise RuntimeError(f"{label} 缺少有效 .prj 文件：{prj}。程序停止，不猜测 CRS。")
    info = pyogrio.read_info(path)
    if not info.get("crs"):
        raise RuntimeError(f"{label} 图层 CRS 缺失。程序停止，不猜测 CRS：{path}")
    sample = gpd.read_file(path, rows=5, encoding="UTF-8")
    log(f"{label} 行数：{info['features']}")
    print(f"  CRS：{info['crs']}")
    print(f"  字段：{list(info['fields'])}")
    print(f"  geometry 类型：{info['geometry_type']}")
    print("  前5行属性：")
    print(sample.drop(columns=sample.geometry.name).to_string(index=False))


def read_and_prepare(path: Path, unit_type: str) -> gpd.GeoDataFrame:
    """读取、校验字段、转换 CRS、清理名称并建立唯一编号。"""
    log(f"读取 {unit_type}：{path.name}")
    gdf = gpd.read_file(path, encoding="UTF-8")
    if gdf.crs is None:
        raise RuntimeError(f"{unit_type} CRS 缺失，停止运行：{path}")
    missing = [c for c in (FID_FIELD, PROVINCE_FIELD, CITY_FIELD) if c not in gdf.columns]
    if missing:
        raise KeyError(
            f"{unit_type} 缺少配置字段 {missing}。实际字段：{list(gdf.columns)}；"
            "请修改脚本顶部 FID_FIELD / PROVINCE_FIELD / CITY_FIELD。"
        )
    geom_types = set(gdf.geometry.dropna().geom_type.unique())
    if not geom_types or not geom_types.issubset({"Polygon", "MultiPolygon"}):
        raise TypeError(f"{unit_type} 必须是面数据，实际 geometry 类型：{sorted(geom_types)}")
    gdf = gdf.to_crs("EPSG:4326")
    gdf["type"] = unit_type
    gdf["province_std"] = gdf[PROVINCE_FIELD].map(clean_name).astype("string")
    gdf["city_name_std"] = gdf[CITY_FIELD].map(clean_name).astype("string")
    valid_names = gdf["province_std"].notna() & gdf["city_name_std"].notna()
    gdf["city_uid"] = pd.Series(pd.NA, index=gdf.index, dtype="string")
    gdf.loc[valid_names, "city_uid"] = (
        gdf.loc[valid_names, "province_std"] + "_" + gdf.loc[valid_names, "city_name_std"]
    )
    
    source_fid = gdf[FID_FIELD].astype("string").fillna("NA")
    gdf["unit_uid"] = unit_type + "_" + source_fid + "_" + pd.Series(
        np.arange(len(gdf)), index=gdf.index
    ).astype("string")
    return gdf


def make_representative_points(units: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """仅对有效非空面计算内部代表点，最终 geometry 仍保留原面。"""
    log("计算居住单元内部代表点")
    ok = units.geometry.notna() & ~units.geometry.is_empty & units.geometry.is_valid
    units["geometry_valid"] = ok
    units["unit_lon"] = np.nan
    units["unit_lat"] = np.nan
    if ok.any():
        points = units.loc[ok, "geometry"].representative_point()
        units.loc[ok, "unit_lon"] = points.x.to_numpy()
        units.loc[ok, "unit_lat"] = points.y.to_numpy()
    log(f"有效 geometry：{int(ok.sum())}；空或无效：{int((~ok).sum())}")
    return units


def build_city_list(units: gpd.GeoDataFrame) -> pd.DataFrame:
    """建立清理后的唯一城市清单，并保留各类型计数。"""
    valid = units.dropna(subset=["city_uid"])
    city_list = (
        valid.groupby(["province_std", "city_name_std", "city_uid"], dropna=False)
        .agg(
            unit_count=("unit_uid", "size"),
            uv_count=("type", lambda x: int((x == "UV").sum())),
            rq_count=("type", lambda x: int((x == "RQ").sum())),
        )
        .reset_index()
        .sort_values(["province_std", "city_name_std"], kind="stable")
    )
    return city_list


def valid_coordinate_mask(df: pd.DataFrame) -> pd.Series:
    """判断经纬度是否为有限且在合法范围。"""
    lon = pd.to_numeric(df.get("center_lon"), errors="coerce")
    lat = pd.to_numeric(df.get("center_lat"), errors="coerce")
    return lon.between(-180, 180) & lat.between(-90, 90) & np.isfinite(lon) & np.isfinite(lat)


def load_center_cache() -> pd.DataFrame:
    """读取 canonical 缓存；若不存在，则兼容读取编号文件。"""
    candidates = [CENTER_CACHE_CSV, OUTPUT_FILES["centers_csv"]]
    existing = next((p for p in candidates if p.exists()), None)
    if existing is None:
        return pd.DataFrame(columns=CENTER_COLUMNS)
    log(f"读取城市中心缓存：{existing}")
    cache = pd.read_csv(existing, dtype={"city_uid": "string"}, encoding="utf-8-sig")
    for col in CENTER_COLUMNS:
        if col not in cache.columns:
            cache[col] = pd.NA
    return cache[CENTER_COLUMNS]


def save_duplicate_centers_and_raise(cache: pd.DataFrame) -> None:
    """多个有效中心违反 many_to_one；先输出检查表，再明确报错。"""
    valid = cache.loc[valid_coordinate_mask(cache) & cache["city_uid"].notna()].copy()
    duplicate_mask = valid.duplicated("city_uid", keep=False)
    duplicates = valid.loc[duplicate_mask].sort_values("city_uid")
    atomic_csv_write(duplicates, OUTPUT_FILES["duplicates"])
    if not duplicates.empty:
        ids = duplicates["city_uid"].drop_duplicates().tolist()
        raise RuntimeError(
            f"发现 {len(ids)} 个 city_uid 存在多个有效中心，已输出 {OUTPUT_FILES['duplicates']}。"
            "请人工保留每个 city_uid 一条有效记录后重新运行。示例：" + ", ".join(ids[:10])
        )


def region_hint(province: str, city: str) -> str:
    """台湾、香港、澳门不强制追加 China。"""
    combined = f"{province} {city}".lower()
    if "taiwan" in combined or "台湾" in combined:
        return "Taiwan"
    if "hong kong" in combined or "香港" in combined:
        return "Hong Kong"
    if "macao" in combined or "macau" in combined or "澳门" in combined:
        return "Macao"
    return "China"


def city_queries(province: str, city: str) -> list[str]:
    """按指定顺序构造去重查询。"""
    region = region_hint(province, city)
    stem = re.sub(r"市$", "", city).strip()
    raw = [
        f"{city}, {province}, {region}",
        f"{city}, {region}",
        f"{stem}, {province}, {region}",
        f"{stem}, {region}",
    ]
    return list(dict.fromkeys(q for q in raw if q.strip(", ")))


def location_to_row(city: pd.Series, query: str | None, location: object | None) -> dict:
    """把 Nominatim Location 转换成缓存行。"""
    base = {
        "province_std": city["province_std"],
        "city_name_std": city["city_name_std"],
        "city_uid": city["city_uid"],
        "query_used": query or pd.NA,
        "center_lon": np.nan,
        "center_lat": np.nan,
        "display_name": pd.NA,
        "osm_id": pd.NA,
        "osm_type": pd.NA,
        "osm_category": pd.NA,
        "osm_feature_type": pd.NA,
        "importance": np.nan,
        "center_source": "OSM_Nominatim",
        "match_status": "unmatched",
    }
    if location is None:
        return base
    raw = getattr(location, "raw", {}) or {}
    base.update({
        "center_lon": float(location.longitude),
        "center_lat": float(location.latitude),
        "display_name": raw.get("display_name", getattr(location, "address", pd.NA)),
        "osm_id": raw.get("osm_id", pd.NA),
        "osm_type": raw.get("osm_type", pd.NA),
        "osm_category": raw.get("category", raw.get("class", pd.NA)),
        "osm_feature_type": raw.get("type", pd.NA),
        "importance": pd.to_numeric(raw.get("importance", np.nan), errors="coerce"),
        "match_status": "matched",
    })
    return base


def geocode_cities(city_list: pd.DataFrame) -> pd.DataFrame:
    """逐城查询、立即保存，并保留全部已有有效坐标（包括人工修订）。"""
    cache = load_center_cache()
    save_duplicate_centers_and_raise(cache)
    
    if not cache.empty:
        cache = cache.drop_duplicates("city_uid", keep="last").reset_index(drop=True)
    valid_existing = set(cache.loc[valid_coordinate_mask(cache), "city_uid"].dropna())
    pending = city_list.loc[~city_list["city_uid"].isin(valid_existing)]
    log(f"有效缓存中心：{len(valid_existing)}；待查询城市：{len(pending)}")

    geolocator = Nominatim(user_agent=NOMINATIM_USER_AGENT, timeout=NOMINATIM_TIMEOUT_SECONDS)
    geocode = RateLimiter(
        geolocator.geocode,
        min_delay_seconds=NOMINATIM_MIN_DELAY_SECONDS,
        max_retries=NOMINATIM_MAX_RETRIES,
        error_wait_seconds=max(NOMINATIM_ERROR_WAIT_SECONDS, NOMINATIM_MIN_DELAY_SECONDS),
        swallow_exceptions=False,
    )
    total = len(pending)
    service_blocked = False
    for number, (_, city) in enumerate(pending.iterrows(), start=1):
        found = None
        used = None
        log(f"OSM 查询 {number}/{total}：{city['city_uid']}")
        try:
            for query in city_queries(str(city["province_std"]), str(city["city_name_std"])):
                used = query
                found = geocode(query, exactly_one=True, addressdetails=True)
                if found is not None:
                    break
        except Exception as exc:  
            log(f"警告：{city['city_uid']} 查询异常：{exc!r}")
            
            if "403" in str(exc) or exc.__class__.__name__ == "GeocoderInsufficientPrivileges":
                service_blocked = True
        row = location_to_row(city, used, found)
        cache = cache.loc[cache["city_uid"] != city["city_uid"]]
        cache = pd.concat([cache, pd.DataFrame([row])], ignore_index=True)
        cache = cache[CENTER_COLUMNS]
        atomic_csv_write(cache, CENTER_CACHE_CSV)  
        atomic_csv_write(cache, OUTPUT_FILES["centers_csv"])
        if service_blocked:
            log("Nominatim 返回 403，停止本轮网络查询；已缓存当前状态并继续生成未匹配检查结果。")
            break

    
    cache = cache[CENTER_COLUMNS].sort_values(["province_std", "city_name_std"], kind="stable")
    atomic_csv_write(cache, CENTER_CACHE_CSV)
    atomic_csv_write(cache, OUTPUT_FILES["centers_csv"])
    save_duplicate_centers_and_raise(cache)
    return cache


def write_center_outputs(city_list: pd.DataFrame, centers: pd.DataFrame) -> pd.DataFrame:
    """输出有效中心空间文件和未匹配城市。"""
    valid = centers.loc[valid_coordinate_mask(centers)].copy()
    valid["center_lon"] = pd.to_numeric(valid["center_lon"])
    valid["center_lat"] = pd.to_numeric(valid["center_lat"])
    center_gdf = gpd.GeoDataFrame(
        valid,
        geometry=gpd.points_from_xy(valid["center_lon"], valid["center_lat"]),
        crs="EPSG:4326",
    )
    remove_gpkg(OUTPUT_FILES["centers_gpkg"])
    center_gdf.to_file(OUTPUT_FILES["centers_gpkg"], layer="city_centers_osm", driver="GPKG")

    matched_ids = set(valid["city_uid"].dropna())
    unmatched = city_list.loc[~city_list["city_uid"].isin(matched_ids)].copy()
    status_cols = centers[["city_uid", "query_used", "match_status"]].drop_duplicates("city_uid", keep="last")
    unmatched = unmatched.merge(status_cols, on="city_uid", how="left", validate="one_to_one")
    atomic_csv_write(unmatched, OUTPUT_FILES["unmatched"])
    log(f"有效城市中心：{len(valid)}；未匹配城市：{len(unmatched)}")
    return valid


def join_centers_and_distances(units: gpd.GeoDataFrame, centers: pd.DataFrame) -> gpd.GeoDataFrame:
    """严格按 city_uid 多对一匹配，并批量计算 WGS84 测地线距离。"""
    center_cols = ["city_uid", "center_lon", "center_lat", "center_source", "match_status"]
    center_one = centers[center_cols].copy()
    if center_one["city_uid"].duplicated().any():
        raise RuntimeError("有效城市中心仍有重复 city_uid，无法执行 many_to_one 合并。")
    joined = units.merge(center_one, on="city_uid", how="left", validate="many_to_one")
    for col in ["unit_lon", "unit_lat", "center_lon", "center_lat"]:
        joined[col] = pd.to_numeric(joined[col], errors="coerce")
    coord_ok = (
        joined[["unit_lon", "unit_lat", "center_lon", "center_lat"]].notna().all(axis=1)
        & joined["unit_lon"].between(-180, 180)
        & joined["center_lon"].between(-180, 180)
        & joined["unit_lat"].between(-90, 90)
        & joined["center_lat"].between(-90, 90)
    )
    joined["dist_center_m"] = np.nan
    if coord_ok.any():
        geod = Geod(ellps="WGS84")
        _, _, distance_m = geod.inv(
            joined.loc[coord_ok, "unit_lon"].to_numpy(),
            joined.loc[coord_ok, "unit_lat"].to_numpy(),
            joined.loc[coord_ok, "center_lon"].to_numpy(),
            joined.loc[coord_ok, "center_lat"].to_numpy(),
        )
        joined.loc[coord_ok, "dist_center_m"] = distance_m
    joined["dist_center_km"] = joined["dist_center_m"] / 1000.0
    log(f"成功计算距离：{int(joined['dist_center_km'].notna().sum())}/{len(joined)}")
    return joined


def add_relative_distance(units: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """按城市计算 P95/最大距离标准化及 10 组分箱，绝不产生无穷值。"""
    groups = units.groupby("city_uid", dropna=True)["dist_center_km"]
    units["dist_p95_km"] = groups.transform(lambda x: x.quantile(0.95))
    units["dist_max_km"] = groups.transform("max")
    units["rel_dist_p95"] = np.nan
    units["rel_dist_max"] = np.nan
    p95_ok = units["dist_center_km"].notna() & units["dist_p95_km"].gt(0)
    max_ok = units["dist_center_km"].notna() & units["dist_max_km"].gt(0)
    units.loc[p95_ok, "rel_dist_p95"] = (
        units.loc[p95_ok, "dist_center_km"] / units.loc[p95_ok, "dist_p95_km"]
    ).clip(0, 1)
    units.loc[max_ok, "rel_dist_max"] = (
        units.loc[max_ok, "dist_center_km"] / units.loc[max_ok, "dist_max_km"]
    ).clip(0, 1)
    
    bins = np.floor(units["rel_dist_p95"] * 10).clip(0, 9)
    units["dist_bin"] = pd.Series(bins, index=units.index).astype("Int64")
    units["dist_bin_mid"] = (units["dist_bin"].astype("Float64") + 0.5) / 10.0
    units["dist_bin_label"] = units["dist_bin"].map(
        lambda b: pd.NA if pd.isna(b) else f"{int(b) / 10:.1f}–{(int(b) + 1) / 10:.1f}"
    ).astype("string")
    
    numeric = ["dist_center_m", "dist_center_km", "dist_p95_km", "dist_max_km", "rel_dist_p95", "rel_dist_max"]
    for col in numeric:
        units.loc[~np.isfinite(pd.to_numeric(units[col], errors="coerce")), col] = np.nan
    return units


def make_city_quality_outputs(units: gpd.GeoDataFrame) -> pd.DataFrame:
    """生成城市级汇总与只标记、不删除的异常检查表。"""
    valid_city = units.dropna(subset=["city_uid"])
    summary = (
        valid_city.groupby(["province_std", "city_name_std", "city_uid"], dropna=False)
        .agg(
            unit_count=("unit_uid", "size"),
            uv_count=("type", lambda x: int((x == "UV").sum())),
            rq_count=("type", lambda x: int((x == "RQ").sum())),
            center_lon=("center_lon", "first"),
            center_lat=("center_lat", "first"),
            center_source=("center_source", "first"),
            match_status=("match_status", "first"),
            min_dist_km=("dist_center_km", "min"),
            median_dist_km=("dist_center_km", "median"),
            p95_dist_km=("dist_center_km", lambda x: x.quantile(0.95)),
            max_dist_km=("dist_center_km", "max"),
            valid_distance_count=("dist_center_km", "count"),
        )
        .reset_index()
    )
    atomic_csv_write(summary, OUTPUT_FILES["summary"])

    check = summary.copy()
    check["flag_min_dist_large"] = check["min_dist_km"].gt(CHECK_MIN_DIST_KM)
    check["flag_median_dist_large"] = check["median_dist_km"].gt(CHECK_MEDIAN_DIST_KM)
    check["flag_max_dist_large"] = check["max_dist_km"].gt(CHECK_MAX_DIST_KM)
    check["flag_uv_only"] = check["uv_count"].gt(0) & check["rq_count"].eq(0)
    check["flag_rq_only"] = check["rq_count"].gt(0) & check["uv_count"].eq(0)
    check["flag_too_few_units"] = check["unit_count"].lt(CHECK_MIN_UNIT_COUNT)
    check["flag_all_units_far"] = (
        check["valid_distance_count"].eq(check["unit_count"])
        & check["min_dist_km"].gt(CHECK_ALL_UNITS_FAR_KM)
    )
    check["flag_center_unmatched"] = check["center_lon"].isna() | check["center_lat"].isna()
    flag_cols = [c for c in check.columns if c.startswith("flag_")]
    check["any_flag"] = check[flag_cols].any(axis=1)
    check["flag_reasons"] = check.apply(
        lambda row: ";".join(c.removeprefix("flag_") for c in flag_cols if bool(row[c])), axis=1
    )
    atomic_csv_write(check, OUTPUT_FILES["check"])
    log(f"城市质量检查：{int(check['any_flag'].sum())}/{len(check)} 个城市至少有一个标记")
    return summary


def write_units_gpkg(units: gpd.GeoDataFrame, path: Path, layer: str) -> None:
    """写 GeoPackage；避免源 FID 与 GeoPackage 内部 fid 主键发生名称冲突。"""
    remove_gpkg(path)
    
    units.to_file(path, layer=layer, driver="GPKG", engine="pyogrio", fid="gpkg_fid")


def main() -> None:
    configure_console()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log("步骤 1/9：检查输入 Shapefile")
    inspect_shapefile(UV_SHP, "UV")
    inspect_shapefile(RQ_SHP, "RQ")

    log("步骤 2/9：读取、标准化并合并 UV/RQ")
    uv = read_and_prepare(UV_SHP, "UV")
    rq = read_and_prepare(RQ_SHP, "RQ")
    units = gpd.GeoDataFrame(pd.concat([uv, rq], ignore_index=True), crs="EPSG:4326")
    if units["unit_uid"].duplicated().any():
        raise RuntimeError("unit_uid 意外重复，停止运行。")
    units = make_representative_points(units)
    write_units_gpkg(units, OUTPUT_FILES["merged"], "units_merged")

    log("步骤 3/9：生成唯一城市清单")
    city_list = build_city_list(units)
    atomic_csv_write(city_list, OUTPUT_FILES["city_list"])
    invalid_city_units = int(units["city_uid"].isna().sum())
    log(f"清理后唯一城市：{len(city_list)}；省份/城市缺失的单元：{invalid_city_units}")
    print(city_list[["province_std", "city_name_std"]].head(20).to_string(index=False))

    log("步骤 4/9：断点续跑获取 OSM 城市中心")
    centers = geocode_cities(city_list)

    log("步骤 5/9：输出城市中心及未匹配清单")
    valid_centers = write_center_outputs(city_list, centers)

    log("步骤 6/9：按 city_uid 匹配中心并计算测地线距离")
    units = join_centers_and_distances(units, valid_centers)

    log("步骤 7/9：计算相对距离和分箱")
    units = add_relative_distance(units)

    log("步骤 8/9：生成城市级质量检查")
    make_city_quality_outputs(units)

    log("步骤 9/9：写最终面数据 GeoPackage 和 CSV")
    write_units_gpkg(units, OUTPUT_FILES["final_gpkg"], "units_with_relative_distance")
    units.drop(columns=units.geometry.name).to_csv(
        OUTPUT_FILES["final_csv"], index=False, encoding="utf-8-sig"
    )
    
    shutil.copyfile(CENTER_CACHE_CSV, OUTPUT_FILES["centers_csv"])
    log(f"全部完成。输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        configure_console()
        print(f"\n致命错误：{exc}", file=sys.stderr, flush=True)
        raise
