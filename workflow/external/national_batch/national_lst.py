"""National UV/RQ Earth Engine exports. Launch through the accompanying Windows file."""
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
import argparse
import csv
import hashlib
import json
import re
import sqlite3
import sys
import time
import uuid
from functools import lru_cache
from pathlib import Path

import ee

HERE = (_EXTERNAL_ROOT / 'national_batch')
YEARS = (2019, 2020, 2021)
MAX_PENDING = 8
SCENES = 4
DAY = ["unit_type", "FID", "year", "day_lst_C", "day_valid_fraction",
       "day_nobs_mean", "area70_m2"]
NIGHT = ["unit_type", "FID", "scene_ms", "lst_C", "valid_fraction"]
TIME = "system:time_start"
GRID = dict(crs="EPSG:4326", tileScale=8, maxPixelsPerRegion=int(1e8))


def number(value):
    return ee.Number(ee.Algorithms.If(value, value, 0))


def fraction(f, numerator, denominator):
    total = number(f.get(denominator))
    return ee.Algorithms.If(total.gt(0), number(f.get(numerator)).divide(total.max(1e-30)), None)


class Study:
    def __init__(self, uv, rq):
        self.layers = [ee.FeatureCollection(uv), ee.FeatureCollection(rq)]

    def cities(self):
        labels = []
        for layer in self.layers:
            names = layer.first().propertyNames().getInfo()
            if not {"FID", "name1", "name2"}.issubset(names):
                raise ValueError("资产缺少 FID/name1/name2。")
            pairs = (layer.filter(ee.Filter.notNull(["name1", "name2"]))
                     .filter(ee.Filter.neq("name1", "")).filter(ee.Filter.neq("name2", ""))
                     .distinct(["name1", "name2"]))
            pairs = pairs.map(lambda f: ee.Feature(None, {"k": f.getString("name1").cat("|").cat(f.getString("name2"))}))
            labels.extend(pairs.aggregate_array("k").getInfo())
        if not labels:
            raise ValueError("资产中无有效省市。")
        return sorted(set(labels))

    @lru_cache(maxsize=8)
    def geography(self, city):
        province, name = city.split("|")
        labels = ee.Filter.And(ee.Filter.eq("name1", province), ee.Filter.eq("name2", name))

        def tagged(layer, kind):
            return layer.filter(labels).map(lambda f: ee.Feature(f.geometry(), {
                "unit_type": kind, "FID": f.get("FID")}))

        units = tagged(self.layers[0], "UV").merge(tagged(self.layers[1], "RQ"))
        region = units.bounds(100)
        longitude = ee.Number(region.centroid(100).coordinates().get(0))
        return units, region, longitude

    @lru_cache(maxsize=12)
    def night_collection(self, city, year):
        _, region, longitude = self.geography(city)
        start, end = ee.Date.fromYMD(year, 6, 1), ee.Date.fromYMD(year, 9, 1)

        def local_time(img):
            local = ee.Date(ee.Number(img.get(TIME)).add(longitude.multiply(240000)))
            hour = local.get("hour").add(local.get("minute").divide(60)).add(local.get("second").divide(3600))
            return img.set({"solar_ms": local.millis(), "solar_hour": hour})

        return (ee.ImageCollection("NASA/ECOSTRESS/L2T_LSTE/V2").filterBounds(region)
                .filterDate(start.advance(-1, "day"), end.advance(1, "day")).map(local_time)
                .filter(ee.Filter.gte("solar_ms", start.millis()))
                .filter(ee.Filter.lt("solar_ms", end.millis()))
                .filter(ee.Filter.Or(ee.Filter.gte("solar_hour", 20), ee.Filter.lt("solar_hour", 6))))

    def inventory(self, city, year):
        images = self.night_collection(city, year)
        
        rows = images.reduceColumns(ee.Reducer.toList(3), [TIME, "solar_hour", "system:index"]).get("list").getInfo()
        scenes = {}
        for ms, hour, tile in rows:
            item = scenes.setdefault(int(ms), [hour, []])
            item[1].append(tile)
        return [(ms, hour, "|".join(sorted(set(tiles)))) for ms, (hour, tiles) in sorted(scenes.items())]

    def day(self, city, year):
        units, region, _ = self.geography(city)

        def mask(img):
            good = img.select("QA_PIXEL").bitwiseAnd(63).eq(0).And(img.select("QA_RADSAT").eq(0))
            return img.select("ST_B10").multiply(0.00341802).add(149).subtract(273.15).rename("temp").toFloat().updateMask(good)

        days = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(region)
                .filterDate(f"{year}-06-01", f"{year}-09-01")
                .filter(ee.Filter.eq("PROCESSING_LEVEL", "L2SP")).map(mask))
        empty = ee.Image.constant(0).rename("temp").toFloat().selfMask()
        days = ee.ImageCollection.fromImages([empty]).merge(days)
        median = days.median()
        area = ee.Image.pixelArea()
        with_area = area.rename("area70_m2").reduceRegions(collection=units,
            reducer=ee.Reducer.sum().setOutputs(["area70_m2"]), scale=70, **GRID)
        stack = (area.rename("total").addBands(area.updateMask(median.mask()).unmask(0, False).rename("valid"))
                 .addBands(median.rename("temp")).addBands(days.count().unmask(0, False).rename("nobs")))
        stats = stack.reduceRegions(collection=with_area, reducer=ee.Reducer.mean(), scale=30, **GRID)
        return stats.map(lambda f: ee.Feature(None, {
            "unit_type": f.get("unit_type"), "FID": f.get("FID"), "year": year,
            "day_lst_C": f.get("temp"), "day_nobs_mean": f.get("nobs"),
            "area70_m2": number(f.get("area70_m2")), "day_valid_fraction": fraction(f, "valid", "total")}))

    def night(self, city, year, times):
        units, _, _ = self.geography(city)
        images = self.night_collection(city, year)
        area = ee.Image.pixelArea()

        def mask(img):
            good = img.select("QC").bitwiseAnd(3).eq(0).And(img.select("cloud").bitwiseAnd(1).eq(0))
            return img.select("LST").subtract(273.15).rename("temp").updateMask(good)

        def observations(ms):
            temp = images.filter(ee.Filter.eq(TIME, ms)).sort("system:index").map(mask).mosaic()
            stack = (area.rename("total").addBands(area.updateMask(temp.mask()).unmask(0, False).rename("valid"))
                     .addBands(temp.rename("temp")))
            stats = stack.reduceRegions(collection=units, reducer=ee.Reducer.mean(), scale=70, **GRID)
            return stats.filter(ee.Filter.notNull(["temp"])).map(lambda f: ee.Feature(None, {
                "unit_type": f.get("unit_type"), "FID": f.get("FID"), "scene_ms": ms,
                "lst_C": f.get("temp"), "valid_fraction": fraction(f, "valid", "total")}))

        return ee.FeatureCollection([observations(ms) for ms in times]).flatten()


def prepare(db, study):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS periods(city TEXT, year INTEGER, planned INTEGER DEFAULT 0,
          error TEXT, PRIMARY KEY(city,year));
        CREATE TABLE IF NOT EXISTS scenes(city TEXT, year INTEGER, ms INTEGER, hour REAL,
          sources TEXT, PRIMARY KEY(city,year,ms));
        CREATE TABLE IF NOT EXISTS jobs(city TEXT, year INTEGER, suffix TEXT, times TEXT,
          state TEXT DEFAULT 'NEW', attempt INTEGER DEFAULT 0, operation TEXT, error TEXT,
          PRIMARY KEY(city,year,suffix));
    """)
    if not db.execute("SELECT count(*) FROM periods").fetchone()[0]:
        cities = study.cities()
        with db:
            db.executemany("INSERT INTO periods(city,year) VALUES(?,?)",
                           [(c, y) for c in cities for y in YEARS])
    print("城市×年份数量", db.execute("SELECT count(*) FROM periods").fetchone()[0], flush=True)


def plan(db, study, city, year):
    scenes = study.inventory(city, year)
    jobs = [(city, year, "day_summer", "[]")]
    for start in range(0, len(scenes), SCENES):
        times = [r[0] for r in scenes[start:start + SCENES]]
        jobs.append((city, year, f"night_s{start}_n{len(times)}", json.dumps(times)))
    with db:
        db.executemany("INSERT INTO scenes VALUES(?,?,?,?,?)", [(city, year, *r) for r in scenes])
        db.executemany("INSERT INTO jobs(city,year,suffix,times) VALUES(?,?,?,?)", jobs)
        db.execute("UPDATE periods SET planned=1,error=NULL WHERE city=? AND year=?", (city, year))
    print(city, year, "候选夜间时刻", len(scenes), flush=True)


def submit(db, study, row, cfg, run_id):
    city, year, suffix, times, attempt = row
    times = json.loads(times)
    table = study.night(city, year, times) if times else study.day(city, year)
    stem = re.sub("[^a-zA-Z0-9_-]", "_", f"UVRQ_{city}_{year}_{suffix}")
    task = ee.batch.Export.table.toDrive(collection=table, description=stem, fileNamePrefix=stem,
        folder=cfg["folder"], fileFormat="CSV", selectors=NIGHT if times else DAY)
    
    request = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{run_id}/{city}/{year}/{suffix}/{attempt}"))
    operation = ee.data.exportTable(request, task.config)
    with db:
        db.execute("UPDATE jobs SET state='ACTIVE',operation=?,error=NULL WHERE city=? AND year=? AND suffix=?",
                   (operation["name"], city, year, suffix))
    print("已提交", stem, flush=True)


def poll(db):
    rows = db.execute("SELECT operation,attempt,city,year,suffix,times FROM jobs WHERE state='ACTIVE'").fetchall()
    for operation, attempt, city, year, suffix, encoded_times in rows:
        result = ee.data.getOperation(operation)
        if not result.get("done"):
            continue
        error = result.get("error")
        state = "DONE"
        children = []
        if error:
            times = json.loads(encoded_times)
            message = str(error.get("message", "")).lower()
            too_large = any(word in message for word in
                            ["memory limit", "timed out", "too many concurrent aggregations", "computed value is too large"])
            transient = error.get("code") in (4, 8, 10, 13, 14)
            state = "NEW" if transient and attempt < 2 else "FAILED"
            if too_large and len(times) > 1:
                offset = int(suffix.split("_")[1][1:])
                middle = len(times) // 2
                for start, part in [(offset, times[:middle]), (offset + middle, times[middle:])]:
                    children.append((city, year, f"night_s{start}_n{len(part)}", json.dumps(part)))
                state = "SPLIT"
            print(state, operation, error, flush=True)
        with db:
            db.executemany("INSERT INTO jobs(city,year,suffix,times) VALUES(?,?,?,?)", children)
            db.execute("UPDATE jobs SET state=?,attempt=?,error=? WHERE operation=?",
                       (state, attempt + int(bool(error)), str(error) if error else None, operation))


def save_csv(db, path, columns, query):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(db.execute(query))
    tmp.replace(path)


def summary(db, directory):
    save_csv(db, directory / "night_scenes.csv", ["city_key","year","scene_ms","solar_hour","source_ids"],
             "SELECT city,year,ms,hour,sources FROM scenes ORDER BY city,year,ms")
    save_csv(db, directory / "coverage_and_tasks.csv",
             ["city_key","year","inventory_state","candidate_scene_count","exports_done","exports_failed","inventory_error"],
             """SELECT p.city,p.year,p.planned,(SELECT count(*) FROM scenes s WHERE s.city=p.city AND s.year=p.year),
                sum(CASE WHEN j.state='DONE' THEN 1 ELSE 0 END),sum(CASE WHEN j.state='FAILED' THEN 1 ELSE 0 END),p.error
                FROM periods p LEFT JOIN jobs j USING(city,year) GROUP BY p.city,p.year ORDER BY p.city,p.year""")
    failed = db.execute("SELECT city,year,suffix,error FROM jobs WHERE state='FAILED'").fetchall()
    for row in failed:
        print("导出失败", *row)
    return len(failed) + db.execute("SELECT count(*) FROM periods WHERE planned=-1").fetchone()[0]


def schedule(db, study, cfg, run_id, directory):
    problems = 0
    while True:
        try:
            poll(db)
            pending = db.execute("SELECT count(*) FROM jobs WHERE state='ACTIVE'").fetchone()[0]
            while pending < MAX_PENDING:
                job = db.execute("SELECT city,year,suffix,times,attempt FROM jobs WHERE state='NEW' ORDER BY rowid LIMIT 1").fetchone()
                if job:
                    submit(db, study, job, cfg, run_id)
                    pending += 1
                    continue
                period = db.execute("SELECT city,year FROM periods WHERE planned=0 ORDER BY rowid LIMIT 1").fetchone()
                if not period:
                    if pending == 0:
                        failures = summary(db, directory)
                        print("全部成功" if not failures else f"结束，仍有 {failures} 项失败。", flush=True)
                        return int(bool(failures))
                    break
                try:
                    plan(db, study, *period)
                except ee.EEException as exc:
                    
                    if not any(s in str(exc).lower() for s in ("memory limit", "computed value is too large")):
                        raise
                    with db:
                        db.execute("UPDATE periods SET planned=-1,error=? WHERE city=? AND year=?",
                                   (str(exc), *period))
                    print("景次清点失败", *period, exc, flush=True)
            problems = 0
            time.sleep(60)
        except (ee.EEException, OSError) as exc:
            problems += 1
            print("连接或请求异常", str(exc), flush=True)
            if problems >= 5:
                summary(db, directory)
                raise RuntimeError("连续请求失败；进度已保存，可重新启动接续。") from exc
            time.sleep(min(60, 5 * 2 ** problems))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    path = Path(_release_os.environ["STUDY_EE_CONFIG"])
    if path.exists():
        cfg = json.loads(path.read_text(encoding="utf-8"))
    else:
        cfg = {key: input(prompt).strip() for key, prompt in [
            ("project", "已启用 Earth Engine 的 Cloud Project ID: "),
            ("uv", "UV 资产 ID (Code Editor 的 table2): "),
            ("rq", "RQ 资产 ID (Code Editor 的 table): ")]}
        if not all(cfg.values()) or cfg["uv"] == cfg["rq"]:
            raise ValueError("需要项目 ID 和两个不同的资产 ID。")
        cfg["folder"] = "UVRQ_LST_national"
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    run_id = hashlib.sha256(json.dumps([cfg, YEARS, SCENES, "summer-v1"], sort_keys=True).encode()).hexdigest()
    directory = HERE / ("run_" + run_id[:12])
    directory.mkdir(exist_ok=True)
    
    import msvcrt
    lock = (directory / "runner.lock").open("a+b")
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    ee.Authenticate()
    ee.Initialize(project=cfg["project"])
    print("进度及景次索引", directory, flush=True)
    db = sqlite3.connect(directory / "progress.sqlite")
    study = Study(cfg["uv"], cfg["rq"])
    try:
        prepare(db, study)
        if args.retry_failed:
            with db:
                db.execute("UPDATE jobs SET state='NEW' WHERE state='FAILED'")
                db.execute("UPDATE periods SET planned=0 WHERE planned=-1")
        return schedule(db, study, cfg, run_id, directory)
    finally:
        db.close()
        lock.close()


if __name__ == "__main__":
    sys.exit(main())
