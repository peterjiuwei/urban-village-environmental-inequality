"""Aqua MYD11A1 nighttime LST around the hottest summer day of each city and year."""
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
import argparse
import csv
import gzip
import hashlib
import json
import msvcrt
import sqlite3
import time
import uuid
from datetime import date, timedelta
from pathlib import Path

import ee
from national_lst import GRID, Study, fraction

HERE = (_EXTERNAL_ROOT / 'national_batch')
OUT = HERE / "MODIS_peak_run"
FOLDER = "UVRQ_MODIS_city_peak"
YEARS = (2019, 2020, 2021)
FIELDS = ["unit_type", "FID", "year", "target_date", "modis_night_C", "valid_fraction", "nobs_mean"]
ERA = "ECMWF/ERA5_LAND/DAILY_AGGR"
MODIS = "MODIS/061/MYD11A1"


def city_daily_series(boundary, year):
    images = ee.ImageCollection(ERA).filterDate(f"{year}-06-01", f"{year}-09-01").select("temperature_2m")
    grid = ee.Image(images.first()).projection()
    def weighted(img):
        area = ee.Image.pixelArea().updateMask(img.mask())
        return (img.multiply(area).rename("ta").addBands(area.rename("a"))
                .set("system:index", img.date().format("yyyyMMdd")))
    
    return images.map(weighted).toBands().reduceRegion(
        reducer=ee.Reducer.sum(), geometry=boundary, crs=grid,
        maxPixels=int(1e8), tileScale=4)


def peak_day(values, year):
    daily = []
    for offset in range(92):
        day = date(year, 6, 1) + timedelta(days=offset)
        key = day.strftime("%Y%m%d")
        area, kelvin_area = values.get(key+"_a"), values.get(key+"_ta")
        if not area or kelvin_area is None:
            raise ValueError(f"{day}: no ERA5 land support inside city boundary")
        daily.append((day.isoformat(), kelvin_area/area - 273.15))
    return max(daily, key=lambda pair: pair[1])  


def peak_modis(units, target):
    ref = ee.Date(target)
    col = ee.ImageCollection(MODIS).filterDate(ref.advance(-10, "day"), ref.advance(11, "day"))
    native_grid = ee.Image(col.first()).select("LST_Night_1km").projection()
    def mask(img):
        raw = img.select("LST_Night_1km")
        produced = img.select("QC_Night").bitwiseAnd(3).lte(1)
        return raw.multiply(0.02).subtract(273.15).rename("lst").updateMask(produced.And(raw.gt(0)))
    nights = col.map(mask)
    
    
    med = nights.median().setDefaultProjection(native_grid)
    nobs = nights.count().setDefaultProjection(native_grid).unmask(0, False)
    area = ee.Image.pixelArea()
    stack = (area.rename("total").addBands(area.updateMask(med.mask()).unmask(0,False).rename("valid"))
             .addBands(med.rename("lst")).addBands(nobs.rename("nobs")))
    stats = stack.reduceRegions(collection=units, reducer=ee.Reducer.mean(), scale=30, **GRID)
    return stats.map(lambda f: ee.Feature(None, {
        "unit_type": f.get("unit_type"), "FID": f.get("FID"), "year": int(target[:4]),
        "target_date": target, "modis_night_C": f.get("lst"),
        "valid_fraction": fraction(f,"valid","total"), "nobs_mean": f.get("nobs")}))


def write_status(db):
    path = OUT / "城市最热日与任务状态.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["city_key","year","target_date","city_mean_daily_air_C","state","error"])
        writer.writerows(db.execute("SELECT c.city,d.year,d.date,d.air,c.state,c.error FROM cities c LEFT JOIN dates d USING(city) ORDER BY c.city,d.year"))
    tmp.replace(path)


def loop(db, bounds, study, config, pilot):
    scope = " AND city='Guangdong|Shenzhen'" if pilot else ""
    while True:
        for city, op, attempt in db.execute("SELECT city,op,attempt FROM cities WHERE state='ACTIVE'"+scope).fetchall():
            result = ee.data.getOperation(op)
            if not result.get("done"):
                continue
            err = result.get("error")
            state = "DONE" if not err else "FAILED"
            if err and err.get("code") in (4,8,10,13,14) and attempt < 2:
                state = "NEW"
            with db:
                db.execute("UPDATE cities SET state=?,attempt=?,error=? WHERE city=?",
                           (state, attempt+int(bool(err)), str(err) if err else None,city))
            print(city,state,err or "",flush=True)
            write_status(db)
        active = db.execute("SELECT count(*) FROM cities WHERE state='ACTIVE'"+scope).fetchone()[0]
        for city, attempt in db.execute("SELECT city,attempt FROM cities WHERE state='NEW'"+scope+
                " ORDER BY (city='Guangdong|Shenzhen') DESC,city LIMIT ?", (max(0,3-active),)).fetchall():
            dates = db.execute("SELECT date FROM dates WHERE city=? ORDER BY year",(city,)).fetchall()
            if not dates:
                boundary = ee.Geometry(bounds[city], proj="EPSG:4326", geodesic=False)
                values = ee.Dictionary({str(y): city_daily_series(boundary,y) for y in YEARS}).getInfo()
                try:
                    targets = [(city,y,*peak_day(values[str(y)],y)) for y in YEARS]
                except ValueError as exc:
                    with db:
                        db.execute("UPDATE cities SET state='FAILED',error=? WHERE city=?",(str(exc),city))
                    write_status(db)
                    continue
                with db:
                    db.executemany("INSERT INTO dates VALUES(?,?,?,?)",targets)
                dates = [(r[2],) for r in targets]
            units, _, _ = study.geography(city)
            result = ee.FeatureCollection([peak_modis(units, t) for t, in dates]).flatten()
            stem = "MODIS_peak_"+city.replace("|","_").replace(" ","_").replace("'","")
            task = ee.batch.Export.table.toDrive(collection=result,description=stem,fileNamePrefix=stem,
                folder=FOLDER,fileFormat="CSV",selectors=FIELDS)
            request = str(uuid.uuid5(uuid.NAMESPACE_URL, f"modis-peak-v1/{config}/{city}/{attempt}"))
            op = ee.data.exportTable(request, task.config)["name"]
            with db:
                db.execute("UPDATE cities SET state='ACTIVE',op=?,error=NULL WHERE city=?",(op,city))
            print(city,dates,op,flush=True)
            active += 1
        if not db.execute("SELECT count(*) FROM cities WHERE state IN ('NEW','ACTIVE')"+scope).fetchone()[0]:
            write_status(db)
            return int(bool(db.execute("SELECT count(*) FROM cities WHERE state='FAILED'"+scope).fetchone()[0]))
        time.sleep(45)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--retry-failed",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    lock=(OUT/"runner.lock").open("a+b")
    lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    cfg=json.loads(Path(_release_os.environ["STUDY_EE_CONFIG"]).read_text(encoding="utf8"))
    geo=HERE/"modis_city_bounds.json.gz"
    config=hashlib.sha256(json.dumps([cfg["project"],cfg["uv"],cfg["rq"],hashlib.sha256(geo.read_bytes()).hexdigest()],sort_keys=True).encode()).hexdigest()
    with gzip.open(geo,"rt",encoding="utf8") as f:
        bounds=json.load(f)
    db=sqlite3.connect(OUT/"progress.sqlite")
    db.executescript("""CREATE TABLE IF NOT EXISTS cities(city TEXT PRIMARY KEY,state TEXT DEFAULT 'NEW',op TEXT,attempt INTEGER DEFAULT 0,error TEXT);
    CREATE TABLE IF NOT EXISTS dates(city TEXT,year INTEGER,date TEXT,air REAL,PRIMARY KEY(city,year));
    CREATE TABLE IF NOT EXISTS settings(id TEXT PRIMARY KEY);""")
    saved=db.execute("SELECT id FROM settings").fetchone()
    if saved and saved[0]!=config:
        raise ValueError("Inputs differ from checkpoint")
    with db:
        db.execute("INSERT OR IGNORE INTO settings VALUES(?)",(config,))
        db.executemany("INSERT OR IGNORE INTO cities(city) VALUES(?)",[(c,) for c in bounds])
        if args.retry_failed:
            db.execute("UPDATE cities SET state='NEW',error=NULL WHERE state='FAILED'")
    ee.Initialize(project=cfg["project"])
    study=Study(cfg["uv"],cfg["rq"])
    try:
        for attempt in range(6):
            try:
                return loop(db,bounds,study,config,args.pilot)
            except (ee.EEException,OSError) as exc:
                print("Request error:",exc,flush=True)
                if attempt==5:
                    raise
                time.sleep(min(60,5*2**attempt))
    finally:
        write_status(db)
        db.close()
        lock.close()


if __name__=="__main__":
    raise SystemExit(main())
