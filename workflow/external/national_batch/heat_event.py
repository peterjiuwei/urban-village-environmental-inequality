"""Heat event extraction. Run in the national runner's installed Python environment."""
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
import argparse
import gzip
import hashlib
import json
import msvcrt
import re
import sqlite3
import time
import uuid
from datetime import date, timedelta
from pathlib import Path

import ee
import modis_peak as hot
import national_lst as base

HERE = (_EXTERNAL_ROOT / 'national_batch')
OUT = HERE / "heat_event_v1"
DRIVE = "UVRQ_heat_event_v1"
MOD_FIELDS = ["unit_type","FID","target_date","night_C","night_fraction",
              "window_C","window_fraction","window_nobs"]
SCENE_FIELDS = ["unit_type","FID","scene_ms","lst_C","valid_fraction"]


def modis(units, target):
    ref = ee.Date(target)
    col = ee.ImageCollection(hot.MODIS).filterDate(ref.advance(-10,"day"),ref.advance(11,"day"))
    grid = ee.Image(col.first()).select("LST_Night_1km").projection()

    def clear(i):
        raw = i.select("LST_Night_1km")
        return raw.multiply(.02).subtract(273.15).rename("lst").updateMask(
            raw.gt(0).And(i.select("QC_Night").bitwiseAnd(3).lte(1)))

    def on_night(i):
        hour = i.select("Night_view_time").multiply(.1)
        offset = ee.Image.pixelLonLat().select("longitude").divide(15)
        
        
        day_delta = ee.Image.constant(i.date().difference(ref,"day")).subtract(
            hour.subtract(offset).divide(24).floor()).subtract(hour.lt(6))
        return clear(i).updateMask(day_delta.eq(0).And(hour.gte(20).Or(hour.lt(6))))

    clear21 = col.map(clear)
    window = clear21.median().setDefaultProjection(grid)
    exact = col.filterDate(ref.advance(-1,"day"),ref.advance(2,"day")).map(on_night).median().setDefaultProjection(grid)
    area = ee.Image.pixelArea()
    stack = (area.rename("total").addBands(exact.rename("night")).addBands(window.rename("window"))
             .addBands(area.updateMask(exact.mask()).unmask(0,False).rename("va"))
             .addBands(area.updateMask(window.mask()).unmask(0,False).rename("vw"))
             .addBands(clear21.count().setDefaultProjection(grid).unmask(0,False).rename("nobs")))
    rows = stack.reduceRegions(collection=units,reducer=ee.Reducer.mean(),scale=30,**base.GRID)
    return rows.map(lambda f: ee.Feature(None,{
        "unit_type":f.get("unit_type"),"FID":f.get("FID"),"target_date":target,
        "night_C":f.get("night"),"window_C":f.get("window"),"window_nobs":f.get("nobs"),
        "night_fraction":base.fraction(f,"va","total"),"window_fraction":base.fraction(f,"vw","total")}))


def collection(sensor, region, longitude, target):
    ref = ee.Date(target)
    if sensor == "L8":
        images = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(region)
                  .filterDate(ref.advance(-16,"day"),ref.advance(17,"day"))
                  .filter(ee.Filter.eq("PROCESSING_LEVEL","L2SP")))
    else:
        images = ee.ImageCollection("NASA/ECOSTRESS/L2T_LSTE/V2").filterBounds(region).filterDate(
            ref.advance(-1,"day"),ref.advance(2,"day"))

    def stamp(i):
        local = ee.Date(i.date().millis().add(longitude.multiply(240000)))
        hour = local.get("hour").add(local.get("minute").divide(60)).add(local.get("second").divide(3600))
        
        day = ee.Date.parse("yyyy-MM-dd",local.format("yyyy-MM-dd")).difference(ref,"day")
        return i.set({"lag":day,"solar_hour":hour})
    images = images.map(stamp)
    if sensor == "L8":
        return images.filter(ee.Filter.gte("lag",-15)).filter(ee.Filter.lte("lag",15))
    return images.filter(ee.Filter.Or(
        ee.Filter.And(ee.Filter.eq("lag",0),ee.Filter.gte("solar_hour",20)),
        ee.Filter.And(ee.Filter.eq("lag",1),ee.Filter.lt("solar_hour",6))))


def inventory(images):
    rows = images.reduceColumns(ee.Reducer.toList(4),[base.TIME,"lag","solar_hour","system:index"]).get("list").getInfo()
    groups = {}
    for ms, lag, hour, identifier in rows:
        groups.setdefault(int(ms),[int(lag),hour,[]])[2].append(identifier)
    return [(ms,lag,hour,"|".join(sorted(ids))) for ms,(lag,hour,ids) in sorted(groups.items())]


def scene_table(sensor, units, images, times):
    def mask(i):
        if sensor=="L8":
            good = i.select("QA_PIXEL").bitwiseAnd(63).eq(0).And(i.select("QA_RADSAT").eq(0))
            return i.select("ST_B10").multiply(.00341802).add(149).subtract(273.15).updateMask(good)
        good = i.select("QC").bitwiseAnd(3).eq(0).And(i.select("cloud").bitwiseAnd(1).eq(0))
        return i.select("LST").subtract(273.15).updateMask(good)

    def one(ms):
        t = images.filter(ee.Filter.eq(base.TIME,ms)).sort("system:index").map(mask).mosaic()
        a = ee.Image.pixelArea()
        stack = a.rename("total").addBands(a.updateMask(t.mask()).unmask(0,False).rename("valid")).addBands(t.rename("temp"))
        rows = stack.reduceRegions(collection=units,reducer=ee.Reducer.mean(),scale=30 if sensor=="L8" else 70,**base.GRID)
        return rows.filter(ee.Filter.notNull(["temp"])).map(lambda f: ee.Feature(None,{
            "unit_type":f.get("unit_type"),"FID":f.get("FID"),"scene_ms":ms,
            "lst_C":f.get("temp"),"valid_fraction":base.fraction(f,"valid","total")}))
    return ee.FeatureCollection([one(ms) for ms in times]).flatten()


def safe(city):
    return re.sub("[^a-zA-Z0-9_-]","_",city)


def completed_eco(old, city, year):
    if old is None:
        return {}
    lookup = {}
    for suffix, encoded in old.execute("SELECT suffix,times FROM jobs WHERE city=? AND year=? AND state='DONE' AND suffix LIKE 'night_%'",(city,year)):
        for ms in json.loads(encoded):
            lookup[ms] = f"UVRQ_{safe(city)}_{year}_{suffix}"
    return lookup


def plan(db, old, study, shape, city, year):
    boundary = ee.Geometry(shape,proj="EPSG:4326",geodesic=False)
    series = hot.city_daily_series(boundary,year).getInfo()
    target, air = hot.peak_day(series,year)
    _,region,lon = study.geography(city)
    records, tasks = [],[]
    prefix = f"HE_{safe(city)}_{year}"
    tasks.append((prefix+"_MODIS",city,year,"MODIS","[]"))
    reused = completed_eco(old,city,year)
    for sensor in ("L8","ECO"):
        items = inventory(collection(sensor,region,lon,target))
        fresh = []
        for ms,lag,hour,ids in items:
            existing = reused.get(ms) if sensor=="ECO" else None
            if existing:
                records.append((city,year,sensor,ms,lag,hour,ids,"reuse",existing))
            else:
                fresh.append((ms,lag,hour,ids))
        for i in range(0,len(fresh),4):
            batch=fresh[i:i+4]
            name=f"{prefix}_{sensor}_{i}"
            tasks.append((name,city,year,sensor,json.dumps([v[0] for v in batch])))
            records.extend((city,year,sensor,ms,lag,hour,ids,"new",name) for ms,lag,hour,ids in batch)
    with db:
        db.executemany("INSERT INTO jobs(name,city,year,sensor,times) VALUES(?,?,?,?,?)",tasks)
        db.executemany("INSERT INTO scenes VALUES(?,?,?,?,?,?,?,?,?)",records)
        db.execute("UPDATE events SET state='PLANNED',target=?,air=?,error=NULL WHERE city=? AND year=?",(target,air,city,year))
    print(city,year,target,"new tasks",len(tasks),"reused scenes",sum(r[-2]=="reuse" for r in records),flush=True)


def manifest(db):
    base.save_csv(db,OUT/"events.csv",["city_key","year","target_date","city_air_C","planning","error"],
                  "SELECT city,year,target,air,state,error FROM events ORDER BY city,year")
    base.save_csv(db,OUT/"scene_files.csv",["city_key","year","sensor","scene_ms","local_date_offset","solar_hour","source_ids","origin","file_stem"],
                  "SELECT * FROM scenes ORDER BY city,year,sensor,ms")


def run(db,old,study,bounds,token,pilot):
    scope=" AND city='Guangdong|Shenzhen' AND year=2020" if pilot else ""
    while True:
        for name,op,attempt in db.execute("SELECT name,op,attempt FROM jobs WHERE state='ACTIVE'"+scope).fetchall():
            result=ee.data.getOperation(op)
            if result.get("done"):
                err=result.get("error")
                state="DONE" if not err else ("NEW" if err.get("code") in (4,8,10,13,14) and attempt<2 else "FAILED")
                with db:
                    db.execute("UPDATE jobs SET state=?,error=?,attempt=? WHERE name=?",(state,str(err) if err else None,attempt+int(bool(err)),name))
                print(state,name,err or "",flush=True)
        active=db.execute("SELECT count(*) FROM jobs WHERE state='ACTIVE'"+scope).fetchone()[0]
        while active<3:
            job=db.execute("SELECT name,city,year,sensor,times,attempt FROM jobs WHERE state='NEW'"+scope+" ORDER BY rowid LIMIT 1").fetchone()
            if not job:
                event=db.execute("SELECT city,year FROM events WHERE state='NEW'"+scope+
                                 " ORDER BY (city='Guangdong|Shenzhen' AND year=2020) DESC,city,year LIMIT 1").fetchone()
                if not event:
                    if not active:
                        manifest(db)
                        return int(any(db.execute("SELECT count(*) FROM "+t+" WHERE state='FAILED'"+scope).fetchone()[0] for t in ("events","jobs")))
                    break
                try:
                    plan(db,old,study,bounds[event[0]],*event)
                except ValueError as e:
                    with db:
                        db.execute("UPDATE events SET state='FAILED',error=? WHERE city=? AND year=?",(str(e),*event))
                manifest(db)
                continue
            name,city,year,sensor,encoded,attempt=job
            target=db.execute("SELECT target FROM events WHERE city=? AND year=?",(city,year)).fetchone()[0]
            units,region,lon=study.geography(city)
            if sensor=="MODIS":
                data,fields=modis(units,target),MOD_FIELDS
            else:
                data=scene_table(sensor,units,collection(sensor,region,lon,target),json.loads(encoded))
                fields=SCENE_FIELDS
            task=ee.batch.Export.table.toDrive(collection=data,description=name,fileNamePrefix=name,folder=DRIVE,fileFormat="CSV",selectors=fields)
            request=str(uuid.uuid5(uuid.NAMESPACE_URL,f"{token}/{name}/{attempt}"))
            op=ee.data.exportTable(request,task.config)["name"]
            with db:
                db.execute("UPDATE jobs SET state='ACTIVE',op=? WHERE name=?",(op,name))
            print("submitted",name,op,flush=True)
            active+=1
        time.sleep(45)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true",help="Shenzhen 2020 only")
    parser.add_argument("--retry-failed",action="store_true")
    args=parser.parse_args()
    cfg=json.loads(Path(_release_os.environ["STUDY_EE_CONFIG"]).read_text(encoding="utf8"))
    geo=HERE/"modis_city_bounds.json.gz"
    token=hashlib.sha256(json.dumps(["heat-v1",cfg,hashlib.sha256(geo.read_bytes()).hexdigest()],sort_keys=True).encode()).hexdigest()
    old_id=hashlib.sha256(json.dumps([cfg,base.YEARS,base.SCENES,"summer-v1"],sort_keys=True).encode()).hexdigest()[:12]
    old_path=HERE/f"run_{old_id}"/"progress.sqlite"
    old=sqlite3.connect(old_path.resolve().as_uri()+"?mode=ro",uri=True) if old_path.exists() else None
    OUT.mkdir(exist_ok=True)
    lock=(OUT/"runner.lock").open("a+b")
    lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    with gzip.open(geo,"rt",encoding="utf8") as f:
        bounds=json.load(f)
    db=sqlite3.connect(OUT/"progress.sqlite")
    db.executescript("""CREATE TABLE IF NOT EXISTS settings(id TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS events(city TEXT,year INTEGER,state TEXT DEFAULT 'NEW',target TEXT,air REAL,error TEXT,PRIMARY KEY(city,year));
        CREATE TABLE IF NOT EXISTS jobs(name TEXT PRIMARY KEY,city TEXT,year INTEGER,sensor TEXT,times TEXT,state TEXT DEFAULT 'NEW',op TEXT,attempt INTEGER DEFAULT 0,error TEXT);
        CREATE TABLE IF NOT EXISTS scenes(city TEXT,year INTEGER,sensor TEXT,ms INTEGER,lag INTEGER,hour REAL,ids TEXT,origin TEXT,stem TEXT,PRIMARY KEY(city,year,sensor,ms));""")
    saved=db.execute("SELECT id FROM settings").fetchone()
    if saved and saved[0]!=token:
        raise ValueError("Inputs differ from checkpoint")
    with db:
        db.execute("INSERT OR IGNORE INTO settings VALUES(?)",(token,))
        db.executemany("INSERT OR IGNORE INTO events(city,year) VALUES(?,?)",[(c,y) for c in bounds for y in base.YEARS])
        if args.retry_failed:
            for t in ("events","jobs"):
                db.execute("UPDATE "+t+" SET state='NEW',error=NULL WHERE state='FAILED'")
    ee.Initialize(project=cfg["project"])
    study=base.Study(cfg["uv"],cfg["rq"])
    try:
        for i in range(6):
            try:
                return run(db,old,study,bounds,token,args.pilot)
            except (ee.EEException,OSError) as e:
                print("Request error",e,flush=True)
                if i==5:
                    raise
                time.sleep(min(60,5*2**i))
    finally:
        manifest(db)
        db.close()
        if old:
            old.close()
        lock.close()


if __name__=="__main__":
    raise SystemExit(main())
