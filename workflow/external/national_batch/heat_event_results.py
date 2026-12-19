"""Summarize completed event exports and reuse just the relevant original scene rows."""
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
import csv
import io
import json
import math
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import ee
from google.auth.exceptions import TransportError
from google.auth.transport.requests import AuthorizedSession
from requests.adapters import HTTPAdapter
from requests.exceptions import ConnectionError, Timeout
from urllib3.util.retry import Retry
from heat_event import HERE, OUT, DRIVE, safe

BASE = Path(str(_STUDY_ROOT / 'Outputs'))
SUMMARY = ["city_key","year","target_date","city_air_C","metric","scene_ms","offset_days",
           "solar_hour","source","uv_valid_n","rq_valid_n","uv_valid_population_fraction",
           "rq_valid_population_fraction","uv_C","rq_C","uv_minus_rq_C","interpretation"]


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as file:
        return list(csv.DictReader(file))


def population():
    tr={r["city_name_original"]:r["city"] for r in read_csv(BASE/"UV_NUV_FID_city_English_20261123/city_name_mapping.csv")}
    result=defaultdict(dict)
    with (BASE/"GHSPOP_正式分析更新/01_新版分析总表.csv").open(encoding="utf-8-sig",newline="") as file:
        for r in csv.DictReader(file):
            if not r["p_name1"] or not r["city_name_std"]:
                continue
            p={"Inner Mong":"Inner Mongolia","Heilongjia":"Heilongjiang"}.get(r["p_name1"],r["p_name1"])
            city=p+"|"+tr[r["city_name_std"]]
            k=r["type"],int(float(r["FID"]))
            if k in result[city]:
                raise ValueError(f"duplicate master FID {k}")
            result[city][k]=float(r["pop_sum"])
    return result


def quote(s):
    return s.replace("\\","\\\\").replace("'","\\'")


class Files:
    def __init__(self,cfg):
        self.drive=AuthorizedSession(ee.data.get_persistent_credentials())
        self.drive.mount("https://",HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,
                         status_forcelist=(429,500,502,503,504))))
        self.old=cfg["folder"]
        self.folders={}

    def search(self,q):
        items=[]
        token=None
        while True:
            response=self.drive.get("https://www.googleapis.com/drive/v3/files",params={
                "q":q+" and trashed=false","fields":"nextPageToken,files(id,name,md5Checksum)",
                "pageSize":1000,"pageToken":token},timeout=45)
            response.raise_for_status()
            page=response.json()
            items.extend(page.get("files",[]))
            token=page.get("nextPageToken")
            if not token:
                return items

    def fetch(self,stem,origin):
        name=stem+".csv"
        folder=self.old if origin=="reuse" else DRIVE
        if folder not in self.folders:
            matches=self.search("mimeType='application/vnd.google-apps.folder' and name='"+quote(folder)+"'")
            if not matches:
                raise FileNotFoundError(folder)
            self.folders[folder]=[f["id"] for f in matches]
        parent=" or ".join("'"+quote(i)+"' in parents" for i in self.folders[folder])
        matches=self.search("("+parent+") and name='"+quote(name)+"'")
        if not matches:
            raise FileNotFoundError(name)
        if len({f.get("md5Checksum",f["id"]) for f in matches})!=1:
            raise ValueError("conflicting Drive files: "+name)
        response=self.drive.get("https://www.googleapis.com/drive/v3/files/"+matches[0]["id"],
                                params={"alt":"media"},timeout=120)
        response.raise_for_status()
        return list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"),newline="")))


def stats(rows,weights,field):
    numer={t:0. for t in ("UV","RQ")}
    denom=numer.copy()
    total=numer.copy()
    counts={"UV":0,"RQ":0}
    seen=set()
    for (t,_),w in weights.items():
        total[t]+=max(0,w)
    for r in rows:
        k=r["unit_type"],int(float(r["FID"]))
        if k in seen:
            raise ValueError(f"repeated observation {k}")
        seen.add(k)
        w=weights.get(k,0.)
        if not r[field] or w<=0:
            continue
        temp=float(r[field])
        if not math.isfinite(temp):
            continue
        t=k[0]
        numer[t]+=w*temp
        denom[t]+=w
        counts[t]+=1
    means={t:numer[t]/denom[t] if denom[t] else None for t in numer}
    return [counts["UV"],counts["RQ"],*[denom[t]/total[t] if total[t] else None for t in ("UV","RQ")],
            means["UV"],means["RQ"],means["UV"]-means["RQ"] if all(v is not None for v in means.values()) else None]


def summarize(db,files,weights,event):
    city,year,target,air=event
    prefix=f"HE_{safe(city)}_{year}"
    data=files.fetch(prefix+"_MODIS","new")
    if not data or any(r["target_date"]!=target for r in data):
        raise ValueError("unexpected MODIS target or empty roster: "+prefix)
    if not set(weights).issubset({(r["unit_type"],int(float(r["FID"]))) for r in data}):
        raise ValueError("MODIS export missing official FIDs: "+prefix)
    out=[]
    def add(metric,ms,lag,hour,origin,rows,field,label):
        out.append([city,year,target,air,metric,ms,lag,hour,origin,*stats(rows,weights,field),label])
    add("MODIS_event_night",None,0,None,"new",data,"night_C","target night")
    add("MODIS_21day_median",None,None,None,"new",data,"window_C","window")
    common=[r for r in data if r["night_C"] and r["window_C"]]
    add("MODIS_window_on_matched_units",None,None,None,"new",common,"window_C","same units as exact-night comparison")
    scenes=db.execute("SELECT sensor,ms,lag,hour,origin,stem FROM scenes WHERE city=? AND year=? ORDER BY sensor,stem,ms",(city,year)).fetchall()
    for sensor,field in [("L8","Landsat_day"),("ECO","ECOSTRESS_night")]:
        selected=[v for v in scenes if v[0]==sensor]
        if not selected or (sensor=="L8" and all(v[2]!=0 for v in selected)):
            add(field,None,0,None,"",[],"lst_C","no exact overpass")
        last=None
        for _,ms,lag,hour,origin,stem in selected:
            if last!=(origin,stem):
                rows=files.fetch(stem,origin)
                last=origin,stem
            observed=[r for r in rows if int(r["scene_ms"])==ms]
            label="target night" if sensor=="ECO" else ("target day" if lag==0 else "nearby day only")
            add(field,ms,lag,hour,origin,observed,"lst_C",label)
    return out


def main():
    cfg=json.loads(Path(_release_os.environ["STUDY_EE_CONFIG"]).read_text(encoding="utf8"))
    weights=population()
    files=Files(cfg)
    source=sqlite3.connect((OUT/"progress.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
    local=sqlite3.connect(OUT/"results.sqlite")
    local.execute("CREATE TABLE IF NOT EXISTS results(city TEXT,year INTEGER,rows_json TEXT,PRIMARY KEY(city,year))")
    delay=15
    while True:
        eligible=source.execute("""SELECT e.city,e.year,e.target,e.air FROM events e WHERE e.state='PLANNED'
            AND NOT EXISTS(SELECT 1 FROM jobs j WHERE j.city=e.city AND j.year=e.year AND j.state!='DONE')
            ORDER BY e.rowid""").fetchall()
        completed=set(local.execute("SELECT city,year FROM results"))
        for event in eligible:
            if event[:2] in completed:
                continue
            try:
                rows=summarize(source,files,weights[event[0]],event)
            except FileNotFoundError as exc:
                print("Waiting for Drive file",exc,flush=True)
                continue
            except (TransportError, ConnectionError, Timeout) as exc:
                print("Drive connection interrupted; will retry:", exc, flush=True)
                break
            with local:
                local.execute("INSERT INTO results VALUES(?,?,?)",(*event[:2],json.dumps(rows)))
            print("Analyzed",event[:3],flush=True)
            delay=15
        path=OUT/"city_event_results.csv"
        if local.execute("SELECT count(*) FROM results").fetchone()[0]:
            tmp=path.with_suffix(".tmp")
            with tmp.open("w",encoding="utf-8-sig",newline="") as f:
                w=csv.writer(f);w.writerow(SUMMARY)
                for encoded, in local.execute("SELECT rows_json FROM results ORDER BY city,year"):
                    w.writerows(json.loads(encoded))
            tmp.replace(path)
        if source.execute("SELECT count(*) FROM events").fetchone()[0]==local.execute("SELECT count(*) FROM results").fetchone()[0]:
            return
        time.sleep(delay)
        delay=min(120,delay*2)


if __name__=="__main__":
    main()
