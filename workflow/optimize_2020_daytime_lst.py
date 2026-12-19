"""2020 daytime only. Restart the same command against the same manifest."""
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[0]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
import csv, gzip, io, json, math, sqlite3, sys, threading, time, zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from functools import lru_cache
from pathlib import Path
from statistics import quantiles
import requests
P=(_STUDY_ROOT / '.')/'Outputs'/'全国2020白天LST覆盖优化'
O=P.parent
B=_EXTERNAL_ROOT / 'national_batch'
sys.path.insert(0,str(_CODE_ROOT/'external/national_batch'))
import ee,national_lst as base,modis_peak as hot,heat_event as heat
from heat_event_results import population,Files,read_csv
CFG=json.loads(Path(_release_os.environ['STUDY_EE_CONFIG']).read_text())
H=B/'heat_event_v1'
D=O/'六城_2020夏季白天LST'
F=O/'六城_2020覆盖率优化'
N=O/'最热日LST_最终首轮统计'
DB=P/'任务清单.sqlite'
SENSOR='LANDSAT/LC08/C02/T1_L2'
FIELDS=['unit_type','FID','lst_C']
events={r['city_key']:r['target_date'].replace('-','') for r in read_csv(H/'events.csv') if r['year']=='2020'}
weights=population()
assert set(weights)==set(events)
bounds=json.load(gzip.open(B/'modis_city_bounds.json.gz','rt',encoding='utf8'))
old=defaultdict(dict)
for r in read_csv(H/'scene_files.csv'):
    if r['year']=='2020' and r['sensor']=='L8':
        ids=tuple(r['source_ids'].split('|'))
        old[r['city_key']][ids]=(r['file_stem'],r['origin'],int(r['scene_ms']))
local_rows=defaultdict(dict)
with gzip.open(N/'定稿_新版逐住区白天LST.csv.gz','rt',encoding='utf-8-sig') as src:
    for r in csv.DictReader(src):
        if r['year']=='2020':
            cache=local_rows[r['city'],int(r['scene_ms'])]
            if r['LST_day_raw']:cache[r['type'],int(float(r['FID']))]=float(r['LST_day_raw'])
six=defaultdict(list)
for r in read_csv(F/'逐日候选审计.csv'):
    if float(r['air_C'])>=float(r['P75_C']):six[r['city']].append(r)
six_ids=defaultdict(list)
for r in read_csv(F/'scenes.csv'):six_ids[r['city'],r['scene'][-8:]].append([r['scene'],int(r['ms'])])
airdb=sqlite3.connect((N/'邻近日气温与质控缓存.sqlite').as_uri()+'?mode=ro',uri=True)
air_cache={c:json.loads(v) for c,v in airdb.execute("select city,val from cache where kind='air' and yr='2020'")}
airdb.close()
thread=threading.local()
def db():
    if not hasattr(thread,'db'):thread.db=sqlite3.connect(DB,timeout=90)
    return thread.db
db().executescript("""
pragma journal_mode=WAL;
create table if not exists city(c primary key,plan,status,error);
create table if not exists day(c,d,summary,primary key(c,d));
create table if not exists winner(c primary key,d,score,dist,detail blob);
""")
def pack(rows):return zlib.compress(json.dumps([[t,f,x] for (t,f),x in rows.items()],separators=(',',':'),allow_nan=False).encode())
@lru_cache(maxsize=4)
def drive_file(stem,origin):
    return Files(CFG).fetch(stem,origin)
def plan(c):
    short=c.split('|')[-1]
    if short in six:
        return [[r['date'],float(r['air_C']),float(r['percentile']),float(r['P75_C']),six_ids[short,r['date']]] for r in six[short]]
    air=air_cache.get(c)
    if air is None:
        data=hot.city_daily_series(ee.Geometry(bounds[c],proj='EPSG:4326',geodesic=False),2020).getInfo()
        air={k[:8]:v/data[k[:8]+'_a']-273.15 for k,v in data.items() if k.endswith('_ta')}
    assert len(air)==92 and all(math.isfinite(v) for v in air.values())
    p75=quantiles(air.values(),n=4,method='inclusive')[2]
    eligible={d for d,v in air.items() if v>=p75}
    units,region,_=study.geography(c)
    images=(ee.ImageCollection(SENSOR).filterDate('2020-06-01','2020-09-01').filterBounds(region)
            .filter(ee.Filter.eq('PROCESSING_LEVEL','L2SP'))
            .map(lambda i:i.set('day',i.date().format('yyyyMMdd'))).filter(ee.Filter.inList('day',sorted(eligible))))
    images=images.map(lambda i:i.set('hits',units.filterBounds(i.geometry()).limit(1).size())).filter(ee.Filter.gt('hits',0))
    pairs=images.reduceColumns(ee.Reducer.toList(2),['system:index',base.TIME]).get('list').getInfo()
    grouped=defaultdict(list)
    for id,ms in pairs:grouped[id[-8:]].append([id,int(ms)])
    return [[d,air[d],100*sum(v<=air[d] for v in air.values())/92,p75,sorted(grouped[d])] for d in sorted(grouped)]
def extract(c,d,pairs):
    ids={i for i,_ in pairs}
    values={};duplicates=set(); missing=set(ids)
    for group,(stem,origin,ms) in old[c].items():
        if not set(group)<=ids:continue
        if (c,ms) in local_rows:prior=local_rows[c,ms]
        else:
            prior={(r['unit_type'],int(float(r['FID']))):float(r['lst_C']) for r in drive_file(stem,origin) if int(r['scene_ms'])==ms and r['lst_C']}
        duplicates.update(values.keys()&prior.keys());values.update(prior);missing.difference_update(group)
    if missing or duplicates:
        units,_,_=study.geography(c)
        images=ee.ImageCollection.fromImages([ee.Image(SENSOR+'/'+i) for i in sorted(ids)])
        if missing!=ids:
            filters=[ee.Filter.bounds(ee.Image(SENSOR+'/'+i).geometry()) for i in sorted(missing)]
            for typ in ('UV','RQ'):
                fids=[f for t,f in duplicates if t==typ]
                if fids:filters.append(ee.Filter.And(ee.Filter.eq('unit_type',typ),ee.Filter.inList('FID',fids)))
            units=units.filter(ee.Filter.Or(*filters))
        images=images.map(lambda i:i.set(base.TIME,0))
        fc=heat.scene_table('L8',units,images,[0]).select(FIELDS,retainGeometry=False)
        url=fc.getDownloadURL('csv',selectors=FIELDS)
        resp=requests.get(url,timeout=600);resp.raise_for_status()
        reader=csv.DictReader(io.StringIO(resp.content.decode('utf-8-sig')))
        assert set(reader.fieldnames)==set(FIELDS),reader.fieldnames
        fresh={(r['unit_type'],int(float(r['FID']))):float(r['lst_C']) for r in reader}
        assert duplicates<=fresh.keys(),('missing_overlap',len(duplicates-fresh.keys()))
        values.update(fresh)
    return {k:v for k,v in values.items() if math.isfinite(v) and v>=0}
def run(c):
    conn=db()
    row=conn.execute('select plan,status from city where c=?',(c,)).fetchone()
    if row and row[1] in ('done','undefined'):return
    w=weights[c];den={t:math.fsum(v for (typ,_),v in w.items() if typ==t and v>0) for t in ('UV','RQ')}
    if min(den.values())<=0:
        with conn:conn.execute("insert or replace into city values(?,null,'undefined',null)",(c,))
        return
    jobs=json.loads(row[0]) if row and row[0] is not None else plan(c)
    with conn:conn.execute("insert or replace into city values(?,?,'running',null)",(c,json.dumps(jobs)))
    short=c.split('|')[-1]
    for d,air,pct,p75,pairs in jobs:
        if conn.execute('select 1 from day where c=? and d=?',(c,d)).fetchone():continue
        times=[ms for _,ms in pairs];assert max(times)-min(times)<=300000,(c,d)
        sixrow=next((r for r in six.get(short,[]) if r['date']==d),None)
        values=None
        s=dict(city=c,date=d,air_C=air,P75_C=p75,percentile=pct,scene_ids='|'.join(i for i,_ in sorted(pairs)),span_seconds=(max(times)-min(times))/1000)
        if sixrow:
            for t in den:
                for k in ('units','pop','coverage','den'):s[t+'_'+k]=float(sixrow[t+'_'+k])
        else:
            values=extract(c,d,pairs)
            for t in den:
                keys=[k for k in values if k[0]==t]
                pop=math.fsum(w[k] for k in keys if w.get(k,0)>0)
                s.update({t+'_units':len(keys),t+'_pop':pop,t+'_coverage':pop/den[t],t+'_den':den[t]})
        score=min(s['UV_coverage'],s['RQ_coverage']);s['min_coverage']=score
        dist=abs((date.fromisoformat(d)-date.fromisoformat(events[c])).days)
        prev=conn.execute('select score,dist,d from winner where c=?',(c,)).fetchone()
        with conn:
            if score>0 and (not prev or (score,-dist,-int(d))>(prev[0],-prev[1],-int(prev[2]))):
                if values is None:
                    with gzip.open(D/'daily'/f'{short}_{d}.csv.gz','rt') as f:
                        values={(r['unit_type'],int(float(r['FID']))):float(r['lst_C']) for r in csv.DictReader(f) if float(r['lst_C'])>=0}
                conn.execute('insert or replace into winner values(?,?,?,?,?)',(c,d,score,dist,pack(values)))
            conn.execute('insert into day values(?,?,?)',(c,d,json.dumps(s)))
    with conn:conn.execute("update city set status='done' where c=?",(c,))
def export():
    cs=[];ds=[];unitpath=P/'入选日逐住区LST.csv'
    with unitpath.with_suffix('.tmp').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['city','unit_type','FID','LST_day_C'])
        for c in sorted(events):
            dates=[json.loads(v) for v, in db().execute('select summary from day where c=? order by d',(c,))]
            ds.extend(dates);win=db().execute('select d,detail from winner where c=?',(c,)).fetchone()
            status=db().execute('select status from city where c=?',(c,)).fetchone()[0]
            sel=dict(city=c,target_date=events[c],candidate_count=len(dates),status='selected' if win else ('undefined_population_denominator' if status=='undefined' else 'no_joint_positive_coverage' if dates else 'no_eligible_overpass'))
            if win:
                summary=next(r for r in dates if r['date']==win[0]);sel.update(summary)
                rows=json.loads(zlib.decompress(win[1]));assert len(rows)==summary['UV_units']+summary['RQ_units']
                for t in ('UV','RQ'):
                    pop=math.fsum(weights[c][t,fid] for typ,fid,v in rows if typ==t and weights[c].get((t,fid),0)>0)
                    assert abs(pop-summary[t+'_pop'])<1e-4
                writer.writerows([c,*r] for r in rows)
            cs.append(sel)
    for name,rows in [('最终选景',cs),('候选日覆盖率',ds)]:
        tmp=P/(name+'.tmp')
        with tmp.open('w',encoding='utf-8-sig',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));wr.writeheader();wr.writerows(rows)
        tmp.replace(P/(name+'.csv'))
    unitpath.with_suffix('.tmp').replace(unitpath)
    with db():db().execute('update winner set detail=null')
    db().execute('vacuum')
if __name__=='__main__':
    if (P/'入选日逐住区LST.csv').exists():sys.exit(0)
    ee.Initialize(project=CFG['project']);study=base.Study(CFG['uv'],CFG['rq'])
    with ThreadPoolExecutor(8) as pool:
        pending={pool.submit(run,c):c for c in events}
        for future in as_completed(pending):
            c=pending[future]
            try:future.result()
            except Exception as e:
                msg=str(e).split('https://')[0][:500] or type(e).__name__
                with db():db().execute("insert into city values(?,null,'failed',?) on conflict(c) do update set status='failed',error=excluded.error",(c,msg))
                print(c,msg,flush=True)
    if db().execute("select count(*) from city where status in ('done','undefined')").fetchone()[0]!=len(events):sys.exit(2)
    export()


