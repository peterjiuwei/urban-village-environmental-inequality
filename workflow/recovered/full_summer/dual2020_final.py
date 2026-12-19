from pathlib import Path
import csv,io,gzip,json,math,sqlite3,sys,time,zlib
import os as _release_os
from datetime import date
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import requests
O=Path(_release_os.environ['STUDY_ROOT']).resolve()/'Outputs'
S=O/'全国2020白天LST_P50增量'
P=O/'全国2020白天LST_全夏季与P50'
G=O/'全国2020白天LST覆盖优化'
N=O/'最热日LST_最终首轮统计'
D=O/'六城_2020夏季白天LST'
B=Path(_release_os.environ['STUDY_EXTERNAL_ROOT'])/'national_batch'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'external/national_batch'))
import ee,national_lst as base,heat_event as heat
from heat_event_results import Files,population,read_csv
cfg=json.loads(Path(_release_os.environ['STUDY_EE_CONFIG']).read_text())

dbpath=P/'任务清单.sqlite'
fields=['unit_type','FID','lst_C']
sensor='LANDSAT/LC08/C02/T1_L2'
types=('UV','RQ')
weights=population()
def connect():
    return sqlite3.connect(dbpath,timeout=60)
db=connect()
def valid(rows):return {k:v for k,v in rows.items() if math.isfinite(v) and v>=0}
def pop(c,keys):return {t:math.fsum(weights[c].get(k,0) for k in keys if k[0]==t and weights[c].get(k,0)>0) for t in types}
def stats(c,d,air,pct,ids,rows,source):
    w=pop(c,rows);den=pop(c,weights[c]);out=dict(city=c,date=d,air_C=air,percentile=pct,scene_ids='|'.join(sorted(ids)),source=source)
    for t in types:
        out.update({t+'_units':sum(k[0]==t for k in rows if k in weights[c]),t+'_pop':w[t],t+'_den':den[t],t+'_coverage':w[t]/den[t] if den[t] else 0})
    out['min_coverage']=min(out[t+'_coverage'] for t in types)
    return out
def rank(s):
    return (float(s['min_coverage']),-abs((date.fromisoformat(s['date'])-date.fromisoformat(p75[s['city']]['target_date'])).days),-int(s['date'].replace('-','')))
def outranks(s,prev):
    score=float(s['min_coverage']);oldscore=float(prev['min_coverage']) if prev else 0
    if score<=0:return False
    if abs(score-oldscore)>1e-12:return score>oldscore
    return bool(prev and prev['source']!='P75正式缓存' and rank(s)[1:]>rank(prev)[1:])
@lru_cache(maxsize=24)
def drive(stem,origin):
    return Files(cfg).fetch(stem,origin)
def historical_values(c,group,meta):
    stem,origin,ms=meta
    if (c,ms) in historical:return historical[c,ms]
    try:
        return {(r['unit_type'],int(float(r['FID']))):float(r['lst_C']) for r in drive(stem,origin) if str(ms)==r['scene_ms'] and r['lst_C']}
    except (FileNotFoundError, requests.HTTPError):
        return None
def extract(conn,c,d,ids,units):
    reuse={};dups=set();missing=set(ids)
    for group,meta in hist_meta[c].items():
        if not set(group)<=missing:continue
        prior_rows=historical_values(c,group,meta)
        if prior_rows is None:continue
        dups.update(reuse.keys()&prior_rows.keys());reuse.update(prior_rows);missing.difference_update(group)
    if not missing and not dups:return valid(reuse)
    if missing!=set(ids):
        filters=[ee.Filter.bounds(ee.Image(sensor+'/'+i).geometry()) for i in sorted(missing)]
        for t in types:
            fids=sorted(i for k,i in dups if k==t)
            if fids:filters.append(ee.Filter.And(ee.Filter.eq('unit_type',t),ee.Filter.inList('FID',fids)))
        units=units.filter(ee.Filter.Or(*filters))
    images=ee.ImageCollection.fromImages([ee.Image(sensor+'/'+i).set(base.TIME,0) for i in sorted(ids)])
    fc=heat.scene_table('L8',units,images,[0]).select(fields,retainGeometry=False)
    with conn:conn.execute('update final_jobs set attempts=attempts+1 where city=? and date=?',(c,d))
    resp=requests.get(fc.getDownloadURL('csv',selectors=fields),timeout=600);resp.raise_for_status()
    data=csv.DictReader(io.StringIO(resp.content.decode('utf-8-sig')))
    assert set(data.fieldnames)==set(fields)
    fresh={}
    for r in data:
        k=r['unit_type'],int(float(r['FID']))
        assert k not in fresh
        fresh[k]=float(r['lst_C'])
    assert dups<=fresh.keys(),('overlap',len(dups-fresh.keys()))
    reuse.update(fresh)
    return valid(reuse)

import hashlib,threading
from concurrent.futures import wait,FIRST_COMPLETED
from bisect import bisect_right
from collections import deque
db.executescript("""
pragma journal_mode=WAL;
create table if not exists final_jobs(city,date,status,attempts integer default 0,summary,error,primary key(city,date));
create table if not exists final_pick(city,mode,date,summary,primary key(city,mode));
create table if not exists final_detail(city,date,detail,primary key(city,date));
create table if not exists final_info(key primary key,value);
create table if not exists final_checkpoints(n primary key,payload);
""")
def get(k):
    r=db.execute('select value from final_info where key=?',(k,)).fetchone()
    return json.loads(r[0]) if r else None
def put(k,v):
    db.execute('insert or replace into final_info values(?,?)',(k,json.dumps(v,ensure_ascii=False)))
if get('published'):sys.exit(0)
def publish():
    for n in ['入选日逐住区LST','最终选景','候选日覆盖率']:
        f=P/(n+'.tmp')
        if f.exists():f.replace(f.with_suffix('.csv'))
    with db:
        db.execute('delete from final_detail')
        put('published',True)
if get('staged'):
    publish()
    sys.exit(0)
p75={r['city']:r for r in read_csv(G/'最终选景.csv')}
mode_names=('P50','全夏季')
first={(r['city'],r['scheme']):r for r in read_csv(P/'最终选景.csv')}
firstdays=read_csv(P/'候选日覆盖率.csv')
done={(r['city'],r['date']):r for r in firstdays}
assert len(done)==len(firstdays)
base_rows=defaultdict(dict)
for r in read_csv(P/'入选日逐住区LST.csv'):
    k=(r['unit_type'],int(r['FID']));v=float(r['LST_day_C'])
    for m,flag in [('P50','P50'),('全夏季','full_summer')]:
        if r[flag]=='1':base_rows[r['city'],m][k]=v
den_city={c:pop(c,w) for c,w in weights.items()}
assert all(abs(pop(c,base_rows[c,m])[t]-float(r[t+'_pop']))<1e-5 for (c,m),r in first.items() for t in types)
m0=O/'GHSPOP_正式分析更新/01_新版分析总表.csv'
gmeta={r['city_uid']:r['p_region4_display'] for r in read_csv(O/'GHSPOP_正式分析更新/02_统计结果/Result2_city_population_weighted_greenness.csv')}
geo={};uid={};region_den=Counter();den=Counter();city_region={}
for r in read_csv(m0):
    k=r['type'],int(float(r['FID']))
    reg=gmeta.get(r['city_uid']) or {'东部':'East','中部':'Central','西部':'West','东北':'Northeast'}.get(r['p_region4'],'Other/Unclassified')
    v=float(r['pop_sum'] or 0);v=v if v>0 else 0
    geo[k]=(reg,v);region_den[reg,k[0]]+=v;den[k[0]]+=v
for r in read_csv(O/'图3昼夜温差与图4白天绿热_2020/台湾市县统一版/定稿_原版住区属性.csv'):
    uid[r['type'],int(float(r['FID']))]=r['city_uid']
for c,w in weights.items():
    reg=Counter()
    for k,v in w.items():
        if v>0:reg[geo[k][0]]+=v
    city_region[c]=reg.most_common(1)[0][0] if reg else 'Other/Unclassified'
def baseline():
    return {m:{t:math.fsum(float(r[t+'_pop']) for (c,n),r in first.items() if n==m) for t in types} for m in mode_names}
def read_air(file,sql):
    with sqlite3.connect(file.resolve().as_uri()+'?mode=ro',uri=True) as source:
        return {c:json.loads(v) for c,v in source.execute(sql)}
air=read_air(N/'邻近日气温与质控缓存.sqlite',"select city,val from cache where kind='air' and yr='2020'")
air.update(read_air(S/'任务清单.sqlite','select city,payload from batch2_air'))
air.update({c:json.loads(v) for c,v in db.execute('select city,series from air')})
sixnames={c.split('|')[-1]:c for c in p75 if c.split('|')[-1] in ['Beijing','Shanghai','Guangzhou','Wuhan','Chengdu','Haerbin']}
sixair=defaultdict(dict)
for r in read_csv(D/'高温方案_逐日气温.csv'):sixair[sixnames[r['city']]][r['date']]=float(r['air'])
air.update(sixair)
air_values={c:sorted(v.values()) for c,v in air.items()}
def weather(c,d):
    t=air[c][d.replace('-','')]
    return t,100*bisect_right(air_values[c],t)/92
def start_rank(c,d):
    return (-abs((date.fromisoformat(d)-date.fromisoformat(p75[c]['target_date'])).days),-int(d.replace('-','')))
def maybe_better(c,d,upper,inc):
    score=float(inc['min_coverage'])
    if upper<=0:return False
    if upper>score+1e-12:return True
    return upper+1e-12>=score and bool(inc['date']) and inc['source']!='P75正式缓存' and start_rank(c,d)>start_rank(c,inc['date'])
eligible_cities={c for c,w in den_city.items() if min(w.values())>0}
ready={c:json.loads(v) for c,v in db.execute('select city,scenes from catalog where error is null')}
unneeded={c for c in eligible_cities-ready.keys() if all(float(first[c,m]['min_coverage'])>=1-1e-12 and
          (first[c,m]['source']=='P75正式缓存' or first[c,m]['date']==p75[c]['target_date']) for m in mode_names)}
need=eligible_cities-ready.keys()-unneeded
assert set(ready)|need<=air.keys(),(set(ready)|need)-air.keys()
ee.Initialize(project=cfg['project'])
study=base.Study(cfg['uv'],cfg['rq'])
def fetch_catalog(c):
    units,region,_=study.geography(c)
    def describe(img):
        return img.set({'hit':units.filterBounds(img.geometry()).limit(1).size(),
                        'box':img.geometry().bounds(100,ee.Projection('EPSG:4326')).coordinates()})
    col=(ee.ImageCollection(sensor).filterBounds(region).filterDate('2020-06-01','2020-09-01')
        .filter(ee.Filter.eq('PROCESSING_LEVEL','L2SP')).map(describe).filter(ee.Filter.gt('hit',0)))
    out=defaultdict(list)
    for i,ms,b in col.reduceColumns(ee.Reducer.toList(3),['system:index',base.TIME,'box']).get('list').getInfo():
        d=date.fromisoformat(i[-8:]).isoformat()
        if (c,d) not in done:
            x,y=zip(*b[0]);out[d].append((i,int(ms),min(x),min(y),max(x),max(y)))
    return dict(out)
catalog_errors={}
for c in sorted(need):
    try:
        v=fetch_catalog(c);ready[c]=v
        with db:db.execute('insert or replace into catalog values(?,?,null)',(c,json.dumps(v)))
    except Exception as e:catalog_errors[c]=str(e).split('https://')[0][:350]
print('INDEX',len(ready),'追加',len(need)-len(catalog_errors),'满覆盖且不可改选',len(unneeded),flush=True)
historical=defaultdict(dict);hist_meta=defaultdict(dict)
scene_ids={c:{i for g in q.values() for i,*_ in g} for c,q in ready.items()}
for r in read_csv(B/'heat_event_v1/scene_files.csv'):
    c=r['city_key']
    if r['year']=='2020' and r['sensor']=='L8' and c in ready:
        group=tuple(r['source_ids'].split('|'))
        if set(group)<=scene_ids[c]:hist_meta[c][group]=(r['file_stem'],r['origin'],int(r['scene_ms']))
todo_cache={(c,m[2]) for c,r in hist_meta.items() for m in r.values()}
with gzip.open(N/'定稿_新版逐住区白天LST.csv.gz','rt',encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        if r['year']=='2020':
            key=r['city'],int(r['scene_ms'])
            if key in todo_cache:
                z=historical[key]
                if r['LST_day_raw']:z[r['type'],int(float(r['FID']))]=float(r['LST_day_raw'])
di={}
local=threading.local()
drv=Files(cfg)
for origin,folder in [('new',heat.DRIVE),('reuse',cfg['folder'])]:
    names={z[0]+'.csv' for c,m in hist_meta.items() for z in m.values() if z[1]==origin and (c,z[2]) not in historical}
    if not names:continue
    fl=drv.search("mimeType='application/vnd.google-apps.folder' and name='"+folder.replace("'","\'")+"'")
    for f in fl:
        for x in drv.search("'"+f['id']+"' in parents"):
            if x['name'] not in names:continue
            key=origin,x['name']
            if key in di and di[key]['md5Checksum']!=x['md5Checksum']:raise ValueError('Historical Drive exports conflict')
            di[key]=x
print('CACHE INDEX',len(di),'本地单景',len(historical),flush=True)
@lru_cache(maxsize=96)
def drive(stem,origin):
    obj=di.get((origin,stem+'.csv'))
    if not obj:raise FileNotFoundError(stem)
    if not hasattr(local,'client'):local.client=Files(cfg)
    resp=local.client.drive.get('https://www.googleapis.com/drive/v3/files/'+obj['id'],params={'alt':'media'},timeout=120)
    resp.raise_for_status()
    assert hashlib.md5(resp.content).hexdigest()==obj['md5Checksum']
    return tuple(csv.DictReader(io.StringIO(resp.content.decode('utf-8-sig'))))
def historical_values(c,group,meta):
    stem,origin,ms=meta
    if (c,ms) in historical:return historical[c,ms]
    try:
        return {(r['unit_type'],int(float(r['FID']))):float(r['lst_C']) for r in drive(stem,origin)
                if str(ms)==r['scene_ms'] and r['lst_C']}
    except FileNotFoundError:return None
def load_blob(z):return {(t,i):v for t,i,v in json.loads(zlib.decompress(z))}
def incumbent(c,mode):
    r=db.execute('select date,summary from final_pick where city=? and mode=?',(c,mode)).fetchone()
    if r:
        d,s=r
        z=db.execute('select detail from final_detail where city=? and date=?',(c,d)).fetchone()[0]
        return json.loads(s),load_blob(z)
    return first[c,mode],base_rows[c,mode]
def accept(c,d,j,rows):
    ids,span,pct,_,_,_=j
    t,_=weather(c,d)
    n=db.execute('select attempts from final_jobs where city=? and date=?',(c,d)).fetchone()[0]
    s=stats(c,d,t,pct,ids,rows,'最终GEE共享候选' if n else '最终复用历史温度')
    s['span_seconds']=span/1000
    ways=[m for m in mode_names if (m!='P50' or pct>=50) and outranks(s,incumbent(c,m)[0])]
    with db:
        if ways:
            z=zlib.compress(json.dumps([[t,i,x] for (t,i),x in rows.items()],allow_nan=False).encode())
            db.execute('insert or replace into final_detail values(?,?,?)',(c,d,z))
            for m in ways:db.execute('insert or replace into final_pick values(?,?,?,?)',(c,m,d,json.dumps(s,ensure_ascii=False)))
            db.execute('delete from final_detail where city=? and date not in (select date from final_pick where city=?)',(c,c))
        db.execute("update final_jobs set status=?,summary=?,error=null where city=? and date=?",('有效计算' if n else '复用历史',json.dumps(s,ensure_ascii=False),c,d))
    return ways
boxes={(t,i):(a,b,c,d) for t,i,a,b,c,d in json.loads((Path(_release_os.environ['STUDY_WORK_DIR'])/'dual_final_bounds.json').read_text('utf8'))}
def footprint(c,scenes):
    bs=[r[2:] for r in scenes]
    keys=set()
    for k,p in weights[c].items():
        if not p>0:continue
        b=boxes.get(k)
        # Use the union of both local geometry sources. Keep unresolved FIDs in the upper bound.
        # Expand by more than the 30 m grid diameter across all study latitudes.
        if b is None or any(b[0]<=s[2]+.002 and b[2]>=s[0]-.002 and b[1]<=s[3]+.002 and b[3]>=s[1]-.002 for s in bs):keys.add(k)
    return keys
old_status={(c,d):s for c,d,s in db.execute('select city,date,status from final_jobs')}
q={}
assert all(c in eligible_cities for c in ready)
with db:
    for c,dates in ready.items():
        for d,sc in dates.items():
            if (c,d) in done or old_status.get((c,d)) in ('有效计算','复用历史','严格上限排除','服务限制未完成','无有效景幅'):continue
            ids=tuple(sorted({r[0] for r in sc}))
            span=max(r[1] for r in sc)-min(r[1] for r in sc)
            assert span<=300000,(c,d,span)
            t,pct=weather(c,d)
            hit=footprint(c,sc);cap=pop(c,hit)
            upper=min(cap[t]/den_city[c][t] for t in types)
            hist=[group for group in hist_meta[c] if set(group)<=set(ids)]
            reusable=[g for g in hist if (c,hist_meta[c][g][2]) in historical or (hist_meta[c][g][1],hist_meta[c][g][0]+'.csv') in di]
            covered={i for g in reusable for i in g}
            cost=0 if covered==set(ids) and len(reusable)==1 else 1 if covered else 2
            q.setdefault(c,{})[d]=(ids,span,pct,cost,hit,upper)
            db.execute("insert or ignore into final_jobs(city,date,status) values(?,?,'待处理')",(c,d))
def shortlist(c):
    current={m:incumbent(c,m) for m in mode_names}
    pruned=[];top=None
    for d,j in q[c].items():
        _,_,pct,cost,hit,upper=j
        modes=[m for m in mode_names if (m!='P50' or pct>=50) and maybe_better(c,d,upper,current[m][0])]
        if not modes:pruned.append(d);continue
        candidate=[pop(c,hit-current[m][1].keys()) for m in modes]
        gain=max(v['UV']+.25*v['RQ']*den['UV']/den['RQ'] for v in candidate)
        priority=gain*(1.30 if city_region[c]=='West' else 1)/(1+.22*cost)
        score=(cost==0,priority,start_rank(c,d),d)
        if top is None or score>top[0]:top=(score,d)
    with db:
        for d in pruned:
            j=q[c].pop(d)
            db.execute("update final_jobs set status='严格上限排除',error=? where city=? and date=?",(f'较低覆盖率上限={j[-1]:.15g}',c,d))
    return top
def worker(c,d,j):
    try:
        with connect() as cn:
            units,_,_=study.geography(c)
            return extract(cn,c,d,j[0],units),None
    except Exception as e:
        msg=str(e).split('https://')[0][:500] or type(e).__name__
        return None,msg
def classify(err):
    s=err.lower()
    if any(v in s for v in ['daily quota','per day','daily eecu','quota limit has been reached','user project has been suspended','billing account','permission denied','not registered']):return 'hard'
    if any(v in s for v in ['429','503','502','504','500 server','temporar','timed out','deadline','connection reset','too many concurrent','service unavailable','connection aborted']):return 'transient'
    return 'other'
def totals():
    out=baseline()
    for c,m,s in db.execute('select city,mode,summary from final_pick'):
        z=json.loads(s)
        for t in types:out[m][t]+=z[t+'_pop']-float(first[c,m][t+'_pop'])
    return out
def checkpoint(n):
    d={m:{t:100*x/den[t] for t,x in z.items()} for m,z in totals().items()}
    with db:db.execute('insert or replace into final_checkpoints values(?,?)',(n,json.dumps(d,ensure_ascii=False)))
    print('CHECKPOINT',n,d,flush=True)
def attempts():
    return db.execute('select coalesce(sum(attempts),0) from final_jobs').fetchone()[0]
stop=None
for c in catalog_errors:print('INDEX ERROR',c,catalog_errors[c],flush=True)
recent=deque(maxlen=12)
last=num=attempts()
if last:print('RESUME',last,flush=True)
choices={c:shortlist(c) for c in q}
retry_after={}
max_workers=14
probe=False
with ThreadPoolExecutor(max_workers) as pool:
    inflight={}
    while (any(choices.values()) or inflight) and not (stop and not inflight):
        if not stop and not (not probe and len(recent)>=8 and sum(recent)>=7):
            target=(2 if probe else max_workers)
            for c in sorted((c for c,v in choices.items() if v),key=lambda c:choices[c][0],reverse=True):
                if len(inflight)>=target:break
                _,d=choices[c]
                if retry_after.get((c,d),0)>time.monotonic():continue
                j=q[c][d]
                choices[c]=None
                with db:db.execute("update final_jobs set status='处理中' where city=? and date=?",(c,d))
                inflight[pool.submit(worker,c,d,j)]=(c,d,j)
        if not inflight:
            if not stop and any(choices.values()):
                time.sleep(4);continue
            break
        ready_f,_=wait(inflight,return_when=FIRST_COMPLETED)
        for f in ready_f:
            c,d,j=inflight.pop(f)
            rows,error=f.result()
            if error is None:
                q[c].pop(d)
                changed=accept(c,d,j,rows)
                recent.append(False)
                if changed:print('PICK',c,d,changed,flush=True)
                if probe:probe=False;recent.clear()
            else:
                kind=classify(error)
                print('ERROR',c,d,kind,error,flush=True)
                with db:
                    if kind=='transient' and (c,d) not in retry_after:
                        retry_after[c,d]=time.monotonic()+45
                        db.execute("update final_jobs set status='暂缓一次恢复',error=? where city=? and date=?",(error,c,d))
                    else:
                        q[c].pop(d)
                        db.execute("update final_jobs set status='服务限制未完成',error=? where city=? and date=?",(error,c,d))
                recent.append(kind=='transient')
                if kind=='hard':stop='GEE账户或项目额度限制'
                elif probe and kind=='transient':stop='GEE服务限流在冷却复查后仍未恢复'
            choices[c]=shortlist(c) if q[c] else None
        if not stop and not probe and len(recent)>=8 and sum(recent)>=7:
            if inflight:continue
            print('COOLDOWN',flush=True)
            time.sleep(45);probe=True;recent.clear()
        num=attempts()
        if num//25>last//25:
            checkpoint(num);last=num
with db:
    db.execute("update final_jobs set status='服务限制未完成' where status in ('处理中','暂缓一次恢复')")
print('STOP',stop,attempts(),totals(),flush=True)
def write(name,rows):
    f=P/(name+'.tmp')
    with f.open('w',encoding='utf-8-sig',newline='') as target:
        w=csv.DictWriter(target,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
    return f
def export():
    states={(c,d):s for c,d,s in db.execute('select city,date,status from final_jobs')}
    candidates=dict(done)
    for c,d,s in db.execute('select city,date,summary from final_jobs where summary is not null'):
        assert (c,d) not in candidates
        a=json.loads(s)
        for t in types:a.pop(t+'_units',None)
        a['in_P50']=int(a['percentile']>=50)
        candidates[c,d]=a
    bycity=defaultdict(list)
    for (c,d),r in candidates.items():bycity[c].append(r)
    selected=[];out=[]
    regional=defaultdict(Counter);regional0=defaultdict(Counter)
    total=defaultdict(Counter);gained=defaultdict(Counter);lost=defaultdict(Counter)
    counts=defaultdict(Counter);searches=defaultdict(Counter);support=defaultdict(lambda:defaultdict(Counter))
    pending_totals=Counter();pending_cap=defaultdict(Counter)
    for c in sorted(p75):
        dates=defaultdict(lambda:({},set()))
        cap=den_city[c]
        for m in mode_names:
            r,z=incumbent(c,m);d=r['date'] or None
            prev=base_rows[c,m];pr=first[c,m]
            chosen=pop(c,z);before=pop(c,prev)
            gp=pop(c,z.keys()-prev.keys());lp=pop(c,prev.keys()-z.keys())
            tested=[x for x in bycity[c] if m!='P50' or int(x['in_P50'])]
            blocking=[dd for dd in ready.get(c,{}) if (c,dd) not in done and (m!='P50' or weather(c,dd)[1]>=50)
                      and states.get((c,dd)) not in ('有效计算','复用历史','严格上限排除','无有效景幅')]
            excluded=sum(states.get((c,dd))=='严格上限排除' for dd in ready.get(c,{}) if (m!='P50' or weather(c,dd)[1]>=50))
            if min(cap.values())<=0:state='无配对人口分母'
            elif c in unneeded:state='有效搜索完成：满覆盖且平局不可改选'
            elif c in catalog_errors or blocking:state='实际计算限制尚未完成'
            else:state='有效搜索完成'
            searches[m][state]+=1;pending_totals[m]+=len(blocking)
            score=float(r['min_coverage'])
            assert abs(max((float(x['min_coverage']) for x in tested),default=0)-score)<1e-10
            row=dict(city=c,scheme=m,date=d,source=r.get('source'),scene_ids=r.get('scene_ids'),percentile=r.get('percentile'),
                     air_C=r.get('air_C'),status='已选' if d else '无共同有效覆盖',incumbent_date=pr['date'],
                     search=state,known_temp_dates=len(tested),pending_dates=len(blocking),footprint_excluded_dates=excluded,
                     min_coverage=score)
            for t in types:
                assert abs(chosen[t]-float(r[t+'_pop']))<1e-5 and abs(chosen[t]-before[t]-gp[t]+lp[t])<1e-5
                left=max(cap[t]-chosen[t],0)
                upper=left if blocking or c in catalog_errors else 0
                pending_cap[m][t]+=upper
                row.update({t+'_total':cap[t],t+'_pop':chosen[t],t+'_coverage':chosen[t]/cap[t] if cap[t] else None,
                            t+'_gained':gp[t],t+'_lost':lp[t],t+'_net':gp[t]-lp[t],t+'_missing':left,t+'_remaining_upper_gain':upper})
            total[m].update(chosen);gained[m].update(gp);lost[m].update(lp)
            selected.append(row)
            for k in prev:
                reg,v=geo[k];regional0[m][reg,k[0]]+=v
            if d:
                if dates[d][1]:assert dates[d][0]==z
                else:dates[d]=(z,set())
                dates[d][1].add(m)
                for k in z:
                    if k not in weights[c]:continue
                    reg,v=geo[k];regional[m][reg,k[0]]+=v;counts[m][k[0]]+=1
                    if v>0:support[m][uid[k]][k[0]]+=1
        for d,(z,modes) in sorted(dates.items()):
            for (t,i),v in z.items():
                if (t,i) in weights[c]:
                    out.append(dict(city=c,date=d,unit_type=t,FID=i,LST_day_C=v,P50=int('P50' in modes),full_summer=int('全夏季' in modes)))
    region_out={}
    for m in mode_names:
        region_out[m]=[(r,t,100*regional[m][r,t]/n,regional[m][r,t]-regional0[m][r,t]) for (r,t),n in sorted(region_den.items())]
    result=dict(pop=total,coverage={m:{t:100*total[m][t]/den[t] for t in types} for m in mode_names},
                units=counts,gained=gained,lost=lost,net={m:{t:gained[m][t]-lost[m][t] for t in types} for m in mode_names},
                search=searches,pending=pending_totals,remaining=pending_cap,regions=region_out,
                paired={m:sum(min(x.get(t,0) for t in types)>0 for x in support[m].values()) for m in mode_names},
                attempts=attempts(),stop=stop,jobs=list(db.execute('select status,count(*),sum(attempts) from final_jobs group by status')),
                catalog_errors=catalog_errors,baseline=baseline())
    write('入选日逐住区LST',out)
    write('最终选景',selected)
    write('候选日覆盖率',sorted(candidates.values(),key=lambda z:(z['city'],z['date'])))
    with db:
        for c in p75:
            status='无配对人口分母' if c not in eligible_cities else '满覆盖且按平局规则不可改选' if c in unneeded else '目录查询成功' if c in ready else '目录查询失败'
            db.execute('insert or replace into final_info values(?,?)',('catalog:'+c,json.dumps(status,ensure_ascii=False)))
        put('result',result);put('staged',True)
    publish()
    db.execute('vacuum')
    db.execute('pragma journal_mode=delete')
    print('RESULT',json.dumps(result,ensure_ascii=False),flush=True)
export()
