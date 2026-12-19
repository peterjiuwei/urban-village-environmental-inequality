from pathlib import Path
import sqlite3,sys,json,math
import pyogrio,shapely
import os
O=Path(os.environ['STUDY_ROOT'])/'Outputs'
p=O/'city_distance_workflow/01_units_merged.gpkg'
with sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True) as cn:
    bounds={(t,int(i)):[a,b,c,d] for t,i,a,b,c,d in cn.execute(
        'select type,FID,minx,miny,maxx,maxy from units_merged u join rtree_units_merged_geom r on u.gpkg_fid_out=r.id')}
out=[]
for t in ('UV','RQ'):
    f=pyogrio.read_dataframe((Path(os.environ['STUDY_ROOT'])/'Files/figure2')/(t+'_Z_C_P.shp'),columns=['FID'])
    assert f.crs.to_epsg()==4326 and f.FID.is_unique
    n=0
    for fid,v in zip(f.FID,shapely.bounds(f.geometry.values)):
        if not all(math.isfinite(x) for x in v):continue
        k=t,int(fid)
        if k in bounds:
            q=bounds[k]
            v=[min(q[0],v[0]),min(q[1],v[1]),max(q[2],v[2]),max(q[3],v[3])]
            n+=1
        out.append((t,int(fid),*[float(x) for x in v]))
    print(t,len(f),n)
Path(sys.argv[1]).write_text(json.dumps(out,separators=(',',':')),encoding='utf8')
