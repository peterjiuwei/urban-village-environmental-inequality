from pathlib import Path
import os
import sys
import pandas as pd,numpy as np
W=Path(os.environ['STUDY_WORK_DIR'])/'formal'
O=Path(os.environ['STUDY_ROOT']).resolve()/'Outputs'
F=O/'图3昼夜温差与图4白天绿热_2020'
T=F/'台湾市县统一版'
S=O/'2020白天LST_全夏季正式分析'
G=O/'全国2020白天LST_全夏季与P50'
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_statistics as r
def save(frame,name):
    q=pd.DataFrame(frame);q.to_csv(W/(name+'.csv'),index=False,encoding='utf-8-sig');print(name,len(q),flush=True)
m=pd.read_csv(S/'2020新版正式分析总表.csv')
d=m[m.city_uid.notna()].copy()
variants={'全夏季主分析':'LST_day_full_summer','P50':'LST_day_P50','P75':'LST_day_P75','原版质控':'LST_day_original_QC'}
common=d.dropna(subset=list(variants.values()))
core=[];threshold=[];joint=[]
for label,metric in variants.items():
    for sample,frame in [('各版有效',d),('四版共同住区',common)]:
        f=frame[frame[metric].notna()].copy()
        c=r.components(f,metric)
        paired=c[c.delta.notna()]
        for band,g in [('正人口配对',paired),('Methods各类至少5个',paired[paired.UV_count.ge(5)&paired.RQ_count.ge(5)])]:
            for method in ['unit_equal','city_equal','UV_population']:
                core.append(dict(version=label,sample=sample,cohort=band,method=method,**r.nationwide(g,method)))
            z=f[f.city_uid.isin(g.city_uid)&f.pop_sum.gt(0)].copy()
            z['diff']=z[metric]-z.city_uid.map(g.set_index('city_uid').RQ_mean)
            for t,p in z.groupby('type'):
                for cut in [1,3,5]:
                    q=p[p['diff'].gt(cut)]
                    threshold.append(dict(version=label,sample=sample,cohort=band,type=t,threshold_C=cut,units=len(q),
                                          pop=q.pop_sum.sum(),den=p.pop_sum.sum(),share=q.pop_sum.sum()/p.pop_sum.sum()*100))
        z=r.joint_sample(frame,metric,False)
        masks=r.joint_masks(z)
        record=r.bootstrap_rates(r.event_by_city(z,masks),list(masks)).assign(version=label,sample=sample)
        joint.append(record)
save(core,'敏感性_四版温差');save(threshold,'敏感性_四版超阈人口');save(pd.concat(joint),'敏感性_四版联合绿热')
rows=[]
for label,metric in variants.items():
    for t,q in m.groupby('type'):
        z=q[q[metric].notna()]
        rows.append(dict(version=label,type=t,total_units=len(q),total_pop=q.pop_sum.sum(),valid_units=len(z),
                         valid_pop=z.pop_sum.sum(),unit_coverage_pct=len(z)/len(q)*100,pop_coverage_pct=z.pop_sum.sum()/q.pop_sum.sum()*100))
save(rows,'敏感性_四版覆盖')
cs=pd.read_csv(G/'最终选景.csv')
cs=cs[cs.date.notna()]
details=[];distribution=[]
for scheme,suffix in [('全夏季','full_summer'),('P50','P50')]:
    units=cs[cs.scheme.eq(scheme)].copy()
    cols=['city','scheme','date','percentile','air_C','scene_ids','UV_pop','RQ_pop','UV_coverage','RQ_coverage']
    cols=[x for x in cols if x in units.columns]
    details.append(units[cols])
    z=m[m['LST_day_'+suffix].notna()&m.city_uid.notna()]
    counts=z.groupby(['city_uid','type']).agg(units=('FID','size'),pop=('pop_sum','sum')).unstack(fill_value=0)
    dates=z.groupby('city_uid').agg(selection_city_key=('selection_city_key','first'),n_units=('selection_city_key','nunique'),
          date=('LST_date_'+suffix,'first'),n_dates=('LST_date_'+suffix,'nunique'),percentile=('ERA5_pct_'+suffix,'first'),air_C=('ERA5_air_C_'+suffix,'first'))
    assert dates.n_units.eq(1).all() and dates.n_dates.eq(1).all()
    for t in r.KINDS:
        for kind in ['units','pop']:dates[t+'_'+kind]=counts[kind,t]
    dates['paired']=(dates[['UV_pop','RQ_pop']]>0).all(axis=1)
    dates['Methods']=dates.paired&(dates[['UV_units','RQ_units']]>=5).all(axis=1)
    save(dates.reset_index(),'ERA5_统计城市_'+suffix)
    cohorts=[('选景单元',units),('正式正人口配对城市',dates[dates.paired]),('正式Methods城市',dates[dates.Methods])]
    for tag,frame in cohorts:
        x=frame.percentile
        distribution.append(dict(scheme=scheme,cohort=tag,n=len(x),below50=int(x.lt(50).sum()),n50_75=int((x.ge(50)&x.lt(75)).sum()),
                                 n75_90=int((x.ge(75)&x.lt(90)).sum()),n90_100=int(x.ge(90).sum()),
                                 min=x.min(),q25=x.quantile(.25),median=x.median(),q75=x.quantile(.75),max=x.max()))
save(pd.concat(details),'ERA5_选景单元');save(distribution,'ERA5_百分位分布')