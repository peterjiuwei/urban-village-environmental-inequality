from pathlib import Path
import os
import inspect,sys,json,hashlib
import numpy as np,pandas as pd
O=Path(os.environ['STUDY_ROOT']).resolve()/'Outputs'
F=O/'图3昼夜温差与图4白天绿热_2020'
T=F/'台湾市县统一版'
M=O/'GHSPOP_正式分析更新/01_新版分析总表.csv'
G=O/'全国2020白天LST_全夏季与P50'
P75=O/'全国2020白天LST覆盖优化'
S=O/'2020白天LST_全夏季正式分析'
W=Path(os.environ['STUDY_WORK_DIR'])/'formal'
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_statistics as r
m=pd.read_csv(M)
link=pd.read_csv(T/'定稿_原版住区属性.csv',usecols=['unit_uid','city_uid','city_name_std','LST_day','LST_day_raw','day_negative','gb','pop_sum'])
assert m.unit_uid.is_unique and set(m.unit_uid)==set(link.unit_uid)
m=m.rename(columns={'city_uid':'原统计城市键','city_name_std':'原统计城市名','LST_day':'LST_day_raw_master'})
l=link.rename(columns={'LST_day':'LST_day_original_QC','pop_sum':'pop_QC'})
m=m.merge(l,on='unit_uid',validate='one_to_one')
assert np.allclose(m.pop_sum,m.pop_QC)
assert np.allclose(m.LST_day_raw,m.LST_day_raw_master,equal_nan=True)
m=m.drop(columns=['pop_QC','LST_day_raw_master'])
assert len(m)==232268 and not m.duplicated(['type','FID']).any()
e=pd.read_csv(O/'UV_NUV_FID_city_English_20261123/city_name_mapping.csv').dropna().set_index('city_name_original').city
m['selection_city_key']=m.p_name1.replace({'Inner Mong':'Inner Mongolia','Heilongjia':'Heilongjiang'})+'|'+m['原统计城市名'].map(e)
keys=['selection_city_key','type','FID']
shared=pd.read_csv(G/'入选日逐住区LST.csv').rename(columns={'city':keys[0],'unit_type':'type'})
choices=pd.read_csv(G/'最终选景.csv').rename(columns={'city':keys[0]})
assert shared.LST_day_C.ge(0).all() and np.isfinite(shared.LST_day_C).all() and (shared.P50+shared.full_summer).ge(1).all()
assert not choices.duplicated([keys[0],'scheme']).any()
def attach(temp,sel,suffix):
    cols=keys+['LST_day_C','date','percentile','air_C']
    assert not temp.duplicated(keys).any()
    z=temp.merge(sel[[keys[0],'date','percentile','air_C']],on=[keys[0],'date'],validate='many_to_one',how='left',indicator=True)
    assert z._merge.eq('both').all()
    z=z[cols].rename(columns={'LST_day_C':'LST_day_'+suffix,'date':'LST_date_'+suffix,'percentile':'ERA5_pct_'+suffix,'air_C':'ERA5_air_C_'+suffix})
    return z
for flag,scheme,suffix in [('full_summer','全夏季','full_summer'),('P50','P50','P50')]:
    x=attach(shared[shared[flag].eq(1)],choices[choices.scheme.eq(scheme)&choices.date.notna()],suffix)
    assert x.merge(m[keys],on=keys,how='left',indicator=True)._merge.eq('both').all()
    m=m.merge(x,on=keys,how='left',validate='one_to_one')
p=pd.read_csv(P75/'最终选景.csv').query("status=='selected'").rename(columns={'city':keys[0]})
p.date=pd.to_datetime(p.date.astype(int).astype(str)).dt.strftime('%Y-%m-%d')
u=pd.read_csv(P75/'入选日逐住区LST.csv').rename(columns={'city':keys[0],'unit_type':'type'})
u['date']=u[keys[0]].map(p.set_index(keys[0]).date)
x=attach(u,p,'P75')
missing=x.merge(m[keys],on=keys,how='left',indicator=True)
assert len(missing[missing._merge.ne('both')])==25795 and missing.loc[missing._merge.ne('both'),'type'].eq('UV').all()
m=m.merge(x,on=keys,how='left',validate='one_to_one')
m['LST_day']=m.LST_day_full_summer
assert m.groupby('type').LST_day.count().to_dict()=={'RQ':90117,'UV':92806}
assert m.groupby('type').LST_day_P50.count().to_dict()=={'RQ':81480,'UV':85481}
if sys.argv[1]=='master':
    m.to_csv(S/'2020新版正式分析总表.csv',index=False,encoding='utf-8-sig',float_format=None)
    sys.exit()
meta=pd.read_csv(r.META)[['city_uid','City_Tier','p_region4_display','city_name_std','province_std']].rename(columns={'City_Tier':'tier','p_region4_display':'region'})
tw=meta[meta.city_uid.eq('Taiwan_台湾省')].iloc[0]
b=pd.read_csv(T/'台湾市县连接键.csv')
meta=pd.concat([meta[~meta.city_uid.eq('Taiwan_台湾省')],b[['city_uid','city_name_std']].assign(tier=tw.tier,region=tw.region,province_std=tw.province_std)])
dx=pd.read_csv(r.PLOTS/'Result2_Figure2e_city_bin.csv')[['city_uid','city_tier']].drop_duplicates().set_index('city_uid')
meta['dist_tier']=meta.city_uid.map(dx.city_tier).fillna(meta.tier)
d=m[m.city_uid.notna()].copy();d['excluded']=d.p_name1.isin(r.NOT_INCLUDED)
meta['excluded']=meta.city_uid.map(d.groupby('city_uid').excluded.first()).eq(True)
assert d.city_uid.isin(meta.city_uid).all()
def save(name,data):
    frame=pd.DataFrame(data)
    frame.to_csv(W/(name+'.csv'),index=False,encoding='utf-8-sig')
    print(name,len(frame),flush=True)
r.save=save
if sys.argv[1]=='fig3':r.fig3(d,meta)
if sys.argv[1]=='fig4':
    centers=pd.read_csv(r.PLOTS/'Result4_Figure4c_ExtendedFigure5b_city_quadrants.csv')
    r.mapping_frame=lambda data:(data,centers)
    code=inspect.getsource(r.fig4)
    start=code.index('            if not common and label=="composite":')
    end=code.index('            result.append',start)
    exec(code[:start]+code[end:],r.__dict__)
    r.fig4(m)