"""Run from any directory with Python, numpy, pandas, and openpyxl."""
from pathlib import Path
import os
import re,zipfile,xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

from openpyxl import load_workbook
from openpyxl.styles import PatternFill,Font
from openpyxl.utils import get_column_letter
P=Path(os.environ['STUDY_ROOT'])/'Outputs/Fig4_联合环境劣势严重程度试验'
base=P.parent
formal=base/'2020白天LST_全夏季正式分析'
master=formal/'2020新版正式分析总表.csv'
rankfile=formal/'Fig. 4绘图数据.xlsx'
old=base/'Fig4_联合绿热_全夏季正式版/逐城市事件.csv'
# Stream the archived XML rows, filtering by BOTH source tags before reading rank fields.
def archived_rows():
    with zipfile.ZipFile(rankfile) as z:
        sheets=ET.fromstring(z.read('xl/workbook.xml')).findall('.//{*}sheet')
        sheet=next(s for s in sheets if s.get('name')=='住区绿热相对百分位')
        rid=next(v for k,v in sheet.attrib.items() if k.endswith('}id'))
        target=next(n.get('Target') for n in ET.fromstring(z.read('xl/_rels/workbook.xml.rels')) if n.get('Id')==rid)
        with z.open('xl/'+target if not target.startswith('/') else target[1:]) as stream:
            tail=b''; fields=None
            while block:=stream.read(2**20):
                chunks=(tail+block).split(b'</row>');tail=chunks.pop()
                for row in chunks:
                    if fields is not None and not (b'>metric_valid<' in row and b'>day<' in row): continue
                    root=ET.fromstring(row[row.index(b'<row '):]+b'</row>')
                    cells={re.match(r'[A-Z]+',c.get('r'))[0]:''.join(c.itertext()) for c in root}
                    if fields is None: fields={v:k for k,v in cells.items()};continue
                    if cells[fields['heat']]=='day' and cells[fields['sample']]=='metric_valid':
                        yield [cells[fields[k]] for k in ['unit_uid','city_uid','type','kNDVI','heat_C','pop_sum','green_pct','heat_pct']]
keys=['unit_uid','city_uid','type']; nums=['kNDVI','heat_C','pop_sum']
rank=pd.DataFrame(archived_rows(),columns=keys+nums+['green_pct','heat_pct'])
for k in rank.columns[3:]: rank[k]=pd.to_numeric(rank[k])
m=pd.read_csv(master,usecols=keys+['City_Tier','kNDVI','LST_day_full_summer','pop_sum']).rename(columns={'LST_day_full_summer':'heat_C'})
f=rank.merge(m,on=keys,validate='one_to_one',suffixes=('_arch',''))
assert len(f)==len(rank)==170190 and f.unit_uid.is_unique and f.pop_sum.gt(0).all()
for k in nums:np.testing.assert_allclose(f[k],f[k+'_arch'],rtol=1e-12,atol=1e-12)

group=(f.green_pct<50)&(f.heat_pct>=50)
eg=f.green_pct<25
eh=f.heat_pct>=75
regions=['两项均非极端','仅极端低绿度','仅极端高LST','双重极端']
masks=[group&~eg&~eh,group&eg&~eh,group&~eg&eh,group&eg&eh]
assert np.array_equal(np.sum(masks,axis=0),group.astype(int))
for name,mask in zip(['全部有效','低绿高热',*regions],[f.pop_sum.gt(0),group,*masks]):
    f[name]=f.pop_sum.where(mask,0)
    f[name+'住区数']=mask.astype(int)
amounts=['全部有效','低绿高热',*regions]
cols=amounts+[k+'住区数' for k in amounts]
city=f.groupby(['city_uid','type'])[cols].sum()
check=pd.read_csv(old)
for event,k in [('low_green_high_heat','低绿高热'),('severe_ge75','双重极端')]:
    other=check[check.event.eq(event)].set_index(['city_uid','type']).sort_index()
    assert city.index.equals(other.index)
    np.testing.assert_allclose(city[[k,'全部有效']],other[['event_pop','pop']],rtol=1e-12)
    np.testing.assert_array_equal(city[k+'住区数'],other.event_units)
national=city.groupby('type').sum()
composition=[]
for name in ['全部有效','低绿高热','双重极端']:
    total=national[name].sum()
    for t,v in national[name].items():
        composition.append([name,t,v,total,100*v/total])
comp=pd.DataFrame(composition,columns=['条件','类型','人口','条件内两类总人口','构成百分比'])
assert np.allclose(comp.groupby('条件').构成百分比.sum(),100)
for frame in [city,national]:
    den=frame['低绿高热']
    np.testing.assert_allclose(frame[regions].sum(axis=1),den)
    for k in regions:frame[k+'占比']=frame[k].div(den.where(den.gt(0)))*100
shares=[k+'占比' for k in regions]
for frame in [city,national]:
    ok=frame['低绿高热'].gt(0)
    assert np.allclose(frame.loc[ok,shares].sum(axis=1),100)
    assert frame.loc[~ok,shares].isna().all().all()
uv=city.xs('UV',level='type');rq=city.xs('RQ',level='type')
ids=city.index.get_level_values(0).unique().sort_values()
u=uv.reindex(ids);r=rq.reindex(ids)
roster=pd.DataFrame({'UV有效住区':u['全部有效住区数'],'RQ有效住区':r['全部有效住区数'],'UV低绿高热住区':u['低绿高热住区数'],'RQ低绿高热住区':r['低绿高热住区数']}).fillna(0).astype(int)
gaps=(u[shares]-r[shares]).set_axis(regions,axis=1)
records=[]
for name,minimum in [('共同有效',1),('两组各至少5个',5)]:
    include=roster[['UV低绿高热住区','RQ低绿高热住区']].ge(minimum).all(axis=1)
    roster[name]=include
    sub=gaps.loc[include];n=len(sub)
    assert np.allclose(sub.sum(axis=1),0,atol=1e-10) and sub.notna().all().all()
    draws=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=5000)@sub.to_numpy()/n
    assert np.allclose(draws.sum(axis=1),0,atol=1e-10)
    for i,k in enumerate(regions):
        v=sub[k];a,b=np.quantile(draws[:,i],[.025,.975])
        records.append([name,n,k,u.loc[include,shares[i]].mean(),r.loc[include,shares[i]].mean(),v.mean(),a,b,*v.quantile([.25,.5,.75]),(v>0).sum(),(v<0).sum(),(v==0).sum()])
summary=pd.DataFrame(records,columns=['样本','城市数','区域','UV均值%','RQ均值%','差均值pp','CI下限','CI上限','Q1','中位数','Q3','正','负','零'])
nd=pd.DataFrame({'区域':regions,'UV占比%':national.loc['UV',shares].values,'RQ占比%':national.loc['RQ',shares].values})
nd['差pp']=nd['UV占比%']-nd['RQ占比%']
city=city.reindex(pd.MultiIndex.from_product([ids,['UV','RQ']],names=city.index.names))
city[cols]=city[cols].fillna(0)
tables={'人口构成':comp,'全国子区域':nd,'全国人口及住区数':national.reset_index(),'城市差值分布':summary,'逐城分子分母及占比':city.reset_index(),'逐城比例差与纳入状态':roster.join(gaps).reset_index()}
book=P/'联合环境劣势严重程度.xlsx'
with pd.ExcelWriter(book,engine='openpyxl') as writer:
    for sh,df in tables.items():
        df.to_excel(writer,sheet_name=sh,index=False)
        ws=writer.sheets[sh];ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
        for cell in ws[1]:
            cell.font=Font(color='FFFFFF',bold=True);cell.fill=PatternFill('solid',fgColor='36564F')
            ws.column_dimensions[get_column_letter(cell.column)].width=30 if cell.column==1 else 20
for sh,df in tables.items():
    pd.testing.assert_frame_equal(pd.read_excel(book,sheet_name=sh),df.reset_index(drop=True),check_dtype=False)
print(comp.to_string(index=False));print(nd.to_string(index=False));print(summary.round(4).to_string(index=False))
