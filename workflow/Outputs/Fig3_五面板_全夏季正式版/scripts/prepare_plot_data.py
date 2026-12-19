from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[3]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
from pathlib import Path
import csv,datetime,zipfile,xml.etree.ElementTree as ET,json,shapefile
import numpy as np,pandas as pd
from openpyxl import load_workbook,Workbook
P=(_STUDY_ROOT / 'Outputs/Fig3_五面板_全夏季正式版'); D=P/'data'
SRC=P.parent/'2020白天LST_全夏季正式分析'
F=SRC/'Fig. 3绘图数据.xlsx'; MASTER=SRC/'2020新版正式分析总表.csv'
G=Path(str(_EXTERNAL_ROOT / 'fig3_2.0')); PROJECT=G/'a.qgz'
UP=P.parent/'图3昼夜温差与图4白天绿热_2020'
w=load_workbook(F,read_only=True,data_only=True)
def sheet(name):
    rows=iter(w[name].values);cols=next(rows);return pd.DataFrame.from_records(rows,columns=cols)
def main(x):
    return x[x['sample'].eq('metric_valid') & x.metric.eq('LST_day') & x.scope.eq('full')].copy()
a=sheet('3a 城市地图'); a.gb=a.gb.astype(str); assert a.gb.is_unique and a.city_uid.is_unique and len(a)==349
old=G/'Fig3_345城代表点.shp'
with shapefile.Reader(str(old),encoding='gbk') as r:
    geo={i.record['gb']:(i.record['city_uid'],*i.shape.points[0]) for i in r.iterShapeRecords()}
for i,x in a.iterrows():
    if x.gb in geo:
        uid,lon,lat=geo[x.gb];assert uid==x.city_uid
        method='approved representative point (GB + city_uid)'
    else:lon,lat=x.center_lon,x.center_lat;method='official city coordinates'
    a.loc[i,['longitude','latitude','point_source']]=[lon,lat,method]
assert a.loc[a.missing_coordinates,'longitude'].notna().sum()==19
sp=main(sheet('空间分层'));b=sp.query("panel=='distance'").sort_values('bin');c=sp.query("panel=='distance_tier'").copy()
for x in [b,c]:x['mid']=(x.bin+.5)/10
assert len(b)==10 and len(c)==60 and not c.duplicated(['dist_tier','bin']).any()
matrix=sheet('3d 等级距离矩阵').set_index('dist_tier'); piv=c.pivot(index='dist_tier',columns='bin',values='delta').loc[matrix.index]
np.testing.assert_allclose(piv,matrix,equal_nan=True)
d=sheet('3b 超阈曲线');u=sheet('超阈人数及分母').query("level=='tier' and threshold==3 and key!='港澳台'").set_index('key')
cities=sheet('城市各口径').query("sample=='metric_valid' and metric=='LST_day'").set_index('city_uid').loc[a.city_uid]
m=pd.read_csv(MASTER,usecols=['type','FID','unit_uid','city_uid','LST_day_full_summer','LST_day','pop_sum'])
assert len(m)==232268 and m.unit_uid.is_unique and m.LST_day.equals(m.LST_day_full_summer)
valid=m[m.LST_day.notna() & m.pop_sum.gt(0) & m.city_uid.isin(cities.index)].copy()
valid['tier']=valid.city_uid.map(cities.tier)
rq=valid[valid.type.eq('RQ')].copy();rq['above']=rq.pop_sum.where((rq.LST_day-rq.city_uid.map(cities.RQ_mean)).gt(3),0)
r=rq.groupby('tier')[['pop_sum','above']].sum();e=u[['pop','den','share']].rename(columns={'pop':'UV_exceed','den':'UV_den','share':'UV_pct'})
e['RQ_exceed']=r.above;e['RQ_den']=r.pop_sum;e['RQ_pct']=100*e.RQ_exceed/e.RQ_den
for typ in ['UV','RQ']:
    z=valid[valid.type.eq(typ)].groupby('tier');e[typ+'_units']=z.size();e['cities']=valid.groupby('tier').city_uid.nunique()
e=e.rename_axis('tier').reset_index()
assert len(e)==6 and np.isclose(r.above.sum(),d.query("type=='RQ' and threshold_C==3").exceed_pop.item())
stats=main(sheet('距离等级交互')).assign(statistic='OLS tier × bin, city-clustered CR1 joint Wald');assert len(stats)==1
stats=pd.concat([stats,b.assign(statistic='distance delta, city bootstrap 95% CI')],ignore_index=True)

z=zipfile.ZipFile(PROJECT);root=ET.fromstring(z.read(next(k for k in z.namelist() if k.endswith('.qgs'))))
renderer=next(m.find('renderer-v2') for m in root.findall('.//projectlayers/maplayer') if m.findtext('layername')=='Fig3_345城代表点')
expr=[''.join(o.get('value','').split()) for o in renderer.iter('Option') if o.get('name')=='expression']
assert any('6*sqrt("above3"/500000.0)'==v for v in expr) and any(all(t in v for t in ['#729FC7','#F7F7F7','#C35F96','("delta"+6)/12']) for v in expr)
(D/'map_style.json').write_text(json.dumps(dict(colors=['#729FC7','#F7F7F7','#C35F96'],limits=[-6,6],diameter_mm=6,reference_pop=500000,expressions=expr),indent=2),encoding='utf8')
frames=[a,b,c,d,e,stats];files=['panel_a_map','panel_b_distance_gradient','panel_c_tier_distance','panel_d_exceedance','panel_e_tier_population','statistical_annotations']
names=['Panel_a','Panel_b','Panel_c','Panel_d','Panel_e','Statistics']
source=['3a 城市地图','空间分层 / distance','空间分层 / distance_tier；3d 等级距离矩阵；距离等级交互','3b 超阈曲线','超阈人数及分母；城市各口径','空间分层；距离等级交互']
rules=['两类正人口加权均温均有效；颜色为城市UV均温减RQ均温；面积为相对同城RQ均温严格>3°C的UV人数。','按城市×距离带先要求两类各≥5个距离质控住区，再要求两类均温可定义。带内城市温差等权平均。','同b，在正式距离等级内等权平均。仅六档。标准化距离≥1排除。','各类全部配对市县正人口住区，严格超过阈值的人口除以该类有效人口。','六档等级分别汇总；分母为等级内该住区类型的有效人口；不取全国构成比例。','b为5000次按城市整簇百分位bootstrap（种子42）；c为OLS按城市聚类CR1联合Wald；单项交互检验，无多重校正。']
sources=[]
md=['# Fig. 3 全夏季正式版','2020-06-01 至 08-31，同日多景实测日Landsat 8。LST_day = LST_day_full_summer。城市人口加权参照使用修正GHS-POP。',f'输入口径说明：{SRC/"统一数据来源与统计口径说明.txt"}。全国有效观测住区数（含未配对）为 '+str(m.groupby('type').LST_day.count().to_dict())+'。343城Methods汇总与地图349城是不同样本。']
for j,(frame,file,name) in enumerate(zip(frames,files,names)):
    path=D/(file+'.csv');frame.to_csv(path,index=False,encoding='utf-8-sig')
    size=(f'{len(a)}城；UV/RQ正人口住区 {int(a.UV_positive.sum())}/{int(a.RQ_positive.sum())}；有效人口 {a.UV_total.sum():.3f}/{a.RQ_total.sum():.3f}' if j in [0,3] else '逐行见 n_city、UV_n、RQ_n、UV_pop、RQ_pop' if j in [1,2] else '逐档见 cities、UV_units、RQ_units、UV_den、RQ_den' if j==4 else '见 n_city、n_city_bins、df')
    src=str(F)+(f'；{MASTER}' if j==4 else f'；{old}；{PROJECT}' if j==0 else '')
    upstream=str(UP/(['plot_sources_day.py','run_statistics.py','run_statistics.py','plot_sources_day.py','plot_sources_day.py','run_statistics.py'][j]))
    row=dict(panel=name,version='2020 full_summer；'+datetime.datetime.fromtimestamp(F.stat().st_mtime).isoformat(),source=src,sheet=source[j],fields=', '.join(frame.columns),upstream=upstream,keys='city_uid；unit_uid（type、FID）',filter_and_weight=rules[j],missing='正式质控缺失保留；无效温度排除，数值0有效。人口统计要求正人口。',formula='住区LST或城市（带内）UV人口加权均温 − 相应RQ人口加权均温',sample=size,inference=rules[5] if j in [1,2,5] else '无',output=str(path),processing='仅补汇RQ等级内人数、分母和比例' if j==4 else '正式数值直接复用；关联已核实空间代表点' if j==0 else '直接复用',notes='统计逻辑脚本据正式口径说明；未发现本次上游运行入口的独立版本号。')
    row['statistical_protocol']=str(SRC/'统一数据来源与统计口径说明.txt')
    row['key_fields']=['delta, above3, gb, city_uid, UV_total, longitude, latitude','bin, n_city, delta, lower, upper','dist_tier, bin, delta；距离等级交互：n_city, n_city_bins, df, chi_square, p','type, threshold_C, exceed_pop, valid_pop, exceed_pct','超阈人数及分母：level, key, threshold, pop, den, share；城市各口径：city_uid,tier,RQ_mean；总表：type,city_uid,LST_day_full_summer,pop_sum','sample, metric, scope, df, chi_square, p；bin, delta, lower, upper'][j]
    if j==0:row.update(map_pdf=str(P/'assets/新版QGIS地图.pdf'),geometry_source=str(old),qgis_project=str(PROJECT),symbol_parameters=str(expr),missing='保留原始中心坐标缺失标记；19个缺失代表点通过行政区既有代表点按GB+city_uid匹配；longitude和latitude为实际制图坐标。')
    if j in [1,2]:row['sample']+=f'；本面板每组城市数范围 {int(frame.n_city.min())}–{int(frame.n_city.max())}。不同分带可有相同城市。'
    if j==2:row['interaction_source']=str(F)+' / 距离等级交互；metric_valid, LST_day, full；城市数='+str(int(stats.n_city.iloc[0]))+'；城市×带数='+str(int(stats.n_city_bins.iloc[0]))
    if j==4:row['sample']+=f'；六档合计 {int(e.cities.sum())} 城。'
    sources.append(row);md+=['','## '+name]+[f'- {k}：{v}' for k,v in row.items()]
md+=['','地图使用工程布局1；投影和比例尺保留，图层按新版GB及city_uid连接。'+str(expr),'地图点数据：data/panel_a_map.gpkg；PDF：assets/新版QGIS地图.pdf。原表中心坐标与实际制图代表点分别保留。']
manifest=pd.DataFrame(sources);manifest.to_csv(D/'data_source_manifest.csv',index=False,encoding='utf-8-sig')
(P/'README_数据来源与统计口径.md').write_text('\n'.join(md),encoding='utf8')
types=['String' if k in ['city_uid','city_name_std','province_std','tier','gb','point_source'] else 'Integer(Boolean)' if k in ['missing_coordinates','taiwan_aggregate'] else 'Integer' if k in ['UV_positive','RQ_positive','UV_count','RQ_count'] else 'Real' for k in a.columns]
(D/'panel_a_map.csvt').write_text(','.join('"'+v+'"' for v in types),encoding='ascii')
audit=load_workbook(SRC/'温度统计及敏感性分析.xlsx',read_only=True,data_only=True)
def audit_sheet(name):
    it=iter(audit[name].values);cols=next(it);z=pd.DataFrame.from_records(it,columns=cols);return z[z.version.eq('全夏季主分析')]
coverage=audit_sheet('四版人口覆盖');summary=audit_sheet('四版温差与固定样本').query("sample=='各版有效'")
verify=summary.query("cohort=='Methods各类至少5个' and method=='city_equal'").iloc[0]
assert verify.n_city==343 and round(verify.delta,2)==1.09 and round(verify.lower,2)==.89 and round(verify.upper,2)==1.30
with (P/'README_数据来源与统计口径.md').open('a',encoding='utf8') as info:
    print('\n\n## 版本核对及运行顺序',file=info)
    print('核对源：'+str(SRC/'温度统计及敏感性分析.xlsx')+'，四版人口覆盖、四版温差与固定样本，仅全夏季主分析。',file=info)
    print(coverage.to_string(index=False),file=info)
    print(summary[summary.method.isin(['city_equal','UV_population'])][['cohort','method','n_city','delta','lower','upper']].to_string(index=False),file=info)
    print('依次运行 scripts/prepare_plot_data.py、使用本机 the QGIS Python launcher（Windows Qt 后端）运行 scripts/export_qgis_map.py、运行 scripts/plot_fig3.py。地图仅替换项目内存副本的点图层，保留原布局1及固定显示图层。制图采用登记的新版PDF；人口图例直径随页面等比缩放。',file=info)
book=Workbook(write_only=True)
for name,frame in [('Index',pd.DataFrame({'sheet':names+['Sources'],'description':rules+['数据来源清单'],'version':'2020 full_summer Fig3','generated':datetime.date.today().isoformat()})),*zip(names,frames),('Sources',manifest)]:
    ws=book.create_sheet(name);ws.append(list(frame.columns))
    for row in frame.itertuples(index=False,name=None):ws.append([None if pd.isna(v) else v for v in row])
book.save(D/'Fig3_绘图数据总表.xlsx')
