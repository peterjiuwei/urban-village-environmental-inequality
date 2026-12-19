from pathlib import Path
import os
import json,sys
import numpy as np,pandas as pd
W=Path(os.environ['STUDY_WORK_DIR'])/'formal'
O=Path(os.environ['STUDY_ROOT']).resolve()/'Outputs'; F=O/'图3昼夜温差与图4白天绿热_2020'; sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_statistics as r
def csv(name):return W/(name+'.csv')
def read(name):return pd.read_csv(csv(name),dtype={'gb':'string'})
def write(df,name):pd.DataFrame(df).to_csv(csv(name),index=False,encoding='utf-8-sig')
c=read('fig3_city').query("sample=='metric_valid' and metric=='LST_day'").dropna(subset=['delta']);x=c.delta.to_numpy()
rng=np.random.default_rng(20261202);draw=x[rng.integers(len(x),size=(5000,len(x)))]
st=read('fig3_national').query("sample=='metric_valid' and metric=='LST_day' and scope=='full' and method=='city_equal'").iloc[0]
write([dict(cities=len(c),UV_n=st.UV_n,RQ_n=st.RQ_n,UV_pop=st.UV_pop,RQ_pop=st.RQ_pop,
    mean=st.delta,mean_lo=st.lower,mean_hi=st.upper,median=np.median(x),median_lo=np.quantile(np.median(draw,1),.025),
    median_hi=np.quantile(np.median(draw,1),.975),positive=100*(x>0).mean(),positive_lo=np.quantile(100*(draw>0).mean(1),.025),
    positive_hi=np.quantile(100*(draw>0).mean(1),.975))],'全国温差分布')
# The published tier composition denominator is the event population summed over six tiers.
tiers=read('fig4_tier_compound')
by=['sample','heat','cohort','type','event']
tiers['six_tier_event_pop']=tiers.groupby(by).event_pop.transform('sum')
tiers['six_tier_valid_pop']=tiers.groupby(by)['pop'].transform('sum')
tiers['six_tier_event_composition_pct']=100*r.ratio(tiers.event_pop,tiers.six_tier_event_pop)
tiers['six_tier_valid_composition_pct']=100*r.ratio(tiers['pop'],tiers.six_tier_valid_pop)
write(tiers,'fig4_tier_composition')
cols=['city_uid','type','unit_uid','pop_sum','LST_day_full_summer','LST_day_P50','LST_day_P75','LST_day_original_QC']
d=pd.read_csv(O/'2020白天LST_全夏季正式分析/2020新版正式分析总表.csv',usecols=cols).dropna(subset=['city_uid'])
den=d.groupby(['city_uid','type']).pop_sum.sum().unstack(fill_value=0)
checks=[]
for f in cols[4:]:
    c=r.components(d[d[f].notna()],f).dropna(subset=['delta'])
    for t in ['UV','RQ']:c[t+'_cov']=c[t+'_total']/c.city_uid.map(den[t])
    for h in [0,.25,.5,.75,.90]:
        u=c[c[['UV_cov','RQ_cov']].min(axis=1).ge(h)]
        for label,g in [('正人口配对',u),('Methods各类至少5个',u[u.UV_count.ge(5)&u.RQ_count.ge(5)])]:
            for method in ['city_equal','UV_population']:
                checks.append(dict(temperature=f,threshold=h,cohort=label,method=method,**r.nationwide(g,method)))
write(checks,'敏感性_城市覆盖门槛')
def notes(rows):return {'headers':['工作表','用途和口径'], 'rows':rows}
def book(file,entries):
    all_data={'索引':notes([[tab,hint] for tab,source,hint in entries])}
    streams={}
    for tab,source,hint in entries:
        path=csv(source)
        if path.stat().st_size>9_000_000:
            head=list(pd.read_csv(path,nrows=0).columns)
            all_data[tab]={'headers':head,'rows':[]}
            streams[tab]=source
        else:
            f=read(source)
            all_data[tab]={'headers':list(f.columns),'rows':json.loads(f.to_json(orient='values',force_ascii=False,double_precision=15))}
    (W/(file+'.json')).write_text(json.dumps({'sheets':all_data,'streams':streams},ensure_ascii=False,allow_nan=False),encoding='utf8')
def trip(rows):
    return [(tab,src,hint) for tab,src,hint in rows]
book('Fig3',trip([
('3a 城市地图','全国城市地图','正式市县；颜色为城市温差，标记大小为UV超过本地RQ均温3°C人口'),
('3b 超阈曲线','全国UV和RQ实际温差超越曲线','严格大于阈值；UV、RQ各自有效正人口分母；保留所有断点'),
('3c 三种排序累计','三种城市排序累计超阈UV人口','按above3、UV_total或delta排序；分母为全部配对城市的UV超3°C人口'),
('3d 等级距离矩阵','等级距离热力图矩阵','六等级×十距离带；城内人口、城际等权；底层长表见空间分层'),
('前10 30 50城','前10_30_50城覆盖','三种排序的定点累计贡献'),
('超阈人数及分母','超阈人口分布','UV超阈按全国、等级和市县；配对城市有效UV人口为分母'),
('等级构成及基线','城市等级超阈构成与基线','港澳台与六档分母分别保留；完整断点'),
('逐住区实际温差','逐住区实际温差','配对城市正人口UV；温度减同城市RQ人口加权均温'),
('城市热差与影响人口','城市热差与受影响人口','UV超阈和局地RQ分位数，沿用原图计算'),
('温差分位数','温差分位数','城市等权温差及UV人口加权住区差分位数'),
('全国温差分布','全国温差分布','配对城市均值、中位数和正差比例，沿用城市整簇区间'),
('全国各口径','fig3_national','住区等权、城市等权、有效UV人口加权；保留昼夜和共同样本'),
('城市各口径','fig3_city','逐市县均温、分母和组内区间'),
('空间分层','fig3_spatial','地区、等级、地区×等级、距离及距离×等级'),
('逐城市距离带','fig3_city_distance','区间[0,1)；相对距离带候选样本沿用原脚本'),
('距离等级交互','fig3_interaction','城市聚类CR1联合Wald检验'),
('相对热度CDF','fig3_temperature_cdf','按同城市RQ无权经验秩计算，类型独立与共同城市'),
('相对高温人口','fig3_high_temperature_population','严格超过同城RQ温度中位数或Q75')]))
book('Fig4',trip([
('4a 25乘25联合格网','fig4_grid_25x25','格内人口除以对应类型有效联合观测人口，保留全套指标与CI'),
('4a 四象限与严重负担','fig4_quadrants_compound','全国正人口有效联合样本的四象限与两个严重阈值'),
('4b 六档联合暴露','fig4_tier_compound','类型特异与共同城市；分母为对应等级有效联合人口'),
('4b 六档人口构成','fig4_tier_composition','事件与有效基线人口构成分别以各六档总和为分母'),
('4c 及扩展图城市地图','fig4_city_quadrants','既有地图城市和坐标；城市有效样本及CI、风险比、主象限'),
('等级共同城市名册','fig4_tier_city_cohort','同城两类是否共同纳入及每类有效住区数'),
('城市人口分子分母','fig4_city_population_inputs','两类人口分母和各事件人数，供重采样核查'),
('昼温与合成共同住区','fig4_common_paired_change','共同住区的白天减合成；固定人口重采样'),
('住区绿热相对百分位','fig4_unit_percentiles','所有既有热量和样本口径的住区相对秩、权重与观察值')]))
book('统计',trip([
('四版人口覆盖','敏感性_四版覆盖','分母为完整正式样本，保留温度缺失城市人口'),
('四版温差与固定样本','敏感性_四版温差','各版有效或四版共同住区；正人口配对及Methods分别计算'),
('四版绝对超阈人口','敏感性_四版超阈人口','本版有效人口；严格超过本版同城RQ人口加权均温1、3、5°C'),
('四版联合绿热','敏感性_四版联合绿热','本版有效人口；共同样本在计算参照秩前固定'),
('城市覆盖门槛敏感性','敏感性_城市覆盖门槛','两类均有正人口覆盖及两类各≥25%、50%、75%、90%'),
('白天夜间及日夜差','fig3_national','原有夜间与白天夜间共同样本，采用现有夜间温度'),
('白天与合成配对','fig4_common_paired_change','有效共同住区，以白天减合成比较各事件'),
('ERA5气温百分位分布','ERA5_百分位分布','按选景单元、正人口配对与Methods城市分列'),
('ERA5选景单元','ERA5_选景单元','提取用区域选景单元及同日气温和景号'),
('ERA5全夏季正式城市','ERA5_统计城市_full_summer','台湾按既有市县分开统计并继承同一选景单元日'),
('ERA5 P50正式城市','ERA5_统计城市_P50','台湾按既有市县分开统计并继承同一选景单元日')]))