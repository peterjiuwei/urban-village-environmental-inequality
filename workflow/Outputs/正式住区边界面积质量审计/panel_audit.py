from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
from geometry_audit import *
import json

d=pd.read_pickle(cache)
assert len(d)==232268 and d.unit_uid.is_unique and d.area.gt(0).all()
plots=O/'GHSPOP_正式分析更新/03_绘图数据'
f2=O/'Fig2_PlanB'
f3=O/'Fig3_五面板_全夏季正式版/data'
f4=O/'Fig4_联合劣势严重程度_正式版/data'
tw=O/'图3昼夜温差与图4白天绿热_2020/台湾市县统一版'
tiers=['Tier 1','New Tier 1','Tier 2','Tier 3','Tier 4','Tier 5']
d['w']=d.pop_sum.where(d.pop_sum.gt(0),0)
d['bin']=np.floor(10*d.rel_dist_p95)
oldkey='原统计城市键'
res={}; national=[]; cities=[]; panels=[]; stats=[]; gates=[]; dist=[]
def summarize(g):
    return [len(g),g.w.sum(),g.pop_sum.gt(0).sum(),g.kNDVI.notna().sum(),g.LST_day.notna().sum(),(g.w.gt(0)&g.kNDVI.notna()&g.LST_day.notna()).sum()]
for t in T:
    for typ,g in d.groupby('type'):
        x=g[g.area<t]
        national.append([t,typ,len(g),100*len(x)/len(g),100*x.w.sum()/g.w.sum(),x.city_uid.nunique(),x.city_uid.isna().sum(),(g.sphere<t).sum(),((g.area<t)!=(g.sphere<t)).sum(),*summarize(x)])
        for (uid,name),c in g.groupby(['city_uid','city_name_std'],dropna=False):
            small=c[c.area<t]
            cities.append([t,typ,uid,name,len(c),100*len(small)/len(c),*summarize(small)])
cols=['小面数','估计人口','正人口数','有效kNDVI数','有效白天LST数','三项共同有效数']
res['全国']=pd.DataFrame(national,columns=['面积小于m²','类型','正式数','占住区%','占人口%','有小面城市','小面无城市键','球面口径数','阈值归类不一致数']+cols)
res['城市分布']=pd.DataFrame(cities,columns=['面积小于m²','类型','城市键','城市','本城正式数','占比%']+cols)
res['深圳上游全量比对']=pd.read_pickle(cache.with_suffix('.lineage'));trace=pd.read_pickle(cache.with_suffix('.trace'));res['深圳形状溯源']=trace
tier2=pd.read_csv(f2/'data/source/02_绿度劣势与人口负担.csv').query("统计层次=='城市'").set_index('city_uid').城市等级
tier3=pd.read_csv(f3/'panel_a_map.csv').set_index('city_uid').tier
disttier=pd.read_csv(plots/'Result2_Figure2e_city_bin.csv').drop_duplicates('city_uid').set_index('city_uid').city_tier
covered=set()
def sample(label,g):
    if cut:return
    for typ,s in g.groupby('type'):
        for th in T:
            x=s[s.area<th]
            panels.append([label,typ,th,len(s),s.w.sum(),len(x),x.w.sum(),100*x.w.sum()/s.w.sum() if s.w.sum() else None])
    if '参照' not in label and '门槛' not in label:covered.update(g.unit_uid)
def val(label,value):stats.append([cut,label,value])
def rank(g,key,field):
    out=pd.Series(np.nan,index=g.index)
    for _,s in g.groupby(key,sort=False):
        r=np.sort(s.loc[s.type.eq('RQ'),field].dropna())
        if len(r):
            ix=s[field].dropna().index
            out.loc[ix]=100*np.searchsorted(r,s.loc[ix,field],side='right')/len(r)
    return out
def paired(g,key,minimum=1):
    groups=g.groupby([key,'type']).size().unstack(fill_value=0)
    return groups.index[groups.ge(minimum).all(axis=1)]
def means(g,key,field):
    a=g.assign(wx=g.w*g[field]).groupby([key,'type'])[['wx','w']].sum()
    return (a.wx/a.w).unstack().dropna()
def participation_with_gate(name,g,key,k):
    current=set(paired(g,key,k))
    if cut==0:base_gates[name]=current
    delta=base_gates[name]-current
    gates.append([cut,name,k,len(current),len(delta),len(current-base_gates[name]),'；'.join(map(str,sorted(delta,key=str)))])
    return current
def fraction(g,flag):
    return g.w[flag].sum()/g.w.sum()*100
base_gates={}; city5=[]; fit=[]; checks=[]
for cut in [0]+T:
    frame=d[d.area>=cut].copy()
    
    for key,part in [('city_uid','2ab'),(oldkey,'2c')]:
        pos=frame[frame.kNDVI.notna() & frame.w.gt(0)].copy()
        ids=paired(pos,key)
        if part=='2c':ids=ids.intersection(tier2[tier2.isin(tiers)].index)
        g=pos[pos[key].isin(ids)].copy()
        ref=frame[frame[key].isin(ids) & frame.kNDVI.notna() & frame.type.eq('RQ')]
        sample(part+' RQ绿秩参照（人口为描述量）',ref)
        g['rank']=rank(frame,key,'kNDVI').reindex(g.index)
        m=means(g,key,'kNDVI')
        u=g[g.type.eq('UV')];r=g[g.type.eq('RQ')]
        if part=='2ab':
            sample('2a UV加权及等权；RQ为同城加权参照',g)
            sample('2b 两组正人口',g)
            delta=u[key].map(m.RQ)-u.kNDVI
            val('2a UV人口锚定RQ−UV kNDVI',np.average(delta,weights=u.w))
            val('2a UV等权RQ−UV kNDVI',delta.mean())
            val('2b ≤P50 UV−RQ百分点',fraction(u,u['rank']<=50)-fraction(r,r['rank']<=50))
        else:
            sample('2b等级插图及2c 六档正人口',g)
            val('2c 城市等权RQ−UV kNDVI',(m.RQ-m.UV).mean())
            for tier in tiers:
                sub=u[u[key].map(tier2).eq(tier)]
                val('2c '+tier+' UV低绿人口',sub.w[sub['rank']<50].sum())
    for fig,key,field in [('2',oldkey,'kNDVI'),('3','city_uid','LST_day')]:
        r=frame[frame.distance_valid.eq(1)&frame.rel_dist_p95.ge(0)&frame.rel_dist_p95.lt(1)&~np.isclose(frame.rel_dist_p95,1,atol=1e-12,rtol=0)&frame[key].notna()].copy()
        r['cell']=list(zip(r[key],r.bin.astype(int)))
        cells=participation_with_gate(fig+' 距离质控城市带',r,'cell',5)
        v=r[r.cell.isin(cells)&r[field].notna()&r.w.gt(0)]
        m=means(v,'cell',field)
        for label,idx in [(fig+('d' if fig=='2' else 'b'),m.index),(fig+('e' if fig=='2' else 'c'),[k for k in m.index if disttier.get(k[0],tier3.get(k[0])) in tiers])]:
            used=v[v.cell.isin(idx)]
            sample(label+' 人口加权',used)
            sample(label+' 门槛计数（含零权重）',r[r.cell.isin(idx)])
            diff=(m.RQ-m.UV if fig=='2' else m.UV-m.RQ).reindex(idx)
            if label in ['2e','3c']:
                
                table=pd.DataFrame({'city':[k[0] for k in idx],'band':[k[1] for k in idx],'delta':diff.values})
                table['tier']=table.city.map(lambda c: disttier.get(c,tier3.get(c)))
                bs=[table.band.eq(i).to_numpy() for i in range(1,10)]
                ts=[table.tier.eq(t).to_numpy() for t in tiers[1:]]
                X=np.column_stack([np.ones(len(table)),*bs,*ts,*[a*b for a in bs for b in ts]]).astype(float)
                beta=np.linalg.lstsq(X,table.delta,rcond=None)[0]
                score=pd.DataFrame(X*(table.delta-X@beta).to_numpy()[:,None]).groupby(table.city.to_numpy()).sum().to_numpy()
                inv=np.linalg.pinv(X.T@X); n=len(X); nc=table.city.nunique()
                cov=nc/(nc-1)*(n-1)/(n-np.linalg.matrix_rank(X))*inv@(score.T@score)@inv
                v=cov[-45:,-45:];stat=beta[-45:]@np.linalg.pinv(v)@beta[-45:]
                import subprocess
                df=int(np.linalg.matrix_rank(v))
                fit.append([cut,label,n,nc,df,stat,float(subprocess.check_output(['python','-c','from scipy.stats import chi2; import sys; print(chi2.sf(float(sys.argv[1]),int(sys.argv[2])))',str(stat),str(df)]))])
            for b in range(10):
                vs=[v for k,v in diff.items() if k[1]==b]
                dist.append([cut,label,b,len(vs),np.mean(vs) if vs else None])
    h=frame[frame.LST_day.notna()&frame.w.gt(0)].copy()
    m=means(h,'city_uid','LST_day')
    h=h[h.city_uid.isin(m.index)].copy()
    sample('3a地图及3d超阈人口',h)
    sample('3e 六档超阈人口',h[h.city_uid.map(tier3).isin(tiers)])
    participation_with_gate('3 Methods指标有效住区',frame[frame.LST_day.notna()],'city_uid',5)
    dif=m.UV-m.RQ
    val('3a 城市等权UV−RQ °C',dif.mean());val('3a UV更热城市数',(dif>0).sum())
    val('3a 配对城市数',len(m))
    for typ,g in h.groupby('type'):
        val('3d 超同城RQ均温3°C人口% '+typ,fraction(g,(g.LST_day-g.city_uid.map(m.RQ))>3))
    frame['gp']=rank(frame,'city_uid','kNDVI')
    for field,fig in [('LST_day','4')]:
        frame['hp']=rank(frame,'city_uid',field)
        j=frame[frame.gp.notna()&frame.hp.notna()&frame.w.gt(0)].copy()
        j['event']=(j.gp<50)&(j.hp>=50)
        j['extreme']=(j.gp<25)&(j.hp>=75)
        if fig=='4':
            if cut==0:
                assert len(j)==170190
                official=pd.read_csv(f4/'d_denominators.csv').set_index(['city_uid','type']).sort_index()
                check=j.groupby(['city_uid','type']).agg(n=('w','size'),w=('w','sum'),event=('event','sum'),extreme=('extreme','sum'))
                np.testing.assert_allclose(check,official[['全部有效住区数','全部有效','低绿高热住区数','双重极端住区数']].reindex(check.index))
            sample('4a及4c 外环全部有效',j)
            sample('4b 城市比例差',j[j.city_uid.isin(paired(j,'city_uid'))])
            sample('4c 中环低绿高热',j[j.event]);sample('4c 内环双重极端',j[j.extreme])
            event=j[j.event]
            for k in [1,5]:
                eligible=participation_with_gate('4d 低绿高热 k='+str(k),event,'city_uid',k)
                sub=event[event.city_uid.isin(eligible)].copy()
                sample('4d 低绿高热 每类≥'+str(k),sub)
                sub['wx']=sub.extreme*sub.w
                v=sub.groupby(['city_uid','type'])[['wx','w']].sum()
                mix=(100*v.wx/v.w).unstack()
                val('4d 双重极端在低绿高热内占比差 pp ≥'+str(k),(mix.UV-mix.RQ).mean())
        for key in ['event','extreme']:
            shares={t:fraction(g,g[key]) for t,g in j.groupby('type')}
            val(fig+' '+key+' 人口占比差UV−RQ pp',shares['UV']-shares['RQ'])
        if cut==0:
            ids=j.city_uid.unique()
            for var in ['kNDVI',field]:
                sample(fig+' '+var+' RQ等权参照',frame[frame.type.eq('RQ')&frame.city_uid.isin(ids)&frame[var].notna()])

p5=O/'city_uv_quadrants_landscape_compact/Plotted_city_data.csv'
five=pd.read_csv(p5).set_index('city_uid')
old=pd.read_csv(O/'green_heat_analysis_data_package/00_base_data/08_analysis_distance_gradient_v2.csv',
                usecols=['unit_uid','FID','type','city_uid','kNDVI','LST','pop_sum'])
reg=pd.read_csv(O/'GHSPOP_MASTER_变量整合与质量审计_20261125/00_原几何名单及重复映射.csv',usecols=['type','FID','canonical_FID'])
old=old.merge(reg,on=['type','FID'],validate='one_to_one').merge(d[['type','FID','area','city_uid','unit_uid']].rename(columns={'FID':'canonical_FID','city_uid':'formal_city','unit_uid':'canonical_uid'}),on=['type','canonical_FID'],validate='many_to_one')
assert len(old)==268365
twrows=old.city_uid.str.startswith('Taiwan_',na=False)
old.loc[twrows,'city_uid']=old.loc[twrows,'formal_city']
old=old[old.city_uid.isin(five.index)].copy()
old['w']=old.pop_sum.where(old.pop_sum.gt(0),0)
f5s=[]
for cut in [0]+T:
    s=old.loc[old.area.ge(cut)].copy()
    s['gp']=rank(s,'city_uid','kNDVI');s['hp']=rank(s,'city_uid','LST')
    uv=s[s.type.eq('UV')&s.gp.notna()&s.hp.notna()&s.w.gt(0)].copy()
    uv['q']=np.select([(uv.gp>=50)&(uv.hp<50),(uv.gp>=50)&(uv.hp>=50),(uv.gp<50)&(uv.hp<50)],['high_green_low_heat','high_green_high_heat','low_green_low_heat'],default='low_green_high_heat')
    pop=uv.groupby('city_uid').w.sum()
    shares=uv.pivot_table(index='city_uid',columns='q',values='w',aggfunc='sum',fill_value=0).div(pop,axis=0)*100
    if not cut:
        np.testing.assert_allclose(pop,five.loc[pop.index,'uv_valid_population'])
        assert len(pop)==len(five)==345
        for c in shares:
            np.testing.assert_allclose(shares[c],five.loc[shares.index,c+'_uv_share_pct'],atol=1e-9)
        sample('5 UV实际图源（含副本及原权重）',uv)
        sample('5 UV仅正式FID直接出现（原权重）',uv[uv.unit_uid.eq(uv.canonical_uid)])
        sample('5 RQ绿秩参照',s[s.type.eq('RQ')&s.kNDVI.notna()])
        sample('5 RQ热秩参照',s[s.type.eq('RQ')&s.LST.notna()])
        for th in T:
            v=uv[uv.area<th]
            f5s.append([th,len(v),v.canonical_uid.nunique(),v.unit_uid.eq(v.canonical_uid).sum(),v.w.sum(),v.loc[v.unit_uid.ne(v.canonical_uid),'w'].sum()])
    delta=shares.low_green_high_heat-five.loc[shares.index,'low_green_high_heat_uv_share_pct']
    for uid,row in shares.iterrows():
        city5.append([cut,uid,pop[uid],row.low_green_high_heat,delta[uid],row.idxmax(),five.loc[uid,'dominant_quadrant']])
    val('5 保留有效城市数',len(pop));val('5 主导象限改变城市数',(shares.idxmax(axis=1)!=five.loc[shares.index,'dominant_quadrant']).sum())
    val('5 城市低绿高热占比最大绝对变化pp',delta.abs().max())
    val('5 城市低绿高热占比平均绝对变化pp',delta.abs().mean())
res['Fig5原权重及副本']=pd.DataFrame(f5s,columns=['面积小于m²','实际UV源行','归并后正式几何数','其中正式FID直接出现','原图人口','其中副本人口'])
res['面板实际参与']=pd.DataFrame(panels,columns=['面板及角色','类型','面积小于m²','全部住区数','全部人口','小面住区数','小面人口','占该类型权重%或人口%'])
res['重算核心估计']=pd.DataFrame(stats,columns=['剔除小于m²','指标','重算值'])
res['门槛变化']=pd.DataFrame(gates,columns=['剔除小于m²','计数规则','每类至少','达标数','退出数','新增数','退出键'])
res['距离分带重算']=pd.DataFrame(dist,columns=['剔除小于m²','面板','带序0至9','有效城市带','等权均差'])
u=d[d.unit_uid.isin(covered)]
res['跨面板去重']=pd.DataFrame([[t,typ,*summarize(g[g.area<t])] for t in T for typ,g in u.groupby('type')],columns=['面积小于m²','类型']+cols)
res['深圳个案']=d.loc[(d.city_name_std=='深圳市')&(d.type=='RQ')&(d.area<1),['unit_uid','FID','area','sphere','vertices','pop_sum','kNDVI','LST_day']]
res['城市等级距离交互']=pd.DataFrame(fit,columns=['剔除小于m²','面板','城市带','城市','Wald自由度','Wald统计量','p值'])
res['Fig5逐城变化']=pd.DataFrame(city5,columns=['剔除小于m²','城市键','原图权重人口','低绿高热占比%','较图源变化pp','诊断主导象限','原主导象限'])
for th in [0]+T:
    sz=d[(d.city_name_std=='深圳市')&(d.type=='RQ')]
    x=sz if not th else sz[sz.area<th]
    checks.append([th,*summarize(x)])
res['深圳RQ核对']=pd.DataFrame(checks,columns=['小于m²（0为全体）']+cols)
z=res['距离分带重算'].iloc[:40]
for label,file,expected in [('2d',f2/'data/plotting/panel_d_v4.csv','difference_RQ_minus_UV'),('3b',f3/'panel_b_distance_gradient.csv','delta')]:
    np.testing.assert_allclose(z.loc[z.面板.eq(label),'等权均差'],pd.read_csv(file)[expected],atol=1e-10)
base=res['重算核心估计'].loc[lambda x:x.iloc[:,0].eq(0)].set_index('指标').重算值
np.testing.assert_allclose(base['2b ≤P50 UV−RQ百分点'],pd.read_csv(tw/'panel_b.csv').iloc[50].difference_pp)
np.testing.assert_allclose(base['3a 城市等权UV−RQ °C'],pd.read_csv(f3/'panel_a_map.csv').delta.mean())
assert len(covered)>0 and res['全国'].groupby('类型').正式数.first().sum()==232268
res['局部缓冲重演']=pd.read_pickle(cache.with_suffix('.buffer'))
path=cache.with_suffix('.json')
path.write_text(json.dumps({k:[list(v.columns)]+v.astype(object).where(pd.notna(v),None).values.tolist() for k,v in res.items()},ensure_ascii=False,allow_nan=False),encoding='utf8')
print(res['全国'].to_string(index=False),flush=True)
print(res['重算核心估计'].pivot(index='指标',columns='剔除小于m²',values='重算值').to_string(),flush=True)





