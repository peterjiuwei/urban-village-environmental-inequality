"""Run with project dependencies: python Outputs/GHSPOP_正式分析更新/recompute.py.
Only writes this delivery folder. Does not call any drawing or sensitivity routines.
Original calculation functions are archived verbatim under code/.
"""
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
from pathlib import Path
import ast, types, sys, os, hashlib, json, platform, itertools
import numpy as np
import pandas as pd
import scipy
from scipy import stats

OUT = (_STUDY_ROOT / 'Outputs/GHSPOP_正式分析更新')
ROOT = OUT.parents[1]
BASE = ROOT / 'Outputs/figures_2_4_deduplicated_rerun'
MASTER = OUT / '01_新版分析总表.csv'
CITY = OUT / '02_统计结果/Result2_city_population_weighted_greenness.csv'
CODE = OUT / 'code'
sys.dont_write_bytecode = True
os.environ.setdefault('MPLCONFIGDIR', str(Path(os.environ.get('TEMP', str(OUT))) / 'ghspop_mpl_cache'))
for p in [CODE, CITY.parent, OUT/'03_绘图数据']:
    p.mkdir(parents=True, exist_ok=True)
provenance = {}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def method(name, relative):
    original = ROOT / relative
    saved = _CODE_ROOT / 'Outputs/GHSPOP_正式分析更新/code' / relative
    saved.parent.mkdir(parents=True, exist_ok=True)
    if not saved.exists():
        saved.write_bytes(original.read_bytes())
    provenance[relative] = sha(saved)
    tree = ast.parse(saved.read_text(encoding='utf-8-sig'))
    
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == 'mkdir')]
    m = types.ModuleType(name)
    m.__file__ = str(saved)
    sys.modules[name] = m
    exec(compile(tree, str(original), 'exec'), m.__dict__)
    return m

def save(df, relative):
    p = OUT / relative
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, encoding='utf-8-sig')
    return df

def plot(df, name):
    return save(df, '03_绘图数据/'+name+'.csv')

def result(df, name):
    return save(df, '02_统计结果/'+name+'.csv')

def main():
    source = BASE/'00_master_data/08_analysis_distance_gradient_v2_exact_geometry_deduplicated.csv'
    old = pd.read_csv(source, low_memory=False)
    keys = ['type', 'FID']
    assert not old.duplicated(keys).any()
    pops = []
    inputs = {str(source.relative_to(ROOT)): sha(source)}
    for typ in ['UV', 'RQ']:
        p = ROOT/f'Files/新版人口数据/修正后数据/{typ}_GHSPOP_2020_Final.csv'
        a = pd.read_csv(p)
        assert a.FID.notna().all() and np.equal(a.FID, a.FID.astype('int64')).all()
        a['type'] = typ
        assert not a.duplicated(keys).any()
        assert np.isfinite(a[['pop_raw','pop_sum']].to_numpy()).all()
        assert a[['pop_raw','pop_sum']].ge(0).all().all()
        pops.append(a)
        inputs[str(p.relative_to(ROOT))] = sha(p)
    population = pd.concat(pops, ignore_index=True)
    new = old.rename(columns={'pop_sum':'pop_sum_WorldPop'}).merge(
        population, on=keys, how='left', sort=False, validate='one_to_one', indicator=True)
    assert new['_merge'].eq('both').all() and len(new)==len(old)
    new = new.drop(columns='_merge')
    new = new[list(old.columns)+['pop_raw', 'pop_sum_WorldPop']]
    pd.testing.assert_frame_equal(old.drop(columns='pop_sum'), new.drop(columns=['pop_sum','pop_raw','pop_sum_WorldPop']))
    save(new, MASTER.name)
    
    d = pd.read_csv(MASTER, low_memory=False)
    pd.testing.assert_frame_equal(new, d, check_exact=False, rtol=1e-14, atol=1e-14)
    extra = population.merge(old[keys], on=keys, how='left', indicator=True)
    extras = extra.loc[extra['_merge'].eq('left_only'), keys]
    audit = []
    for typ,g in d.groupby('type'):
        o=old[old.type.eq(typ)]
        audit.append(dict(type=typ, old_rows=len(o), new_rows=len(g), unmatched=0, duplicate_keys=0,
            extra_population_source_rows=int(extras.type.eq(typ).sum()),
            old_positive=int(o.pop_sum.gt(0).sum()), new_positive=int(g.pop_sum.gt(0).sum()),
            became_positive=int((~g.pop_sum_WorldPop.gt(0)&g.pop_sum.gt(0)).sum()),
            became_zero=int((g.pop_sum_WorldPop.gt(0)&g.pop_sum.eq(0)).sum()),
            old_missing=int(g.pop_sum_WorldPop.isna().sum()), new_missing=int(g.pop_sum.isna().sum()),
            old_population=o.pop_sum.sum(), new_population=g.pop_sum.sum(),
            unchanged_nonpopulation_columns=len(old.columns)-1))
    result(pd.DataFrame(audit), '匹配与样本核对')
    print('MASTER COMPLETE',len(d),flush=True)

    r = method('ghs_rerun','rerun_figures_2_4_deduplicated.py')
    
    r.CITY_CSV = CITY
    city = r.build_city_table(d)
    
    
    city = city[[c for c in city if not ('LST' in c)]]
    city.to_csv(CITY,index=False,encoding='utf-8-sig')
    a, _ = r.weighting_stats(d, 'kNDVI')
    plot(a, 'Result2_Figure2a_weighting_comparison')
    b = method('ghs_panel_b','fig2b/make_figure2b.py')
    c = method('ghs_panel_c','fig2c/make_figure2c.py')
    bp,_=b.load_city_data(CITY,b.METRIC_SPECS['kNDVI'],MASTER)
    bs=b.tier_stats(bp)
    plot(bp,'Result2_Figure2b_city_values')
    plot(bs,'Result2_Figure2b_tier_summary')
    cp,_=c.load_city_data(CITY,c.METRIC_SPECS['kNDVI'])
    cs=c.summarize_cells(cp,c.METRIC_SPECS['kNDVI'])
    plot(cp,'Result2_Figure2c_city_values')
    plot(cs,'Result2_Figure2c_tier_region_summary')
    gd=method('make_figure4b','fig4b/make_figure4b.py')
    gd.ANALYSIS_CSV=MASTER
    sample=gd.analysis_sample(gd.load_analysis())
    bins=gd.build_city_bin_table(sample)
    
    dp=gd.build_national_summary(bins,gd.build_pooled_unit_qc(sample))
    dp['greenness_deficit_RQ_minus_UV']=-dp.national_city_balanced_mean
    dp['deficit_ci95_lower']=-dp.ci95_upper
    dp['deficit_ci95_upper']=-dp.ci95_lower
    plot(dp,'Result2_Figure2d_distance_gradient')
    plot(bins,'Result2_Figure2d_city_bin')
    ge=method('ghs_panel_e','fig4c/make_figure4c.py')
    ge.CITY_BIN_SOURCE_CSV=OUT/'03_绘图数据/Result2_Figure2d_city_bin.csv'
    
    ge.DISPLAY_BIN_ORDER=ge.DISPLAY_BIN_ORDER[:-1]
    ep=ge.load_city_level()
    es=ge.build_tier_level(ep)
    interaction,model_text=ge.run_interaction_test(ep)
    es['greenness_deficit_RQ_minus_UV']=-es.mean_delta_kndvi
    es['deficit_ci95_lower']=-es.ci95_upper
    es['deficit_ci95_upper']=-es.ci95_lower
    plot(ep,'Result2_Figure2e_city_bin')
    plot(es,'Result2_Figure2e_tier_distance_summary')
    result(interaction,'Result2_Figure2e_interaction_test')
    (OUT/'02_统计结果/Result2_Figure2e_model.txt').write_text(model_text,encoding='utf-8')
    print('RESULT 2 PANELS COMPLETE',flush=True)

    
    hd=method('ghs_heat_distance','fig4b/make_figure4b_lst_avg.py')
    hd.ANALYSIS_CSV=MASTER
    hb=hd.build_city_bin_table(hd.analysis_sample(hd.load_analysis()))
    intervals={'inner':[0,1], 'middle':[4,5], 'outer':[8,9]}
    tests=[]; longparts=[]
    for metric,frame,valid,delta in [('kNDVI',bins,'paired_valid_5','delta_kNDVI_popweighted'),
            ('LST_avg',hb,'LST_avg_valid_5','delta_LST_avg_popweighted')]:
        selected=frame[frame[valid].eq(1)&np.isfinite(frame[delta])]
        parts=[]
        for label,orders in intervals.items():
            part=selected[selected.bin_order.isin(orders)].groupby('city_uid')[delta].agg(['mean','count']).reset_index()
            part=part[part['count'].ge(1)].assign(interval=label,metric=metric)
            parts.append(part)
        long=pd.concat(parts,ignore_index=True); longparts.append(long)
        wide=long.pivot(index='city_uid',columns='interval',values='mean')
        for early,late in itertools.combinations(intervals,2):
            p=wide[[early,late]].dropna(); av=p[early].to_numpy(); bv=p[late].to_numpy(); diff=bv-av; n=len(diff)
            t=stats.ttest_rel(bv,av,alternative='two-sided')
            ci=stats.t.interval(.95,n-1,loc=diff.mean(),scale=stats.sem(diff))
            w=stats.wilcoxon(np.round(diff,12),zero_method='wilcox',correction=False,alternative='two-sided',method='asymptotic')
            tests.append(dict(metric=metric,comparison=f'{late}_minus_{early}',minimum_bins=1,n_cities=n,
                mean_earlier=av.mean(),mean_later=bv.mean(),mean_change=diff.mean(),median_change=np.median(diff),
                ci_lower_95=ci[0],ci_upper_95=ci[1],t_statistic=t.statistic,df=n-1,t_p=t.pvalue,
                wilcoxon_W=w.statistic,wilcoxon_p=w.pvalue))
    it=method('ghs_interval','supplement_paired_interval_tests.py')
    tests=pd.DataFrame(tests)
    for test in ['t','wilcoxon']:
        tests[test+'_p_holm_6']=it.holm(tests[test+'_p'])
    result(tests,'Result2_paired_interval_tests_Holm6')
    plot(pd.concat(longparts,ignore_index=True),'Result2_interval_city_means_with_Holm_heat_dependency')
    print('PAIRED TESTS COMPLETE',flush=True)

    
    low=method('ghs_low','calculate_relative_low_greenness_exposure.py')
    baselines=low.build_city_baselines(d)
    eligible=baselines[baselines.has_valid_city_benchmark.eq(1)&baselines.has_valid_UV_population.eq(1)]
    lowstats=pd.DataFrame([low.exposure_stats(d,eligible,col,label) for col,label in [('RQ_median','median'),('RQ_Q25','Q25')]])
    plot(lowstats,'Other_relative_low_greenness_exposure')
    plot(baselines,'Other_relative_low_greenness_city_baselines')
    joint=method('ghs_joint','make_population_weighted_joint_exposure.py')
    joint.INPUT_FILE=MASTER
    j,ja=joint.load_analysis_data()
    plot(joint.binned_population_table(j),'Result4_Figure4a_binned_population_share')
    jq=joint.quadrant_summary(j)
    plot(jq,'Result4_Figure4a_quadrant_summary')
    compound=method('ghs_compound','make_figure_b_compound_exposure_dumbbell.py')
    compound.INPUT_FILE=MASTER
    comp,ca=compound.load_analysis_data()
    plot(compound.summarize_exposure(comp),'Result4_Figure4b_compound_exposure')
    plot(compound.summarize_joint_composition(comp),'Result4_Figure4b_joint_composition')
    
    plot(j.merge(d[['unit_uid','FID','province_std','dist_bin','rel_dist_p95']],on='unit_uid',validate='one_to_one'),
         'Result4_joint_exposure_unit_source')
    tier_compound=method('ghs_tier_compound','summarize_city_tier_compound_exposure.py')
    tier_compound.MASTER_CSV=MASTER
    tier_compound.PERCENTILE_CSV=OUT/'03_绘图数据/Result4_joint_exposure_unit_source.csv'
    td=tier_compound.load_analysis_data()
    tc=tier_compound.build_city_cohort(td)
    plot(tc,'Result4_compound_exposure_city_cohort')
    for label,data in [('group_specific_cities',td),('common_cities',tier_compound.restrict_to_common_cities(td,tc))]:
        plot(tier_compound.summarize_wide(tier_compound.summarize_long(data)),
            'Result4_tier_compound_exposure_'+label)

    
    legacy=method('ghs_legacy','city_bin_greenness_gradient_stats.py')
    legacy.INPUT_CSV=MASTER
    ls=legacy.analysis_sample(legacy.load_analysis())
    lt=legacy.build_city_bin_type(ls); lp=legacy.build_paired_difference(lt,ls)
    plot(lt,'Other_NDVI_kNDVI_legacy_city_bin_type')
    plot(lp,'Other_NDVI_kNDVI_legacy_city_bin_difference')
    plot(legacy.build_bootstrap(lp),'Other_NDVI_kNDVI_legacy_distance_CI')
    ineq=method('ghs_inequality','analyze_and_plot_city_level_environmental_inequality.py')
    attrs=pd.read_csv(r.SOURCE_CITY,low_memory=False).drop_duplicates('city_uid')
    attrs=attrs[[col for col in ['city_uid','province_std','city_name_std','city_label',
        'p_region4','p_region4_display','p_7','City_Tier','City_Tier_fill_source'] if col in attrs]]
    ineq.METRICS=['NDVI','kNDVI']; ineq.THRESHOLDS=[5]
    st=ineq.city_type_summary(d,attrs)
    
    dd=attrs.copy()
    for metric in ineq.METRICS:
        for field,suffix in [('valid_unit_count','valid_count'),('population_weighted_mean','weighted_mean')]:
            wide=st.pivot(index='city_uid',columns='type',values=metric+'_'+field)
            for typ in ['UV','RQ']:
                dd=dd.merge(wide[typ].rename(f'{metric}_{typ}_{suffix}'),left_on='city_uid',right_index=True,how='left')
        dd[f'delta_{metric}_popweighted']=dd[f'{metric}_UV_weighted_mean']-dd[f'{metric}_RQ_weighted_mean']
        dd[f'{metric}_paired_valid_5']=(dd[f'{metric}_UV_valid_count'].ge(5)&dd[f'{metric}_RQ_valid_count'].ge(5)).astype(int)
    keep=[c for c in dd if not any(x in c for x in ['LST','heat_excess','greenness_deficit','kNDVI_deficit'])]
    dd=dd[keep]
    result(dd,'Other_NDVI_kNDVI_city_summary')
    result(ineq.summarize_prevalence(dd),'Other_NDVI_kNDVI_prevalence')
    for field,order,name in [('City_Tier',ineq.KNOWN_TIER_ORDER,'tier'),('p_region4_display',ineq.REGION_ORDER,'region')]:
        plot(ineq.grouped_summary(dd,field,order),'Other_NDVI_kNDVI_'+name+'_summary')
        models,_=ineq.model_tables(dd,field,order)
        result(models,'Other_NDVI_kNDVI_'+name+'_models_HC3_KW')

    
    comparisons=[]
    oa=pd.read_csv(BASE/'01_figure2_greenness/a/Figure2a_kNDVI_weighting_comparison_plot_data.csv')
    for row in a.itertuples():
        oldrow=oa[oa.weighting.eq(row.weighting)&oa.group.eq(row.group)].iloc[0]
        for field in ['mean','q1','q3','n_valid','delta_mean_uv_minus_rq']:
            comparisons.append(dict(result='Figure2a',group=row.weighting+' / '+row.group,field=field,
                WorldPop=oldrow[field],GHSPOP=getattr(row,field)))
    oldbp=pd.read_csv(BASE/'01_figure2_greenness/b/Figure2b_city_level_kNDVI_difference_plot_data.csv')
    compare=oldbp[['city_uid','delta_value']].merge(bp[['city_uid','delta_value']],on='city_uid',suffixes=('_WorldPop','_GHSPOP'),validate='one_to_one',how='outer',indicator=True)
    result(compare,'Result2_city_change_WorldPop_to_GHSPOP')
    od=pd.read_csv(BASE/'01_figure2_greenness/d/Figure2d_distance_gradient_plot_data.csv')
    for row in dp.itertuples():
        o=od[od.bin_order.eq(row.bin_order)].iloc[0]
        comparisons.append(dict(result='Figure2d',group=row.distance_bin,field='national_city_balanced_mean_UV_minus_RQ',WorldPop=o.national_city_balanced_mean,GHSPOP=row.national_city_balanced_mean))
    oi=pd.read_csv(BASE/'01_figure2_greenness/e/Figure2e_interaction_test.csv')
    comparisons.append(dict(result='Figure2e',group='interaction',field='P_interaction',WorldPop=oi.P_interaction.iloc[0],GHSPOP=interaction.P_interaction.iloc[0]))
    for stem,table,rel,keys_cmp,fields_cmp in [
        ('Figure2b',bs,'b/Figure2b_city_level_kNDVI_difference_tier_summary.csv',['city_tier'],['mean','n_cities']),
        ('Figure2c',cs,'c/Figure2c_city_tier_region_kNDVI_heatmap_cell_summary.csv',['city_tier','region'],[]),
        ('Figure2e',es,'e/Figure2e_heatmap_plot_data.csv',['city_tier','distance_bin'],['mean_delta_kndvi','n_cities'])]:
        prior=pd.read_csv(BASE/'01_figure2_greenness'/rel)
        if not fields_cmp:
            fields_cmp=[f for f in table if f in prior and ('mean' in f or f=='n_cities')]
        
        join_keys=[k for k in keys_cmp if k in table and k in prior]
        assert len(join_keys)==len(keys_cmp),(stem,table.columns.tolist(),prior.columns.tolist())
        joined=prior.merge(table,on=join_keys,validate='one_to_one',suffixes=('_old','_new'))
        for _,row in joined.iterrows():
            for field in fields_cmp:
                comparisons.append(dict(result=stem,group=' / '.join(str(row[k]) for k in join_keys),field=field,
                    WorldPop=row[field+'_old'],GHSPOP=row[field+'_new']))
    changes=pd.DataFrame(comparisons); changes['change']=changes.GHSPOP-changes.WorldPop
    prior_joint=pd.read_csv(BASE/'03_figure4_joint_exposure/a/data/population_weighted_joint_exposure_quadrant_summary.csv')
    for row in jq.itertuples():
        prev=prior_joint[prior_joint.group.eq(row.group)&prior_joint.zone.eq(row.zone)].iloc[0]
        for field in ['population_share_pct','population']:
            comparisons.append(dict(result='Figure4a',group=row.group+' / '+row.zone,field=field,
                WorldPop=prev[field],GHSPOP=getattr(row,field)))
    changes=pd.DataFrame(comparisons); changes['change']=changes.GHSPOP-changes.WorldPop
    result(changes,'主要结果新旧对照')
    inputs[str(r.SOURCE_CITY.relative_to(ROOT))]=sha(r.SOURCE_CITY)
    inputs[str(ge.CITY_TIER_SOURCE_CSV.relative_to(ROOT))]=sha(ge.CITY_TIER_SOURCE_CSV)
    metadata=dict(input_sha256=inputs,archived_methods_sha256=provenance,master_sha256=sha(MASTER),
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        extra_source_key_counts=extras.groupby('type').size().to_dict(),joint_audit=ja,compound_audit=ca)
    (OUT/'复现与溯源.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    same=compare[compare['_merge'].eq('both')]
    flips=(np.sign(same.delta_value_WorldPop)!=np.sign(same.delta_value_GHSPOP)).sum()
    headline=changes[(changes.result.eq('Figure2a')&changes.group.str.startswith('Population-weighted')&changes.field.isin(['mean','n_valid','delta_mean_uv_minus_rq']))|changes.result.eq('Figure2e')&changes.field.eq('P_interaction')]
    lines=['# GHS-POP 2020 正式分析更新（2026-11-24）','',
        '按本次授权，将指定修正后人口作为正式权重。未重新开展人口数据验证或敏感性分析。',
        f'共同总表沿用精确几何去重正式表：{len(d):,}行，UV {d.type.eq("UV").sum():,}，RQ {d.type.eq("RQ").sum():,}；原31列完整保留，pop_sum改为GHS-POP，新增pop_raw及pop_sum_WorldPop用于溯源。',
        '匹配为类型+FID、一对一左连接；未匹配及重复均为0，所有非人口列逐值一致，记录顺序、城市属性、距离和几何去重名单完全保留。人口源表额外键不并入正式样本，详见核对文件。',
        '', '## Result 2 变化',
        f'Figure2b城市数：旧{len(oldbp)}、新{len(bp)}；共同城市符号改变{flips}个。正值表示RQ−UV绿度亏缺，符号变化不是显著性逆转。',
        f'共同城市平均亏缺：{same.delta_value_WorldPop.mean():.6f} → {same.delta_value_GHSPOP.mean():.6f}；UV绿度低于RQ的城市占比：{same.delta_value_WorldPop.gt(0).mean()*100:.2f}% → {same.delta_value_GHSPOP.gt(0).mean()*100:.2f}%。',
        headline.to_string(index=False),
        '完整新旧数值对照见02_统计结果/主要结果新旧对照.csv；逐城市对照另含符号变化所需原始值。', '',
        '城市×距离内按正人口加权，跨城市仍等权；每类至少5单元规则、原距离边界、P95单点箱、5000次城市bootstrap及种子均沿用原代码。2d保留11箱；2e和交互模型按正式重算脚本排除末端P95箱，保留10箱。2a的RQ为同城市人口加权基线，并以UV人口锚定全国汇总，不能解释为全国RQ总体均值。',
        '2b/2c只提供原方法的分位数/组均值，不新增显著性检验或置信区间。2d/2e原始差异为UV−RQ，另附RQ−UV及反向置信界，避免新设计时符号误用。',
        f'2e仍为OLS、城市聚类稳健协方差及联合Wald检验：P={interaction.P_interaction.iloc[0]:.6g}。',
        '区间配对沿用inner=[0,1]、middle=[4,5]、outer=[8,9]，每区至少1个有效带，城市内距离带等权；双侧配对t和Wilcoxon，分别在两个指标×三个比较的6项族内Holm校正。按原代码outer不含bin_order=10的P95单点箱（原旧说明曾写含截断1，实际代码不含；本次沿用代码）。为此同步重算温度城市距离带，未重跑其其他图表。未重复两带齐全等敏感性分析。',
        '绿度三个区间比较的t与Wilcoxon Holm校正p均为1，未检测到区间差异；这不代表区间等效。完整统计量、置信区间与原始/校正p见Result2_paired_interval_tests_Holm6.csv。', '', '## 更新范围和文件',
        '- 01_新版分析总表.csv：唯一正式人口源，所有本次分析先从该文件读取。',
        '- 02_统计结果：城市估计、交互模型、区间检验、HC3/Kruskal-Wallis分组模型、样本核对及新旧对照。',
        '- 03_绘图数据：Result2 Figure2a–e、低绿暴露、NDVI/kNDVI旧距离口径、Result4 Figure4a–b复合暴露；汇总即统计输出，不重复复制。',
        '- 另同步更新六档城市复合暴露的原分组城市/共同城市两种口径，保留原共同城市筛选规则。原代码严重负担阈值：全国图4a为heat_pct>75，分档汇总为heat_pct>=75；该既有差别原样保留，后续绘图应按对应文件的definition字段使用。四象限表中的严重负担是叠加子集，不能作为第五个互斥象限求和。',
        '- recompute.py及code：编排与原计算代码快照。使用具备numpy/pandas/scipy/matplotlib的Python运行（本次为the recorded Python environment）；不调用任何绘图函数。复现与溯源.json记录输入、方法快照和总表哈希及软件版本。',
        '- verify_results.py：独立核对人口连接、非人口字段、城市加权均值、跨城市汇总、差值/置信界方向、Holm校正及代码和输入哈希。执行python Outputs/GHSPOP_正式分析更新/verify_results.py。',
        '', '## 论文需同步更新',
        'Result2正文、Figure2a–e及其图注/源数据、相关城市数/亏缺幅度、区间比较p值和交互检验；绿度暴露人口、比例与风险比及Result4图4a–b绿热复合暴露。其他人口加权热度面板也将受人口替换影响，本次只计算保持Holm校正必需的温度区间依赖；不得把旧版Figure3其他结果标记为已更新。非人口加权遥感值、几何、距离和连续距离非加权模型无需重算。',
        '本次未生成图片，未覆盖旧版数据、结果和图表。旧敏感性/验证报告按要求保留，本交付采用用户指定版本，不将本次匹配核对表述为独立人口产品验证。']
    (OUT/'更新说明.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    print('COMPLETE',OUT,flush=True)
    print('city deficit',same.delta_value_WorldPop.mean(),same.delta_value_GHSPOP.mean(),'flips',flips,flush=True)
    print(tests.to_string(index=False),flush=True)

if __name__=='__main__':
    main()
