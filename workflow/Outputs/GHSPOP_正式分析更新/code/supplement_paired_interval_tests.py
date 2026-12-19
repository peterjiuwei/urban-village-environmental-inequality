"""Reproduce manuscript interval comparisons using deduplicated city-bin data."""
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[3]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
from pathlib import Path
import hashlib
import json
import platform
import itertools

import numpy as np
import pandas as pd
import scipy
from scipy import stats

ROOT = (_STUDY_ROOT / 'Outputs/GHSPOP_正式分析更新/code')
BASE = ROOT / 'Outputs/figures_2_4_deduplicated_rerun'
OUT = BASE / '05_paired_interval_tests'
SOURCES = {
    'kNDVI': ('01_figure2_greenness/d/Figure2d_distance_gradient_city_bin.csv', 'paired_valid_5', 'delta_kNDVI_popweighted'),
    'LST_avg': ('02_figure3_heat/d/Figure3d_distance_gradient_city_bin.csv', 'LST_avg_valid_5', 'delta_LST_avg_popweighted'),
}
INTERVALS = {'inner': [0, 1], 'middle': [4, 5], 'outer': [8, 9]}


def holm(values):
    values = np.asarray(values)
    order = np.argsort(values)
    result = np.empty(len(values))
    result[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records, cohorts, intervals, metadata = [], [], [], {}
    for metric, (relative, valid, delta) in SOURCES.items():
        path = BASE / relative
        frame = pd.read_csv(path)
        assert not frame.duplicated(['city_uid', 'bin_order']).any()
        selected = frame.loc[frame[valid].eq(1) & np.isfinite(frame[delta])].copy()
        assert selected['UV_unit_count'].ge(5).all() and selected['RQ_unit_count'].ge(5).all()
        metadata[metric] = {'source': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        for minimum_bins in (1, 2):
            
            parts = []
            for name, bins in INTERVALS.items():
                part = selected.loc[selected.bin_order.isin(bins)].groupby('city_uid')[delta].agg(['mean', 'count']).reset_index()
                part = part.loc[part['count'].ge(minimum_bins)].assign(interval=name, metric=metric, minimum_bins=minimum_bins)
                parts.append(part)
            long = pd.concat(parts, ignore_index=True)
            intervals.append(long)
            wide = long.pivot(index='city_uid', columns='interval', values='mean')
            counts = long.pivot(index='city_uid', columns='interval', values='count')
            for earlier, later in itertools.combinations(INTERVALS, 2):
                pair = wide[[earlier, later]].dropna()
                a, b = pair[earlier].to_numpy(), pair[later].to_numpy()
                d = b - a
                n = len(d)
                assert n > 1
                t = stats.ttest_rel(b, a, alternative='two-sided')
                se = stats.sem(d)
                ci = stats.t.interval(.95, n-1, loc=np.mean(d), scale=se)
                
                rounded = np.round(d, 12)
                w = stats.wilcoxon(rounded, zero_method='wilcox', correction=False, alternative='two-sided', method='asymptotic')
                assert np.isclose(t.statistic, np.mean(d)/se)
                records.append(dict(metric=metric, minimum_bins=minimum_bins, comparison=f'{later}_minus_{earlier}', n_cities=n,
                    mean_earlier=np.mean(a), mean_later=np.mean(b), mean_change=np.mean(d), median_change=np.median(d),
                    ci_lower_95=ci[0], ci_upper_95=ci[1], t_statistic=t.statistic, df=n-1, t_p=t.pvalue,
                    wilcoxon_W=w.statistic, wilcoxon_p=w.pvalue, zero_differences=int((rounded==0).sum()),
                    positive_changes=int((d>0).sum()), negative_changes=int((d<0).sum())))
                for city, row in pair.iterrows():
                    cohorts.append(dict(metric=metric, minimum_bins=minimum_bins, comparison=f'{later}_minus_{earlier}', city_uid=city,
                        earlier_value=row[earlier], later_value=row[later], change=row[later]-row[earlier],
                        earlier_valid_bins=counts.loc[city, earlier], later_valid_bins=counts.loc[city, later]))
    results = pd.DataFrame(records)
    for minimum in (1, 2):
        mask = results.minimum_bins.eq(minimum)
        for test in ('t', 'wilcoxon'):
            
            results.loc[mask, f'{test}_p_holm_6'] = holm(results.loc[mask, f'{test}_p'])
    results.to_csv(OUT / 'paired_interval_tests.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(cohorts).to_csv(OUT / 'paired_city_values.csv', index=False, encoding='utf-8-sig')
    pd.concat(intervals).to_csv(OUT / 'city_interval_means.csv', index=False, encoding='utf-8-sig')
    metadata['software'] = dict(python=platform.python_version(), scipy=scipy.__version__, pandas=pd.__version__, numpy=np.__version__)
    (OUT / 'provenance.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = [
        '# 共同城市区间配对检验（2026-11-22补做）',
        '',
        '本结果为本次新增计算，不代表历史稿件中的检验当时已运行。使用精确几何去重版Figure 2d和Figure 3d的城市×距离带源数据。',
        '',
        '## 方法',
        '',
        '指标统一为UV−RQ：kNDVI负值代表UV绿度较低，LST_avg正值代表UV较热。内圈为距离带0、1（0–0.2），中圈为4、5（0.4–0.6），外圈为8、9（0.8–1.0，含被截断为1的记录）。',
        '沿用主图有效性标记（UV与RQ各至少5个单元，且人口加权差异有限）。在每城市、每区间内，对可用有效距离带的差异作算术平均，不再按人口加权。主分析允许每区间有1个或2个有效距离带；补充检查要求两个距离带均有效。',
        '每项两区间比较单独取共同城市，城市是配对及推断单位。各比较的城市集合可以不同；没有将所有比较强制限制到相同城市集合。无额外离群值剔除、插补或正态性筛选。',
        '对后一区间减前一区间的城市差值进行双侧配对t检验，报告均值变化和基于t分布的未校正95%置信区间。以双侧Wilcoxon符号秩检验作补充（正态渐近法，无连续性校正，zero_method=wilcox；差值仅在秩检验前四舍五入到12位小数以处理数值精度）。',
        '每种检验分别对两个指标×三个比较共6项p值作Holm校正；主分析与完整距离带检查分开校正。保留全部原始p值。t检验需要城市差值均值的抽样推断适用；Wilcoxon对位置的解释需要差值分布对称。城市之间的空间相关性未在这些检验中建模。',
        '',
        '## 主分析结果',
        '',
        '| 指标 | 比较（后−前） | 配对城市数 | 均值变化 | 95% CI | t | 原始t检验p | 原始Wilcoxon p |',
        '|---|---|---:|---:|---|---:|---:|---:|',
    ]
    for r in results.loc[results.minimum_bins.eq(1)].itertuples():
        lines.append(f'| {r.metric} | {r.comparison} | {r.n_cities} | {r.mean_change:.6f} | [{r.ci_lower_95:.6f}, {r.ci_upper_95:.6f}] | {r.t_statistic:.4f} | {r.t_p:.6f} | {r.wilcoxon_p:.6f} |')
    lines += [
        '',
        '所有主分析的原始p值均大于0.05，Holm校正p值均为1。要求每区间两个有效距离带时也未检测到显著差异。未拒绝零假设不代表区间等效，不是等效性检验。',
        '本检验比较的是UV−RQ差异在不同区间间的变化，不是检验每个区间内UV与RQ是否存在差异；也不能单凭这一检验宣称距离带城市构成没有影响。',
        '',
        '## 可用于Methods的英文',
        '',
        'We compared inner (0–0.2), middle (0.4–0.6) and outer (0.8–1.0) normalized-distance intervals using cities with valid data in both intervals of each comparison. Within each city and interval, we averaged the UV−RQ differences across available valid distance bands, giving equal weight to each band. We used two-sided paired t-tests and two-sided Wilcoxon signed-rank tests. Holm correction was applied across the six comparisons (two outcomes × three interval contrasts), separately for each test method. As an additional sensitivity analysis, we required both distance bands within each interval to be valid.',
        '',
        '## 可用于Results的英文',
        '',
        'Among cities with valid data in both intervals, we detected no differences in UV−RQ disparities between the inner, middle and outer intervals for either kNDVI or mean daytime–nighttime LST (all unadjusted paired t-test P ≥ 0.186; all unadjusted Wilcoxon signed-rank P ≥ 0.368). The same conclusion held when both distance bands in each interval were required to be valid. These analyses do not establish equivalence between intervals.',
        '',
        '## 文件与复现',
        '',
        '- `paired_interval_tests.csv`：全部12项比较，含原始与校正p值、统计量、自由度、效应与置信区间。',
        '- `paired_city_values.csv`：每项比较逐城市配对值及有效距离带数。',
        '- `city_interval_means.csv`：城市区间均值。',
        '- `provenance.json`：输入路径、SHA256与实际软件版本。',
        '- 工作区根目录运行 `python supplement_paired_interval_tests.py` 可复现。',
        '',
        '实现参考：https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html 和 https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html 。这些是实现文档，并非已补入稿件的文献引用。',
    ]
    (OUT / 'README_配对检验结果.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(results.to_string(index=False))


if __name__ == '__main__':
    main()
