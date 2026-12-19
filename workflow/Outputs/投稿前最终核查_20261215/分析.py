"""Compute the requested Fig. 4 tables and emit JSON for the workbook builder."""
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

OUTPUTS = (_STUDY_ROOT / 'Outputs')
FORMAL = OUTPUTS / '2020白天LST_全夏季正式分析'
RELEASE = OUTPUTS / 'Fig4_联合劣势严重程度_正式版/data'
KEY = ['city_uid', 'type']
KINDS = ['UV', 'RQ']


def archived_ranks():
    
    with ZipFile(FORMAL / 'Fig. 4绘图数据.xlsx') as archive:
        sheets = ET.fromstring(archive.read('xl/workbook.xml')).findall('.//{*}sheet')
        sheet = next(s for s in sheets if s.get('name') == '住区绿热相对百分位')
        rid = next(v for k, v in sheet.attrib.items() if k.endswith('}id'))
        links = ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
        target = next(n.get('Target') for n in links if n.get('Id') == rid)
        with archive.open(target.lstrip('/') if target.startswith('/') else 'xl/' + target) as source:
            tail, fields = b'', None
            while block := source.read(2**20):
                chunks = (tail + block).split(b'</row>')
                tail = chunks.pop()
                for row in chunks:
                    if fields is not None and not (b'>metric_valid<' in row and b'>day<' in row):
                        continue
                    root = ET.fromstring(row[row.index(b'<row '):] + b'</row>')
                    cells = {re.match(r'[A-Z]+', c.get('r'))[0]: ''.join(c.itertext()) for c in root}
                    if fields is None:
                        fields = {v: k for k, v in cells.items()}
                    elif cells[fields['heat']] == 'day' and cells[fields['sample']] == 'metric_valid':
                        yield [cells[fields[k]] for k in columns]


columns = ['unit_uid', *KEY, 'kNDVI', 'heat_C', 'pop_sum', 'green_pct', 'heat_pct']
ranks = pd.DataFrame(archived_ranks(), columns=columns)
for col in columns[3:]:
    ranks[col] = pd.to_numeric(ranks[col])
master = pd.read_csv(
    FORMAL / '2020新版正式分析总表.csv',
    usecols=['unit_uid', *KEY, 'kNDVI', 'LST_day_full_summer', 'pop_sum'],
).rename(columns={'LST_day_full_summer': 'heat_C'})
sample = ranks.merge(master, on=columns[:3], suffixes=('', '_master'), validate='one_to_one')
assert len(sample) == len(ranks) == 170190 and sample.unit_uid.is_unique
assert np.isfinite(sample[columns[3:]]).all().all() and sample.pop_sum.gt(0).all()
for col in ['kNDVI', 'heat_C', 'pop_sum']:
    np.testing.assert_allclose(sample[col], sample[col + '_master'], rtol=1e-12, atol=1e-12)
base = sample.groupby(KEY).pop_sum.agg(pop='sum', units='size')
totals = base.groupby('type').sum().reindex(KINDS)
baseline_uv = totals.loc['UV', 'pop'] / totals['pop'].sum()
release_city = pd.read_csv(RELEASE / 'd_denominators.csv').set_index(KEY).loc[base.index]
national = pd.read_csv(RELEASE / 'a_events.csv').set_index(['event', 'type'])
archive_city = pd.read_csv(OUTPUTS / 'Fig4_联合绿热_全夏季正式版/逐城市事件.csv')
checks = []


def event_rows(q):
    return sample.loc[sample.green_pct.lt(q) & sample.heat_pct.ge(100-q)]


def event_by_city(rows):
    return rows.groupby(KEY).pop_sum.agg(event_pop='sum', event_units='size').reindex(base.index, fill_value=0)


for q, label, field in [(50, 'low_green_high_heat', '低绿高热'), (25, 'severe_ge75', '双重极端')]:
    event = event_by_city(event_rows(q))
    observed = base.join(event)
    published = archive_city.loc[archive_city.event.eq(label)].set_index(KEY).sort_index()
    assert observed.index.equals(published.index)
    np.testing.assert_allclose(observed, published[observed.columns], rtol=1e-12, atol=1e-7)
    np.testing.assert_allclose(observed, release_city[['全部有效', '全部有效住区数', field, field+'住区数']],
                               rtol=1e-12, atol=1e-7)
    agg = observed.groupby('type').sum().reindex(KINDS)
    agg['share'] = 100*agg.event_pop/agg['pop']
    ref = national.loc[label].reindex(KINDS)
    np.testing.assert_allclose(agg[['event_pop', 'pop', 'share']], ref[['event_pop', 'pop', 'share']],
                               rtol=1e-12, atol=1e-7)
    for kind in KINDS:
        checks.append([q, kind, int(agg.loc[kind, 'units']), int(agg.loc[kind, 'event_units']),
                       float(agg.loc[kind, 'pop']), float(agg.loc[kind, 'event_pop']),
                       float(agg.loc[kind, 'share']), float(ref.loc[kind, 'share'])])

thresholds = []
for q in range(1, 51):
    rows = event_rows(q)
    group = rows.groupby('type').pop_sum.agg(pop='sum', units='size').reindex(KINDS, fill_value=0)
    u, r = group['pop']
    up, rp = 100*group['pop']/totals['pop']
    cities = [set(rows.loc[rows.type.eq(k), 'city_uid']) for k in KINDS]
    uv_comp = u/(u+r) if u+r else None
    thresholds.append([q, 100-q, u, r, up, rp, up-rp, up/rp if rp else None,
                       uv_comp*100 if uv_comp is not None else None,
                       uv_comp/baseline_uv if uv_comp is not None else None,
                       *map(int, group.units), *map(len, cities), len(cities[0] | cities[1]),
                       len(cities[0] & cities[1])])

decomp = OUTPUTS / 'Fig4_联合分解试验/Fig4_配对城市联合分解.xlsx'
cond = OUTPUTS / 'Fig4_条件概率分析试验/条件概率结果.xlsx'
low = '实际低绿高热人口比例'
a = pd.read_excel(decomp, sheet_name='配对城市等权汇总', index_col=0).loc[low]
b = pd.read_excel(decomp, sheet_name='配对城市Bootstrap', index_col=0).loc[low]
c = pd.read_excel(cond, sheet_name='全配对逐指标有效').query("metric=='P(GH)'").set_index('group')
np.testing.assert_allclose(a.iloc[:3].to_numpy(float), c.loc[['UV', 'RQ', 'UV-RQ'], 'estimate'],
                           rtol=1e-12)
np.testing.assert_allclose(a['UV−RQ（百分点）'], b['点估计（百分点）'], rtol=1e-12)
pops = base['pop'].unstack().dropna().sort_index()[KINDS]
assert len(pops) == int(a['配对城市数']) == 349
extreme = event_by_city(event_rows(25))['event_pop'].unstack().loc[pops.index, KINDS]
values = 100*extreme/pops
gap = (values.UV-values.RQ).to_numpy()
n = len(gap)
draw = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=5000)
lo, hi = np.quantile(draw @ gap/n, [.025, .975])
d = pd.read_csv(RELEASE / 'd_summary.csv').query("样本=='共同有效' and 区域=='双重极端'").iloc[0]
common = [
    ['低绿高LST', '全部有效人口', 349, *a.iloc[:3].to_list(), *b.iloc[1:3].to_list(), '联合分解试验'],
    ['低绿高LST', '全部有效人口', 349, *c.loc[['UV','RQ','UV-RQ'], 'estimate'],
     *c.loc['UV-RQ', ['lo','hi']], '条件概率试验（全配对）'],
    ['双重极端', '全部有效人口', n, *values.mean(), gap.mean(), lo, hi, '本次补算'],
    ['双重极端', '低绿高LST人口', int(d['城市数']), *d.iloc[3:8].to_list(), 'Fig. 4d正式源表'],
]
diagnostics = [[k, int(totals.loc[k, 'units']), float(totals.loc[k,'pop']),
                len(base.xs(k, level='type'))] for k in KINDS]
print(json.dumps(dict(thresholds=thresholds, common=common, checks=checks,
                      diagnostics=diagnostics, baseline_uv=baseline_uv*100,
                      cities=base.index.get_level_values(0).nunique()), ensure_ascii=False, allow_nan=False))
