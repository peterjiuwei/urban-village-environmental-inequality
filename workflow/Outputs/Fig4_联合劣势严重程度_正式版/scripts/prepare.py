from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[3]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
from pathlib import Path
import shutil, re, zipfile, xml.etree.ElementTree as ET
import pandas as pd, numpy as np, pymupdf as pdf

P=(_STUDY_ROOT / 'Outputs/Fig4_联合劣势严重程度_正式版')
D=P/'data'
base=P.parent
joint=base/'Fig4_联合绿热_全夏季正式版/Fig4_联合绿热绘图数据.xlsx'
severity=base/'Fig4_联合环境劣势严重程度试验/联合环境劣势严重程度.xlsx'
project=Path(str(_EXTERNAL_ROOT / 'fig3_2.0/a.qgz'))
original=Path(str(_EXTERNAL_ROOT / 'fig4/b.pdf'))
manifest=[]
def save(name, frame, source, sheet, scope):
    frame.to_csv(D/(name+'.csv'),index=False,encoding='utf-8-sig')
    manifest.append([name,str(source),sheet,', '.join(frame.columns),scope])
def extract(name,source,sheet,columns,scope):
    data=pd.read_excel(source,sheet)
    if name=='a_events': data=data[data.event.ne('severe_gt75')]
    save(name,data[columns],source,sheet,scope)
extract('a_grid',joint,'联合格网',['type','x_bin','y_bin','green_min','green_max','heat_min','heat_max','event_pop','pop','share'],'全国同类有效人口；每格4个百分点')
extract('a_events',joint,'全国四象限及极端条件',['type','event','event_pop','pop','share','gap','gap_lower','gap_upper'],'全国同类有效人口；极端条件仅用severe_ge75')
extract('b_city',joint,'城市低绿高热比例差',['city_uid','city_name_std','UV','RQ','gap'],'城市内同类有效人口；差值单位pp；直接使用QGIS地图')
ap=pd.read_excel(severity,'全国人口及住区数')[['type','全部有效']].rename(columns={'全部有效':'pop_sum'})
save('a_population',ap,severity,'全国人口及住区数','两组全部有效人口，人')
for name,sheet,scope in [
    ('c_composition','人口构成','嵌套集合内全国UV与RQ人口构成，%'),
    ('d_city','逐城比例差与纳入状态','四区UV−RQ百分点；共同有效为主图，另保留每组至少5住区标志'),
    ('d_summary','城市差值分布','归档的均值、四分位数、Bootstrap 95% CI及方向计数，含限制样本'),
    ('d_denominators','逐城分子分母及占比','各城各类型低绿高热人口为分母')]:
    save(name,pd.read_excel(severity,sheet),severity,sheet,scope)
shutil.copyfile(original,P/'assets/b.pdf')
with zipfile.ZipFile(project) as z:
    root=ET.fromstring(z.read(next(k for k in z.namelist() if k.endswith('.qgs'))))
doc=pdf.open(original)
assert len(doc)==1 and not doc[0].get_images()
colors={tuple(round(float(v)*255) for v in c.split()) for c in re.findall(rb'([.\d]+ [.\d]+ [.\d]+) (?:scn|rg)',doc[0].read_contents())}
styles=[]
for layer in root.findall('.//projectlayers/maplayer'):
    r=layer.find('renderer-v2')
    if r is None or 'joint_gap_pp' not in r.get('attr',''):continue
    rows=[]
    for entry in r.findall('ranges/range'):
        symbol=r.find("symbols/symbol[@name='"+entry.get('symbol')+"']")
        rgb=tuple(map(int,symbol.find(".//Option[@name='color']").get('value').split(',')[:3]))
        actual=next(c for c in colors if c==rgb)
        rows.append((float(entry.get('lower')),float(entry.get('upper')),'#%02x%02x%02x'%actual))
    styles.append(rows)
assert len(styles)==2 and styles[0]==styles[1]
assert [r[0] for r in styles[0]]+[styles[0][-1][1]]==[-100,-50,-30,-10,10,30,50,100]
assert (255,255,255) in colors
save('b_legend',pd.DataFrame(styles[0]+[(np.nan,np.nan,'#ffffff')],columns=['lower','upper','color']),str(original)+' | '+str(project),'joint_gap_pp renderer','PDF实际填色；末行为白色无数据区域')
pd.DataFrame(manifest,columns=['绘图表','源文件','源表或图层','字段','口径']).to_csv(D/'数据来源清单.csv',index=False,encoding='utf-8-sig')