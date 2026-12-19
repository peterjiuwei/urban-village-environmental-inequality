from pathlib import Path
import os
from zipfile import ZipFile, ZIP_DEFLATED
from xml.etree import ElementTree as E
from xml.sax.saxutils import escape
import csv,re,json,sys
W=Path(os.environ['STUDY_WORK_DIR'])/'formal'
S=Path(os.environ['STUDY_ROOT'])/'Outputs/2020白天LST_全夏季正式分析'
name=sys.argv[1]
target=S/({'Fig3':'Fig. 3绘图数据','Fig4':'Fig. 4绘图数据','统计':'温度统计及敏感性分析'}[name]+'.xlsx')
manifest=json.loads((W/(name+'.json')).read_text('utf8'))
ns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
num=re.compile(r'-?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?')
def col(i):
    v=''
    while i:
        i,a=divmod(i-1,26);v=chr(65+a)+v
    return v
def stream(fn,xmlbase,dest):
    root=E.fromstring(xmlbase)
    header=root.find('{'+ns+'}sheetData').find('{'+ns+'}row')
    style=header.find('{'+ns+'}c').get('s')
    st=f' s="{style}"' if style else ''
    with fn.open(encoding='utf-8-sig',newline='') as src:
        rd=csv.reader(src);keys=next(rd)
        letters=[col(i) for i in range(1,len(keys)+1)]
        def write(s):dest.write(s.encode('utf8'))
        write(f'<worksheet xmlns="{ns}"><sheetViews><sheetView showGridLines="0" workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews><cols>')
        for i,k in enumerate(keys,1):write(f'<col min="{i}" max="{i}" width="{max(15,min(26,len(k)+3))}" customWidth="1"/>')
        write('</cols><sheetData><row r="1" ht="29" customHeight="1">')
        write(''.join(f'<c r="{x}1" t="inlineStr"{st}><is><t>{escape(k)}</t></is></c>' for x,k in zip(letters,keys)))
        write('</row>')
        n=1
        for n,row in enumerate(rd,2):
            assert n<=1048576 and len(row)==len(keys)
            vals=[]
            for x,k,v in zip(letters,keys,row):
                if v=='' or v.lower() in ('nan','inf','-inf'):continue
                if k not in ('gb','unit_uid','city_uid') and num.fullmatch(v):
                    vals.append(f'<c r="{x}{n}"><v>{v}</v></c>')
                elif v in ('True','False'):
                    vals.append(f'<c r="{x}{n}" t="b"><v>{int(v=="True")}</v></c>')
                else:
                    vals.append(f'<c r="{x}{n}" t="inlineStr"><is><t>{escape(v)}</t></is></c>')
            write(f'<row r="{n}">'+''.join(vals)+'</row>')
        write('</sheetData></worksheet>')
        print(fn.name,n-1,flush=True)
base=W/(name+'-base.xlsx')
tmp=W/(name+'-ready.xlsx')
pre={f'xl/worksheets/sheet{i}.xml':W/(manifest['streams'][n]+'.csv') for i,n in enumerate(manifest['sheets'],1) if n in manifest['streams']}
if pre:
    with ZipFile(base) as src,ZipFile(tmp,'w',ZIP_DEFLATED,compresslevel=3) as dst:
        for f in src.namelist():
            if f in pre:
                with dst.open(f,'w',force_zip64=True) as z:stream(pre[f],src.read(f),z)
            else:dst.writestr(f,src.read(f))
else:
    import shutil
    shutil.copyfile(base,tmp)
import shutil
shutil.copyfile(tmp,target)
print(target,flush=True)