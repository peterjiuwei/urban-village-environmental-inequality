"""Assemble the packaged Fig. 4 data and unmodified QGIS vector artwork."""
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[3]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
from pathlib import Path
import re, tempfile
import numpy as np, pandas as pd, pymupdf as pdf
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.patches import Rectangle
from matplotlib import patheffects
from PIL import Image,ImageDraw,ImageFont

P=(_STUDY_ROOT / 'Outputs/Fig4_联合劣势严重程度_正式版'); D=P/'data'; O=P/'figures'; A=P/'assets'
def read(name): return pd.read_csv(D/(name+'.csv'))
MM=72/25.4
source_path = A/'b.pdf'
src = pdf.open(source_path)
page = src[0]

pix = page.get_pixmap(matrix=pdf.Matrix(2,2), alpha=False)
rgb = np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,3)
yy,xx = np.where(rgb.min(axis=2) < 255)
clip = pdf.Rect(max(0, xx.min()/2-2), max(0, yy.min()/2-2),
                min(page.rect.width,(xx.max()+1)/2+2), min(page.rect.height,(yy.max()+1)/2+2))
stem='Fig4_asymmetric_release'
map_left,map_top,map_width=74,1.5,107
scale = map_width*MM/clip.width
map_height = scale*clip.height/MM
map_bottom = map_top + map_height
rect = pdf.Rect(map_left*MM,map_top*MM,(map_left+map_width)*MM,map_bottom*MM)
heat_size=47
heat_x=14
heat_y=[8.5,8.5+heat_size+9]
heat_end=heat_y[-1]+heat_size
c_top=heat_end+23
ring_height=30.2
d_top=map_bottom+18
d_x,d_width=89,78
d_height=max(33,c_top+ring_height-8-d_top)
W,H=183,max(c_top+ring_height,d_top+d_height+8)+2
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 7, 'axes.labelsize': 7, 'axes.labelpad': 2.5, 'axes.linewidth': 0.55, 'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold', 'mathtext.cal': 'Arial', 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.3, 'ytick.major.size': 2.3, 'xtick.major.pad': 2, 'ytick.major.pad': 2, 'text.color': '#222222', 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
def axis(fig,x,y,w,h):
    fw,fh=fig.get_size_inches()*25.4
    return fig.add_axes([x/fw,1-(y+h)/fh,w/fw,h/fh])
def label(fig,x,y,text,**kw):
    fw,fh=fig.get_size_inches()*25.4
    return fig.text(x/fw,1-y/fh,text,va='top',**kw)
fig=plt.figure(figsize=(W/25.4,H/25.4))
for x,y,k in [(1,1,'a'),(69.5,1,'b'),(1,c_top-6,'c'),(69.5,d_top-7,'d')]:
    label(fig,x,y,k,fontsize=8,fontweight='bold')
import importlib.util, sys
from unittest.mock import patch
old_dir=P.parent/'GHSPOP_正式分析更新'
spec=importlib.util.spec_from_file_location('original_a',_CODE_ROOT/'Outputs/GHSPOP_正式分析更新/code/make_population_weighted_joint_exposure.py')
orig=importlib.util.module_from_spec(spec)
sys.dont_write_bytecode=True
spec.loader.exec_module(orig)
grid=read('a_grid').rename(columns={'type':'group','share':'population_share_pct'})
summary=read('a_events').rename(columns={'type':'group','share':'population_share_pct'})
zones={'low_green_high_heat':'Low green / High heat','low_green_low_heat':'Low green / Low heat','high_green_high_heat':'High green / High heat','high_green_low_heat':'High green / Low heat','severe_ge75':'Severe compound burden'}
summary['zone']=summary.event.map(zones)

with mpl.rc_context():
    orig.configure_style()
    axes=[axis(fig,heat_x,y,heat_size,heat_size) for y in heat_y]
    axes[1].sharey(axes[0]); axes[0].tick_params(labelbottom=False);axes[1].sharex(axes[0])
    with patch.object(orig.plt,'subplots',return_value=(fig,axes)):
        orig.draw_figure(grid,summary)
    fig.axes[-1].remove()
    for ax,kind in zip(axes,orig.GROUP_ORDER):
        ax.collections[0].set_rasterized(False)  
        ax.set_xlabel('')
        ss=summary[summary.group.eq(kind)].set_index('event').population_share_pct
        ax.texts[0].remove()
        people=read('a_population').set_index('type').loc[kind,'pop_sum']
        ax.set_title(orig.GROUP_TITLES[kind],fontsize=7.5,pad=12)
        ax.text(.5,1.012,f'{people/1e6:.1f} million residents',transform=ax.transAxes,ha='center',va='bottom',fontsize=6,color='#555555')
        for ev,xx,yy in [('low_green_high_heat',25,62),('high_green_high_heat',75,75),('low_green_low_heat',25,25),('high_green_low_heat',75,25),('severe_ge75',12.5,87.5)]:
            ax.text(xx,yy,f'{ss[ev]:.1f}%',ha='center',va='center',fontsize=5.8 if ev=='severe_ge75' else 6.5,fontweight='bold' if ev=='low_green_high_heat' else 'normal',color='#302920',path_effects=[patheffects.withStroke(linewidth=1.0,foreground='#fbf6ee')])
    axes[0].set_ylabel('');axes[1].set_ylabel('')
    fig.text(2.1/W,1-(heat_y[0]+heat_end)/(2*H),'Daytime LST percentile',rotation=90,va='center',ha='center')
    label(fig,heat_x+heat_size/2,heat_end+4.5,'Greenness percentile',ha='center')
    cb=fig.colorbar(axes[0].collections[0],cax=axis(fig,heat_x+2,heat_end+9,heat_size-4,2),orientation='horizontal',ticks=orig.COLOR_TICKS)
    cb.set_ticklabels([f'{v:.1f}' for v in orig.COLOR_TICKS[:-1]]+['≥0.6'])
    cb.outline.set_linewidth(.5); cb.solids.set_rasterized(False)
    cb.ax.tick_params(width=.5,length=2,labelsize=6,pad=2)
    cb.set_label('Population share per cell (%)',fontsize=6,labelpad=1)

legend = read('b_legend')
legend_y = map_bottom + 4.5
label(fig,map_left+16,map_bottom+.5,'Low-greenness, high-LST population share (UV − RQ, pp)',fontsize=6)
leg=axis(fig,map_left+17,legend_y,59,2.3)
leg.set(xlim=(0,7),ylim=(0,1),yticks=[])
for i,row in legend.dropna().iterrows():
    leg.add_patch(Rectangle((i,0),1,1,fc=row.color,ec='none'))
ticks=legend.lower.dropna().tolist()+[legend.upper.dropna().iloc[-1]]
leg.set(xticks=range(8),xticklabels=[f'{int(v)}'.replace('-','−') for v in ticks])
nd=axis(fig,map_left+80,legend_y,3.2,2.3)
nd.set(xticks=[],yticks=[],facecolor=legend.color.iloc[-1])
for key_axis in (leg,nd):
    for spine in key_axis.spines.values():
        spine.set_edgecolor('#A3A3A3')
leg.tick_params(axis='x',color='#A3A3A3')
label(fig,map_left+84.5,legend_y-0.1,'No data',fontsize=6)

composition=read('c_composition').pivot(index='条件',columns='类型',values='构成百分比').loc[['全部有效','低绿高热','双重极端']]
np.testing.assert_allclose(composition.sum(axis=1),100)
from matplotlib.patches import Wedge, Patch
from matplotlib.lines import Line2D
ax=axis(fig,6,c_top,60,ring_height)
ax.set_aspect('equal');ax.axis('off')
ax.set(xlim=(-1.06,2.68),ylim=(-1.04,1.04))
uv_color,rq_color='#C69AAA','#A0B5C5'
ink='#414141'
for i,(name,row) in enumerate(composition.iterrows()):
    radius=1-i*.31
    theta=90-3.6*row.UV
    ax.add_patch(Wedge((0,0),radius,theta,90,width=.25,facecolor=uv_color,edgecolor='none'))
    ax.add_patch(Wedge((0,0),radius,90,theta+360,width=.25,facecolor=rq_color,edgecolor='none'))
    angle=np.deg2rad([26,0,-39][i])
    assert theta < np.rad2deg(angle) < 90
    x,y=(radius-.125)*np.array([np.cos(angle),np.sin(angle)])
    assert radius-.25 < np.hypot(x,y) < radius
    ty=[.44,-.035,-.48][i]
    ax.plot([x,.91,.985],[y,ty,ty],color=ink,lw=.4)
    title=['All included residents','Low greenness, high LST','Both extremes'][i]
    ax.text(1.02,ty,title+f'\n{row.UV:.1f}% UV',ha='left',multialignment='left',va='center',fontsize=6,color=ink)
ax.legend(handles=[Patch(fc=uv_color,label='UV'),Patch(fc=rq_color,label='RQ')],loc='lower left',bbox_to_anchor=(0,1),frameon=False,ncol=2,handlelength=1.1,columnspacing=1)

source=read('d_city')
city=source.loc[source['共同有效']].sort_values('city_uid')
stats=read('d_summary').query("样本=='共同有效'").set_index('区域')
names=['两项均非极端','仅极端低绿度','仅极端高LST','双重极端']
ax=axis(fig,d_x,d_top,d_width,d_height)
ax.axvline(0,color='#98928D',ls='--',lw=.55,zorder=0)
for i,name in enumerate(names):
    values=city[name].to_numpy()
    stat=stats.loc[name]
    assert len(values)==stat['城市数'] and np.count_nonzero(values>0)==stat['正']
    np.testing.assert_allclose(np.quantile(values,[.25,.5,.75]),stat[['Q1','中位数','Q3']].to_numpy(float))
    np.testing.assert_allclose(values.mean(),stat['差均值pp'])
    color='#995F49' if i==3 else '#647C72'
    
    from matplotlib.mlab import GaussianKDE
    xx=np.linspace(values.min(),values.max(),256)
    assert -100 <= xx.min() <= xx.max() <= 100
    print(name,xx.min(),xx.max())
    density=GaussianKDE(values,bw_method='scott')(xx)
    ax.fill_between(xx,i,i-.44*density/density.max(),facecolor=color,alpha=.60,lw=0)
    ax.plot([stat.Q1,stat.Q3],[i,i],color=color,lw=2.3,solid_capstyle='butt')
    ax.plot(stat['中位数'],i,'o',ms=3.2,color='#303633',mec='white',mew=.45)
    mean=stat['差均值pp']
    ax.errorbar(mean,i+.22,xerr=[[mean-stat['CI下限']],[stat['CI上限']-mean]],fmt='D',ms=3.2,color=color,lw=.9,capsize=2,label='Mean (95% CI)' if i==0 else None)
    ax.text(1.092,i,f"{100*stat['正']/len(values):.1f}%",transform=ax.get_yaxis_transform(),ha='center',va='center',fontsize=6)
ax.text(1.092,1.035,'Cities with\nUV > RQ (%)',transform=ax.transAxes,ha='center',fontsize=6)
ax.set(yticks=range(4),yticklabels=['Neither extreme','Extreme low\ngreenness only','Extreme high\nLST only','Both extremes'],ylim=(3.55,-.5),xlim=(-105,105),xticks=[-100,-50,0,50,100],xlabel='UV − RQ share of low-green, high-LST population (pp)')
ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0,pad=.4)
mean_handle=ax.get_legend_handles_labels()[0][0]
iqr_handle=Line2D([],[],color='#647C72',lw=2,marker='o',markersize=3,mfc='#303633')
ax.legend([iqr_handle,mean_handle],['Median (IQR)','Mean (95% CI)'],frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.44,1.01),handlelength=1.2,columnspacing=1)
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp)
    fig.savefig(tmp/'charts.pdf',facecolor='none')
    fig.savefig(tmp/'charts.svg',facecolor='none')
    final = pdf.open()
    sheet = final.new_page(width=W*MM,height=H*MM)
    original_form = sheet.show_pdf_page(rect,src,clip=clip,keep_proportion=True)
    
    charts = pdf.open(stream=(tmp/'charts.pdf').read_bytes(),filetype='pdf')
    sheet.show_pdf_page(sheet.rect,charts)
    out=O/(stem+'.pdf')

    final.save(out,garbage=0,deflate=True)
    with pdf.open(out) as saved:
        page_out=saved[0]
        assert not page_out.get_images()
        assert saved.xref_stream(original_form)==page.read_contents()
        forms=page_out.get_xobjects()
        wrapper=next(parent for ref,name,parent,box in forms if ref==original_form)
        matrix=saved.xref_get_key(wrapper,'Matrix')[1]
        a,b,c,d,tx,ty=map(float,matrix.strip('[]').split())
        assert a==d and b==c==0 and abs(a-scale)<5.1e-6
        print('Original crop (pt)',clip,'placed (mm)',map_width,map_height,'matrix',matrix)
        print('Original vector stream verified:',len(page.read_contents()),'bytes')
        page_out.get_pixmap(dpi=600).save(O/(stem+'.png'))
    svg=(tmp/'charts.svg').read_text(encoding='utf8')
    inner=re.search(r'<svg\b[^>]*>(.*)</svg>',page.get_svg_image(),re.S).group(1)
    
    inner=re.sub(r'(id="|href="#|url\(#)([A-Za-z_][\w.-]*)',r'\1qgis_\2',inner)
    view=f'<svg x="{rect.x0}" y="{rect.y0}" width="{scale*clip.width}" height="{scale*clip.height}" viewBox="{clip.x0} {clip.y0} {clip.width} {clip.height}" preserveAspectRatio="xMinYMin meet" overflow="hidden">{inner}</svg>'
    svg=svg.replace('<g id="figure_1">',view+'<g id="figure_1">',1)
    (O/(stem+'.svg')).write_text(svg,encoding='utf8')
    charts.close()
    print(stem,W,H,heat_size,d_width)



