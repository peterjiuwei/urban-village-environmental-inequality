"""Render from the packaged CSVs and QGIS PDF. Requires numpy, pandas, matplotlib, PyMuPDF, Pillow."""
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[3]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
from pathlib import Path
import json,re,io,tempfile
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.ticker import FormatStrFormatter
import numpy as np,pandas as pd,pymupdf as pdf
from PIL import Image
P=(_STUDY_ROOT / 'Outputs/Fig3_五面板_全夏季正式版');D=P/'data';O=P/'figures'
UV_RQ = {'UV': '#F27BB6', 'RQ': '#6F9FC7'}
TIER_COLORS = {'Tier 1': '#D8489F', 'New Tier 1': '#E47EB9', 'Tier 2': '#E6ACBC', 'Tier 3': '#E0E077', 'Tier 4': '#B6D98A', 'Tier 5': '#75C97C'}
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 7, 'axes.labelsize': 7, 'axes.labelpad': 2.5, 'axes.linewidth': 0.55, 'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold', 'mathtext.cal': 'Arial', 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.3, 'ytick.major.size': 2.3, 'xtick.major.pad': 2, 'ytick.major.pad': 2, 'text.color': '#222222', 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
mpl.rcParams.update({'path.simplify':False,'lines.solid_joinstyle':'round','lines.solid_capstyle':'round'})
M=72/25.4;W,H=183,148
fig=plt.figure(figsize=(W/25.4,H/25.4))
def ax(x,y,w,h):return fig.add_axes((x/W,1-(y+h)/H,w/W,h/H))
def label(x,y,t,**kw):fig.text(x/W,1-y/H,t,va='top',**kw)
for x,y,k in [(1,1,'a'),(94,1,'b'),(94,43,'c'),(1,99,'d'),(71,99,'e')]:label(x,y,k,fontsize=8,fontweight='bold')
geo=pd.read_csv(D/'panel_a_map.csv',dtype={'gb':str});assert geo.city_uid.is_unique and geo.gb.is_unique
ms=json.loads((D/'map_style.json').read_text(encoding='utf8'))
source=pdf.open(P/'assets/新版QGIS地图.pdf');page=source[0]

measure=page.get_pixmap(alpha=False);rgb=np.frombuffer(measure.samples,np.uint8).reshape(measure.height,measure.width,3)
iy,ix=np.where(rgb.min(axis=2)<247);clip=pdf.Rect(max(0,ix.min()-2),max(0,iy.min()-2),ix.max()+3,iy.max()+3)
scale=90*M/clip.width;rect=pdf.Rect(M,4*M,91*M,4*M+clip.height*scale)
assert rect.y1 < 82*M
cmap=LinearSegmentedColormap.from_list('qgis',ms['colors'],N=513)
cb=fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(*ms['limits']),cmap=cmap),cax=ax(3,88,36,2),orientation='horizontal',ticks=np.linspace(*ms['limits'],5))
cb.ax.set_xticklabels(['≤−6','−3','0','3','≥6']);cb.ax.tick_params(length=2,pad=1);cb.solids.set_rasterized(False);cb.solids.set_edgecolor('face')
label(3,83,'Mean daytime ΔLST (UV − RQ, °C)',fontsize=6)
label(43,83,'UV residents >3 °C above local RQ mean',fontsize=6)
leg=ax(43,87,48,8);leg.set(xlim=(0,48),ylim=(0,8));leg.axis('off')
for x,n in [(5,100000),(22,300000),(39,700000)]:
    leg.plot(x,5.7,'o',ms=ms['diameter_mm']*np.sqrt(n/ms['reference_pop'])*M*scale,mew=.12*M*scale,mec='#939393',mfc='#DDB6CB')
    leg.text(x,2.5,f'{n//1000}k',ha='center',va='top',fontsize=6)
b=pd.read_csv(D/'panel_b_distance_gradient.csv').sort_values('bin')
a=ax(111,4,70,30);a.vlines(b.mid,b.lower,b.upper,color='#777777',lw=.7,linestyles=(0,(1.3,1)))
for values in [b.lower,b.upper]:a.plot(b.mid,values,'_',ms=4.8,mew=.75,color='#777777')
a.plot(b.mid,b.delta,'o-',color='#A15D83',lw=.85,ms=2.8)
a.set(xlim=(0,1),ylabel='Daytime ΔLST (°C)');a.tick_params(axis='x',labelbottom=False)
a.spines[['top','right']].set_visible(False)
heat=pd.read_csv(D/'panel_c_tier_distance.csv').pivot(index='dist_tier',columns='bin',values='delta').loc[list(TIER_COLORS)]
v=heat.to_numpy();lim=np.ceil(np.nanmax(abs(v))*2)/2
cm=LinearSegmentedColormap.from_list('tier_distance',['#587D9C','#A4B9CB','#F3F3F3','#C9A0B5','#A15D83'],N=513);cm.set_bad('#686868')
h=ax(111,45,70,32);edges=np.linspace(0,1,11)
im=h.pcolormesh(edges,np.arange(7),np.ma.masked_invalid(v),norm=Normalize(-lim,lim),cmap=cm,edgecolors='white',linewidth=.7)
h.set(xlim=(0,1),ylim=(6,0),yticks=np.arange(6)+.5,yticklabels=heat.index,xticks=edges,xlabel='Relative distance to city centre');h.spines[:].set_visible(False);h.tick_params(length=0,labelsize=6.8);h.tick_params(axis='x',labelsize=6.2);h.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
for i,j in set([np.unravel_index(np.nanargmin(v),v.shape),np.unravel_index(np.nanargmax(v),v.shape)]+[(i,np.nanargmin(row)) for i,row in enumerate(v) if np.nanmin(row)<0]):
    rgb=cm(im.norm(v[i,j]))[:3];luminance=np.dot(rgb,[.2126,.7152,.0722])
    h.text((j+.5)/10,i+.5,f'{v[i,j]:.2f}'.replace('-','−'),ha='center',va='center',fontsize=5.3,color='white' if luminance<.51 else '#222222')
for l,r,t in [(0,.3,'Urban core'),(.3,.7,'Intermediate urban zone'),(.7,1,'Urban periphery')]:
    for ys in [[1.225,1.205,1.205,1.225],[1.045,1.065,1.065,1.045]]:
        h.plot([l+.004,l+.004,r-.004,r-.004],ys,transform=h.transAxes,clip_on=False,lw=.5,color='#6F766D')
    h.text((l+r)/2,1.10,t,transform=h.transAxes,fontsize=5.3,ha='center',va='bottom')
cb=fig.colorbar(im,cax=ax(111,88,37,2.3),orientation='horizontal',ticks=[-lim,0,lim]);cb.set_label('Mean ΔLST (UV − RQ, °C)',fontsize=6,labelpad=1);cb.solids.set_rasterized(False);cb.solids.set_edgecolor('face')
p=pd.read_csv(D/'statistical_annotations.csv').p.dropna().item()
label(153,88,r'$P_{\mathrm{interaction}} < 0.001$' if p<.001 else f'Interaction P = {p:.3g}',fontsize=5.8)
curve=pd.read_csv(D/'panel_d_exceedance.csv');d=ax(12,106,55,31)
d.axvline(0,color='#999999',lw=.55);pt=curve[curve.threshold_C.eq(3)].set_index('type').exceed_pct
d.vlines(3,pt.RQ,pt.UV,color='#999999',lw=.55)
for t,col in UV_RQ.items():
    part=curve[curve.type.eq(t)].sort_values('threshold_C');x=part.threshold_C.to_numpy();y=part.exceed_pct.to_numpy();assert (np.diff(y)<1e-8).all()
    sl=slice(max(0,np.searchsorted(x,-6)-1),np.searchsorted(x,9,'right')+1)
    d.step(x[sl],y[sl],where='post',lw=1.35,color=col,label=t);d.plot(3,pt[t],'o',ms=3,color=col)
    d.annotate(f'{pt[t]:.1f}%',(3,pt[t]),xytext=(3,3) if t=='UV' else (-4,0),textcoords='offset points',ha='left' if t=='UV' else 'right',va='bottom' if t=='UV' else 'center',fontsize=6)
d.set(xlim=(-6,9),ylim=(0,100),xticks=range(-6,10,3),yticks=[0,25,50,75,100],xlabel='Daytime LST difference from local RQ mean (°C)',ylabel='Population above threshold (%)')
d.xaxis.label.set_size(6);d.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,frameon=False,handlelength=1.3)
e=pd.read_csv(D/'panel_e_tier_population.csv').set_index('tier').loc[list(TIER_COLORS)]
q=ax(87,106,39,31);bar=ax(131,106,50,31);y=np.arange(6)
q.hlines(y,e.RQ_pct,e.UV_pct,color='#AAA',lw=.65)
for t,col in UV_RQ.items():q.scatter(e[t+'_pct'],y,s=25,color=col,edgecolor='white',linewidth=.45,zorder=3)
q.set(xlim=(0,np.ceil(e.UV_pct.max()/5)*5),ylim=(5.5,-.5),yticks=y,yticklabels=e.index,xlabel='Population above 3 °C (%)')
amount=e.UV_exceed/1e6;bar.barh(y,amount,height=.52,color=list(TIER_COLORS.values()))
bar.set(xlim=(0,amount.max()*1.25),ylim=(5.5,-.5),yticks=y,xlabel='UV population above 3 °C (million)');bar.tick_params(axis='y',left=False,labelleft=False)
for i,value in enumerate(amount):bar.annotate(f'{value:.2f}',(value,i),xytext=(2,0),textcoords='offset points',va='center',fontsize=6)
fig.canvas.draw();np.testing.assert_allclose(a.transData.transform(np.c_[edges,edges])[:,0],h.transData.transform(np.c_[edges,edges])[:,0])
with tempfile.TemporaryDirectory() as tmp:
    base=Path(tmp)/'panels';fig.savefig(base.with_suffix('.pdf'));fig.savefig(base.with_suffix('.svg'))
    final=pdf.open(stream=base.with_suffix('.pdf').read_bytes(),filetype='pdf');final[0].show_pdf_page(rect,source,clip=clip)
    final.save(O/'Fig3_Final.pdf',garbage=4,deflate=True);final[0].get_pixmap(dpi=600).save(O/'Fig3_Final.png')
    svg=base.with_suffix('.svg').read_text(encoding='utf8');inner=re.search(r'<svg\b[^>]*>(.*)</svg>',page.get_svg_image(),re.S).group(1)
    embed=f'<svg x="{rect.x0}" y="{rect.y0}" width="{rect.width}" height="{rect.height}" viewBox="{clip.x0} {clip.y0} {clip.width} {clip.height}" overflow="hidden">{inner}</svg>'
    (O/'Fig3_Final.svg').write_text(svg.rsplit('</svg>',1)[0]+embed+'</svg>',encoding='utf8')
