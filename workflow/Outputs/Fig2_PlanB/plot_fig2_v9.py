"""Render v9 with the Taiwan city/county national tables. Run: python plot_fig2_v9.py."""
from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

ROOT = (_STUDY_ROOT / 'Outputs/Fig2_PlanB')
UV_RQ = {"UV": "#F27BB6", "RQ": "#6F9FC7"}  

TIER_COLORS = {"Tier 1": "#D8489F", "New Tier 1": "#E47EB9", "Tier 2": "#E6ACBC",
               "Tier 3": "#E0E077", "Tier 4": "#B6D98A", "Tier 5": "#75C97C"}

GREENS = ["#F3FAF0", "#D7EED0", "#A7D09D", "#74AA76", "#4F8A59"]
DATA = ROOT / "data/plotting"
NATIONAL = ROOT.parent / "图3昼夜温差与图4白天绿热_2020" / "台湾市县统一版"


def box(ax, color):
    for spine in ax.spines.values():
        spine.set_color(color)
        spine.set_linewidth(.55)


def plot_a(ax, a):
    
    centers = np.arange(2)
    ax.axhline(0, color="#8A8A8A", lw=.65, ls=(0, (4, 3)), zorder=1)
    for group, offset in [("UV", -.08), ("RQ", .08)]:
        g = a[a.group.eq(group)].set_index("weighting").loc[["Unweighted", "Population-weighted"]]
        ax.vlines(centers+offset, g.q1, g.q3, color=UV_RQ[group], lw=1.35, alpha=.95, zorder=3)
        ax.scatter(centers+offset, g["mean"], s=29, color=UV_RQ[group], edgecolor="white",
                   linewidth=.45, zorder=4)
    ax.axvline(.5, color="#E9E9E9", lw=.7, zorder=0)
    ax.yaxis.grid(True, color="#ECECEC", lw=.65)
    ax.set_axisbelow(True)
    ax.set(xlim=(-.42, 1.42), ylim=(-.006, 0.1637826284138976 * 1.12),
           xticks=centers, xticklabels=["Unweighted","Weighted by\npopulation"], ylabel="kNDVI",
           yticks=[0,.05,.10,.15])
    ax.tick_params(colors="#333333", pad=2)
    ax.tick_params(axis="x", labelsize=6.2)
    values = a.pivot(index="weighting", columns="group", values="mean")
    for x,mode in enumerate(["Unweighted","Population-weighted"]):
        delta=values.loc[mode,"RQ"]-values.loc[mode,"UV"]
        ax.text(x,.020,f"Δ = {delta:.3f}",ha="center",va="center",fontsize=6)
    box(ax, "#555555")
    handles = [Line2D([], [], color=color, lw=1.35, marker="o", ms=5,
                      mec="white", mew=.45, label=g) for g,color in UV_RQ.items()]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,1.02), ncol=2,
              handlelength=1.2, columnspacing=1.7, frameon=False, borderaxespad=0)


def plot_b(ax, b, inset_data):
    assert b.percentile.tolist() == list(range(101))
    mid = b[b.percentile.eq(50)].iloc[0]
    ax.vlines(50, mid.rq_pct_le, mid.uv_pct_le, color="#9A9A9A",
              linewidth=.5, linestyles=(0,(2,2)), zorder=1)
    for group, column in [("UV","uv_pct_le"),("RQ","rq_pct_le")]:
        ax.plot(b.percentile, b[column], color=UV_RQ[group], lw=1.35)
        ax.plot(50, mid[column], "o", color=UV_RQ[group], ms=3)
        ax.annotate(f"{mid[column]:.1f}%", (50,mid[column]),
                    xytext=(-2.5,3), textcoords="offset points",
                    ha="right", va="bottom", fontsize=6)
    peak = b.loc[b.difference_pp.idxmax()]
    ax.text(.035, .95, f"Max gap: {peak.difference_pp:.1f} pp at P{peak.percentile:.0f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=6)
    ax.set(xlim=(0,100),ylim=(0,102), xticks=[0,25,50,75,100], yticks=[0,25,50,75,100],
           xlabel="RQ greenness percentile within each city", ylabel="Cumulative population (%)")
    box(ax, "#555555")
    small=ax.inset_axes([.566,.135,.242,.27])
    for tier,color in TIER_COLORS.items():
        part=inset_data[inset_data.city_tier.eq(tier)]
        small.plot(part.percentile,part.delta_F_pp,color=color,lw=.78,label=tier)
    small.set(xlim=(0,100),ylim=(-2,62),xticks=[0,50,100],yticks=[0,30,60])
    small.tick_params(labelsize=5,length=1.2,pad=.7,width=.4)
    small.set_xlabel("Greenness percentile",fontsize=5.0,labelpad=0)
    small.set_ylabel("UV − RQ (p.p.)",fontsize=5.0,labelpad=.3)
    small.yaxis.set_label_coords(-.24,.34)
    small.spines[["right","top"]].set_visible(False)
    small.legend(loc="center left",bbox_to_anchor=(1.015,.54),fontsize=5,frameon=False,
                 borderaxespad=0,handlelength=.6,handletextpad=.25,labelspacing=.01)


def plot_c(gap, burden, c):
    c = c.set_index("city_tier").loc[list(TIER_COLORS)]
    for y,(tier,r) in enumerate(c.iterrows()):
        color = TIER_COLORS[tier]
        gap.hlines(y, r.p10, r.p90, color=color, lw=.78, alpha=.36, zorder=2)
        gap.hlines(y, r.q1, r.q3, color=color, lw=1.75, alpha=.82, zorder=3)
        gap.scatter(r.delta_mean, y, s=42, color=color, edgecolors="none", zorder=4)
        burden.barh(y, r.burden_millions, height=.52, color=color)
        burden.annotate(f"{r.burden_millions:.2f} ({r.prevalence_pct:.1f}%)", (r.burden_millions,y), xytext=(2,0),
                        textcoords="offset points", ha="left", va="center", fontsize=6,color="#222222")
    gap.axvline(0, color="#9A9A9A", lw=.72, ls=(0,(4,3)), zorder=1)
    gap.set(xlim=(-.028,.135), xticks=[0,.05,.10], ylim=(5.5,-.5),
            yticks=np.arange(6), yticklabels=list(TIER_COLORS), xlabel="Mean ΔkNDVI\n(RQ − UV)")
    gap.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    burden.set(xlim=(0,26),xticks=[0,5,10,15,20,25],xlabel="UV population below\nRQ median greenness (million)")
    for ax in [gap,burden]:
        box(ax,"#707070")
        ax.tick_params(colors="#666666", labelsize=6.5, length=2, pad=2)
    burden.tick_params(axis="y", left=False, labelleft=False)


def plot_distance(ax, heat, scale, d, e):
    for group,color in UV_RQ.items():
        low=d[group+"_ci95_lower"]
        high=d[group+"_ci95_upper"]
        darker=np.array(to_rgb(color))*.65
        ax.vlines(d.distance_bin_mid,low,high,color=darker,lw=.7,linestyles=(0,(1.3,1.0)))
        for cap in [low,high]:
            ax.plot(d.distance_bin_mid,cap,"_",ms=4.8,mew=.75,color=darker)
        ax.plot(d.distance_bin_mid,d[group+"_mean"],"o-",color=color,lw=.85,ms=2.8,zorder=3)
        
        end=d.iloc[-1]
        ax.annotate(group,(end.distance_bin_mid,end[group+"_mean"]),
                    xytext=(-4,-6),textcoords="offset points",
                    ha="right",va="top",fontsize=6,color="black")
    ax.set(xlim=(0,1),ylabel="kNDVI")
    ax.yaxis.label.set_size(7)
    ax.tick_params(axis="x", labelbottom=False)
    ax.spines[["top","right"]].set_visible(False)
    for side in ["left","bottom"]:
        ax.spines[side].set_color("#222222")
        ax.spines[side].set_linewidth(.7)

    m = e.pivot(index="city_tier", columns="bin_order", values="greenness_deficit_RQ_minus_UV")
    m = m.loc[list(TIER_COLORS), range(10)]
    cmap = LinearSegmentedColormap.from_list("original_Figure2e",GREENS,N=256)
    cmap.set_bad("#F2F2F2")
    norm = Normalize(-.02,.12,clip=False)
    assert np.nanmin(m)>=norm.vmin and np.nanmax(m)<=norm.vmax
    edges = np.linspace(0,1,11)
    np.testing.assert_allclose((edges[1:]+edges[:-1])/2,d.distance_bin_mid)
    im=heat.pcolormesh(edges,np.arange(7),np.ma.masked_invalid(m),norm=norm,cmap=cmap,
                       edgecolors="#FFFFFF",linewidth=.7)
    for i,j in zip(*np.where(m.to_numpy()<0)):
        heat.text(d.distance_bin_mid.iloc[j],i+.5,f"{m.iloc[i,j]:.3f}".replace("-","−"),
                  ha="center",va="center",fontsize=5.3,color="#222222")
    heat.set(ylim=(6,0),yticks=np.arange(6)+.5,yticklabels=list(TIER_COLORS),
             xticks=edges,xlabel="Relative distance to city centre")
    heat.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    heat.spines[:].set_visible(False)
    heat.tick_params(length=0,labelsize=6.8)
    heat.tick_params(axis="x",labelsize=6.2)
    for start,end,label in [(0,.3,"Urban core"),(.3,.7,"Intermediate urban zone"),(.7,1,"Urban periphery")]:
        lo,hi=start+.004,end-.004
        heat.plot([lo,lo,hi,hi],[1.225,1.205,1.205,1.225],color="#6F766D",lw=.5,
                  transform=heat.transAxes,clip_on=False)
        heat.plot([lo,lo,hi,hi],[1.045,1.065,1.065,1.045],color="#6F766D",lw=.5,
                  transform=heat.transAxes,clip_on=False)
        heat.text((lo+hi)/2,1.10,label,ha="center",va="bottom",transform=heat.transAxes,fontsize=5.3)
    p=e.p_interaction.iloc[0]
    heat.text(1,-.26, r"$P_{\mathrm{interaction}} < 0.001$" if p<.001 else f"P = {p:.3g}",
              ha="right",va="top",transform=heat.transAxes,fontsize=5.8)
    cb=ax.figure.colorbar(im,cax=scale,orientation="horizontal",ticks=[-.02,0,.03,.06,.09,.12])
    cb.solids.set_rasterized(False)
    cb.ax.tick_params(labelsize=6.2,width=.5,length=2.5,pad=1.5)
    cb.outline.set_linewidth(.45)
    cb.set_label("Mean ΔkNDVI (RQ − UV)",fontsize=7,labelpad=1.5)
    ax.figure.canvas.draw()
    coords=np.column_stack([edges,np.zeros_like(edges)])
    np.testing.assert_allclose(ax.transData.transform(coords)[:,0],heat.transData.transform(coords)[:,0])


def main():
    a, b = [pd.read_csv(NATIONAL / f"panel_{p}.csv") for p in ["a", "b"]]
    c,d,e,inset=[pd.read_csv(DATA/f"panel_{p}.csv") for p in ["c","d_v4","e","b_inset_v4"]]
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
                         "font.size":7,"axes.labelsize":7,"axes.labelpad":2.5,"axes.linewidth":.55,
                         "xtick.labelsize":6,"ytick.labelsize":6,"legend.fontsize":6,
                         "mathtext.fontset":"custom","mathtext.rm":"Arial","mathtext.it":"Arial:italic",
                         "mathtext.bf":"Arial:bold","mathtext.cal":"Arial",
                         "xtick.major.width":.5,"ytick.major.width":.5,"xtick.major.size":2.3,"ytick.major.size":2.3,
                         "xtick.major.pad":2,"ytick.major.pad":2,"text.color":"#222222","svg.fonttype":"none",
                         "pdf.fonttype":42,"figure.facecolor":"white","savefig.facecolor":"white"})
    w,h=183,101
    fig=plt.figure(figsize=(w/25.4,h/25.4))
    def axes(x,y,width,height,**kwargs):
        return fig.add_axes((x/w,1-(y+height)/h,width/w,height/h),**kwargs)
    for x,y,letter in [(1,1,"a"),(36.8,1,"b"),(1,45.5,"c"),(108,1,"d"),(108,40.5,"e")]:
        fig.text(x/w,1-y/h,letter,ha="left",va="top",fontsize=8,fontweight="bold")
    plot_a(axes(11,8,24,26),a)
    plot_b(axes(48,4,57,32),b,inset)
    gap=axes(14,48,35,41)
    burden=axes(51.5,48,54,41,sharey=gap)
    plot_c(gap,burden,c)
    gradient=axes(119.5,4,61,34)
    heat=axes(119.5,47,61,31,sharex=gradient)
    plot_distance(gradient,heat,axes(119.5,90,61,2.4),d,e)
    out=ROOT/"figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out/"Fig2_PlanB_v9.pdf")
    fig.savefig(out/"Fig2_PlanB_v9.svg")
    fig.savefig(out/"Fig2_PlanB_v9.png",dpi=600)
    plt.close(fig)


if __name__=="__main__":
    main()

