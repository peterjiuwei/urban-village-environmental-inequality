"""Figure 3 and Figure 4 statistics from the immutable 2020 GHS-POP master."""
from pathlib import Path
import os
import hashlib
import warnings
import numpy as np
import pandas as pd

OUT = Path(os.environ['STUDY_ROOT'])/'Outputs/图3昼夜温差与图4白天绿热_2020'
ROOT = Path(os.environ['STUDY_ROOT'])
FORMAL = ROOT / "Outputs/GHSPOP_正式分析更新"
MASTER = FORMAL / "01_新版分析总表.csv"
PLOTS = FORMAL / "03_绘图数据"
META = FORMAL / "02_统计结果/Result2_city_population_weighted_greenness.csv"
NOT_INCLUDED = ["Inner Mong", "Inner Mongolia", "Qinghai", "Tibet", "Xizang"]
TIERS = ["Tier 1", "New Tier 1", "Tier 2", "Tier 3", "Tier 4", "Tier 5"]
REGIONS = ["East", "Central", "West", "Northeast"]
KINDS = ["UV", "RQ"]
TEMPS = ["LST_day", "LST_night"]
SEED = 42
N_CITY_DRAW = 5000
N_UNIT_DRAW = 1500

def save(name, data):
    pd.DataFrame(data).to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")

def intervals(draws):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        return np.nanquantile(draws, [.025, .975], axis=0)

def bootstrap_city_count(size):
    rng = np.random.default_rng(SEED)
    return rng.multinomial(size, np.ones(size) / size, size=N_CITY_DRAW).astype(float)

def ratio(n, d):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0, n / d, np.nan)

def stat_sample(frame, metric, common):
    required = TEMPS if common else [metric]
    return frame.loc[frame[required].notna().all(axis=1)].copy()

def components(f, metric, levels=("city_uid",)):
    f = f.assign(wt=f.pop_sum * f[metric])
    a = f.groupby(list(levels) + ["type"], observed=True).agg(
        count=(metric, "size"), total=("pop_sum", "sum"), numerator=("wt", "sum"),
        plain=(metric, "sum"), positive=("pop_sum", lambda w: int(w.gt(0).sum())))
    a = a.unstack().dropna(subset=[("count", "UV"), ("count", "RQ")])
    a.columns = [f"{typ}_{field}" for field, typ in a.columns]
    for t in KINDS:
        a[t + "_mean"] = ratio(a[t + "_numerator"], a[t + "_total"])
        a[t + "_plain_mean"] = a[t + "_plain"] / a[t + "_count"]
    a["delta"] = a.UV_mean - a.RQ_mean
    a["delta_plain"] = a.UV_plain_mean - a.RQ_plain_mean
    return a.reset_index()

def nationwide(c, mode):
    c = c.dropna(subset=["delta"]) if mode != "unit_equal" else c
    if c.empty:
        return dict(n_city=0, UV_n=0, RQ_n=0, UV_pop=0, RQ_pop=0,
                    UV_mean=np.nan, RQ_mean=np.nan, delta=np.nan, lower=np.nan, upper=np.nan)
    h = {}
    for t in KINDS:
        h[t+"_n"] = int(c[t+("_count" if mode=="unit_equal" else "_positive")].sum())
        h[t+"_pop"] = c[t+"_total"].sum()
    if mode == "unit_equal":
        numer = c[["UV_plain","RQ_plain"]].to_numpy()
        denom = c[["UV_count","RQ_count"]].to_numpy()
    else:
        weight = c.UV_total.to_numpy() if mode == "UV_population" else np.ones(len(c))
        numer = c[["UV_mean","RQ_mean"]].to_numpy() * weight[:, None]
        denom = np.repeat(weight[:, None], 2, axis=1)
    point = numer.sum(0) / denom.sum(0)
    if len(c) > 1:
        draw = bootstrap_city_count(len(c))
        samples = ratio(draw @ numer, draw @ denom)
        lo, hi = intervals(samples[:,0] - samples[:,1])
    else:
        lo = hi = np.nan
    return dict(n_city=len(c), **h, UV_mean=point[0], RQ_mean=point[1], delta=point[0]-point[1],
                lower=lo, upper=hi, n_city_positive=int((c["delta_plain" if mode=="unit_equal" else "delta"] > 0).sum()))

def city_limits(groups, field, weighted):
    """Within-city conditional interval from independent resampling of units by type."""
    rng = np.random.default_rng(SEED)
    est = []
    for part in groups:
        if weighted:
            part = part[part.pop_sum.gt(0)]
        x = part[field].to_numpy(); w = part.pop_sum.to_numpy()
        if len(part) == 0:
            return np.nan, np.nan
        res = []
        for start in range(0, N_UNIT_DRAW, 50):
            draw = rng.integers(len(x), size=(min(50,N_UNIT_DRAW-start),len(x)))
            v = x[draw]
            if weighted:
                z = w[draw]
                res.extend((v*z).sum(1)/z.sum(1))
            else:
                res.extend(v.mean(1))
        est.append(np.array(res))
    return intervals(est[0]-est[1])

def matrix(df, row, cols, value, order):
    return df.pivot_table(index=row, columns=cols, values=value, aggfunc="sum", fill_value=0).reindex(columns=order,fill_value=0)

def bootstrap_rates(c, keys):
    """Population-ratio estimates with common city draws for all categories and types."""
    identifiers = [(t,k) for t in KINDS for k in keys]
    num = matrix(c, "city_uid", ["type","event"], "event_pop", identifiers)
    den_city = c.drop_duplicates(["city_uid","type"])
    den = matrix(den_city,"city_uid","type","pop",KINDS).reindex(num.index,fill_value=0)
    h = bootstrap_city_count(len(num))
    values = 100*ratio(h @ num.to_numpy(), (h @ den.to_numpy()).repeat(len(keys),axis=1))
    limits = intervals(values) if len(num)>1 else np.full((2,len(identifiers)),np.nan)
    agg = c.groupby(["type","event"]).agg(
        n_city=("city_uid","nunique"), units=("units","sum"), pop=("pop","sum"),
        event_units=("event_units","sum"), event_pop=("event_pop","sum")).reindex(identifiers)
    result = agg.assign(share=100*ratio(agg.event_pop,agg["pop"]),lower=limits[0],upper=limits[1]).reset_index()
    diffs = values[:,:len(keys)]-values[:,len(keys):]
    diff_limits = intervals(diffs) if len(num)>1 else np.full((2,len(keys)),np.nan)
    u,v = (result[result.type==t].set_index("event")["share"].reindex(keys).to_numpy() for t in KINDS)
    risk_limits=intervals(ratio(values[:,:len(keys)],values[:,len(keys):])) if len(num)>1 else np.full((2,len(keys)),np.nan)
    gap = pd.DataFrame(dict(event=keys,gap=u-v,gap_lower=diff_limits[0],gap_upper=diff_limits[1],
                            risk_ratio=ratio(u,v),risk_lower=risk_limits[0],risk_upper=risk_limits[1]))
    return result.merge(gap,on="event")

def add_rank(f, field, target):
    f[target] = np.nan
    for _, rows in f.groupby("city_uid", sort=False):
        ref = np.sort(rows.loc[rows.type.eq("RQ"),field].dropna().to_numpy())
        if len(ref):
            ok = rows[field].notna()
            f.loc[rows.index[ok],target] = 100*np.searchsorted(ref,rows.loc[ok,field],side="right")/len(ref)
    return f

def event_by_city(f, masks):
    base = f.groupby(["city_uid","type"]).agg(units=("unit_uid","size"),pop=("pop_sum","sum"))
    res = []
    for event, mask in masks.items():
        exp = f.loc[mask].groupby(["city_uid","type"]).agg(event_units=("unit_uid","size"),event_pop=("pop_sum","sum"))
        res.append(base.join(exp).fillna(0).reset_index().assign(event=event))
    return pd.concat(res,ignore_index=True)

def relative_temperature(data, metric, common):
    f = stat_sample(data,metric,common)
    q = f[f.type.eq("RQ")].groupby("city_uid")[metric].quantile([.5,.75]).unstack()
    f = add_rank(f,metric,"rank")
    f = f.loc[f["rank"].notna() & f.pop_sum.gt(0)].join(q.rename(columns={.5:"q50",.75:"q75"}),on="city_uid")
    f["event50"] = f[metric] > f.q50
    f["event75"] = f[metric] > f.q75
    return f

def distance_interaction(f):
    from scipy.stats import chi2
    a = f[f.tier.isin(TIERS)].sort_values(["city_uid","bin"])
    x0 = a.bin.to_numpy()
    ds = [x0==i for i in range(1,10)]
    ts = [a.tier.eq(t).to_numpy() for t in TIERS[1:]]
    x = np.column_stack([np.ones(len(a)),*ds,*ts,*[i*j for i in ds for j in ts]]).astype(float)
    beta = np.linalg.lstsq(x,a.delta.to_numpy(),rcond=None)[0]
    score = pd.DataFrame(x*(a.delta.to_numpy()-x@beta)[:,None]).groupby(a.city_uid.to_numpy()).sum().to_numpy()
    inv = np.linalg.pinv(x.T@x)
    rank = int(np.linalg.matrix_rank(x))
    g = a.city_uid.nunique()
    v = (g/(g-1))*((len(a)-1)/(len(a)-rank))*inv@(score.T@score)@inv
    sub = v[-45:,-45:]; b = beta[-45:]; df = np.linalg.matrix_rank(sub)
    st = b @ np.linalg.pinv(sub) @ b
    return dict(n_city=g,n_city_bins=len(a),df=df,chi_square=st,p=chi2.sf(st,df))

def fig3(d, attrs):
    national=[]; detail=[]; groups=[]; dist_detail=[]; cdfs=[]; warm=[]; interactions=[]
    r = d[d.distance_valid.eq(1)&d.rel_dist_p95.ge(0)&d.rel_dist_p95.lt(1)&~np.isclose(d.rel_dist_p95,1,atol=1e-12,rtol=0)].copy()
    r["bin"] = np.floor(r.rel_dist_p95*10).astype(int)
    base_bin = r.groupby(["city_uid","bin","type"]).size().unstack(fill_value=0).reindex(columns=KINDS,fill_value=0)
    eligible = base_bin[(base_bin>=5).all(axis=1)].index
    for common in (False,True):
        for metric in TEMPS:
            keys = dict(sample="day_night_common" if common else "metric_valid", metric=metric)
            s = stat_sample(d,metric,common)
            c = components(s,metric).merge(attrs,on="city_uid",how="left",validate="one_to_one")
            source = {city:group for city,group in s.groupby("city_uid")}
            cis=[]
            for city in c.city_uid:
                part=source[city]
                pair=[part[part.type.eq(t)] for t in KINDS]
                cis.append([*city_limits(pair,metric,False),*city_limits(pair,metric,True)])
            c[["plain_ci_lo","plain_ci_hi","pop_ci_lo","pop_ci_hi"]]=pd.DataFrame(cis,index=c.index)
            detail.append(c.assign(**keys))
            cells=components(stat_sample(r,metric,common),metric,("city_uid","bin"))
            ok=pd.MultiIndex.from_frame(cells[["city_uid","bin"]]).isin(eligible)
            cells=cells.loc[ok & cells.delta.notna()].merge(attrs,on="city_uid",how="left")
            dist_detail.append(cells.assign(**keys))
            rel=relative_temperature(d,metric,common).merge(attrs[["city_uid","tier"]],on="city_uid",how="left",validate="many_to_one")
            for excluded in (False,True):
                tag=dict(**keys,scope="exclude_three" if excluded else "full")
                co=c[~c.excluded] if excluded else c
                for method in ["unit_equal","UV_population","city_equal"]:
                    national.append(dict(**tag,method=method,**nationwide(co,method)))
                typed=co[co.tier.isin(TIERS)&co.UV_count.ge(5)&co.RQ_count.ge(5)]
                cc=cells[~cells.excluded] if excluded else cells
                specifications=[
                    ("tier",typed,["tier"],[(v,) for v in TIERS]),
                    ("region",typed,["region"],[(v,) for v in REGIONS]),
                    ("region_tier",typed,["region","tier"],[(v,t) for v in REGIONS for t in TIERS]),
                    ("distance",cc,["bin"],[(v,) for v in range(10)]),
                    ("distance_tier",cc,["bin","dist_tier"],[(v,t) for v in range(10) for t in TIERS])]
                for label,frame,by,levels in specifications:
                    for level in levels:
                        keep=np.logical_and.reduce([frame[col].eq(v).fillna(False) for col,v in zip(by,level)])
                        groups.append(dict(**tag,panel=label,**dict(zip(by,level)),**nationwide(frame[keep],"city_equal")))
                interactions.append(dict(**tag,**distance_interaction(cc.drop(columns="tier").rename(columns={"dist_tier":"tier"}))))
                v=rel[~rel.excluded] if excluded else rel
                both=v.groupby("city_uid")["type"].nunique()
                for cohort, v0 in [("type_specific",v),("common_cities",v[v.city_uid.isin(both[both.eq(2)].index)])]:
                    threshold={p:v0["rank"].le(p) for p in range(1,100)}
                    cdfs.append(bootstrap_rates(event_by_city(v0,threshold),list(threshold)).assign(**tag,cohort=cohort))
                    for tier in ["National"]+TIERS:
                        u=v0 if tier=="National" else v0[v0.tier.eq(tier)]
                        masks={"above_RQ_median":u.event50,"above_RQ_Q75":u.event75}
                        warm.append(bootstrap_rates(event_by_city(u,masks),list(masks)).assign(**tag,tier=tier,cohort=cohort))
    both=d.dropna(subset=TEMPS).copy()
    both["day_minus_night"]=both.LST_day-both.LST_night
    paired=components(both,"day_minus_night").merge(attrs,on="city_uid",validate="one_to_one")
    for scope,c in [("full",paired),("exclude_three",paired[~paired.excluded])]:
        for method in ["unit_equal","UV_population","city_equal"]:
            national.append(dict(sample="day_night_common",metric="day_minus_night",scope=scope,method=method,**nationwide(c,method)))
    for name, data in [("fig3_national",national),("fig3_city",pd.concat(detail)),
                       ("fig3_spatial",groups),("fig3_city_distance",pd.concat(dist_detail)),
                       ("fig3_interaction",interactions),("fig3_temperature_cdf",pd.concat(cdfs)),
                       ("fig3_high_temperature_population",pd.concat(warm))]:
        save(name,data)

def joint_masks(f):
    g=f.green_pct; h=f.heat_pct
    return {
        "low_green_high_heat":g.lt(50)&h.ge(50),
        "high_green_high_heat":g.ge(50)&h.ge(50),
        "low_green_low_heat":g.lt(50)&h.lt(50),
        "high_green_low_heat":g.ge(50)&h.lt(50),
        "severe_ge75":g.lt(25)&h.ge(75),
        "severe_gt75":g.lt(25)&h.gt(75),
    }

def joint_sample(data, field, common):
    f=data.copy()
    if common:
        f=f[f[["LST_day","LST"]].notna().all(axis=1)].copy()
    f=add_rank(add_rank(f,"kNDVI","green_pct"),field,"heat_pct")
    return f[f.pop_sum.gt(0)&f.green_pct.notna()&f.heat_pct.notna()].copy()

def grid(f):
    x=np.minimum((f.green_pct//4).astype(int),24)
    y=np.minimum((f.heat_pct//4).astype(int),24)
    z=f.assign(bin_index=x*25+y).groupby(["city_uid","type","bin_index"]).agg(
        event_pop=("pop_sum","sum"),event_units=("unit_uid","size")).reset_index()
    den=f.groupby(["city_uid","type"]).agg(pop=("pop_sum","sum"),units=("unit_uid","size")).reset_index()
    ids=sorted(f.city_uid.unique())
    h=bootstrap_city_count(len(ids))
    res=[]
    for t in KINDS:
        a=z[z.type.eq(t)]
        num=matrix(a,"city_uid","bin_index","event_pop",range(625)).reindex(ids,fill_value=0)
        q=den[den.type.eq(t)].set_index("city_uid")
        v=q["pop"].reindex(ids,fill_value=0).to_numpy()
        vals=100*ratio(h@num.to_numpy(),(h@v)[:,None])
        lo,hi=intervals(vals)
        w=num.sum().to_numpy()
        n=a.groupby("bin_index").event_units.sum().reindex(range(625),fill_value=0).to_numpy()
        for i in range(625):
            x0,y0=4*(i//25),4*(i%25)
            res.append(dict(type=t,x_bin=x0//4+1,y_bin=y0//4+1,green_min=x0,green_max=x0+4,
                            heat_min=y0,heat_max=y0+4,green_mid=x0+2,heat_mid=y0+2,
                            n_city=len(q),units=q.units.sum(),pop=v.sum(),event_units=n[i],event_pop=w[i],
                            share=100*w[i]/v.sum(),lower=lo[i],upper=hi[i]))
    return pd.DataFrame(res)

def mapping_frame(data):
    import sys
    sys.path.insert(0,str(ROOT))
    import make_taiwan_city_compound_exposure as tw
    tw.ANALYSIS_CSV=MASTER
    centers=pd.read_csv(PLOTS/"Result4_Figure4c_ExtendedFigure5b_city_quadrants.csv")
    assigned,unmatched=tw.assign_units_to_taiwan_cities(tw.read_taiwan_units(),tw.read_taiwan_boundaries())
    assert assigned.unit_uid.is_unique
    link=assigned[["unit_uid","city_uid"]].set_index("unit_uid").city_uid
    tai=data.loc[data.city_uid.str.startswith("Taiwan_")].copy()
    tai["city_uid"]=tai.unit_uid.map(link)
    assert int(tai.city_uid.isna().sum())==unmatched
    return pd.concat([data.loc[~data.city_uid.str.startswith("Taiwan_")],tai.dropna(subset=["city_uid"])]),centers

def city_joint_intervals(f, counts):
    """Conditional polygon intervals for a given city and fixed RQ thresholds."""
    rng=np.random.default_rng(SEED)
    res=[]
    events=list(joint_masks(f))
    city_draws = {}
    for (city,t),g in f.groupby(["city_uid","type"]):
        w=g.pop_sum.to_numpy()
        masks=np.column_stack([m.to_numpy() for m in joint_masks(g).values()])
        draws=[]
        for i in range(0,N_UNIT_DRAW,50):
            take=rng.integers(len(g),size=(min(50,N_UNIT_DRAW-i),len(g)))
            z=w[take]
            weighted=z[:,:,None]*masks[take]
            draws.append(100*weighted.sum(1)/z.sum(1)[:,None])
        values=np.concatenate(draws)
        city_draws.setdefault(city,{})[t]=values
        lo,hi=intervals(values)
        res.extend(dict(city_uid=city,type=t,event=e,lower=l,upper=h) for e,l,h in zip(events,lo,hi))
    contrast=[]
    for city, values in city_draws.items():
        if set(values)==set(KINDS):
            lo,hi=intervals(values["UV"]-values["RQ"])
            rl,rh=intervals(ratio(values["UV"],values["RQ"]))
            contrast.extend(dict(city_uid=city,event=e,gap_lower=l,gap_upper=h,risk_lower=a,risk_upper=b)
                            for e,l,h,a,b in zip(events,lo,hi,rl,rh))
    return (counts.merge(pd.DataFrame(res),on=["city_uid","type","event"],validate="one_to_one")
            .merge(pd.DataFrame(contrast),on=["city_uid","event"],how="left",validate="many_to_one"))

def present_cohort(f):
    q=f.groupby(["city_uid","type"]).size().unstack(fill_value=0).reindex(columns=KINDS,fill_value=0)
    return q.assign(included_common_city=q.gt(0).all(axis=1)).reset_index()

def fig4(d):
    d=d[d.city_uid.notna()].copy()
    map_data, centers=mapping_frame(d)
    native=pd.read_csv(PLOTS/"Result4_Figure4a_quadrant_summary.csv")
    event_labels=dict(zip(joint_masks(pd.DataFrame({"green_pct":[],"heat_pct":[]})),
        ["Low green / High heat","High green / High heat","Low green / Low heat",
         "High green / Low heat","Severe compound burden","Severe compound burden"]))
    result=[]; tier=[]; cohort=[]; binned=[]; maps=[]; source=[]; nat_city=[]
    for common in (False,True):
        frames={}
        for heat,label in [("LST_day","day"),("LST","composite")]:
            tag=dict(sample="common_day_composite" if common else "metric_valid",heat=label)
            f=joint_sample(d,heat,common)
            frames[label]=f
            counts=event_by_city(f,joint_masks(f))
            stats=bootstrap_rates(counts,list(event_labels)).assign(**tag)
            if not common and label=="composite":
                baseline=stats[~stats.event.eq("severe_ge75")].assign(zone=lambda x:x.event.map(event_labels))
                chk=baseline.merge(native,left_on=["type","zone"],right_on=["group","zone"],validate="one_to_one")
                assert len(chk)==10 and np.allclose(chk.share,chk.population_share_pct,atol=1e-8)
            result.append(stats); binned.append(grid(f).assign(**tag))
            nat_city.append(counts.assign(**tag))
            source.append(f[["unit_uid","city_uid","city_name_std","type","FID","province_std","City_Tier",
                "dist_bin","rel_dist_p95","pop_sum","kNDVI",heat,"green_pct","heat_pct"]].rename(columns={heat:"heat_C"}).assign(**tag))
            for t in TIERS:
                part=f[f.City_Tier.eq(t)]
                co=present_cohort(part)
                cohort.append(co.assign(**tag,tier=t))
                for mode, sub in [("group_specific",part),
                                  ("common_cities",part[part.city_uid.isin(co.loc[co.included_common_city,"city_uid"])])]:
                    if len(sub):
                        tier.append(bootstrap_rates(event_by_city(sub,joint_masks(sub)),list(event_labels)).assign(**tag,tier=t,cohort=mode))
            mf=joint_sample(map_data,heat,common)
            by=event_by_city(mf,joint_masks(mf))
            by["share"]=100*ratio(by.event_pop,by["pop"])
            by=city_joint_intervals(mf,by)
            center_columns=["city_uid","city_name_std","city_center_lon","city_center_lat","City_Tier","tier_order"]
            maps.append(centers[center_columns].merge(by,on="city_uid",how="left").assign(**tag))
        if common:
            a,b=frames["day"],frames["composite"]
            assert a.unit_uid.equals(b.unit_uid) and np.allclose(a.green_pct,b.green_pct)
            n1=event_by_city(a,joint_masks(a));n2=event_by_city(b,joint_masks(b))
            paired=n1.merge(n2,on=["city_uid","type","event"],suffixes=("","_composite"),validate="one_to_one")
            assert np.allclose(paired["pop"],paired["pop_composite"])
            paired["event_pop"]=paired.event_pop-paired.event_pop_composite
            paired["event_units"]=paired.event_units-paired.event_units_composite
            changes=bootstrap_rates(paired,list(event_labels))
            save("fig4_common_paired_change",changes.drop(columns=["risk_ratio","risk_lower","risk_upper"]))
    mr=pd.concat(maps,ignore_index=True)
    mr["has_both_uv_and_rq"]=mr.groupby(["sample","heat","city_uid"])["type"].transform("nunique").eq(2)
    quad=["low_green_high_heat","high_green_high_heat","low_green_low_heat","high_green_low_heat"]
    uv=mr[mr.type.eq("UV") & mr.event.isin(quad)]
    dom=uv.loc[uv.groupby(["sample","heat","city_uid"]).share.idxmax(),["sample","heat","city_uid","event","share"]]
    dom=dom.rename(columns={"event":"dominant_quadrant","share":"dominant_quadrant_share"})
    mr=mr.merge(dom,on=["sample","heat","city_uid"],how="left",validate="many_to_one")
    events=["low_green_high_heat","severe_ge75"]
    tmp=mr[mr.event.isin(events)].pivot(index=["sample","heat","city_uid","event"],columns="type",values="share")
    tmp["gap"]=tmp.UV-tmp.RQ
    tmp["risk_ratio"]=ratio(tmp.UV,tmp.RQ)
    mr=mr.merge(tmp[["gap","risk_ratio"]].reset_index(),on=["sample","heat","city_uid","event"],how="left")
    for name,x in [("fig4_quadrants_compound",result),("fig4_grid_25x25",binned),("fig4_unit_percentiles",source),
                   ("fig4_tier_compound",tier),("fig4_tier_city_cohort",cohort),("fig4_city_quadrants", [mr]),
                   ("fig4_city_population_inputs",nat_city)]:
        save(name,pd.concat(x,ignore_index=True))

def main():
    import sys
    choice=sys.argv[1] if len(sys.argv)>1 else "all"
    assert choice in ("all","fig3","fig4")
    checksum=hashlib.sha256(MASTER.read_bytes()).hexdigest()
    f=pd.read_csv(MASTER)
    assert f.unit_uid.is_unique and f.pop_sum.ge(0).all()
    for metric in TEMPS+["LST","kNDVI"]:
        f[metric]=f[metric].replace([np.inf,-np.inf],np.nan)
    a=pd.read_csv(META,usecols=["city_uid","City_Tier","p_region4_display","city_name_std","province_std"])
    a=a.rename(columns={"City_Tier":"tier","p_region4_display":"region"})
    assert a.city_uid.is_unique
    dx=pd.read_csv(PLOTS/"Result2_Figure2e_city_bin.csv",usecols=["city_uid","city_tier"]).drop_duplicates()
    a=a.merge(dx.rename(columns={"city_tier":"dist_tier"}),on="city_uid",how="left",validate="one_to_one")
    a["dist_tier"]=a.dist_tier.fillna(a.tier)
    province=f.dropna(subset=["city_uid"]).groupby("city_uid").p_name1.first()
    a["excluded"]=a.city_uid.map(province).isin(NOT_INCLUDED)
    d=f[f.city_uid.notna()].assign(excluded=lambda x:x.p_name1.isin(NOT_INCLUDED))
    assert d.city_uid.isin(a.city_uid).all()
    if choice in ("all","fig3"): fig3(d,a)
    if choice in ("all","fig4"): fig4(f)
    assert checksum==hashlib.sha256(MASTER.read_bytes()).hexdigest()
    save("input_checksums_"+choice,[dict(path=p.relative_to(ROOT),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [MASTER,META,PLOTS/"Result2_Figure2e_city_bin.csv",PLOTS/"Result4_Figure4a_quadrant_summary.csv"]])

if __name__=="__main__":
    main()




