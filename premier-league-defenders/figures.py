"""Render the static charts using the saved CSVs. No online data or fonts."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
lookup = json.loads((ROOT/"data"/"labels.json").read_text())
targets, features = lookup["targets"], lookup["features"]
labels = dict(zip(features,lookup["labels"]))
names = dict(zip(targets,lookup["names"]))
ink, muted, accent, blue = "#102d43", "#4a6374", "#077261", "#2a5696"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.unicode_minus":True,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False})


def read(name):
    with (ROOT/"results"/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def export(fig,name):
    fig.savefig(FIG/(name+".png"),facecolor="white",dpi=135,metadata={"Software":"Matplotlib"})
    plt.close(fig)


shapes = {}
for r in read("shapes.csv"):
    key = r["model"],r["target"],r["feature"]
    shapes.setdefault(key,[]).append([float(r[c]) for c in ("left","right","effect","p025","p975","rows")])


def nice(x):
    if abs(x)<1e-8:
        return "0"
    return (f"{x:.2f}" if abs(x)<1 else f"{x:.1f}").rstrip("0").rstrip(".").replace("-","−")


def draw_curve(ax,model,target,feature,title,color,large=False):
    a,b,e,low,high,n = np.array(shapes[model,target,feature]).T
    x=np.r_[a,b[-1]]
    lim=1.09*max(np.abs(low).max(),np.abs(high).max(),np.abs(e).max())
    ax.set_ylim(-lim*1.27,lim)
    ax.set_xlim(x[0],x[-1])
    # The short strip shows observations per bin. No density interpretation.
    ax.bar(a,.20*lim*n/max(n),width=b-a,bottom=-1.26*lim,align="edge",
           color="#c7d2d8",linewidth=.55,edgecolor="white",zorder=0)
    ax.axhline(0,color="#899daa",lw=.9,ls=(0,(3,3)),zorder=2)
    ax.fill_between(x,np.r_[low,low[-1]],np.r_[high,high[-1]],step="post",
                    color=color,alpha=.15,linewidth=0)
    ax.stairs(e,x,baseline=None,color=color,lw=2.05,zorder=4)
    ax.set_title(title,fontsize=13.6 if large else 12.5,weight="bold",loc="left",pad=10,color=ink)
    integer = feature in ["age","height","weight","year","seasons","starts","minutes",
                         "past_minutes","past_air_n","past_ground_n"]
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4,integer=integer,min_n_ticks=2))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v/1000:g}k" if abs(v)>=5000 else f"{v:g}"))
    steps = np.array([1,1.5,2,2.5,3,4,5,6,8,10])*10**np.floor(np.log10(lim))
    mark=steps[steps<=lim][-1] if any(steps<=lim) else lim*.8
    ax.set_yticks([-mark,0,mark],labels=[nice(-mark),"0",nice(mark)])
    ax.tick_params(axis="both",pad=5,labelsize=10 if large else 9.2,colors=muted,length=0)
    ax.set_facecolor("#f7fafb")


def atlas(model,target):
    color=accent if model=="EBM" else blue
    unit="percentage points" if target in targets[:2] else "actions per 90 minutes"
    fig,axes=plt.subplots(6,4,figsize=(16,19.6))
    fig.subplots_adjust(left=.066,right=.974,top=.883,bottom=.064,wspace=.295,hspace=.69)
    fig.text(.044,.965,f"DEFENDER NOTES     /     {model.upper()}     /     FORECAST FOR 2025–26",
             color=color,fontsize=12,weight="bold")
    fig.text(.044,.929,names[target]+"   ·   24 feature curves",color=ink,fontsize=27,weight="bold")
    fig.text(.044,.904,f"Y shows the model adjustment in {unit}.  Each panel has its own scale.  The dashed line is zero.",
             color=muted,fontsize=13)
    for i,(ax,feature) in enumerate(zip(axes.flat,features)):
        draw_curve(ax,model,target,feature,f"{i+1:02}   {labels[feature]}",color)
    fig.text(.044,.025,"Line = fitted contribution     /     Shading = middle 95% of 1,000 player refits at each bin     /     Grey bars = training rows per bin",
             fontsize=12,color=muted)
    fig.text(.044,.010,"659 player-seasons from 246 defenders.  The bands show model stability.  They do not establish a causal effect or joint coverage.",
             color=muted,fontsize=11)
    export(fig,("ebm_" if model=="EBM" else "averaged_")+target)


def examples():
    fig,axes=plt.subplots(2,3,figsize=(14.5,7.85))
    fig.subplots_adjust(left=.063,right=.977,top=.74,bottom=.165,wspace=.26,hspace=.76)
    fig.text(.035,.928,"What changes a defender’s forecast?",fontsize=25,color=ink,weight="bold")
    fig.text(.035,.866,"Read across for the feature, then up for its contribution. Each chart uses a different scale.",fontsize=13,color=muted)
    pairs=[("air","air_hist","Air win rate (%) → air wins, pp"),
           ("ground","ground_hist","Ground win rate (%) → ground wins, pp"),
           ("air","height","Height (cm) → air wins, pp"),
           ("interceptions","possession","Possession (%) → interceptions / 90"),
           ("tackles","tackles_hist","Tackles won / 90 → tackles won / 90"),
           ("clearances","clearances_rate","Clearances / 90 → clearances / 90")]
    for i,(ax,(t,f,title)) in enumerate(zip(axes.flat,pairs)):
        draw_curve(ax,"EBM",t,f,title,accent if i<3 else blue,True)
    fig.text(.035,.065,"Lines show EBM contributions. Shading covers the middle 95% of 1,000 player refits. Grey bars show the number of rows per bin.",color=muted,fontsize=11.5)
    fig.text(.035,.026,"History through the input season applies to both win rates and tackles. Clearances use the input season alone.  pp = percentage points.",color=muted,fontsize=10.3)
    export(fig,"examples")


def map_groups():
    scores={r["target"]:float(r["mae"]) for r in read("scores.csv") if r["model"]=="EBM" and r["min_minutes"]=="900" and r["year"]=="all"}
    entries={(r["name"],r["target"]):r for r in read("broad_ranges.csv") if r["kind"]=="group"}
    groups=lookup["groups"]
    cells=np.array([[100*float(entries[g,t]["gain"])/scores[t] for t in targets] for g in groups])
    fig,ax=plt.subplots(figsize=(12.6,7.9))
    fig.subplots_adjust(top=.748,bottom=.128,left=.232,right=.965)
    fig.text(.038,.919,"What did the model miss when it lost a clue?",color=ink,fontsize=22,weight="bold")
    fig.text(.038,.866,"Change in average error after removing one group and retraining, relative to the full EBM.",fontsize=12.3,color=muted)
    fig.text(.038,.826,"Green means that removing the group hurt. Orange means that removing it helped.",fontsize=11.6,color=muted)
    cmap=LinearSegmentedColormap.from_list("football",["#f1b389","#f9f9f5","#a4dccc","#006451"])
    ax.imshow(cells,aspect="auto",cmap=cmap,norm=TwoSlopeNorm(vcenter=0,vmin=-4,vmax=14),interpolation="nearest")
    ax.set_xticks(range(5),labels=["Air win %","Ground win %","Interceptions","Tackles won","Clearances"])
    ax.set_yticks(range(len(groups)),labels=groups)
    ax.xaxis.tick_top()
    ax.tick_params(axis="both",length=0,pad=10,labelsize=12,colors=ink)
    for i in range(len(groups)):
        for j in range(5):
            row=entries[groups[i],targets[j]]
            flag=float(row["broad_low"])>0 or float(row["broad_high"])<0
            v=cells[i,j]
            value=(f"{v:+.1f}%" if abs(v)>=.05 else "0.0%").replace("-","−")
            ax.text(j,i,value+(" *" if flag else ""),color="white" if v>10.8 else ink,
                    fontsize=12.3,weight="bold" if flag else "normal",ha="center",va="center")
    for y in np.arange(.5,len(groups)-1): ax.axhline(y,lw=2.5,color="white")
    for x in np.arange(.5,4): ax.axvline(x,lw=2.5,color="white")
    fig.text(.038,.068,"* The wider player-bootstrap range across 45 checks excludes zero. This is an exploratory screen.",color=muted,fontsize=11)
    fig.text(.038,.03,"Context includes club possession, passes per 90 and season. All five tests use the same 352 player-seasons.",color=muted,fontsize=11)
    export(fig,"clues")


if __name__=="__main__":
    examples()
    map_groups()
    for model in ("EBM","iEBM-style"):
        for target in targets:
            atlas(model,target)
