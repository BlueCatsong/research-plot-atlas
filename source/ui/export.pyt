"""折线工作台 · 当前数据和样式已写入本文件。需要 numpy 与 matplotlib。
运行 python atlas_custom.py -o my_plot.pdf，或从其他脚本调用 make_figure()。
CSV 第一行为列名，第一列为严格递增的横坐标，其余每列为一路信号。
"""
import argparse
import io
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib.ticker import MaxNLocator

CONFIG = json.loads(@JSON@)
DATA = """@DATA@"""

@mpl.rc_context({"font.family":["DejaVu Sans"], "text.parse_math":False,
                 "axes.edgecolor":"black","text.color":"black","axes.titlecolor":"black",
                 "axes.labelcolor":"black","xtick.color":"black","ytick.color":"black",
                 "xtick.direction":"in","ytick.direction":"in","legend.labelcolor":"black",
                 "axes.grid":False,"axes.facecolor":"white","figure.constrained_layout.use":False,
                 "pdf.fonttype":42,"svg.fonttype":"none","axes.unicode_minus":False})
def make_figure(csv=None, config=None):
    cfg = config or CONFIG
    from matplotlib import font_manager
    installed={f.name for f in font_manager.fontManager.ttflist}
    fonts=[cfg.get('font','Arial'),'Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans']
    mpl.rcParams['font.family']=[n for n in dict.fromkeys(fonts) if n in installed]
    stream = io.StringIO(DATA) if csv is None else csv
    matrix = np.genfromtxt(stream, delimiter=',', invalid_raise=True, ndmin=2,
                           skip_header=int(csv is not None), encoding="utf-8-sig")
    if matrix.shape[0]<2 or matrix.shape[1] != len(cfg["series"])+1:
        raise ValueError("列数与配置不符，请保持相同的通道及顺序")
    x,y = matrix[:,0],matrix[:,1:]
    if not np.all(np.isfinite(x)) or np.any(np.diff(x)<=0):
        raise ValueError("横坐标须为严格递增的有限数值")
    if np.isinf(y).any() or not np.isfinite(y).any(axis=0).all():
        raise ValueError("每个信号至少要有一个有效数值，不能有无穷值")
    fig = plt.figure(figsize=(9.45,6.14),facecolor="white")
    ax = fig.add_axes([.108,.13,.845,.72])
    visible = [i for i,item in enumerate(cfg["series"]) if item["show"]]
    if not visible:raise ValueError('请至少选择一个通道')
    ink="#000000"
    def lines(a,detail=False,span=None):
        for j in visible:
            st=cfg["series"][j];col=st["color"]
            style=dict(linestyle=st["ls"],linewidth=cfg["width"]*(.78 if detail else 1),
                       color=col,label=st["name"])
            if st["marker"]!="none" and cfg["marks"]>0:
                target=np.where(np.isfinite(y[:,j]))[0]
                if span is not None:
                    target=target[(x[target]>=span[0]) & (x[target]<=span[1])]
                step=max(1,round(len(target)/cfg["marks"]))
                mark=target[int(step*((j*.381966)%1))::step]
                style.update(marker=st["marker"],markevery=mark.tolist(),markersize=cfg["size"]*(.75 if detail else 1),
                             markerfacecolor=col if st["fill"] else "white",markeredgewidth=1.05)
            a.plot(x,y[:,j],**style)
        for key in ("left","right","top","bottom"):
            sp=a.spines[key];sp.set_visible(True);sp.set_color(ink);sp.set_linewidth(.98);sp.set_zorder(11)
        if cfg["grid"]:a.grid(True,color="#DCDCDC",lw=.65)
        a.set_axisbelow(True)
        a.tick_params(which="both",labelsize=8 if detail else 10,colors=ink,direction="in")
    lines(ax)
    ax.set(xlabel=cfg["xlabel"],ylabel=cfg["ylabel"],xlim=(x[0],x[-1]))
    lo,hi=np.nanmin(y[:,visible]),np.nanmax(y[:,visible]);dy=max(hi-lo,abs(hi)*.001,1e-8)
    zones=cfg["zones"]
    upper=(1.55 if len(cfg['notes'])>6 else 1.20) if zones else .25
    ax.set_ylim(lo-.1*dy,hi+dy*upper)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.018),frameon=False,ncol=min(6,len(visible)),fontsize=8.7,columnspacing=1.30,handletextpad=.45)
    if cfg["title"]:fig.suptitle(cfg["title"],fontsize=14,weight="bold",color=ink,y=.998)
    for k,(l,r) in enumerate(zones):
        if len(zones)==1:pos=[.357,.578,.451,.225]
        else:pos=[.158+k*.407,.578,.334,.225]
        part=y[(x>=l)&(x<=r)][:,visible]
        if not part.size or not np.isfinite(part).any():continue
        a=fig.add_axes(pos,facecolor="white")
        lines(a,True,(l,r));u,v=np.nanmin(part),np.nanmax(part)
        pad=max((v-u)*.14,.012*dy)
        a.set(xlim=(l,r),ylim=(u-pad,v+pad));a.xaxis.set_major_locator(MaxNLocator(3));a.yaxis.set_major_locator(MaxNLocator(3))
        c=cfg["series"][visible[min(k,len(visible)-1)]]["color"]
        ax.add_patch(Rectangle((l,u-pad),r-l,v-u+2*pad,fc='none',ec=c,lw=1.12,ls='--'))
        for edge,xx in enumerate([l,r]):
            link=ConnectionPatch((xx,v+pad),(edge,-.13),"data","axes fraction",axesA=ax,axesB=a,color=c,lw=.78,ls="--",alpha=.59)
            link.set_in_layout(False);fig.add_artist(link)
        a.text(.035,.93,"AB"[k],va="top",transform=a.transAxes,weight="bold",fontsize=9,bbox=dict(fc='white',ec='none',pad=1))
    for note in cfg["notes"]:
        j=note["j"];idx=note["i"]
        if j not in visible or idx>=len(x) or not np.isfinite(y[idx,j]):continue
        col=cfg['series'][j]['color'];pos=(x[idx],y[idx,j])
        ax.scatter(*pos,s=51,ec="white",color=col,zorder=7)
        # Put leaders behind all labels. Offsets are defined in preview coordinates.
        offset=(note['dx']*.6804,note['dy']*.6802)
        ax.annotate("",pos,xytext=offset,textcoords="offset points",zorder=5,
                    arrowprops=dict(arrowstyle="-",lw=1,color=col))
        ax.annotate(note["text"],pos,xytext=offset,textcoords="offset points",
                    ha="center",va="center",color=ink,fontsize=9.55,weight="bold",zorder=10,
                    bbox=dict(fc="white",ec="none",alpha=.98,pad=1.45))
    return fig

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('-o','--output',default='atlas_custom.pdf')
    p.add_argument('--data',help="CSV path")
    p.add_argument('--dpi',type=int,default=450)
    p.add_argument('--show',action='store_true')
    args=p.parse_args()
    f=make_figure(args.data)
    dest=Path(args.output)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context({"pdf.fonttype":42,"svg.fonttype":"none"}):
        f.savefig(dest,dpi=args.dpi,bbox_inches='tight',pad_inches=.14)
    if args.show:plt.show()
    plt.close(f)
