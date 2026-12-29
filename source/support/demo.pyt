"""@CN@  /  @EN@   ·   @KEY@
@USE@
所有数据为合成样本。这里只依赖 NumPy、SciPy、Matplotlib。
直接运行默认示例，或用 python atlas_@KEY@.py --case 2 --palette balance -o myplot.pdf
替换数据可传 source="my.csv"（含列名）或二维数组。脚本末尾保留全部原始演示数据。
@CASES@
参考入口  @URL@
"""
from pathlib import Path
import csv, io, argparse
import numpy as np
from scipy import stats, signal, cluster, ndimage
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Ellipse, Wedge, ConnectionPatch
from matplotlib.colors import LinearSegmentedColormap, to_rgb, Normalize
from matplotlib.ticker import MaxNLocator, FuncFormatter

# 改动下列参数即可定制线型、点标记和输出。不依赖图库目录。
DEFAULT_CASE = 1
DEFAULT_PALETTE = "auto"
# PRESETS contains exact swatches in screenshot order. CHANNELS stores line order and colour ramps.
PRESETS = @PALETTES@
CHANNELS = @CHANNELS@
CASES = @META@
KEY = '@KEY@'
OPTIONS = dict(width=1.75, size=5.4, marks=10, markers="os^Dv<>phX*+", styles=["-","--","-.",":","-","--",":","-.","-","--","-.",":"], fill=False, font="@FONT@", fontsize=11, ordered=False, zoom=None, zoom2=None, focus=1, threshold=None, grid=False, figsize=(@SIZE@), dpi=450)

def render(scenario=None, palette=None, source=None, **options):
    """Return an editable Figure. For CSV use numeric columns and a header."""
    s=DEFAULT_CASE if scenario is None else scenario
    if not 1<=s<=len(CASES): raise ValueError("Unknown case")
    meta=CASES[s-1]
    o={**OPTIONS, **options}
    if set(options)-set(OPTIONS): raise TypeError("Unknown options: "+str(set(options)-set(OPTIONS)))
    palette=palette if palette is not None else DEFAULT_PALETTE
    if isinstance(palette,str):
        if palette=="auto":palette=meta["palette"]
        if palette not in PRESETS: raise ValueError("Choose from "+", ".join(PRESETS))
        raw=PRESETS[palette]
        order,seq,ramp=CHANNELS[palette]
        colors=raw if o["ordered"] else [raw[i-1] for i in order]
    else:
        raw=colors=list(palette)
        if not colors:raise ValueError('Palette is empty')
        seq=['#ffffff',*colors]
        ramp=[colors[0],'#ffffff',colors[-1]] if len(colors)<3 else colors
    P=np.array([to_rgb(colors[i%len(colors)]) for i in range(64)])
    rawRGB=np.array([to_rgb(c) for c in raw])
    cm=LinearSegmentedColormap.from_list('atlas',seq)
    div=LinearSegmentedColormap.from_list('balance',ramp)
    if source is None or isinstance(source,(str,Path)):
        content=SAMPLES[s-1] if source is None else Path(source).read_text(encoding="utf-8-sig")
        h=next(csv.reader([content.splitlines()[0]]))
        D=np.genfromtxt(io.StringIO(content),delimiter=",",skip_header=1,dtype=float,ndmin=2)
    else:
        D=np.asarray(source,dtype=float)
        h=meta["h"]
    if D.ndim!=2 or D.shape[1]!=len(h) or not D.size:raise ValueError("The data shape does not match the header.")
    if not np.isfinite(D).all() and KEY not in ("async_lines","line_gaps","ribbon_forecast"):raise ValueError("Non-finite data")
    if np.isinf(D).any():raise ValueError("Infinite data")
    if o["marks"]<0 or o["width"]<=0 or o["size"]<=0 or not o["styles"]:raise ValueError("Invalid style")
    xl,yl=meta['x'],meta['y']
    ink="#000000";grey="#777777";grid="#DCDCDC"
    r=np.random.default_rng(731+s)
    rc={"font.family":font_family(o["font"]),"font.size":o["fontsize"],"text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,"axes.spines.top":True,"axes.spines.right":True,"axes.spines.left":True,"axes.spines.bottom":True,"axes.edgecolor":ink,"axes.linewidth":.95,"axes.titlecolor":ink,"xtick.direction":"in","ytick.direction":"in","xtick.major.width":.9,"ytick.major.width":.9,"xtick.minor.width":.7,"ytick.minor.width":.7,"axes.labelpad":6,"axes.grid":o["grid"],"axes.axisbelow":True,"axes.titlesize":o["fontsize"],"axes.titleweight":"bold","grid.color":grid,"grid.linewidth":.65,"grid.alpha":.72,"legend.fontsize":o['fontsize']*.88,"legend.frameon":False,"xtick.labelsize":o['fontsize']*.89,"ytick.labelsize":o['fontsize']*.89,"xtick.major.size":3,"ytick.major.size":3,"figure.facecolor":"white","axes.facecolor":"white","axes.unicode_minus":False,"figure.constrained_layout.use":False,"svg.fonttype":"none","pdf.fonttype":42}
    with mpl.rc_context(rc):
        f=plt.figure(figsize=o["figsize"],facecolor="white",dpi=110)
        f.subplots_adjust(left=.125,right=.947,bottom=.153,top=.86,wspace=.38,hspace=.53)
        def trace(ax,x,y,i=0,label=None,mark=True,**kw):
            style=dict(color=P[i%len(P)],ls=o["styles"][i%len(o["styles"])],lw=o["width"],label=label)
            if mark and o['marks'] and o['markers']:
                marker=o["markers"][i%len(o["markers"])]
                step=max(1,int(round(len(x)/o["marks"])))
                start=int(step*(i*.381966%1))
                style.update(marker=marker,ms=o['size'],markevery=(start,step),mfc=P[i%len(P)] if o["fill"] or marker in "x+*" else "white",mew=1.1)
            style.update(kw)
            return ax.plot(x,y,**style)[0]
        a=f.add_subplot(111)
@BODY@
        black_frame(f)
        return f

def font_family(name):
    from matplotlib import font_manager
    if not isinstance(name,str):return name
    available={v.name for v in font_manager.fontManager.ttflist}
    fallback='DejaVu Serif' if name=='Times New Roman' else 'DejaVu Sans'
    return [f for f in dict.fromkeys([name,'Microsoft YaHei','Noto Sans CJK SC',fallback]) if f in available]

def black_frame(fig):
    """Use black text and a closed frame on main axes, panels, detail axes and colorbars."""
    for ax in fig.axes:
        for t in [ax.title,ax._left_title,ax._right_title]:
            t.set_color('black')
        for ruler in [ax.xaxis,ax.yaxis]+([ax.zaxis] if hasattr(ax,'zaxis') else []):
            ruler.label.set_color('black')
            ruler.get_offset_text().set_color('black')
        if ax.get_label()=='<colorbar>' or hasattr(ax,'_colorbar'):
            ax.tick_params(which='both',colors='black',direction='in')
            if 'outline' in ax.spines:
                ax.spines['outline'].set(color='black',linewidth=.95,visible=True)
            continue
        if ax.name=='polar':
            ax.tick_params(colors='black')
            ax.spines['polar'].set(color='black',linewidth=1)
            # Polar labels sit outside the circle. Include them in a thin rectangular frame.
            margin=(.28,.205) if KEY=='radar' else (.245,.195) if KEY=='error_rose' else (.17,.15)
            dx,dy=margin
            border=Rectangle((-dx,-dy),1+2*dx,1+2*dy,fill=False,ec='black',lw=.90,transform=ax.transAxes,clip_on=False)
            border.set_gid('atlas-polar-frame')
            ax.add_patch(border)
            continue
        if ax.name=='3d':
            from mpl_toolkits.mplot3d.art3d import Line3DCollection
            from itertools import product
            bounds=[ax.get_xlim3d(),ax.get_ylim3d(),ax.get_zlim3d()]
            segments=[]
            for origin in product([0,1],repeat=3):
                for j in range(3):
                    if origin[j]:continue
                    start=[bounds[i][side] for i,side in enumerate(origin)]
                    final=start.copy();final[j]=bounds[j][1]
                    segments.append([start,final])
            frame=Line3DCollection(segments,colors='black',linewidths=.83)
            frame.set_gid("atlas-box3d")
            ax.add_collection3d(frame,autolim=False)
            for ruler in (ax.xaxis,ax.yaxis,ax.zaxis):
                ruler.line.set_color('black');ruler.line.set_linewidth(.95)
                ruler.set_tick_params(which='both',colors='black')
                ruler.pane.set_edgecolor('black');ruler.pane.set_alpha(1);ruler.pane.fill=False
            continue
        if not ax.axison:
            ax.set_axis_on()
            # Hiding labels on a marginal must not remove ticks on its shared main axis.
            ax.tick_params(which='both',bottom=False,top=False,left=False,right=False,
                           labelbottom=False,labeltop=False,labelleft=False,labelright=False)
            ax.grid(False)
        ax.set_frame_on(True)
        ax.tick_params(which='both',colors='black',direction='in')
        for side in ('left','right','top','bottom'):
            ax.spines[side].set(visible=True,color='black',linewidth=.95,zorder=11)
        if ax.get_legend():
            ax.get_legend().get_title().set_color('black')
            for t in ax.get_legend().get_texts():t.set_color('black')
    for legend0 in fig.legends:
        legend0.get_title().set_color('black')
        for t in legend0.get_texts():t.set_color('black')

def tint(c,a=.6):
    return np.clip(np.array(to_rgb(c))*(1-abs(a))+max(0,a),0,1)
def axes_label(ax,x=None,y=None,title=None):
    if x:ax.set_xlabel(x)
    if y:ax.set_ylabel(y)
    if title:ax.set_title(title,loc="left",pad=8)
def legend(ax,n=4,**kw):
    handles,labels=ax.get_legend_handles_labels()
    if not handles:return
    style=dict(loc="lower center",bbox_to_anchor=(.5,1.015),ncol=min(n,len(labels)),handlelength=2.6,columnspacing=1.35,handletextpad=.52,borderaxespad=0)
    style.update(kw)
    return ax.legend(**style)
def panel(f,n,m,**kwargs):
    f.clear()
    return f.subplots(n,m,squeeze=False,**kwargs).ravel()
@HELP@
def save(fig,output,dpi=None):
    """PDF/SVG retain editable text. Images use the chosen dpi."""
    target=Path(output)
    target.parent.mkdir(parents=True,exist_ok=True)
    with mpl.rc_context({'pdf.fonttype':42,'svg.fonttype':'none'}):
        fig.savefig(target,facecolor="white",bbox_inches="tight",pad_inches=.15,dpi=dpi or OPTIONS['dpi'])
    return target

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=int,dest='scenario',default=DEFAULT_CASE)
    parser.add_argument('--palette',default=DEFAULT_PALETTE,choices=['auto',*PRESETS])
    parser.add_argument('--ordered',action='store_true',help='Use original swatch order instead of alternating series hues')
    parser.add_argument('--font',default=OPTIONS['font'],help='Example: Times New Roman or Arial')
    parser.add_argument('--grid',action='store_true',help='Show light grid on standard axes')
    parser.add_argument('--data',help='Numeric CSV file with header')
    parser.add_argument('--output','-o',help='PDF, SVG or PNG')
    parser.add_argument('--dpi',type=int,default=OPTIONS['dpi'])
    parser.add_argument('--show',action='store_true')
    args=parser.parse_args()
    fig=render(args.scenario,args.palette,args.data,ordered=args.ordered,font=args.font,grid=args.grid)
    name=args.output or f"{KEY}_{args.scenario:02d}.png"
    print(save(fig,name,args.dpi))
    if args.show:plt.show()
    plt.close(fig)

# 每段含 CSV 表头和数据，也可用 --data 替换为自己的 CSV
SAMPLES = [
@DATA@
]
if __name__=="__main__":
    main()
