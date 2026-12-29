"""Prepare editable, standalone code from the selected local Atlas v4 source.

Only expected anchors in the trusted template are transformed. User strings are
loaded as JSON at run time. No CSV, MAT or worksheet text becomes source code.
"""

from __future__ import annotations

from rules import DISTRIBUTION, PAIRED, REPEATED
from sources import require

PY_BEGIN = '''"""Paper plot | Re-run with python render_plot.py. Edit figure.json first.
Keep this file, figure.json and data.csv together. The CSV has only selected columns.
No default data are embedded. A rerun always writes into a new directory.
"""
import json
import matplotlib
matplotlib.use("Agg")
'''

PY_READ = """
ROOT = Path(__file__).resolve().parent


def read_spec():
    cfg = json.loads((ROOT / "figure.json").read_text(encoding="utf-8-sig"))
    if cfg["requires_review"]:
        raise ValueError("Review mapping, labels, assumptions, and units before rendering")
    return cfg


def render():
    cfg = read_spec()
    s, palette, options = cfg["case"], cfg["palette"], dict(cfg["options"])
    if "markers" in options:
        options["markers"] = options["markers"].replace("d", "D")
    options["dpi"] = cfg["dpi"]
    meta = {"x": cfg["xlabel"], "y": cfg["ylabel"], "palette": cfg["palette"]}
"""
PY_DATA = """    source = ROOT / "data.csv"
    h = cfg["labels"]
    D = np.loadtxt(ROOT / "data.csv", delimiter=",", skiprows=1, ndmin=2, comments=None)
    if list(D.shape) != cfg["shape"]:
        raise ValueError("Snapshot shape differs from figure.json")
"""
PY_TITLE = """        black_frame(f)
        # Keep automatic log ticks in mathematical notation. Treat user labels literally.
        for axis in f.axes:
            for ruler in (axis.xaxis, axis.yaxis):
                if ruler.get_scale() == "log":
                    for tick in ruler.get_ticklabels(which="both"):
                        tick.set_parse_math(True)
        if cfg["title"]:
            f.canvas.draw()
            top = f.get_tightbbox(f.canvas.get_renderer()).y1 / f.get_figheight()
            f.text(0.5, top + 0.035, cfg["title"], ha="center", va="bottom",
                   color="black", weight="bold", fontsize=o["fontsize"] + 1)
        return f"""
PY_END = """

def main():
    cfg = read_spec()
    fig = render()
    for i in range(1,100000):
        target = ROOT / ("python" if i == 1 else f"python_{i:03d}")
        try:
            target.mkdir()
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError("No new result directory available")
    for suffix in [".pdf", ".png"]:
        save(fig, target / ("figure" + suffix), dpi=cfg["dpi"])
    print(target)
    plt.close(fig)


if __name__ == "__main__":
    main()
"""

MAT_BEGIN = """function f = render_plot(exportResult)
% 直接运行 render_plot 可编辑图形。render_plot(true) 导出到未用过的目录。
% 与同目录的 figure.json 和 data.csv 一起保留，无其他输入或演示数据。
if nargin < 1, exportResult=false; end
basePath=fileparts(mfilename('fullpath'));
cfg=jsondecode(fileread(fullfile(basePath,'figure.json'),'Encoding','UTF-8'));
assert(~cfg.requires_review, 'Review mapping, labels, assumptions, and units before rendering.');
options=cfg.options;
options.dpi=cfg.dpi;
if isfield(options,'markers')
    options.markers=cellstr(options.markers(:))';
end
if isfield(options,'styles'), options.styles=reshape(options.styles,1,[]); end
if isfield(options,'zoom'), options.zoom=reshape(options.zoom,1,[]); end
if isfield(options,'zoom2'), options.zoom2=reshape(options.zoom2,1,[]); end
if exportResult, options.visible='off'; end
scenario=cfg.case;
palette=cfg.palette;
source=fullfile(basePath,'data.csv');
h=reshape(cfg.labels,1,[]);
xl=cfg.xlabel; yl=cfg.ylabel;
D=readmatrix(fullfile(basePath,'data.csv'),'FileType','text','Delimiter',',','NumHeaderLines',1);
assert(isequal(size(D),reshape(cfg.shape,1,[])),'Snapshot shape differs from figure.json.');
"""
MAT_EXPORT = """blackFrame(f,key);
% 保留真实列名中的下划线。需要公式时可单独设为 tex 或 latex。
for pp_ax=reshape(findall(f,'Type','axes'),1,[])
    if ~strcmp(pp_ax.XScale,'log') && ~strcmp(pp_ax.YScale,'log') && ...
            (strcmp(pp_ax.XTickLabelMode,'manual') || strcmp(pp_ax.YTickLabelMode,'manual'))
        pp_ax.TickLabelInterpreter='none';
    end
end
drawnow;
if ~isempty(cfg.title), addCaption(f,cfg.title,o); end
if exportResult
    outDir=fullfile(basePath,'matlab');
    serial=1;
    while isfolder(outDir) || isfile(outDir)
        serial=serial+1;outDir=fullfile(basePath,sprintf('matlab_%03d',serial));
    end
    [ok,msg]=mkdir(outDir);
    assert(ok && isempty(msg),'Cannot create a new output directory.');
    drawnow;
    % Store a normally visible FIG even when batch rendering runs without windows.
    oldVisibility=f.Visible;
    f.Visible='on';
    savefig(f,fullfile(outDir,'figure.fig'));
    f.Visible=oldVisibility;
    exportgraphics(f,fullfile(outDir,'figure.pdf'),'ContentType','vector','BackgroundColor','white');
    exportgraphics(f,fullfile(outDir,'figure.png'),'Resolution',o.dpi,'BackgroundColor','white');
    disp(outDir);
end
"""
MAT_TITLE = """
function addCaption(f,caption,o)
% Reserve new space above the original artwork so insets and links stay aligned.
drawnow;
layout=findall(f,'Type','tiledlayout');
if ~isempty(layout)
    header=title(layout(1),caption,'Color','k','FontWeight','bold','FontName',o.font,...
        'FontSize',o.fontsize+1,'Interpreter','none');
    if isprop(header,'Tag'),header.Tag='paper-plot-title';end
    drawnow;
    return;
end
objs=findall(f,'-property','Units');
keep={};units={};
for j=1:numel(objs)
    item=objs(j);
    if any(strcmp(item.Type,{'axes','legend','colorbar','polaraxes','line','textboxshape',...
            'arrowshape','doubleendarrowshape','textarrowshape','lineshape','rectangleshape'}))
        keep{end+1}=item; units{end+1}=item.Units;
        item.Units='pixels';
    end
end
p=f.Position;
extra=ceil(max(42,(o.fontsize+4)*2.6));
f.Position=[p(1:3) p(4)+extra];
drawnow;
for j=1:numel(keep)
    keep{j}.Units=units{j};
end
boxHeight=extra/(p(4)+extra);
annotation(f,'textbox',[.01 1-boxHeight .98 boxHeight],'String',caption,...
    'FontSize',o.fontsize+1,'FontWeight','bold','FontName',o.font,'Color','k',...
    'Interpreter','none','VerticalAlignment','middle','HorizontalAlignment','center',...
    'EdgeColor','none','Tag','paper-plot-title');
drawnow;
end
"""


def between(s, first, stop):
    require(
        s.count(first) == 1 and s.count(stop) == 1,
        f"图册结构有变，请检查适配器的定位字段 {first!r} 和 {stop!r}",
    )
    a, b = s.index(first), s.index(stop)
    require(a < b, "模板片段次序异常，未改动图册")
    return s[a:b]


def replacements(s, pairs):
    for old, new in pairs:
        require(old in s, f"模板内容已变化，无法定位 {old!r}")
        s = s.replace(old, new)
    return s


def python_code(code, idx):
    s = PY_BEGIN + between(code, "from pathlib import Path", "DEFAULT_CASE = 1")
    s += between(code, "# PRESETS contains", "CASES = [") + between(code, "KEY = ", "def render(")
    s += PY_READ + between(code, "    o = {**OPTIONS", "    if source is None")
    s += PY_DATA + between(code, "    if D.ndim", "def main():").rstrip() + PY_END
    s = replacements(
        s,
        [
            ("    palette = palette if palette is not None else DEFAULT_PALETTE\n", ""),
            (
                '"font.family": font_family(o["font"]),',
                '"font.family": font_family(o["font"]),\n        "text.parse_math": False,',
            ),
            ("        black_frame(f)\n        return f", PY_TITLE),
        ],
    )
    if idx in DISTRIBUTION:
        s = s.replace('xl, yl = meta["x"], meta["y"]', 'xl, yl = "", cfg["xlabel"]')
        s = s.replace("D.min() - 0.45, D.max() + 0.45", "D.min() - .12*np.ptp(D), D.max() + .12*np.ptp(D)")
    if idx in REPEATED:
        s = replacements(
            s,
            [
                ("reps = 8", 'reps = cfg["reps"]'),
                ('label = f"Group {i+1}"', 'label = cfg["group_labels"][i]'),
                ("blocks of 8 replicate columns", "blocks of replicate columns"),
                ('"mean of 8 trials"', 'f"mean of {reps} trials"'),
            ],
        )
    if idx in {"D01", "H10"}:
        s = replacements(
            s,
            [
                (
                    'groupedCloud(a, D, P, o["markers"], KEY == "scatter_ellipse", 22)\n        legend(a, 3)',
                    'a.scatter(D[:, 0], D[:, 1], s=24, fc=[P[0]], ec="white", lw=.4, alpha=.74, marker=o["markers"][0])',
                ),
                (
                    'groupedCloud(b, D, P, o["markers"], False, 45)',
                    'b.scatter(D[:, 0], D[:, 1], s=45, fc=[P[0]], ec="white", lw=.4, alpha=.85, marker=o["markers"][0])',
                ),
            ],
        )
    if idx == "I08":
        s = replacements(
            s,
            [
                ("{limit:.2f}   /   {x[pt]:.2f} s", "{limit:.5g}   /   {xl} = {x[pt]:.5g}"),
                (
                    'limit = o["threshold"] if o["threshold"] is not None else np.quantile(y, 0.86)',
                    'limit = float(o["threshold"])\n            a.set_ylim(withPadding(np.r_[Y.ravel(),limit], .09, .26))',
                ),
            ],
        )
    if idx == "I06":
        s = replacements(s, [('"Difference vs " + h[1]', '"Δ " + yl + " vs " + h[1]')])
    if idx == "K01":
        s = replacements(s, [('"Error"', '"Δ " + yl')])
    if idx == "I02":
        s = replacements(s, [("{v[j]:.2f}", "{v[j]:.4g}")])
    if idx == "I19":
        s = replacements(
            s,
            [
                (
                    "a.set_ylim(np.min(Y) * 0.6, np.max(Y) * 1.55)",
                    """base = np.min(Y) * .6
            covered = np.max(Y[x >= x[0] + .45*(x[-1] - x[0])])
            a.set_ylim(base, max(np.max(Y)*1.55, base*(covered/base)**2.05))""",
                )
            ],
        )
    if idx == "E11":
        s = replacements(
            s,
            [
                (
                    'xl, yl = meta["x"], meta["y"]',
                    'xl, yl = "Mean predicted probability", "Observed fraction"',
                )
            ],
        )
    if idx in PAIRED - {"C12"}:
        s = replacements(
            s,
            [
                ("pairedLines(a, D, P, ink)", "pairedLines(a, D, P, ink, h)"),
                ("def pairedLines(ax, D, P, ink):", "def pairedLines(ax, D, P, ink, h):"),
                ('["Before", "After"]', "h"),
                ("Mean change   /   {diff.mean():+.2f} ms", "Mean change   /   {diff.mean():+.4g}"),
                ('"After - before (ms)"', 'h[1] + " - " + h[0]'),
                ('"Subject ID (sorted)"', '"Row index (sorted)"'),
                ('"Mean paired change (ms)"', '"Mean change in " + yl'),
            ],
        )
    if idx == "J01":
        s = replacements(
            s,
            [
                (
                    "boot = diff[r.integers(0, n, (3000, n))].mean(1)",
                    """# Match MATLAB's seeded MT19937 uniform draws in bounded batches.
            gen = np.random.RandomState(731+s)
            boot = np.empty(3000)
            for start in range(0,3000,50):
                sample = np.floor(gen.random_sample((50,n))*n).astype(int)
                boot[start:start+50] = diff[sample].mean(1)""",
                )
            ],
        )
    if idx in {"A07", "A13", "D29"}:
        s = replacements(s, [('" minus "', '" − "')])
    if idx in {"A07", "A13"}:
        s = replacements(s, [('def deltaUnit(yl):', '''def deltaUnit(yl):
    if any("一" <= c <= "鿿" for c in yl):
        return "差值（百分点）" if "%" in yl or "％" in yl else "差值  /  " + yl''')])
    require("SAMPLES" not in s and "CASES" not in s and "DEFAULT_CASE" not in s, "演示数据未完全移除")
    compile(s, "render_plot.py", "exec")
    return s


def matlab_code(code, idx):
    s = MAT_BEGIN + between(code, "o.width=", "[D,h,xl,yl,automatic]=demoData(s);")
    s += between(code, "assert(~isempty(D)", "blackFrame(f,key);") + MAT_EXPORT
    s += between(code, "    function lh=drawLine", "% -------- 独立示例数据").rstrip() + "\n" + MAT_TITLE
    s = replacements(s, [("if strcmpi(palette,'auto'), palette=automatic; end\n", "")])
    if idx in DISTRIBUTION:
        s = s.replace("xl=cfg.xlabel; yl=cfg.ylabel;", "xl=''; yl=cfg.xlabel;")
        s = s.replace(
            "q=linspace(min(D,[],'all')-.45,max(D,[],'all')+.45,240)';",
            "pad=.12*(max(D,[],'all')-min(D,[],'all'));q=linspace(min(D,[],'all')-pad,max(D,[],'all')+pad,240)';",
        )
    if idx in REPEATED:
        s = replacements(
            s,
            [
                ("reps=8;", "reps=cfg.reps;"),
                ("names{i}=sprintf('Group %d',i);", "names{i}=cfg.group_labels{i};"),
                ("blocks of 8 replicates", "blocks of replicates"),
                ("desc='mean of 8 trials'", "desc=sprintf('mean of %d trials',reps)"),
            ],
        )
    if idx in {"D01", "H10"}:
        s = replacements(
            s,
            [
                (
                    "[L,names]=groupedCloud(a,D,P,o.markers,strcmp(key,'scatter_ellipse'),24);\ntopLegend(a,L,names,3);",
                    "scatter(a,D(:,1),D(:,2),24,P(1,:),o.markers{1},'filled','MarkerEdgeColor','w','MarkerFaceAlpha',.74);",
                ),
                (
                    "groupedCloud(b,D,P,o.markers,false,45);",
                    "scatter(b,D(:,1),D(:,2),45,P(1,:),o.markers{1},'filled','MarkerEdgeColor','w','MarkerFaceAlpha',.85);",
                ),
            ],
        )
    if idx == "I08":
        s = replacements(
            s,
            [
                (
                    "'%s > %.2f   /   %.2f s',h{2},limit,x(pt)",
                    "'%s > %.5g   /   %s = %.5g',h{2},limit,xl,x(pt)",
                ),
                (
                    "if isempty(limit),limit=sampleQuant(y,.86);end",
                    "assert(isscalar(limit)&&isfinite(limit),'A measured threshold is required.');bounds=withPadding([Y(:);limit],.09,.26);ylim(a,bounds);",
                ),
            ],
        )
    if idx == "I06":
        s = replacements(s, [("['Difference vs ' h{2}]", "['Δ ' yl ' vs ' h{2}]")])
    if idx == "K01":
        s = replacements(s, [("'Error'", "['Δ ' yl]")])
    if idx == "I02":
        s = replacements(s, [("'%s   %.2f',h{j+1},v(j)", "'%s   %.4g',h{j+1},v(j)")])
    if idx == "I19":
        s = replacements(
            s,
            [
                (
                    "ylim(a,[min(Y,[],'all')*.6 max(Y,[],'all')*1.55]);",
                    """lowEnd=min(Y,[],'all')*.6;
    covered=max(Y(x>=x(1)+.45*(x(end)-x(1)),:),[],'all');
    ylim(a,[lowEnd max(max(Y,[],'all')*1.55,lowEnd*(covered/lowEnd)^2.05)]);""",
                )
            ],
        )
    if idx == "E11":
        s = replacements(
            s,
            [("xl=cfg.xlabel; yl=cfg.ylabel;", "xl='Mean predicted probability'; yl='Observed fraction';")],
        )
    if idx in PAIRED - {"C12"}:
        s = replacements(
            s,
            [
                ("pairedLines(a,D,P,ink)", "pairedLines(a,D,P,ink,h)"),
                ("function pairedLines(ax,D,P,ink)", "function pairedLines(ax,D,P,ink,h)"),
                ("{'Before','After'}", "h"),
                ("Mean change   /   %+.2f ms", "Mean change   /   %+.4g"),
                ("'After - before (ms)'", "[h{2} ' - ' h{1}]"),
                ("'Subject ID (sorted)'", "'Row index (sorted)'"),
                ("'Mean paired change (ms)'", "['Mean change in ' yl]"),
            ],
        )
    if idx == "J01":
        s = replacements(
            s,
            [
                (
                    "boot=mean(delta(randi(n,3000,n)),2);",
                    """boot=zeros(3000,1);rng(731+s,'twister');
    for first=1:50:3000
        pick=1+floor(n*rand(n,50));
        boot(first:first+49)=mean(delta(pick),1)';
    end
    """,
                )
            ],
        )
    if idx in {"A07", "A13", "D29"}:
        s = replacements(s, [("' minus '", "' − '")])
    if idx in {"A07", "A13"}:
        s = replacements(s, [("function out=deltaUnit(yl)", """function out=deltaUnit(yl)
if any(double(yl)>=19968 & double(yl)<=40959)
    if contains(yl,{'%','％'}),out='差值（百分点）';else,out=['差值  /  ' yl];end
    return
end""")])
    require("demoData" not in s and "automatic" not in s, "演示数据未完全移除")
    return s
