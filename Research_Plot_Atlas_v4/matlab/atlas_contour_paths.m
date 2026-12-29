function f = atlas_contour_paths(scenario, palette, source, output, options)
% 轨迹与代价等高线  /  Paths on a cost surface    ·   contour_paths
% 对照多条迭代路径和沿程目标值
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_contour_paths(2,'balance',[],'myplot.pdf');
% 例  f = atlas_contour_paths(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  水平起步   /   balance   ·   每两列为一条迭代路径的横纵坐标。示例代价函数为 x² + 1.7y²，在代码中修改。
%   02  斜向起步   /   tide   ·   每两列为一条迭代路径的横纵坐标。示例代价函数为 x² + 1.7y²，在代码中修改。
%   03  纵向起步   /   spectrum   ·   每两列为一条迭代路径的横纵坐标。示例代价函数为 x² + 1.7y²，在代码中修改。
% 参考入口  https://www.mathworks.com/help/matlab/ref/tiledlayout.html  ·  https://matplotlib.org/stable/gallery/

% -------- 可修改的默认值 --------
if nargin<1 || isempty(scenario), scenario=1; end
if nargin<2 || isempty(palette), palette='auto'; end
if nargin<3, source=[]; end
if nargin<4, output=''; end
if nargin<5, options=struct(); end
o.width=1.65; o.size=6.3; o.marks=10;
o.markers={'o','s','^','d','v','<','>','p','h','x','*','+'};
o.styles={'-','--','-.',':','-','--',':','-.','-','--','-.',':'};
o.fill=false; o.font='Arial'; o.fontsize=11; o.grid=false; o.ordered=false;
o.zoom=[]; o.zoom2=[]; o.focus=1; o.threshold=[];
o.visible='on'; o.dpi=450; o.figsize=[837 579];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='contour_paths'; s=scenario;
assert(isscalar(s) && s>=1 && s<=3 && fix(s)==s,'Unknown case.');
[D,h,xl,yl,automatic]=demoData(s);
if ~isempty(source)
    if isnumeric(source)
        D=double(source);
    else
        linesIn=readlines(source,'Encoding','UTF-8');
        h=cellstr(strip(split(linesIn(1),',')))';
        D=readmatrix(source,'NumHeaderLines',1,'Delimiter',',');
    end
end
assert(~isempty(D) && ismatrix(D) && size(D,2)==numel(h),'The data shape does not match the header.');
assert(~any(isinf(D),'all'),'Infinite input.');
assert(~any(isnan(D),'all') || ismember(key,{'async_lines','line_gaps','ribbon_forecast'}),'Non-finite input.');
if strcmpi(palette,'auto'), palette=automatic; end
[P,rawRGB,seqRGB,divRGB]=colorsOf(palette,o.ordered);
ink=[0 0 0]; grey=[119 119 119]/255; gridColor=[220 220 220]/255;
cm=interp1(linspace(0,1,size(seqRGB,1)),seqRGB,linspace(0,1,256));
div=interp1(linspace(0,1,size(divRGB,1)),divRGB,linspace(0,1,256));
% 运行后还原原来的随机数状态，不会清空已有窗口或变量。
oldRng=rng; rngGuard=onCleanup(@()rng(oldRng)); %#ok<NASGU>
rng(731+s,'twister');
f=figure('Color','w','Visible',o.visible,'Units','pixels','Position',[65 65 o.figsize],...
    'NumberTitle','off','Name',sprintf('%s  /  %02d',key,s),'InvertHardcopy','off');
flag='off'; if o.grid, flag='on'; end
set(f,'DefaultAxesFontName',o.font,'DefaultAxesFontSize',o.fontsize,'DefaultTextFontName',o.font,...
    'DefaultAxesBox','on','DefaultAxesLineWidth',.95,'DefaultAxesTickDir','in',...
    'DefaultAxesXColor',ink,'DefaultAxesYColor',ink,'DefaultAxesZColor',ink,...
    'DefaultAxesXGrid',flag,'DefaultAxesYGrid',flag,'DefaultAxesGridColor',gridColor,...
    'DefaultAxesGridAlpha',.55,'DefaultAxesTickLabelInterpreter','tex',...
    'DefaultTextInterpreter','none','DefaultLegendInterpreter','none','DefaultTextColor',ink,...
    'DefaultAxesColorOrder',P(1:12,:),'DefaultLineLineWidth',o.width);
a=axes('Parent',f); hold(a,'on'); colormap(a,cm);
% -------- 绘图主体 --------
aa=panels(f,1,2);a=aa(1);b=aa(2);
[X,Y]=meshgrid(linspace(-2.6,2.6,92),linspace(-2.25,2.25,85));
contour(a,X,Y,X.^2+1.7*Y.^2,12,'LineColor',tint(grey,.53),'LineWidth',.89);
L=gobjects(1,size(D,2)/2);
for i=1:numel(L)
    u=D(:,i*2-1);v=D(:,i*2);
    L(i)=drawLine(a,u,v,i,'',true,'MarkerSize',3.8);drawLine(b,0:numel(u)-1,u.^2+1.7*v.^2,i,'',true,'MarkerSize',4);
end
scatter(a,0,0,81,ink,'p','filled');labelAxes(a,xl,yl,'a)  Cost contours');labelAxes(b,'Iteration','Cost','b)  Objective value');
lg=topLegend(a,L,compose('Path %d',1:numel(L)));lg.Layout.Tile='north';
blackFrame(f,key);
% -------- 输出 --------
if ~isempty(output)
    [folder,~,ext]=fileparts(output);
    if ~isempty(folder) && ~isfolder(folder), mkdir(folder); end
    switch lower(ext)
        case '.fig'
            savefig(f,output);
        case '.svg'
            print(f,output,'-dsvg','-vector');
        case '.pdf'
            exportgraphics(f,output,'ContentType','vector','BackgroundColor','white');
        otherwise
            exportgraphics(f,output,'Resolution',o.dpi,'BackgroundColor','white');
    end
end
    function lh=drawLine(ha,xx0,yy0,idx0,lab0,doMark,varargin)
        if nargin<5, lab0=''; end
        if nargin<6, doMark=true; end
        sty=o.styles{mod(idx0-1,numel(o.styles))+1};
        rgb=P(mod(idx0-1,size(P,1))+1,:);
        lh=plot(ha,xx0,yy0,'Color',rgb,'LineStyle',sty,'LineWidth',o.width,'DisplayName',lab0);
        if doMark && o.marks>0 && ~isempty(o.markers)
            mk=o.markers{mod(idx0-1,numel(o.markers))+1};
            gap=max(1,round(numel(xx0)/o.marks));
            first=1+floor(gap*mod((idx0-1)*.381966,1));
            fillCol=[1 1 1]; if o.fill, fillCol=rgb; end
            set(lh,'Marker',mk,'MarkerIndices',first:gap:numel(xx0),'MarkerFaceColor',fillCol,'MarkerSize',o.size);
        end
        if ~isempty(varargin),set(lh,varargin{:});end
    end

end

function [C,raw,seqC,divC]=colorsOf(name,ordered)
if isnumeric(name)
    assert(~isempty(name) && size(name,2)==3 && all(isfinite(name),'all') && all(name>=0 & name<=1,'all'),'Use N-by-3 RGB values in [0,1].');
    raw=double(name);C=raw;seqC=[1 1 1;raw];divC=raw;
    if size(raw,1)<3,divC=[raw(1,:);1 1 1;raw(end,:)];end
else
    switch lower(char(name))
        case 'tide', hex='A50026D73027F46D43FDAE61FEE090E0F3F8ABD9E974ADD14575B4313695'; order=[10 1 3 9 4 8 2 7 5 6]; seq='E0F3F8ABD9E974ADD14575B4313695'; diverging='A50026D73027F46D43FDAE61FEE090E0F3F8ABD9E974ADD14575B4313695';
        case 'prism', hex='0ADFFF1A9CFC8488FD2F3DFAFF5359FD7E21FFBB1AFFFF03'; order=[4 5 2 6 3 7 1 8]; seq='0ADFFF1A9CFC2F3DFA'; diverging='2F3DFA1A9CFC0ADFFFFFFF03FFBB1AFD7E21FF5359';
        case 'coral', hex='D73221E35235E48070FCB777FDE699FEF4AE4573B46491C1D2EDF2'; order=[7 1 8 3 2 4 5 9 6]; seq='D2EDF26491C14573B4'; diverging='D73221E35235E48070FCB777FDE699FEF4AED2EDF26491C14573B4';
        case 'mist', hex='D7312DF2724DFEE395FEF9B7ACD2E56090C1'; order=[1 6 2 5 3 4]; seq='FEF9B7ACD2E56090C1'; diverging='D7312DF2724DFEE395FEF9B7ACD2E56090C1';
        case 'wash', hex='D43325E45238EF764FFBB475FFF2ADF4FAD44476B37DACD1B8D7E9'; order=[1 7 3 8 4 2 9 5 6]; seq='B8D7E97DACD14476B3'; diverging='D43325E45238EF764FFBB475FFF2ADF4FAD4B8D7E97DACD14476B3';
        case 'ember', hex='AB2428FB8275F79015DAA81C115FA482C9FF'; order=[5 1 3 6 2 4]; seq='82C9FF115FA4'; diverging='AB2428FB8275F79015DAA81C82C9FF115FA4';
        case 'balance', hex='B2182BD6604DF4A582FDDBC7D1E5F092C5DE4393C32166AC'; order=[1 8 2 7 3 6 4 5]; seq='D1E5F092C5DE4393C32166AC'; diverging='B2182BD6604DF4A582FDDBC7D1E5F092C5DE4393C32166AC';
        case 'petal', hex='E6DDECD9E2F2D8EBE7FFF9E7FBE7DAF8E2E3'; order=[1 2 3 4 5 6]; seq='FFF9E7FBE7DAF8E2E3'; diverging='F8E2E3FBE7DAFFF9E7D8EBE7D9E2F2E6DDEC';
        case 'pastel', hex='BEA5CC9BB2DE99CBC1FFF0C1F4C09EEDB4B5'; order=[1 2 3 4 5 6]; seq='FFF0C1F4C09EEDB4B5'; diverging='EDB4B5F4C09EFFF0C199CBC19BB2DEBEA5CC';
        case 'bloom', hex='9E78B36589CC6CB4A6EFD37CEB945BDE7476'; order=[2 6 3 1 5 4]; seq='EFD37C6CB4A66589CC'; diverging='DE7476EB945BEFD37C6CB4A66589CC9E78B3';
        case 'fusion', hex='7951903961AD499082DBB336D06925CD3134'; order=[2 6 3 5 1 4]; seq='DBB3364990823961AD'; diverging='CD3134D06925DBB3364990823961AD795190';
        case 'mineral', hex='543863274377326359987C248949208D2224'; order=[2 6 3 4 1 5]; seq='987C24326359274377'; diverging='8D2224894920987C24326359274377543863';
        case 'spectrum', hex='3288BD66C2A5ABDDA4E6F598FEE08BFDAE61F46D43D53E4F'; order=[1 8 2 7 6 3 5 4]; seq='E6F598ABDDA466C2A53288BD'; diverging='3288BD66C2A5ABDDA4E6F598FEE08BFDAE61F46D43D53E4F';
        case 'thermal', hex='B2182BE34A33FDAE61FEE391F0F2F5ABD9E94393C32166AC'; order=[8 1 3 7 2 6 4 5]; seq='F0F2F5ABD9E94393C32166AC'; diverging='B2182BE34A33FDAE61FEE391F0F2F5ABD9E94393C32166AC';
        case 'duo', hex='7951903961AD499082DBB336D06925CD31349E78B36589CC6CB4A6EFD37CEB945BDE7476'; order=[2 6 3 5 1 4 9 12 8 7 11 10]; seq='6589CC3961AD'; diverging='CD3134D06925EFD37C6CB4A66589CC3961AD';
        otherwise, error('Unknown palette.');
    end
    raw=hexRGB(hex);seqC=hexRGB(seq);divC=hexRGB(diverging);
    if ordered,C=raw;else,C=raw(order,:);end
end
C=C(mod(0:63,size(C,1))+1,:);
end
function rgb=hexRGB(values)
rgb=reshape(sscanf(values,'%2x'),3,[])'/255;
end
function blackFrame(fig,key)
% 统一面板、放大窗、左右双轴及色条。隐藏坐标的结构图只恢复边框。
black=[0 0 0];
for ax=reshape(findall(fig,'Type','axes'),1,[])
    if strcmp(ax.Visible,'off')
        set(ax,'XTick',[],'YTick',[],'ZTick',[],'Visible','on','Color','none');
        grid(ax,'off');
    end
    set(ax,'Box','on','XColor',black,'YColor',black,'ZColor',black,...
        'LineWidth',.95,'TickDir','in','BoxStyle','full');
    if isequal(ax.View,[0 90]),ax.Layer='top';end
    for yaxis=reshape(ax.YAxis,1,[])
        yaxis.Color=black;yaxis.Label.Color=black;
    end
    ax.XLabel.Color=black;ax.YLabel.Color=black;ax.ZLabel.Color=black;ax.Title.Color=black;
    if isprop(ax,'Subtitle'),ax.Subtitle.Color=black;end
end
for ax=reshape(findall(fig,'Type','polaraxes'),1,[])
    set(ax,'RColor',black,'ThetaColor',black,'LineWidth',.95);
    ax.Title.Color=black;
    % Polar labels need a little more room than the visible plotting circle.
    if strcmp(key,'error_rose')
        ax.Position=[.64 .555 .21 .302];pos=[.592 .49 .31 .445];
    elseif ismember(key,{'radar','polar'})
        ax.Position=[.16 .222 .68 .658];pos=[.044 .116 .912 .85];
        lg=findall(fig,'Type','legend');
        if ~isempty(lg)
            lg(1).Units='normalized';bounds=lg(1).Position;
            lg(1).Position=[.5-bounds(3)/2 .024 bounds(3:4)];
        end
    else
        ax.Position=[.13 .136 .74 .672];pos=[.045 .045 .91 .915];
    end
    annotation(fig,'rectangle',pos,'Color','k','LineWidth',.95,'Tag','atlas-polar-frame');
end
for cb=reshape(findall(fig,'Type','colorbar'),1,[])
    cb.Color=black;cb.Label.Color=black;cb.Box='on';cb.LineWidth=.95;cb.TickDirection='in';
end
for lg=reshape(findall(fig,'Type','legend'),1,[])
    lg.TextColor=black;lg.Title.Color=black;
end
end

function c=tint(rgb,q)
if nargin<2,q=.6;end
c=max(0,min(1,rgb.*(1-abs(q))+max(0,q)));
end

function labelAxes(ax,xlab,ylab,caption)
if nargin>1 && ~isempty(xlab),xlabel(ax,xlab);end
if nargin>2 && ~isempty(ylab),ylabel(ax,ylab);end
if nargin>3 && ~isempty(caption),title(ax,caption,'FontWeight','bold','HorizontalAlignment','center');end
end

function lg=topLegend(ax,handles,names,ncol)
if nargin<4,ncol=4;end
lg=legend(ax,handles,names,'Location','northoutside','Box','off','NumColumns',min(ncol,numel(names)),...
    'FontSize',max(8,ax.FontSize-1),'AutoUpdate','off');
lg.ItemTokenSize=[28 14];
end

function aa=panels(f,n,m)
delete(findobj(f,'Type','axes'));
layout=tiledlayout(f,n,m,'Padding','compact','TileSpacing','compact');
aa=gobjects(n*m,1);
for p=1:n*m
    aa(p)=nexttile(layout);hold(aa(p),'on');
end
end

% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 水平起步
        h={'Xa','Ya','Xb','Yb','Xc','Yc'};
        xl='Parameter 1'; yl='Parameter 2'; pal='balance';
        D=[
        2.2 0 2.2 0 2.2 0;
        2.14378832 0.0856293265 2.11253032 0.171054935 2.07673105 0.256073594;
        2.0827316 0.166778562 2.00728674 0.33197096 1.91550262 0.494006117;
        2.01722963 0.243269914 1.88668305 0.481339293 1.72365679 0.709118779;
        1.94769162 0.314946809 1.75321051 0.617940776 1.50878531 0.897482695;
        1.8745345 0.381674203 1.60940119 0.740755554 1.27850176 1.05598856;
        1.79818145 0.443338823 1.45779203 0.848970117 1.04022706 1.18239351;
        1.71906022 0.499849322 1.30088995 0.941981668 0.800993734 1.27534457;
        1.63760155 0.551136368 1.14113863 1.0193998 0.567273654 1.33437874;
        1.5542376 0.597152656 0.980887195 1.0810455 0.344832926 1.35990029;
        1.46940029 0.637872838 0.822361248 1.12694757 0.138616799 1.35313656;
        1.38351979 0.673293387 0.667636618 1.15733648 -0.0473336786 1.31607373;
        1.29702289 0.703432383 0.518616059 1.17263586 -0.209932486 1.25137506;
        1.21033149 0.728329222 0.377009175 1.17345167 -0.347067177 1.16228394;
        1.12386107 0.748044266 0.244315767 1.16055929 -0.457586374 1.05251478;
        1.03801922 0.762658406 0.121812747 1.13488873 -0.541258291 0.926134914;
        0.953204182 0.772272574 0.0105447265 1.09750805 -0.598703178 0.787440871;
        0.869803413 0.777007172 -0.0886816838 1.04960542 -0.631303255 0.640832429;
        0.788192264 0.777001451 -0.175299852 0.992469876 -0.641094228 0.490687886;
        0.708732644 0.772412819 -0.248981449 0.927471132 -0.630642896 0.341243865;
        0.631771763 0.763416093 -0.309631208 0.8560387 -0.602915586 0.196482792;
        0.55764093 0.750202689 -0.357378286 0.779640579 -0.561142242 0.0600309198;
        0.486654413 0.73297977 -0.392564396 0.69976179 -0.508680933 -0.0649305501;
        0.419108362 0.711969327 -0.415728978 0.617883043 -0.448887321 -0.175739128;
        0.355279804 0.687407228 -0.427591653 0.535459792 -0.384993282 -0.27030776;
        0.295425704 0.659542206 -0.429032283 0.453901962 -0.319998393 -0.347163423;
        0.239782105 0.628634822 -0.421068972 0.374554583 -0.256577421 -0.405466886;
        0.188563346 0.594956379 -0.40483436 0.298679583 -0.19700628 -0.445013465;
        0.141961351 0.558787807 -0.381550603 0.227438963 -0.143108211 -0.466215133;
        0.100145015 0.520418518 -0.352503422 0.161879555 -0.0962211408 -0.470064833;
        0.0632596529 0.480145231 -0.319015644 0.102919557 -0.0571864497 -0.458084332;
        0.0314265547 0.438270779 -0.282420627 0.0513369969 -0.0263585628 -0.432257402;
        0.00474261151 0.395102897 -0.244036029 0.00776026277 -0.00363409054 -0.394950477;
        -0.0167199638 0.350952994 -0.205138339 -0.027339179 0.0115014534 -0.348823277;
        -0.0329138288 0.306134914 -0.166938666 -0.0536518128 0.0199119197 -0.296732142;
        -0.0438166159 0.260963695 -0.130560401 -0.0710327855 0.0227368608 -0.241628988;
        -0.0494309466 0.215754321 -0.0970195917 -0.0795022823 0.0213094689 -0.186458903;
        -0.0497843578 0.170820482 -0.067209695 -0.0792435701 0.0170700575 -0.134059414;
        -0.0449291386 0.126473336 -0.041894549 -0.0705987455 0.0114795748 -0.0870643744;
        -0.0349420797 0.0830202816 -0.021721573 -0.0540622515 0.00593891686 -0.0478153054;
        -0.0199241355 0.0407637476 -0.00730762398 -0.0302722542 0.00172494427 -0.0182827583;
        -0 0 -0 -0 0 -0;
        ];
    case 2  % 斜向起步
        h={'Xa','Ya','Xb','Yb','Xc','Yc'};
        xl='Parameter 1'; yl='Parameter 2'; pal='tide';
        D=[
        2.02633419 0.700953016 2.02633419 0.700953016 2.02633419 0.700953016;
        1.93380403 0.761912964 1.86525434 0.838156688 1.79359496 0.912406383;
        1.83894362 0.817202771 1.69434614 0.959873269 1.5395179 1.0934148;
        1.74220582 0.866786064 1.51635518 1.06537852 1.27239367 1.24119571;
        1.64404203 0.910648999 1.33397866 1.15416975 1.00021802 1.35388752;
        1.54490058 0.948800045 1.14983122 1.2259658 0.730490553 1.43056165;
        1.44522513 0.981269692 0.966413078 1.28070441 0.470040012 1.47121072;
        1.34545315 1.0081101 0.786080775 1.31853687 0.22487947 1.47671385;
        1.24601439 1.02939464 0.611020811 1.3398202 9.41181285e-05 1.44878048;
        1.14732939 1.04521744 0.443226531 1.34510694 -0.20023686 1.3898748;
        1.04980805 1.05569278 0.28447844 1.33513273 -0.373083893 1.3031231;
        0.953848253 1.06095445 0.136328144 1.3108018 -0.516476673 1.19220706;
        0.859834501 1.06115509 8.60451963e-05 1.27317073 -0.629481426 1.061246;
        0.768136638 1.05646541 -0.123187138 1.22343049 -0.712148271 0.914671409;
        0.679108623 1.0470734 -0.232684988 1.16288724 -0.765431898 0.75709736;
        0.593087364 1.03318341 -0.327856178 1.09294195 -0.791089495 0.593190191;
        0.510391618 1.0150153 -0.408401521 1.01506926 -0.791560339 0.427541022;
        0.431320964 0.992803419 -0.474267384 0.930795732 -0.76983185 0.264544365;
        0.356154841 0.966795613 -0.525635661 0.84167786 -0.729297124 0.108285933;
        0.28515167 0.937252176 -0.562910516 0.749280098 -0.673608962 -0.0375575528;
        0.218548048 0.90444475 -0.586702147 0.655153156 -0.606535356 -0.169804151;
        0.156558025 0.868655203 -0.597807878 0.560812859 -0.531821102 -0.285836095;
        0.0993724599 0.830174475 -0.59719089 0.467719834 -0.453059794 -0.38365128;
        0.0471584682 0.78930139 -0.585956955 0.377260253 -0.373579977 -0.461895835;
        5.89455724e-05 0.746341462 -0.565329542 0.290727895 -0.296348577 -0.519877305;
        -0.041807814 0.701605662 -0.536623677 0.209307712 -0.223894041 -0.557558503;
        -0.0783484151 0.655409191 -0.501218971 0.134061121 -0.158250856 -0.575532599;
        -0.109494568 0.608070226 -0.460532199 0.0659131766 -0.100926322 -0.574980539;
        -0.135203207 0.55990867 -0.415989846 0.0056417831 -0.0528896797 -0.55761234;
        -0.15545652 0.511244902 -0.369000995 -0.0461309382 -0.0145828833 -0.525594229;
        -0.170261885 0.462398518 -0.320930942 -0.0889450315 0.0140483948 -0.481463965;
        -0.179651724 0.413687091 -0.273075864 -0.122506772 0.0335056165 -0.428036964;
        -0.183683262 0.365424935 -0.226638874 -0.146690381 0.0446727648 -0.368306098;
        -0.182438203 0.317921882 -0.18270772 -0.161537381 0.0487394128 -0.305338148;
        -0.176022317 0.271482089 -0.142234329 -0.167253621 0.047115 -0.24216998;
        -0.164564947 0.226402849 -0.106016363 -0.164204016 0.041338095 -0.18170748;
        -0.148218427 0.182973448 -0.0746808302 -0.15290509 0.0329845762 -0.126630179;
        -0.127157421 0.14147404 -0.0486698097 -0.134015424 0.0235787621 -0.0793043247;
        -0.101578189 0.102174559 -0.0282284932 -0.108324158 0.0145117061 -0.0417068755;
        -0.0716977672 0.0653336721 -0.01339735 -0.0767376799 0.00697170736 -0.0153626088;
        -0.0377530841 0.0311977693 -0.004021458 -0.0402647167 0.00189646141 -0.0012961089;
        -0 0 -0 -0 0 0;
        ];
    case 3  % 纵向起步
        h={'Xa','Ya','Xb','Yb','Xc','Yc'};
        xl='Parameter 1'; yl='Parameter 2'; pal='spectrum';
        D=[
        1.53275476 1.29124096 1.53275476 1.29124096 1.53275476 1.29124096;
        1.41851461 1.3179073 1.32349571 1.37293193 1.22728967 1.42469027;
        1.30482688 1.33860863 1.11390554 1.43623269 0.92047715 1.52019733;
        1.19212601 1.35345575 0.906628171 1.48121791 0.620247573 1.57731514;
        1.08083436 1.36257974 0.70414091 1.5081807 0.333738298 1.59654328;
        0.971360823 1.36613122 0.508728173 1.51762301 0.0671509514 1.5792805;
        0.86409954 1.36427965 0.322458753 1.51024365 -0.174356014 1.5277561;
        0.759428619 1.35721245 0.147166733 1.48692409 -0.386738318 1.44494247;
        0.657708951 1.34513414 -0.0155637598 1.44871245 -0.567100277 1.33445165;
        0.559283091 1.32826538 -0.164409858 1.39680557 -0.713693649 1.20041864;
        0.464474197 1.30684204 -0.298317259 1.33252979 -0.825882843 1.04737515;
        0.37358505 1.28111412 -0.416503546 1.25732034 -0.904079356 0.880117109;
        0.286897154 1.25134473 -0.518457553 1.17269994 -0.94964909 0.703569525;
        0.204669906 1.21780894 -0.603934911 1.08025654 -0.964796812 0.522652373;
        0.127139857 1.18079266 -0.672949899 0.981620859 -0.952432556 0.342150912;
        0.054520049 1.14059148 -0.725763822 0.878443674 -0.916025063 0.166593779;
        -0.0130005598 1.09750943 -0.762870149 0.77237336 -0.859447526 0.000141847634;
        -0.0752575819 1.05185784 -0.784976692 0.665033865 -0.786820924 -0.153509437;
        -0.132111601 1.00395401 -0.792985157 0.558003417 -0.702360041 -0.291211988;
        -0.183448483 0.954120022 -0.78796839 0.452794213 -0.610226983 -0.410429459;
        -0.229179599 0.902681468 -0.771145718 0.350833334 -0.51439653 -0.509282752;
        -0.269241951 0.849966161 -0.743856752 0.25344512 -0.418537105 -0.586575876;
        -0.303598219 0.796302884 -0.707534074 0.161835199 -0.325910476 -0.641801909;
        -0.332236711 0.742020119 -0.663675214 0.0770763649 -0.239292569 -0.675129345;
        -0.355171219 0.68744479 -0.613814327 9.6456391e-05 -0.160916947 -0.687369654;
        -0.372440797 0.632901012 -0.559493992 -0.0683316228 -0.0924417433 -0.679927354;
        -0.384109443 0.57870886 -0.502237515 -0.127597644 -0.0349399604 -0.654734369;
        -0.390265697 0.525183154 -0.44352213 -0.177259471 0.0110876834 -0.614170829;
        -0.391022153 0.472632265 -0.384753439 -0.21704611 0.0456789686 -0.560974819;
        -0.386514889 0.421356957 -0.327241425 -0.24685837 0.0693576909 -0.498143854;
        -0.376902816 0.371649247 -0.272178302 -0.266767156 0.0830653066 -0.428831024;
        -0.362366946 0.323791308 -0.220618426 -0.277009415 0.0880799957 -0.3562389;
        -0.343109587 0.27805441 -0.173460425 -0.277981839 0.0859267729 -0.283514284;
        -0.319353461 0.234697896 -0.13143157 -0.270232383 0.0782824905 -0.213646839;
        -0.291340752 0.193968211 -0.0950743189 -0.254449761 0.0668796577 -0.149374503;
        -0.259332092 0.156097971 -0.0647346717 -0.231451043 0.0534129529 -0.0930983558;
        -0.223605476 0.121305091 -0.0405516077 -0.202167545 0.0394521443 -0.0468093344;
        -0.184455124 0.0897919569 -0.0224460316 -0.16762919 0.0263648986 -0.0120288264;
        -0.142190277 0.0617446653 -0.010105779 -0.128947567 0.015252758 0.010235222;
        -0.0971339538 0.0373323123 -0.00295798008 -0.0872979159 0.00690381857 0.0195155059;
        -0.049621651 0.0167063492 -0.000100392226 -0.0439002658 0.00176856899 0.0158951676;
        -0 0 0 -0 0 0;
        ];
end
end
