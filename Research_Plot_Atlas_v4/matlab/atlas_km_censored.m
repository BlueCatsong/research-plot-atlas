function f = atlas_km_censored(scenario, palette, source, output, options)
% 含删失的生存曲线  /  Kaplan–Meier with censoring    ·   km_censored
% 从时间、事件及分组计算生存概率，单列删失点和风险人数
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_km_censored(2,'balance',[],'myplot.pdf');
% 例  f = atlas_km_censored(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  较少删失   /   bloom   ·   每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。
%   02  集中事件   /   coral   ·   每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。
%   03  早期风险   /   wash   ·   每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。
% 参考入口  https://docs.scipy.org/doc/scipy/reference/stats.html  ·  https://matplotlib.org/stable/gallery/statistics/index.html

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
o.visible='on'; o.dpi=450; o.figsize=[728 459];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='km_censored'; s=scenario;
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
groups=unique(D(:,3));tmax=max(D(:,1))*1.04;km=strcmp(key,'km_censored');riskT=linspace(0,floor(tmax),5);
if km
    a.Position=[.03+.95*.16/1.22 .405 .95/1.22 .46];
    % 在险人数各列与上方的时间轴刻度对齐，表名和组名在表格内。
    b=axes('Parent',f,'Position',[.03 .045 .95 .208]);hold(b,'on');xlim(b,[-.16 1.06]*tmax);ylim(b,[.37 numel(groups)+1.65]);axis(b,'off');
    plot(b,xlim(b),(numel(groups)+.48)*[1 1],'k-','LineWidth',.65);
    text(b,-.085*tmax,numel(groups)+1,'At risk','HorizontalAlignment','center','FontWeight','bold','FontSize',9);
    for t=riskT,text(b,t,numel(groups)+1,sprintf('%g h',t),'HorizontalAlignment','center','FontSize',9,'FontWeight','bold');end
end
L=gobjects(1,numel(groups));labs=cell(size(L));
for i=1:numel(groups)
    g=groups(i);z=D(D(:,3)==g,1);event=D(D(:,3)==g,2);
    times=unique(z);at=sum(z'>=times,2);d=sum(z'==times & event'==1,2);
    if km,value=[1;cumprod(1-d./at)];else,value=[0;cumsum(d./at)];end
    [xx,yy]=stepCoords([0;times],value);labs{i}=sprintf('G%d',g);
    L(i)=drawLine(a,xx,yy,i,labs{i},false);
    if km
        c=z(event==0);[~,loc]=ismember(c,times);
        plot(a,c,value(loc+1),'+','Color',P(i,:),'MarkerSize',6.4,'LineWidth',1.1);
        text(b,-.085*tmax,numel(groups)+1-i,labs{i},'HorizontalAlignment','center','Color','k','FontWeight','bold','FontSize',9);
        for t=riskT,text(b,t,numel(groups)+1-i,num2str(sum(z>=t)),'HorizontalAlignment','center','Color','k','FontSize',9);end
    end
end
xlim(a,[0 tmax]);topLegend(a,L,labs,3);
if km
    ylim(a,[0 1.04]);xticks(a,riskT);labelAxes(a,xl,'Survival probability');a.Position=[.03+.95*.16/1.22 .405 .95/1.22 .46];
else
    labelAxes(a,xl,'Cumulative hazard');
end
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
function [xx,yy]=stepCoords(x,y)
xx=repelem(x(:),2);yy=repelem(y(:),2);xx=xx(2:end);yy=yy(1:end-1);
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 较少删失
        h={'Time','Event','Group'};
        xl='Time (h)'; yl='Probability'; pal='bloom';
        D=[
        6.67415316 1 1;
        14.0756578 1 1;
        2.72012475 1 1;
        3.9537449 1 1;
        4.09493219 1 1;
        14.0756089 1 1;
        5.20270327 1 1;
        12.9026094 1 1;
        12.1908654 1 1;
        10.0096587 0 1;
        1.52291267 1 1;
        3.31241597 1 1;
        2.13829848 1 1;
        4.17654059 1 1;
        7.69341185 1 1;
        3.80629403 1 1;
        3.87817673 1 1;
        5.1862543 1 1;
        18.2996267 1 1;
        8.52119807 1 1;
        1.26759939 1 1;
        4.08617311 1 1;
        9.06753502 1 1;
        14.397218 1 1;
        7.35694774 0 1;
        6.92987133 1 1;
        4.93676333 1 1;
        8.4967966 1 1;
        4.47282167 1 1;
        0.242830516 1 1;
        12.9086686 0 1;
        1.97896461 1 1;
        8.04476392 1 1;
        4.32013902 1 1;
        6.6981285 1 1;
        8.31249627 1 1;
        3.41461622 1 1;
        6.05335839 1 1;
        5.54504754 1 1;
        10.5329679 0 1;
        8.0943811 1 1;
        9.04048884 1 1;
        12.0518468 1 1;
        2.66840566 1 1;
        14.5414143 1 1;
        0.0740685055 1 1;
        6.82849564 1 1;
        0.949749045 1 1;
        20.5694198 1 1;
        6.45469895 1 1;
        6.62199127 1 1;
        10.1882064 1 1;
        0.982986714 1 1;
        2.29393055 1 1;
        4.18537362 1 1;
        2.35291079 1 1;
        4.67988622 1 1;
        2.87293253 1 1;
        1.52629846 1 1;
        9.16433315 0 1;
        0.383355338 1 1;
        3.29324058 1 1;
        3.06368978 1 1;
        4.57971116 1 1;
        5.62268503 0 1;
        9.31325596 0 1;
        1.07220533 1 1;
        0.221637461 1 1;
        6.76497023 0 1;
        0.451513429 1 1;
        3.14459678 1 2;
        3.91212577 1 2;
        11.6734031 1 2;
        6.52870106 1 2;
        28.2073701 1 2;
        27.3525066 0 2;
        22.5969869 0 2;
        25.9909899 0 2;
        0.742564796 1 2;
        6.84966709 1 2;
        13.0598739 1 2;
        7.50612144 1 2;
        4.72666646 1 2;
        0.70805885 1 2;
        10.3302575 1 2;
        6.88110128 0 2;
        16.2202682 1 2;
        12.9674784 0 2;
        18.3148156 1 2;
        16.6149877 1 2;
        13.8415492 1 2;
        10.9677456 1 2;
        9.19732674 1 2;
        1.72514836 1 2;
        5.04830587 0 2;
        6.51633352 1 2;
        4.23664087 1 2;
        11.3893067 1 2;
        18.1238386 0 2;
        5.7410563 1 2;
        11.8955632 1 2;
        4.35735268 1 2;
        3.87045073 1 2;
        16.622268 0 2;
        12.2044347 0 2;
        4.88080103 1 2;
        8.27120987 1 2;
        13.6124946 0 2;
        12.840679 1 2;
        9.86111214 1 2;
        11.5816394 0 2;
        16.5835919 0 2;
        14.3305612 0 2;
        4.22623847 1 2;
        5.67856172 1 2;
        1.11970097 1 2;
        8.46658976 1 2;
        0.980077694 1 2;
        20.5162627 0 2;
        9.73347093 1 2;
        6.66119487 1 2;
        14.0437257 0 2;
        4.40286419 1 2;
        12.3717472 0 2;
        4.05293034 1 2;
        7.97805732 0 2;
        16.2890817 1 2;
        12.1391798 0 2;
        20.8581825 0 2;
        20.2587794 1 2;
        2.7097833 1 2;
        2.5889882 1 2;
        2.33067872 1 2;
        5.67705024 1 2;
        1.58887691 1 2;
        3.91785434 1 2;
        4.91209262 1 2;
        5.95738395 1 2;
        8.85147505 1 2;
        1.95672424 1 2;
        5.74030108 1 3;
        20.2941965 1 3;
        10.5318586 1 3;
        6.10692113 1 3;
        6.04892668 0 3;
        24.9102493 0 3;
        1.72768197 1 3;
        32.4740063 0 3;
        1.60682467 1 3;
        21.3683977 1 3;
        12.7368102 1 3;
        5.35926362 0 3;
        36.5640081 0 3;
        20.5325342 0 3;
        19.3094016 1 3;
        25.7570048 1 3;
        13.1088248 0 3;
        3.69656695 1 3;
        11.6801329 1 3;
        12.4931623 1 3;
        22.1064212 1 3;
        20.0440791 1 3;
        13.4149711 1 3;
        8.82333637 1 3;
        33.0852914 0 3;
        1.03316721 1 3;
        8.71533328 0 3;
        9.29987154 1 3;
        13.4747727 1 3;
        6.33556464 1 3;
        2.5319288 1 3;
        10.8316607 1 3;
        4.6559292 1 3;
        15.5452746 1 3;
        4.6979107 1 3;
        2.17223377 1 3;
        15.315094 0 3;
        5.81541145 1 3;
        5.92482272 1 3;
        0.0889302379 1 3;
        9.26018219 0 3;
        2.00723567 1 3;
        5.83158547 1 3;
        15.423837 0 3;
        10.1337309 0 3;
        7.19769117 0 3;
        33.6837848 0 3;
        6.10278461 1 3;
        0.383168057 1 3;
        19.0449784 0 3;
        9.05909143 1 3;
        12.3668983 1 3;
        4.90225785 1 3;
        5.80414913 1 3;
        0.979957098 1 3;
        2.92380062 1 3;
        8.02921586 1 3;
        6.06108256 1 3;
        10.5694876 1 3;
        27.0183676 0 3;
        9.73879658 1 3;
        4.65669683 1 3;
        7.08046825 1 3;
        7.40562854 1 3;
        10.1786055 0 3;
        20.9186002 0 3;
        0.728180058 1 3;
        0.378026107 1 3;
        9.83333417 1 3;
        22.3071847 0 3;
        ];
    case 2  % 集中事件
        h={'Time','Event','Group'};
        xl='Time (h)'; yl='Probability'; pal='coral';
        D=[
        5.07017712 0 1;
        5.73968248 1 1;
        3.45920233 1 1;
        9.61288962 0 1;
        5.3307697 0 1;
        3.21900007 1 1;
        7.4810358 1 1;
        7.21818258 1 1;
        10.0074067 1 1;
        7.88910963 1 1;
        4.47044651 1 1;
        4.77943604 1 1;
        4.50540052 1 1;
        0.239188677 1 1;
        7.30883574 1 1;
        12.3008126 1 1;
        5.14135796 1 1;
        16.462055 1 1;
        12.4269215 1 1;
        10.1760675 0 1;
        10.2166701 1 1;
        2.09720892 1 1;
        16.1175374 1 1;
        9.67053934 1 1;
        6.30734965 1 1;
        9.26758734 0 1;
        7.51910287 1 1;
        5.0386614 1 1;
        4.31114543 1 1;
        4.36781015 1 1;
        6.41134234 1 1;
        9.98529005 1 1;
        11.9836452 1 1;
        5.40533125 0 1;
        10.5885804 1 1;
        5.54200457 1 1;
        2.50274273 1 1;
        3.66485912 1 1;
        9.86096946 0 1;
        3.35113344 1 1;
        6.48736882 1 1;
        9.56872008 1 1;
        2.04768989 1 1;
        8.88061723 1 1;
        5.71200071 1 1;
        5.52160895 1 1;
        6.51432407 1 1;
        8.44213029 0 1;
        8.46698189 0 1;
        4.8087091 1 1;
        8.74666044 1 1;
        0.597776447 1 1;
        11.324473 0 1;
        12.7479599 1 1;
        7.50337195 1 1;
        4.42625254 1 1;
        11.9957143 1 1;
        4.53908547 1 1;
        2.08806287 1 1;
        4.74504228 1 1;
        8.54443392 1 1;
        7.38721694 0 1;
        5.25573708 1 1;
        4.22172817 1 1;
        5.96732235 0 1;
        6.04401073 1 1;
        3.58605215 1 1;
        4.21678986 1 1;
        7.16093157 1 1;
        10.6972328 1 1;
        10.2421145 1 2;
        9.18478152 1 2;
        20.0473365 0 2;
        3.50116163 1 2;
        5.27936141 1 2;
        6.34719897 1 2;
        7.20192951 1 2;
        3.68327412 1 2;
        12.1043157 1 2;
        11.051752 1 2;
        9.66859004 1 2;
        14.5550839 0 2;
        12.2702915 1 2;
        6.8727762 0 2;
        8.27661614 0 2;
        6.789961 0 2;
        4.20447427 1 2;
        7.52704206 1 2;
        6.67992747 0 2;
        6.84537282 0 2;
        4.80555269 1 2;
        2.37652386 1 2;
        7.38835027 0 2;
        16.6928448 0 2;
        8.80070129 0 2;
        11.3010144 0 2;
        11.7911044 0 2;
        20.8213838 1 2;
        5.47041568 0 2;
        7.15013624 0 2;
        11.3331801 1 2;
        10.1478781 1 2;
        4.38989012 1 2;
        11.4026951 1 2;
        7.88688787 1 2;
        2.57443127 1 2;
        7.86511772 1 2;
        5.70312467 0 2;
        9.30673473 1 2;
        12.9471206 1 2;
        3.61985552 1 2;
        5.51609399 0 2;
        9.28539251 0 2;
        6.34104491 1 2;
        5.76443356 0 2;
        12.7559118 0 2;
        6.48602263 1 2;
        10.6201142 1 2;
        8.78126211 0 2;
        12.7470229 1 2;
        15.3117968 0 2;
        10.5856028 0 2;
        9.04456992 1 2;
        6.58237484 1 2;
        6.72826383 1 2;
        3.89326331 1 2;
        5.53981241 1 2;
        12.1166395 1 2;
        9.94087058 0 2;
        3.07540828 1 2;
        5.78232701 1 2;
        15.3664244 0 2;
        6.58718756 0 2;
        9.14018119 1 2;
        6.44847743 1 2;
        6.16082967 0 2;
        14.1309495 1 2;
        9.2677068 0 2;
        2.72936783 1 2;
        17.4576741 0 2;
        3.14748446 1 3;
        15.8599441 1 3;
        8.48953245 0 3;
        12.13503 0 3;
        15.4975493 1 3;
        8.32174483 0 3;
        11.14204 1 3;
        1.85858804 1 3;
        12.4775601 1 3;
        16.0200949 0 3;
        9.94153425 0 3;
        11.7790623 0 3;
        6.98790254 1 3;
        8.399227 1 3;
        1.96164899 1 3;
        4.57076835 1 3;
        6.34077655 0 3;
        13.4322521 0 3;
        9.12089214 1 3;
        5.64761645 0 3;
        4.43207918 1 3;
        6.08494799 0 3;
        18.5309793 0 3;
        4.93227779 1 3;
        5.41793421 0 3;
        5.53597213 1 3;
        7.37781866 0 3;
        3.2230983 1 3;
        12.0732427 0 3;
        8.99106107 1 3;
        10.1091067 1 3;
        14.5865559 1 3;
        5.6149603 0 3;
        7.07690651 1 3;
        11.286783 0 3;
        9.34727839 1 3;
        5.25990116 0 3;
        4.50863735 1 3;
        8.28159503 0 3;
        6.54441814 1 3;
        17.4774045 1 3;
        6.90342541 0 3;
        9.40833783 0 3;
        8.79234395 1 3;
        13.0120507 0 3;
        14.1608751 1 3;
        6.21561146 1 3;
        15.4692186 0 3;
        13.3555318 0 3;
        6.98232614 1 3;
        15.9143483 0 3;
        5.04515014 1 3;
        12.1832252 0 3;
        10.3508457 0 3;
        9.29942967 1 3;
        8.65905295 0 3;
        6.99117566 0 3;
        10.588569 1 3;
        5.16192231 0 3;
        16.2910098 0 3;
        18.293503 1 3;
        5.96758821 1 3;
        14.1393836 0 3;
        11.0069934 0 3;
        6.02342313 0 3;
        18.2045124 0 3;
        1.43305272 1 3;
        11.0603067 0 3;
        5.14417593 1 3;
        16.046266 0 3;
        ];
    case 3  % 早期风险
        h={'Time','Event','Group'};
        xl='Time (h)'; yl='Probability'; pal='wash';
        D=[
        1.4485816 1 1;
        11.6105694 0 1;
        6.57203382 0 1;
        2.93972301 1 1;
        0.211391925 1 1;
        6.25522181 1 1;
        4.75807323 1 1;
        1.42458883 1 1;
        2.71594191 1 1;
        0.40483915 1 1;
        1.41004341 1 1;
        7.55567066 0 1;
        1.08362443 1 1;
        0.290187069 1 1;
        7.24830139 1 1;
        14.7542678 0 1;
        12.0242154 0 1;
        8.91295523 0 1;
        0.584424793 1 1;
        5.96817814 1 1;
        9.45538156 1 1;
        5.2617823 0 1;
        2.77676157 1 1;
        14.1655314 0 1;
        1.08095 1 1;
        10.4432768 1 1;
        9.43129364 0 1;
        1.30425255 1 1;
        7.17502312 0 1;
        5.66895428 1 1;
        1.56086014 1 1;
        13.0017335 0 1;
        0.22607008 1 1;
        3.00148836 1 1;
        11.175813 0 1;
        2.10073554 1 1;
        5.59182649 1 1;
        1.95479626 1 1;
        5.19952911 1 1;
        3.84758101 1 1;
        3.34276974 1 1;
        0.000208473438 1 1;
        9.05567223 0 1;
        6.41595865 0 1;
        0.832680548 1 1;
        8.31665127 0 1;
        1.19241436 1 1;
        5.22447337 0 1;
        0.861549283 1 1;
        0.300950321 1 1;
        6.73351273 0 1;
        3.26148189 1 1;
        2.34562932 1 1;
        0.211578767 1 1;
        1.81453687 1 1;
        0.694755924 1 1;
        0.418109679 1 1;
        2.27968332 1 1;
        3.07183649 1 1;
        9.07465416 0 1;
        6.81024119 1 1;
        0.180767434 1 1;
        6.10940239 1 1;
        7.02439886 1 1;
        12.8275037 0 1;
        13.0064729 0 1;
        7.46360275 1 1;
        7.77406868 1 1;
        4.28400925 1 1;
        15.0964197 0 1;
        6.08992859 0 2;
        5.76783974 0 2;
        2.44578738 1 2;
        8.25290237 1 2;
        1.72981016 1 2;
        6.93778648 1 2;
        12.7391032 1 2;
        15.2836315 0 2;
        6.86422986 0 2;
        5.26070858 0 2;
        3.69782752 1 2;
        5.82398129 0 2;
        7.65250481 1 2;
        0.0187985202 1 2;
        12.4384293 0 2;
        9.42731875 0 2;
        3.7392425 1 2;
        10.1774836 0 2;
        9.62310371 1 2;
        3.09781957 1 2;
        3.10520994 1 2;
        5.46950743 1 2;
        7.90921557 1 2;
        3.79730148 1 2;
        3.68738086 1 2;
        8.28710708 1 2;
        14.0638573 0 2;
        6.82143976 0 2;
        12.8585213 1 2;
        13.6749083 0 2;
        14.8885245 0 2;
        5.0914513 1 2;
        12.9959934 0 2;
        9.31636805 0 2;
        12.9364964 0 2;
        3.82319612 1 2;
        5.85771099 0 2;
        1.85253181 1 2;
        12.3902344 0 2;
        10.8296315 0 2;
        6.96788807 1 2;
        3.0462841 1 2;
        9.20500019 1 2;
        4.89874558 1 2;
        14.8835279 0 2;
        12.5076407 1 2;
        12.6594175 0 2;
        8.51478284 0 2;
        2.04730401 1 2;
        13.826155 0 2;
        7.72844 0 2;
        9.23863489 0 2;
        0.240674259 1 2;
        4.14207785 1 2;
        7.95371898 0 2;
        7.07436271 1 2;
        4.82239347 1 2;
        11.221242 0 2;
        2.33746548 1 2;
        9.75733577 0 2;
        15.4788214 0 2;
        6.49581347 1 2;
        15.6000543 0 2;
        9.55124077 1 2;
        3.03214768 1 2;
        1.63886576 1 2;
        6.00215533 1 2;
        6.10526589 0 2;
        12.4188915 0 2;
        8.93917482 0 2;
        9.92200609 0 3;
        7.37926794 1 3;
        5.76720752 0 3;
        0.690790632 1 3;
        7.89293726 1 3;
        4.26583172 1 3;
        2.94954815 1 3;
        2.91860434 1 3;
        4.52753471 1 3;
        11.4237679 0 3;
        5.07493378 1 3;
        7.57548914 0 3;
        0.287485812 1 3;
        3.94291178 1 3;
        12.9010954 0 3;
        5.07596409 1 3;
        14.4592828 0 3;
        11.3478698 0 3;
        1.14146554 1 3;
        1.80743923 1 3;
        2.28146409 1 3;
        2.87317808 1 3;
        8.25078894 1 3;
        0.433325246 1 3;
        6.2331544 0 3;
        4.97678926 1 3;
        14.2415097 0 3;
        11.5411542 1 3;
        0.205966063 1 3;
        0.71357556 1 3;
        14.6555717 0 3;
        7.32837682 0 3;
        0.807254375 1 3;
        5.03694919 1 3;
        8.26256206 0 3;
        12.7607394 0 3;
        8.44054425 1 3;
        4.98319333 1 3;
        1.90615183 1 3;
        7.73531585 0 3;
        4.59248674 1 3;
        2.48276984 1 3;
        5.35778187 1 3;
        12.5254081 0 3;
        7.67318488 0 3;
        7.841772 0 3;
        9.31675949 0 3;
        12.1142997 0 3;
        1.25588984 1 3;
        7.98213538 0 3;
        5.95855245 0 3;
        10.3447547 0 3;
        10.6577309 0 3;
        12.1107254 0 3;
        9.94756798 0 3;
        11.8100855 0 3;
        8.55928901 0 3;
        1.52235328 1 3;
        7.76916785 0 3;
        13.2329796 0 3;
        0.00703843303 1 3;
        1.67041021 1 3;
        3.00582624 1 3;
        4.71628849 1 3;
        5.3877029 0 3;
        3.5668493 1 3;
        4.18040582 1 3;
        8.43202354 0 3;
        7.84586686 0 3;
        7.44205847 0 3;
        ];
end
end
