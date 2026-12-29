function f = atlas_campbell(scenario, palette, source, output, options)
% 坎贝尔图与交叉转速  /  Campbell diagram and crossings    ·   campbell
% 按模态、阶次和转速列出交点，供排查潜在共振
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_campbell(2,'balance',[],'myplot.pdf');
% 例  f = atlas_campbell(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  柔性转子   /   tide   ·   首列为转速，另两列是给定模态频率。与 1–3 倍转频的交点仅表示可能的共振。
%   02  中等刚度   /   spectrum   ·   首列为转速，另两列是给定模态频率。与 1–3 倍转频的交点仅表示可能的共振。
%   03  高刚度   /   prism   ·   首列为转速，另两列是给定模态频率。与 1–3 倍转频的交点仅表示可能的共振。
% 参考入口  https://github.com/python-control/python-control  ·  https://github.com/thomasp85/patchwork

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
o.zoom=[]; o.zoom2=[]; o.focus=1; o.threshold=[]; o.names={}; o.groups={}; o.reference=[];
o.visible='on'; o.dpi=450; o.figsize=[955 460];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='campbell'; s=scenario;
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
rpm=D(:,1);assert(all(diff(rpm)>0),'Use increasing speeds.');
a.Position=[.092 .162 .486 .674];b=axes('Parent',f,'Position',[.692 .162 .282 .674]);hold(b,'on');
handles=gobjects(1,size(D,2)-1);hits=zeros(0,3);ls={'--',':','-.'};
for j=1:3
    ord=rpm*j/60;plot(a,rpm,ord,'Color',[117 134 151]/255,'LineWidth',1.12,'LineStyle',ls{j});
    centerLabel(a,rpm(end)+.014*(rpm(end)-rpm(1)),ord(end),sprintf('%d×',j),9.5,'left');
    for i=1:size(D,2)-1
        res=D(:,i+1)-ord;ids=find(res(1:end-1).*res(2:end)<0 | res(1:end-1)==0);
        for k=reshape(ids,1,[])
            v=rpm(k);if res(k)~=0,v=v-res(k)*(rpm(k+1)-rpm(k))/(res(k+1)-res(k));end
            hits=[hits;i j v];
        end
        if res(end)==0,hits=[hits;i j rpm(end)];end
    end
end
for i=1:size(D,2)-1,handles(i)=drawLine(a,rpm,D(:,i+1),i,h{i+1},false,'LineWidth',2,'LineStyle','-');end
for k=1:size(hits,1)
    i=hits(k,1);j=hits(k,2);u=hits(k,3);plot(a,u,u*j/60,'o','MarkerFaceColor','w','MarkerEdgeColor',P(i,:),'MarkerSize',6.77,'LineWidth',1.48);
end
xlim(a,[rpm(1) rpm(end)]);ylim(a,[0 1.054*max(max(D(:,2:end),[],'all'),rpm(end)*3/60)]);
doubleLegend(a,handles,h(2:end));labelAxes(a,xl,yl);hits=sortrows(hits);
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},max(1,size(hits,1)));
if isempty(hits),centerLabel(b,.5,1,'No crossing');end
for k=1:size(hits,1)
    i=hits(k,1);j=hits(k,2);v=hits(k,3);plot(b,.083,k,'o','MarkerFaceColor',P(i,:),'MarkerEdgeColor',P(i,:),'MarkerSize',6.04);
    centerLabel(b,.274,k,h{i+1},9.48);centerLabel(b,.534,k,sprintf('%d×',j),9.65);centerLabel(b,.81,k,sprintf('%.0f',v),9.9,'center',true);
end
panelName(b,'Interpolated crossings');xlabel(b,'Mode   /   order   /   rpm','FontSize',10);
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
function rowFrame(ax,labels,n,bands)
if nargin<4,bands=true;end
set(ax,'YLim',[.5 n+.5],'YDir','reverse','YTick',[],'TickLabelInterpreter','none');
if ~isempty(labels),set(ax,'YTick',1:n,'YTickLabel',labels);end
if bands
    xlim(ax,xlim(ax));bound=xlim(ax);
    for j=2:2:n
        patch(ax,bound([1 2 2 1]),j+[-.49 -.49 .49 .49],[241 244 248]/255,'EdgeColor','none','HandleVisibility','off');
    end
end
set(ax,'XGrid','on','YGrid','off','GridColor',[215 223 231]/255,'GridAlpha',.68);
end

function panelName(ax,txt)
title(ax,txt,'FontSize',11,'FontWeight','bold','Interpreter','none');
end

function t=centerLabel(ax,x,y,txt,sz,ha,bold)
if nargin<5,sz=9.4;end
if nargin<6,ha='center';end
if nargin<7,bold=false;end
t=text(ax,x,y,txt,'Color','k','FontSize',sz,'VerticalAlignment','middle','HorizontalAlignment',ha,'Interpreter','none');
if bold,t.FontWeight='bold';end
end

function lg=doubleLegend(ax,handles,labels,k)
if nargin<4,k=3;end
p=ax.Position;lg=topLegend(ax,handles,labels,k);lg.ItemTokenSize=[18 12];lg.FontSize=9.7;
ax.Position=p;lg.Units='normalized';q=lg.Position;
lg.Position=[p(1)+(p(3)-q(3))/2 p(2)+p(4)+.011 q(3:4)];
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 柔性转子
        h={'RPM','Mode1','Mode2'};
        xl='Speed (rpm)'; yl='Frequency (Hz)'; pal='tide';
        D=[
        0 41 108;
        50 41.06 108.15;
        100 41.12 108.3;
        150 41.18 108.45;
        200 41.24 108.6;
        250 41.3 108.75;
        300 41.36 108.9;
        350 41.42 109.05;
        400 41.48 109.2;
        450 41.54 109.35;
        500 41.6 109.5;
        550 41.66 109.65;
        600 41.72 109.8;
        650 41.78 109.95;
        700 41.84 110.1;
        750 41.9 110.25;
        800 41.96 110.4;
        850 42.02 110.55;
        900 42.08 110.7;
        950 42.14 110.85;
        1000 42.2 111;
        1050 42.26 111.15;
        1100 42.32 111.3;
        1150 42.38 111.45;
        1200 42.44 111.6;
        1250 42.5 111.75;
        1300 42.56 111.9;
        1350 42.62 112.05;
        1400 42.68 112.2;
        1450 42.74 112.35;
        1500 42.8 112.5;
        1550 42.86 112.65;
        1600 42.92 112.8;
        1650 42.98 112.95;
        1700 43.04 113.1;
        1750 43.1 113.25;
        1800 43.16 113.4;
        1850 43.22 113.55;
        1900 43.28 113.7;
        1950 43.34 113.85;
        2000 43.4 114;
        2050 43.46 114.15;
        2100 43.52 114.3;
        2150 43.58 114.45;
        2200 43.64 114.6;
        2250 43.7 114.75;
        2300 43.76 114.9;
        2350 43.82 115.05;
        2400 43.88 115.2;
        2450 43.94 115.35;
        2500 44 115.5;
        2550 44.06 115.65;
        2600 44.12 115.8;
        2650 44.18 115.95;
        2700 44.24 116.1;
        2750 44.3 116.25;
        2800 44.36 116.4;
        2850 44.42 116.55;
        2900 44.48 116.7;
        2950 44.54 116.85;
        3000 44.6 117;
        3050 44.66 117.15;
        3100 44.72 117.3;
        3150 44.78 117.45;
        3200 44.84 117.6;
        3250 44.9 117.75;
        3300 44.96 117.9;
        3350 45.02 118.05;
        3400 45.08 118.2;
        3450 45.14 118.35;
        3500 45.2 118.5;
        3550 45.26 118.65;
        3600 45.32 118.8;
        3650 45.38 118.95;
        3700 45.44 119.1;
        3750 45.5 119.25;
        3800 45.56 119.4;
        3850 45.62 119.55;
        3900 45.68 119.7;
        3950 45.74 119.85;
        4000 45.8 120;
        4050 45.86 120.15;
        4100 45.92 120.3;
        4150 45.98 120.45;
        4200 46.04 120.6;
        4250 46.1 120.75;
        4300 46.16 120.9;
        4350 46.22 121.05;
        4400 46.28 121.2;
        4450 46.34 121.35;
        4500 46.4 121.5;
        4550 46.46 121.65;
        4600 46.52 121.8;
        4650 46.58 121.95;
        4700 46.64 122.1;
        4750 46.7 122.25;
        4800 46.76 122.4;
        4850 46.82 122.55;
        4900 46.88 122.7;
        4950 46.94 122.85;
        5000 47 123;
        5050 47.06 123.15;
        5100 47.12 123.3;
        5150 47.18 123.45;
        5200 47.24 123.6;
        5250 47.3 123.75;
        5300 47.36 123.9;
        5350 47.42 124.05;
        5400 47.48 124.2;
        5450 47.54 124.35;
        5500 47.6 124.5;
        5550 47.66 124.65;
        5600 47.72 124.8;
        5650 47.78 124.95;
        5700 47.84 125.1;
        5750 47.9 125.25;
        5800 47.96 125.4;
        5850 48.02 125.55;
        5900 48.08 125.7;
        5950 48.14 125.85;
        6000 48.2 126;
        ];
    case 2  % 中等刚度
        h={'RPM','Mode1','Mode2'};
        xl='Speed (rpm)'; yl='Frequency (Hz)'; pal='spectrum';
        D=[
        0 55 128;
        50 55.06 128.15;
        100 55.12 128.3;
        150 55.18 128.45;
        200 55.24 128.6;
        250 55.3 128.75;
        300 55.36 128.9;
        350 55.42 129.05;
        400 55.48 129.2;
        450 55.54 129.35;
        500 55.6 129.5;
        550 55.66 129.65;
        600 55.72 129.8;
        650 55.78 129.95;
        700 55.84 130.1;
        750 55.9 130.25;
        800 55.96 130.4;
        850 56.02 130.55;
        900 56.08 130.7;
        950 56.14 130.85;
        1000 56.2 131;
        1050 56.26 131.15;
        1100 56.32 131.3;
        1150 56.38 131.45;
        1200 56.44 131.6;
        1250 56.5 131.75;
        1300 56.56 131.9;
        1350 56.62 132.05;
        1400 56.68 132.2;
        1450 56.74 132.35;
        1500 56.8 132.5;
        1550 56.86 132.65;
        1600 56.92 132.8;
        1650 56.98 132.95;
        1700 57.04 133.1;
        1750 57.1 133.25;
        1800 57.16 133.4;
        1850 57.22 133.55;
        1900 57.28 133.7;
        1950 57.34 133.85;
        2000 57.4 134;
        2050 57.46 134.15;
        2100 57.52 134.3;
        2150 57.58 134.45;
        2200 57.64 134.6;
        2250 57.7 134.75;
        2300 57.76 134.9;
        2350 57.82 135.05;
        2400 57.88 135.2;
        2450 57.94 135.35;
        2500 58 135.5;
        2550 58.06 135.65;
        2600 58.12 135.8;
        2650 58.18 135.95;
        2700 58.24 136.1;
        2750 58.3 136.25;
        2800 58.36 136.4;
        2850 58.42 136.55;
        2900 58.48 136.7;
        2950 58.54 136.85;
        3000 58.6 137;
        3050 58.66 137.15;
        3100 58.72 137.3;
        3150 58.78 137.45;
        3200 58.84 137.6;
        3250 58.9 137.75;
        3300 58.96 137.9;
        3350 59.02 138.05;
        3400 59.08 138.2;
        3450 59.14 138.35;
        3500 59.2 138.5;
        3550 59.26 138.65;
        3600 59.32 138.8;
        3650 59.38 138.95;
        3700 59.44 139.1;
        3750 59.5 139.25;
        3800 59.56 139.4;
        3850 59.62 139.55;
        3900 59.68 139.7;
        3950 59.74 139.85;
        4000 59.8 140;
        4050 59.86 140.15;
        4100 59.92 140.3;
        4150 59.98 140.45;
        4200 60.04 140.6;
        4250 60.1 140.75;
        4300 60.16 140.9;
        4350 60.22 141.05;
        4400 60.28 141.2;
        4450 60.34 141.35;
        4500 60.4 141.5;
        4550 60.46 141.65;
        4600 60.52 141.8;
        4650 60.58 141.95;
        4700 60.64 142.1;
        4750 60.7 142.25;
        4800 60.76 142.4;
        4850 60.82 142.55;
        4900 60.88 142.7;
        4950 60.94 142.85;
        5000 61 143;
        5050 61.06 143.15;
        5100 61.12 143.3;
        5150 61.18 143.45;
        5200 61.24 143.6;
        5250 61.3 143.75;
        5300 61.36 143.9;
        5350 61.42 144.05;
        5400 61.48 144.2;
        5450 61.54 144.35;
        5500 61.6 144.5;
        5550 61.66 144.65;
        5600 61.72 144.8;
        5650 61.78 144.95;
        5700 61.84 145.1;
        5750 61.9 145.25;
        5800 61.96 145.4;
        5850 62.02 145.55;
        5900 62.08 145.7;
        5950 62.14 145.85;
        6000 62.2 146;
        ];
    case 3  % 高刚度
        h={'RPM','Mode1','Mode2'};
        xl='Speed (rpm)'; yl='Frequency (Hz)'; pal='prism';
        D=[
        0 69 148;
        50 69.06 148.15;
        100 69.12 148.3;
        150 69.18 148.45;
        200 69.24 148.6;
        250 69.3 148.75;
        300 69.36 148.9;
        350 69.42 149.05;
        400 69.48 149.2;
        450 69.54 149.35;
        500 69.6 149.5;
        550 69.66 149.65;
        600 69.72 149.8;
        650 69.78 149.95;
        700 69.84 150.1;
        750 69.9 150.25;
        800 69.96 150.4;
        850 70.02 150.55;
        900 70.08 150.7;
        950 70.14 150.85;
        1000 70.2 151;
        1050 70.26 151.15;
        1100 70.32 151.3;
        1150 70.38 151.45;
        1200 70.44 151.6;
        1250 70.5 151.75;
        1300 70.56 151.9;
        1350 70.62 152.05;
        1400 70.68 152.2;
        1450 70.74 152.35;
        1500 70.8 152.5;
        1550 70.86 152.65;
        1600 70.92 152.8;
        1650 70.98 152.95;
        1700 71.04 153.1;
        1750 71.1 153.25;
        1800 71.16 153.4;
        1850 71.22 153.55;
        1900 71.28 153.7;
        1950 71.34 153.85;
        2000 71.4 154;
        2050 71.46 154.15;
        2100 71.52 154.3;
        2150 71.58 154.45;
        2200 71.64 154.6;
        2250 71.7 154.75;
        2300 71.76 154.9;
        2350 71.82 155.05;
        2400 71.88 155.2;
        2450 71.94 155.35;
        2500 72 155.5;
        2550 72.06 155.65;
        2600 72.12 155.8;
        2650 72.18 155.95;
        2700 72.24 156.1;
        2750 72.3 156.25;
        2800 72.36 156.4;
        2850 72.42 156.55;
        2900 72.48 156.7;
        2950 72.54 156.85;
        3000 72.6 157;
        3050 72.66 157.15;
        3100 72.72 157.3;
        3150 72.78 157.45;
        3200 72.84 157.6;
        3250 72.9 157.75;
        3300 72.96 157.9;
        3350 73.02 158.05;
        3400 73.08 158.2;
        3450 73.14 158.35;
        3500 73.2 158.5;
        3550 73.26 158.65;
        3600 73.32 158.8;
        3650 73.38 158.95;
        3700 73.44 159.1;
        3750 73.5 159.25;
        3800 73.56 159.4;
        3850 73.62 159.55;
        3900 73.68 159.7;
        3950 73.74 159.85;
        4000 73.8 160;
        4050 73.86 160.15;
        4100 73.92 160.3;
        4150 73.98 160.45;
        4200 74.04 160.6;
        4250 74.1 160.75;
        4300 74.16 160.9;
        4350 74.22 161.05;
        4400 74.28 161.2;
        4450 74.34 161.35;
        4500 74.4 161.5;
        4550 74.46 161.65;
        4600 74.52 161.8;
        4650 74.58 161.95;
        4700 74.64 162.1;
        4750 74.7 162.25;
        4800 74.76 162.4;
        4850 74.82 162.55;
        4900 74.88 162.7;
        4950 74.94 162.85;
        5000 75 163;
        5050 75.06 163.15;
        5100 75.12 163.3;
        5150 75.18 163.45;
        5200 75.24 163.6;
        5250 75.3 163.75;
        5300 75.36 163.9;
        5350 75.42 164.05;
        5400 75.48 164.2;
        5450 75.54 164.35;
        5500 75.6 164.5;
        5550 75.66 164.65;
        5600 75.72 164.8;
        5650 75.78 164.95;
        5700 75.84 165.1;
        5750 75.9 165.25;
        5800 75.96 165.4;
        5850 76.02 165.55;
        5900 76.08 165.7;
        5950 76.14 165.85;
        6000 76.2 166;
        ];
end
end
