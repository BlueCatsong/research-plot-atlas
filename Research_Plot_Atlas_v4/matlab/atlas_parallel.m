function f = atlas_parallel(scenario, palette, source, output, options)
% 平行坐标与逐项领先差  /  Parallel coordinates and gaps    ·   parallel
% 同向量表的指标轮廓与相对逐项最高分的差距
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_parallel(2,'balance',[],'myplot.pdf');
% 例  f = atlas_parallel(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  速度优先   /   tide   ·   每行一个方案，各列指标事先转换到 0–1，数值越大越好。
%   02  均衡指标   /   spectrum   ·   每行一个方案，各列指标事先转换到 0–1，数值越大越好。
%   03  精度优先   /   prism   ·   每行一个方案，各列指标事先转换到 0–1，数值越大越好。
%   04  多模型指标权衡   /   mineral   ·   每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。
%   05  巡检性能指标   /   spectrum   ·   每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。
%   06  导航与能耗评分   /   fusion   ·   每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。
% 参考入口  https://python-graph-gallery.com/parallel-plot/  ·  https://github.com/jokergoo/ComplexHeatmap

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
o.visible='on'; o.dpi=450; o.figsize=[891 540];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='parallel'; s=scenario;
assert(isscalar(s) && s>=1 && s<=6 && fix(s)==s,'Unknown case.');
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
scoreCheck(D);[n,m]=size(D);names=condNames(o.names,n);
a.Position=[.112 .475 .852 .421];b=axes('Parent',f,'Position',[.112 .118 .852 .267]);hold(b,'on');
set(a,'XLim',[.5 m+.5],'YLim',[-.025 1.035],'XTick',1:m,'XTickLabel',{},'YTick',[0 .25 .5 .75 1],'YGrid','on');
for j=1:m
    plot(a,[j j],[0 1],'Color',[196 206 217]/255,'LineWidth',1);
    plot(a,[j j],[min(D(:,j)) max(D(:,j))],'Color',[225 231 239]/255,'LineWidth',9);
end
handles=gobjects(1,n);mk={'o','s','^','d','p'};ls={'-','--','-.',':'};
for i=1:n
    fc=P(i,:);if mod(i,2)==0,fc=[1 1 1];end
    handles(i)=plot(a,1:m,D(i,:),'LineStyle',ls{mod(i-1,4)+1},'Marker',mk{mod(i-1,5)+1},'MarkerEdgeColor',P(i,:),'MarkerFaceColor',fc,'Color',P(i,:),'LineWidth',1.95,'MarkerSize',6.3);
end
doubleLegend(a,handles,names,n);ylabel(a,yl);
chipTable(b,D-max(D,[],1),repmat(P(1,:),m,1),names,h,'%.2f');
panelName(b,'Gap to the highest score on each metric');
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
function panelName(ax,txt)
title(ax,txt,'FontSize',11,'FontWeight','bold','Interpreter','none');
end

function names=condNames(input,n,prefix)
if nargin<3,prefix='M';end
if ~isempty(input)
    names=cellstr(string(input));names=names(:)';
    assert(numel(names)==n,'Supply one label per condition or method.');return
end
names=arrayfun(@(j)sprintf('%s%d',prefix,j),1:n,'UniformOutput',false);
end

function lg=doubleLegend(ax,handles,labels,k)
if nargin<4,k=3;end
p=ax.Position;lg=topLegend(ax,handles,labels,k);lg.ItemTokenSize=[18 12];lg.FontSize=9.7;
ax.Position=p;lg.Units='normalized';q=lg.Position;
lg.Position=[p(1)+(p(3)-q(3))/2 p(2)+p(4)+.011 q(3:4)];
end

function scoreCheck(D)
assert(all(D(:)>=0 & D(:)<=1) && size(D,2)>=3,'Use at least three higher-is-better metrics, already on a common 0 to 1 scale.');
end

function chipTable(ax,V,colors,rows,cols,fmt,signed,leaders,fs)
if nargin<6,fmt='%.2f';end
if nargin<7,signed=false;end
if nargin<8,leaders=false;end
if nargin<9,fs=9.65;end
[nr,nc]=size(V);
set(ax,'XLim',[.5 nc+.5],'YLim',[.5 nr+.5],'YDir','reverse','YTick',1:nr,'YTickLabel',rows,'XTick',1:nc,'XTickLabel',cols,'TickLength',[0 0],'TickLabelInterpreter','none');grid(ax,'off');
for i=1:nr
    for j=1:nc
        v=V(i,j);bold=leaders && v==max(V(i,:));c=colors(j,:);
        if signed,c=colors(1+(v<0),:);end
        col=tint(c,.96-.54*min(1,abs(v)));
        rectangle(ax,'Position',[j-.485 i-.485 .97 .97],'FaceColor',col,'EdgeColor','w','LineWidth',.7);
        if bold,rectangle(ax,'Position',[j-.456 i-.456 .912 .912],'FaceColor','none','EdgeColor',tint(c,-.32),'LineWidth',1.25);end
        centerLabel(ax,j,i,sprintf(fmt,v),fs,'center',bold);
    end
end
end

function t=centerLabel(ax,x,y,txt,sz,ha,bold)
if nargin<5,sz=9.4;end
if nargin<6,ha='center';end
if nargin<7,bold=false;end
t=text(ax,x,y,txt,'Color','k','FontSize',sz,'VerticalAlignment','middle','HorizontalAlignment',ha,'Interpreter','none');
if bold,t.FontWeight='bold';end
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 速度优先
        h={'Precision','Recall','Speed','Stability','Utility'};
        xl='Metric'; yl='Score'; pal='tide';
        D=[
        0.639169809 0.868537148 0.670240097 0.564670111 0.908946989;
        0.664459101 0.567567126 0.897496442 0.583974556 0.757771029;
        0.907913464 0.945480618 0.613068015 0.509218885 0.613036307;
        ];
    case 2  % 均衡指标
        h={'Precision','Recall','Speed','Stability','Utility'};
        xl='Metric'; yl='Score'; pal='spectrum';
        D=[
        0.431583355 0.889018129 0.45110687 0.837418898 0.842207503;
        0.655075354 0.489884562 0.564846559 0.922569638 0.61299438;
        0.939577866 0.587166542 0.593907975 0.767362045 0.697983634;
        ];
    case 3  % 精度优先
        h={'Precision','Recall','Speed','Stability','Utility'};
        xl='Metric'; yl='Score'; pal='prism';
        D=[
        0.631977307 0.581130586 0.650738023 0.798142119 0.590518799;
        0.607634215 0.67862111 0.57697315 0.596956924 0.963834398;
        0.726246376 0.937237627 0.592399465 0.96854071 0.8447028;
        ];
    case 4  % 多模型指标权衡
        h={'Recall','F1','Speed','Stability','Utility','Safety'};
        xl='Metric'; yl='Score'; pal='mineral';
        D=[
        0.64 0.7 0.49 0.83 0.43 0.96;
        0.88 0.77 0.54 0.37 0.6 0.32;
        0.75 0.43 0.5 0.69 0.78 0.73;
        0.52 0.53 0.81 0.77 0.9 0.89;
        ];
    case 5  % 巡检性能指标
        h={'Speed','Power','Recall','Utility','Safety','Accuracy','Range'};
        xl='Metric'; yl='Score'; pal='spectrum';
        D=[
        0.64 0.75 0.32 0.42 0.67 0.66 0.49;
        0.47 0.49 0.52 0.75 0.81 0.81 0.82;
        0.43 0.33 0.64 0.93 0.51 0.9 0.72;
        0.5 0.91 0.42 0.89 0.91 0.81 0.86;
        ];
    case 6  % 导航与能耗评分
        h={'Quality','Range','Precision','Speed','Comfort','Energy','Safety','Recall'};
        xl='Metric'; yl='Score'; pal='fusion';
        D=[
        0.82 0.37 0.83 0.61 0.96 0.49 0.57 0.39;
        0.39 0.42 0.54 0.91 0.87 0.47 0.64 0.51;
        0.69 0.38 0.49 0.3 0.97 0.85 0.47 0.72;
        0.55 0.3 0.65 0.94 0.87 0.89 0.81 0.63;
        ];
end
end
