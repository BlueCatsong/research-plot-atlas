function f = atlas_metric_matrix(scenario, palette, source, output, options)
% 多指标基准矩阵  /  Benchmark matrix and column leaders    ·   metric_matrix
% 各列独立比较同向指标，标出列最高值与每个方案的范围
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_metric_matrix(2,'balance',[],'myplot.pdf');
% 例  f = atlas_metric_matrix(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  感知质量与时效   /   bloom   ·   每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。
%   02  识别性能与部署   /   fusion   ·   每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。
%   03  采集系统评分   /   mineral   ·   每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。
%   04  多模型指标权衡   /   spectrum   ·   每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。
%   05  巡检性能指标   /   fusion   ·   每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。
%   06  导航与能耗评分   /   ember   ·   每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。
% 参考入口  https://github.com/jokergoo/ComplexHeatmap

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
o.visible='on'; o.dpi=450; o.figsize=[926 475];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='metric_matrix'; s=scenario;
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
scoreCheck(D);[n,m]=size(D);names=condNames(o.names,n);b=rowPair(f,a,n,.085,.624,.037);
set(a,'XLim',[.5 m+.5],'YLim',[.5 n+.5],'YDir','reverse','XTick',1:m,'XTickLabel',h,'YTick',1:n,'YTickLabel',names,'TickLabelInterpreter','none','TickLength',[0 0],'FontSize',9.3);grid(a,'off');
xlim(b,[-.035 1.035]);rowFrame(b,{},n);
for i=1:n
    for j=1:m
        v=D(i,j);best=v==max(D(:,j));col=tint(P(1,:),.98-.62*v);
        rectangle(a,'Position',[j-.485 i-.485 .97 .97],'FaceColor',col,'EdgeColor','w','LineWidth',.8);
        if best,rectangle(a,'Position',[j-.458 i-.458 .916 .916],'FaceColor','none','EdgeColor',tint(P(2,:),-.12),'LineWidth',1.65);end
        centerLabel(a,j,i,sprintf('%.2f',v),9.6,'center',best);
    end
    plot(b,[min(D(i,:)) max(D(i,:))],[i i],'Color',tint(P(1,:),.21),'LineWidth',2);
    scatter(b,D(i,:),i*ones(1,m),20,'MarkerEdgeColor',P(1,:),'MarkerFaceColor','w','LineWidth',1.15);
    plot(b,median(D(i,:)),i,'d','MarkerSize',6.1,'MarkerEdgeColor',tint(P(2,:),-.06),'MarkerFaceColor',P(2,:));
end
panelName(a,'Column leaders outlined');panelName(b,'Range and median');xlabel(b,yl);xlabel(a,xl);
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

function b=rowPair(f,a,n,left,width,space)
if nargin<4,left=.115;end
if nargin<5,width=.535;end
if nargin<6,space=.043;end
base=.148;tp=.885;
if n<=5
    base=.189;tp=.85;
    ff=.78;if n<4,ff=.69;end
    f.Position(4)=round(f.Position(4)*ff);
end
a.Position=[left base width tp-base];cut=left+width+space;
b=axes('Parent',f,'Position',[cut base .968-cut tp-base]);hold(b,'on');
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

function names=condNames(input,n,prefix)
if nargin<3,prefix='M';end
if ~isempty(input)
    names=cellstr(string(input));names=names(:)';
    assert(numel(names)==n,'Supply one label per condition or method.');return
end
names=arrayfun(@(j)sprintf('%s%d',prefix,j),1:n,'UniformOutput',false);
end

function scoreCheck(D)
assert(all(D(:)>=0 & D(:)<=1) && size(D,2)>=3,'Use at least three higher-is-better metrics, already on a common 0 to 1 scale.');
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 感知质量与时效
        h={'Recall','Speed','Safety','Precision','Utility'};
        xl='Metric'; yl='Score'; pal='bloom';
        D=[
        0.57 0.86 0.43 0.85 0.38;
        0.9 0.6 0.44 0.32 0.6;
        0.86 0.52 0.97 0.61 0.51;
        0.67 0.63 0.81 0.73 0.78;
        0.57 0.44 0.77 0.46 0.75;
        0.46 0.89 0.82 0.5 0.66;
        0.56 0.38 0.78 0.76 0.46;
        0.91 0.65 0.41 0.74 0.48;
        ];
    case 2  % 识别性能与部署
        h={'Accuracy','Speed','Safety','Cost','Recall','Stability'};
        xl='Metric'; yl='Score'; pal='fusion';
        D=[
        0.82 0.3 0.48 0.44 0.56 0.83;
        0.47 0.51 0.76 0.83 0.36 0.68;
        0.92 0.34 0.81 0.33 0.68 0.35;
        0.82 0.75 0.37 0.52 0.6 0.48;
        0.42 0.78 0.96 0.87 0.96 0.65;
        0.86 0.77 0.43 0.64 0.43 0.44;
        0.63 0.85 0.43 0.95 0.3 0.48;
        0.46 0.53 0.31 0.43 0.46 0.71;
        ];
    case 3  % 采集系统评分
        h={'Quality','Speed','Range','Safety','Energy','Repeat'};
        xl='Metric'; yl='Score'; pal='mineral';
        D=[
        0.77 0.49 0.62 0.64 0.67 0.33;
        0.39 0.92 0.88 0.5 0.92 0.54;
        0.9 0.52 0.35 0.71 0.8 0.7;
        0.84 0.88 0.36 0.78 0.87 0.49;
        0.63 0.32 0.41 0.94 0.38 0.91;
        0.48 0.94 0.43 0.82 0.88 0.6;
        0.46 0.37 0.36 0.31 0.59 0.92;
        0.44 0.92 0.84 0.65 0.85 0.89;
        ];
    case 4  % 多模型指标权衡
        h={'Recall','F1','Speed','Stability','Utility','Safety'};
        xl='Metric'; yl='Score'; pal='spectrum';
        D=[
        0.38 0.6 0.85 0.78 0.46 0.55;
        0.54 0.55 0.43 0.54 0.84 0.5;
        0.8 0.7 0.91 0.7 0.33 0.87;
        0.77 0.87 0.53 0.9 0.84 0.4;
        0.88 0.72 0.81 0.7 0.57 0.76;
        0.69 0.39 0.83 0.59 0.62 0.66;
        0.58 0.54 0.51 0.33 0.91 0.69;
        0.79 0.32 0.39 0.86 0.81 0.76;
        ];
    case 5  % 巡检性能指标
        h={'Speed','Power','Recall','Utility','Safety','Accuracy','Range'};
        xl='Metric'; yl='Score'; pal='fusion';
        D=[
        0.78 0.68 0.41 0.62 0.73 0.85 0.45;
        0.82 0.88 0.96 0.93 0.65 0.83 0.49;
        0.67 0.65 0.73 0.45 0.83 0.32 0.56;
        0.97 0.88 0.7 0.79 0.84 0.31 0.42;
        0.75 0.59 0.42 0.91 0.32 0.84 0.97;
        0.59 0.66 0.38 0.32 0.43 0.38 0.48;
        0.57 0.43 0.95 0.79 0.36 0.91 0.88;
        0.85 0.75 0.9 0.87 0.82 0.79 0.66;
        ];
    case 6  % 导航与能耗评分
        h={'Quality','Range','Precision','Speed','Comfort','Energy','Safety','Recall'};
        xl='Metric'; yl='Score'; pal='ember';
        D=[
        0.45 0.64 0.64 0.4 0.77 0.33 0.92 0.55;
        0.72 0.32 0.93 0.37 0.46 0.97 0.92 0.78;
        0.83 0.85 0.57 0.93 0.4 0.73 0.81 0.69;
        0.95 0.38 0.63 0.92 0.97 0.48 0.31 0.5;
        0.59 0.3 0.37 0.71 0.86 0.71 0.41 0.93;
        0.58 0.43 0.69 0.5 0.84 0.39 0.69 0.46;
        0.9 0.49 0.42 0.72 0.54 0.57 0.44 0.71;
        0.83 0.44 0.48 0.65 0.73 0.49 0.77 0.69;
        ];
end
end
