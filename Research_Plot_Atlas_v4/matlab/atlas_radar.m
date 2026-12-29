function f = atlas_radar(scenario, palette, source, output, options)
% 雷达轮廓与指标读数  /  Radar and score matrix    ·   radar
% 同向 0–1 评分，多方法雷达叠加，右侧矩阵可直接读数
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_radar(2,'balance',[],'myplot.pdf');
% 例  f = atlas_radar(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  速度优先   /   thermal   ·   每行一个方案，各列指标事先转换到 0–1，数值越大越好。
%   02  均衡指标   /   fusion   ·   每行一个方案，各列指标事先转换到 0–1，数值越大越好。
%   03  精度优先   /   bloom   ·   每行一个方案，各列指标事先转换到 0–1，数值越大越好。
%   04  多模型指标权衡   /   fusion   ·   每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。
%   05  巡检性能指标   /   mineral   ·   每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。
%   06  导航与能耗评分   /   spectrum   ·   每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。
% 参考入口  https://matplotlib.org/stable/gallery/specialty_plots/radar_chart.html  ·  https://github.com/NewGuy012/spider_plot  ·  https://github.com/jokergoo/ComplexHeatmap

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
o.visible='on'; o.dpi=450; o.figsize=[950 495];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='radar'; s=scenario;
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
scoreCheck(D);
names=condNames(o.names,size(D,1));b=radarPair(f,a);
[x,y]=webFrame(a,h);handles=gobjects(1,size(D,1));
for i=1:size(D,1),handles(i)=webTrace(a,x,y,D(i,:),P(i,:),i);end
doubleLegend(a,handles,names,numel(names));
xlabel(a,'Score   /   0 to 1 in steps of 0.25','FontSize',10);
chipTable(b,D',P,h,names,'%.2f',false,true);
panelName(b,'Scores by metric');xlabel(b,'Outlined cells mark the highest score','FontSize',9.3);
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

function [x,y]=webFrame(ax,h,mode,fs)
if nargin<3,mode=0;end
if nargin<4,fs=9.25;end
t=pi/2-2*pi*(0:numel(h)-1)/numel(h);
x=cos(t);y=sin(t);
set(ax,'XLim',[-1.52 1.52],'YLim',[-1.245 1.245],'XTick',[],'YTick',[],'DataAspectRatio',[1 1 1]);grid(ax,'off');
if mode<2
    for k=4:-1:1
        v=k*.25;tx=x;ty=y;
        if mode>0,z=linspace(0,2*pi,241);tx=cos(z);ty=sin(z);end
        fillCol=[1 1 1];if mod(k,2)==0,fillCol=[238 242 247]/255;end
        ec=[178 190 203]/255;lw=.62;
        if k==4,ec=[136 151 166]/255;lw=.95;end
        patch(ax,tx*v,ty*v,fillCol,'EdgeColor',ec,'LineWidth',lw);
    end
    if mode==0
        for j=1:numel(h),plot(ax,[0 x(j)],[0 y(j)],'LineWidth',.7,'Color',[163 176 191]/255);end
    end
end
for j=1:numel(h)
    ha='center';if x(j)>.15,ha='left';elseif x(j)<-.15,ha='right';end
    centerLabel(ax,x(j)*1.064,y(j)*1.125,h{j},fs,ha);
end
end

function handle=webTrace(ax,x,y,v,c,j,doFill,width)
if nargin<7,doFill=true;end
if nargin<8,width=1.85;end
X=x.*v;Y=y.*v;
if doFill,patch(ax,X,Y,c,'FaceAlpha',.095,'EdgeColor','none');end
ls={'-','--','-.',':'};mk={'o','s','^','d','v','p'};fc=c;
if mod(j,2)==0,fc=[1 1 1];end
handle=plot(ax,[X X(1)],[Y Y(1)],'Color',tint(c,-.075),'LineWidth',width,'LineStyle',ls{mod(j-1,4)+1},...
    'Marker',mk{mod(j-1,6)+1},'MarkerSize',5.5,'MarkerEdgeColor',tint(c,-.16),'MarkerFaceColor',fc);
end

function b=radarPair(f,a)
a.Position=[.024 .125 .49 .752];
b=axes('Parent',f,'Position',[.63 .125 .345 .752]);hold(b,'on');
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
        xl='Metric'; yl='Score'; pal='thermal';
        D=[
        0.542322347 0.897149096 0.931098597 0.496901705 0.707000379;
        0.965630814 0.688236951 0.80633449 0.782078351 0.653102741;
        0.480664662 0.623004453 0.967905864 0.573518746 0.779265314;
        ];
    case 2  % 均衡指标
        h={'Precision','Recall','Speed','Stability','Utility'};
        xl='Metric'; yl='Score'; pal='fusion';
        D=[
        0.455323444 0.864307998 0.921720319 0.635498678 0.454892074;
        0.942343249 0.588562189 0.625790237 0.81056102 0.867023126;
        0.771737696 0.841143508 0.80880552 0.716168106 0.709895284;
        ];
    case 3  % 精度优先
        h={'Precision','Recall','Speed','Stability','Utility'};
        xl='Metric'; yl='Score'; pal='bloom';
        D=[
        0.684217032 0.758741102 0.721555056 0.960936986 0.775590009;
        0.548161871 0.728128814 0.889267229 0.527542295 0.726505386;
        0.544285691 0.549853978 0.470688687 0.562593876 0.695746411;
        ];
    case 4  % 多模型指标权衡
        h={'Recall','F1','Speed','Stability','Utility','Safety'};
        xl='Metric'; yl='Score'; pal='fusion';
        D=[
        0.88 0.8 0.51 0.41 0.73 0.75;
        0.88 0.63 0.56 0.5 0.9 0.81;
        0.4 0.42 0.81 0.77 0.85 0.82;
        ];
    case 5  % 巡检性能指标
        h={'Speed','Power','Recall','Utility','Safety','Accuracy','Range'};
        xl='Metric'; yl='Score'; pal='mineral';
        D=[
        0.8 0.62 0.94 0.5 0.32 0.93 0.64;
        0.43 0.74 0.67 0.49 0.51 0.89 0.47;
        0.49 0.84 0.49 0.92 0.57 0.75 0.59;
        ];
    case 6  % 导航与能耗评分
        h={'Quality','Range','Precision','Speed','Comfort','Energy','Safety','Recall'};
        xl='Metric'; yl='Score'; pal='spectrum';
        D=[
        0.48 0.92 0.94 0.63 0.83 0.38 0.36 0.35;
        0.71 0.83 0.32 0.93 0.85 0.4 0.92 0.69;
        0.75 0.61 0.78 0.96 0.61 0.66 0.96 0.3;
        ];
end
end
