function f = atlas_likert_share(scenario, palette, source, output, options)
% 双向量表构成  /  Diverging Likert responses    ·   likert_share
% 中性选项居中，五级回答占比与每项样本量对照
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_likert_share(2,'balance',[],'myplot.pdf');
% 例  f = atlas_likert_share(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  系统易用性   /   mineral   ·   五行按强烈反对、反对、中性、赞同、强烈赞同排列，各列为一项的非负整数计数。
%   02  独立评价   /   spectrum   ·   五行按强烈反对、反对、中性、赞同、强烈赞同排列，各列为一项的非负整数计数。
%   03  界面体验   /   fusion   ·   五行按强烈反对、反对、中性、赞同、强烈赞同排列，各列为一项的非负整数计数。
%   04  在线评估   /   ember   ·   五行按强烈反对、反对、中性、赞同、强烈赞同排列，各列为一项的非负整数计数。
%   05  现场评测   /   bloom   ·   五行按强烈反对、反对、中性、赞同、强烈赞同排列，各列为一项的非负整数计数。
%   06  用户反馈   /   fusion   ·   五行按强烈反对、反对、中性、赞同、强烈赞同排列，各列为一项的非负整数计数。
% 参考入口  https://github.com/jbryer/likert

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
o.visible='on'; o.dpi=450; o.figsize=[891 470];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='likert_share'; s=scenario;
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
assert(size(D,1)==5 && min(D(:))>=0 && all(D(:)==floor(D(:))) && min(sum(D,1))>0,'Use five levels of counts, with at least one response per item.');
labels={'Strongly disagree','Disagree','Neutral','Agree','Strongly agree'};
if ~isempty(o.groups),labels=condNames(o.groups,5);end
tot=sum(D,1);v=D./tot*100;n=numel(h);[~,idx]=sort(sum(v(4:5,:),1),'descend');
C=[tint(P(2,:),.17);tint(P(2,:),.61);[219 225 230]/255;tint(P(1,:),.61);tint(P(1,:),.17)];
b=rowPair(f,a,n,.11,.62,.042);xlim(a,[-100 100]);rowFrame(a,h(idx),n,false);
xticks(a,-100:25:100);xticklabels(a,compose('%d',abs(-100:25:100)));
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n);handles=gobjects(1,5);
for j=1:n
    i=idx(j);base=-sum(v(1:2,i))-.5*v(3,i);
    for k=1:5
        handles(k)=patch(a,base+[0 1 1 0]*v(k,i),j+[-1 -1 1 1]*.3555,C(k,:),'EdgeColor','w','LineWidth',.68);
        if v(k,i)>=12,centerLabel(a,base+.5*v(k,i),j,sprintf('%.0f',v(k,i)),8.6);end
        base=base+v(k,i);
    end
    centerLabel(b,.24,j,sprintf('%.0f',tot(i)),9.6);
    centerLabel(b,.709,j,sprintf('%.1f%%',sum(v(4:5,i))),9.55,'center',true);
end
plot(b,[.457 .457],[.5 n+.5],'Color',[185 196 206]/255,'LineWidth',.65);
plot(a,[0 0],[.5 n+.5],':','Color',[99 114 129]/255,'LineWidth',.76);
xlabel(a,yl);xlabel(b,'Agree or above','FontSize',10);panelName(b,'n         Positive');
lg=doubleLegend(a,handles,labels,5);lg.FontSize=8.22;lg.ItemTokenSize=[10 10];lg.Units='normalized';q=lg.Position;
lg.Position=[a.Position(1)+(a.Position(3)-q(3))/2 .904 q(3:4)];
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

function lg=doubleLegend(ax,handles,labels,k)
if nargin<4,k=3;end
p=ax.Position;lg=topLegend(ax,handles,labels,k);lg.ItemTokenSize=[18 12];lg.FontSize=9.7;
ax.Position=p;lg.Units='normalized';q=lg.Position;
lg.Position=[p(1)+(p(3)-q(3))/2 p(2)+p(4)+.011 q(3:4)];
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 系统易用性
        h={'Speed','Clarity','Trust','Ease','Safety','Comfort','Utility','Quality'};
        xl='Item'; yl='Response share (%)'; pal='mineral';
        D=[
        14 21 16 6 12 7 26 8;
        12 18 38 23 27 11 6 40;
        56 16 27 52 15 36 35 10;
        36 36 51 36 44 35 45 42;
        35 71 12 7 23 37 29 42;
        ];
    case 2  % 独立评价
        h={'Speed','Clarity','Trust','Ease','Safety','Comfort','Utility','Quality'};
        xl='Item'; yl='Response share (%)'; pal='spectrum';
        D=[
        16 5 25 22 12 14 21 14;
        27 22 4 34 89 17 70 23;
        17 21 50 18 7 10 28 3;
        27 47 42 14 15 22 28 26;
        15 8 50 31 8 22 17 14;
        ];
    case 3  % 界面体验
        h={'Speed','Clarity','Trust','Ease','Safety','Comfort','Utility','Quality'};
        xl='Item'; yl='Response share (%)'; pal='fusion';
        D=[
        23 5 7 34 19 42 11 14;
        31 35 34 30 23 22 19 26;
        27 16 46 33 14 14 52 8;
        26 27 31 25 79 55 22 23;
        14 13 29 39 24 43 15 16;
        ];
    case 4  % 在线评估
        h={'Speed','Clarity','Trust','Ease','Safety','Comfort','Utility','Quality'};
        xl='Item'; yl='Response share (%)'; pal='ember';
        D=[
        5 48 8 8 9 1 27 6;
        27 39 61 17 27 29 43 14;
        51 15 5 16 31 12 23 21;
        12 16 61 20 49 20 13 16;
        61 45 23 15 55 9 40 20;
        ];
    case 5  % 现场评测
        h={'Speed','Clarity','Trust','Ease','Safety','Comfort','Utility','Quality'};
        xl='Item'; yl='Response share (%)'; pal='bloom';
        D=[
        25 28 5 35 33 16 4 16;
        31 6 30 29 16 12 6 13;
        32 18 56 52 10 30 30 20;
        16 13 8 20 33 42 10 28;
        39 31 45 36 23 17 38 67;
        ];
    case 6  % 用户反馈
        h={'Speed','Clarity','Trust','Ease','Safety','Comfort','Utility','Quality'};
        xl='Item'; yl='Response share (%)'; pal='fusion';
        D=[
        55 2 16 20 2 3 45 12;
        3 14 26 5 36 22 28 21;
        36 2 1 11 12 30 13 36;
        25 18 27 32 51 27 48 53;
        33 47 38 22 60 14 42 27;
        ];
end
end
