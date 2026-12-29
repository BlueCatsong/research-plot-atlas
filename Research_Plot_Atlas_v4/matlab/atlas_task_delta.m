function f = atlas_task_delta(scenario, palette, source, output, options)
% 多任务相对基线热图  /  Task-wise baseline differences    ·   task_delta
% 相对首列基线逐任务计算有符号差与平均差
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_task_delta(2,'balance',[],'myplot.pdf');
% 例  f = atlas_task_delta(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  跨域识别   /   ember   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。首列为基线。
%   02  多工况合格率   /   bloom   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。首列为基线。
%   03  导航任务成功率   /   fusion   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。首列为基线。
%   04  多模型识别率   /   mineral   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。首列为基线。
%   05  多站点检出率   /   spectrum   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。首列为基线。
%   06  抗扰任务完成率   /   fusion   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。首列为基线。
% 参考入口  https://github.com/jokergoo/ComplexHeatmap  ·  https://github.com/ACCLAB/DABEST-python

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
o.visible='on'; o.dpi=450; o.figsize=[950 485];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='task_delta'; s=scenario;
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
[nt,n]=size(D);assert(n>=2,'Use baseline column followed by candidate columns.');
delta=(D(:,2:end)-D(:,1))';avg=mean(delta,2);
[~,idx]=sort(avg,'descend');lim=max(max(abs(delta(:))),1e-8);b=rowPair(f,a,n-1,.097,.593,.045);
labs=condNames(o.groups,nt,'T');
set(a,'XLim',[.5 nt+.5],'YLim',[.5 n-.5],'YDir','reverse','XTick',1:nt,'XTickLabel',labs,'YTick',1:n-1,'YTickLabel',h(idx+1),'TickLabelInterpreter','none','TickLength',[0 0],'FontSize',9.45);
for i=1:n-1
    j=idx(i);
    for t=1:nt
        v=delta(j,t);col=tint(P(1+(v<0),:),.965-.63*abs(v)/lim);
        rectangle(a,'Position',[t-.495 i-.495 .99 .99],'EdgeColor','w','FaceColor',col,'LineWidth',1.2);
        centerLabel(a,t,i,sprintf('%+.1f',v),9.1);
    end
end
signedBars(b,avg(idx),P);panelName(a,['Task differences relative to ' h{1}]);panelName(b,'Mean difference');
xlabel(a,deltaUnit(yl));xlabel(b,sprintf('Across %d tasks',nt));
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

function signedBars(ax,d,P,fmt)
if nargin<4,fmt='%+.1f';end
lim=max(max(abs(d)),1e-9);
xlim(ax,1.59*[-lim lim]);xticks(ax,[-lim 0 lim]);xticklabels(ax,compose('%.3g',[-lim 0 lim]));
rowFrame(ax,{},numel(d));plot(ax,[0 0],[.5 numel(d)+.5],'-','Color',[.21 .25 .29],'LineWidth',.85);
for j=1:numel(d)
    v=d(j);rgb=P(1+(v<0),:);sg=1;ha='left';
    if v<0,sg=-1;ha='right';end
    patch(ax,[0 v v 0],j+[-1 -1 1 1]*.245,tint(rgb,.15),'EdgeColor',tint(rgb,-.15),'LineWidth',.75);
    centerLabel(ax,v+sg*.075*lim,j,sprintf(fmt,v),9,ha,true);
end
end

function names=condNames(input,n,prefix)
if nargin<3,prefix='M';end
if ~isempty(input)
    names=cellstr(string(input));names=names(:)';
    assert(numel(names)==n,'Supply one label per condition or method.');return
end
names=arrayfun(@(j)sprintf('%s%d',prefix,j),1:n,'UniformOutput',false);
end

function out=deltaUnit(yl)
if contains(yl,'%'),out='Difference (percentage points)';else,out=['Difference in ' yl];end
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
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 跨域识别
        h={'SVM','RF','KNN','LSTM','GRU','CNN','TCN','Fusion'};
        xl='Task'; yl='Accuracy (%)'; pal='ember';
        D=[
        79.9 81.1 71 87.2 79.2 83.8 92.6 91.3;
        74.7 92.5 85.2 74.3 85.4 84.5 80.7 83.7;
        84.3 83.7 82.8 87.2 77.9 85.7 86.9 84.9;
        77.5 87.8 79.9 88.2 83.1 82.4 93.3 88.2;
        85.4 82.4 76.5 96.8 73.9 87.6 87.1 90.9;
        79.4 74.5 76.7 78.8 85.4 87.7 80.9 95.4;
        80.5 80.9 84.7 86 91.1 79.1 86.5 98;
        90.6 78.9 87 83.9 95 80.4 83.9 86.9;
        85 78.6 73.4 86.5 90 79.1 78.7 91.7;
        ];
    case 2  % 多工况合格率
        h={'North','West','South','East','Coast','Hills','Lake','City'};
        xl='Task'; yl='Yield (%)'; pal='bloom';
        D=[
        77.8 80.7 72.2 90.8 83 82.2 81.1 96.3;
        79.4 85.1 80.8 76.1 87.9 84.4 88.9 94.9;
        81.9 84.1 75.4 89.3 83.9 71.9 75.8 87.5;
        75 87.4 81.9 88.1 85.2 76 80.1 88.3;
        76.8 69.9 77.1 83.6 79.2 81.7 79.5 85.7;
        88.1 85.6 70.2 86.9 84.4 79.9 80.8 92;
        93.5 79.3 80.5 86.7 91.6 81 84.5 84.8;
        73.5 78.9 80.7 77.1 81.5 80.4 79.2 91.3;
        81 79.6 81.3 84.2 83 81.5 85.7 85.2;
        ];
    case 3  % 导航任务成功率
        h={'PID','MPC','LQR','SMC','TD3','PPO','SAC','Hybrid'};
        xl='Task'; yl='Success rate (%)'; pal='fusion';
        D=[
        73.1 92.1 73.1 85.5 94.5 87 82.3 88;
        81.3 85.2 85.2 88.4 87.3 69.7 80.8 83.7;
        86.6 78.9 82 98.1 76 82.2 79.4 93.9;
        74.6 74.3 85.5 85.9 81.9 82.4 87.5 90.2;
        83.2 79 79.2 96 90 78.6 81.4 82.9;
        86.8 85 68.4 88 86.9 79.9 85.1 87.6;
        86.3 79.8 78.6 85.4 94.6 80.8 78.4 86.5;
        83.3 91 75.5 78.7 84 83.9 87.1 87.1;
        85.9 88.9 84.1 86.6 83.1 69 77.6 83.7;
        ];
    case 4  % 多模型识别率
        h={'SVM','RF','KNN','LSTM','GRU','CNN','TCN','Fusion'};
        xl='Task'; yl='Accuracy (%)'; pal='mineral';
        D=[
        81.9 82.9 76.7 86.4 78.8 76.2 86.5 70.6;
        72.2 83.8 81.5 76.5 84.2 91.7 79.2 89.3;
        76.8 79.5 84.3 97.8 78.1 82.9 76.2 88.7;
        88 91.2 74.8 85.1 78.2 86.3 79.3 95.3;
        85.7 90.8 85.3 92 82.3 86.1 87.3 93.5;
        85.5 79.9 76.6 84 75.7 84.3 80.6 85.4;
        77.4 83.2 70.7 84.7 70.2 81.7 80.1 84.2;
        67.3 86 83.6 89.5 81 83.3 81.4 89.6;
        83.2 88.5 72.9 91.7 79.6 74.9 81.6 97.8;
        ];
    case 5  % 多站点检出率
        h={'North','West','South','East','Coast','Hills','Lake','City'};
        xl='Task'; yl='Recall (%)'; pal='spectrum';
        D=[
        82.8 85 72.8 94.5 85.3 76.9 78.5 86.7;
        80.3 76.9 94 79.4 92.2 79.7 97.5 87.5;
        75.5 82.8 85.5 89.5 78.7 76.5 92.9 91.3;
        85.3 91.1 83.1 85.2 80.7 76.2 81.4 93.4;
        77.9 81.3 79.1 80 85.6 80.1 81.2 85;
        82.4 75.8 76.3 80.2 83.4 79.2 80 88.1;
        86.9 81.2 85.7 96.3 83.2 84.7 82.9 95.4;
        80.4 85.9 77.4 85.1 87.3 76.8 77.5 87.5;
        82.1 85.4 76.8 86.3 86.8 80.5 88.3 81.2;
        ];
    case 6  % 抗扰任务完成率
        h={'PID','MPC','LQR','SMC','TD3','PPO','SAC','Hybrid'};
        xl='Task'; yl='Success rate (%)'; pal='fusion';
        D=[
        78.7 75.6 74.2 93.7 84.9 83.7 81 88;
        83.1 85.2 74.4 88.1 85.8 70 79.6 80.8;
        74.4 83 88.1 89.5 81.4 72.4 87.8 87.8;
        68.6 83.1 80.8 86.5 78.1 77.4 84.5 93.4;
        89.8 88 70 86.4 87.3 79.4 83.6 84.1;
        82.7 81.5 72.1 92.5 88.7 81.8 78.6 89;
        81.5 87.3 78.4 99 77.2 85.2 72.7 86.1;
        83.1 79.5 81.8 94.2 77.8 69.1 84.6 92.3;
        74.5 79.1 87.9 75.8 90.8 79.7 81 86.6;
        ];
end
end
