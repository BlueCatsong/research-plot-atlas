function f = atlas_rank_bump(scenario, palette, source, output, options)
% 多阶段排名轨迹  /  Rank trajectories    ·   rank_bump
% 按各阶段数值降序排名，连接名次并保留端点实测值
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_rank_bump(2,'balance',[],'myplot.pdf');
% 例  f = atlas_rank_bump(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  分档排名   /   fusion   ·   每行为一个按时序排列的阶段，每列为一种方法。指标越大越好，按各阶段降序排名。
%   02  异域验证   /   mineral   ·   每行为一个按时序排列的阶段，每列为一种方法。指标越大越好，按各阶段降序排名。
%   03  阶段排名   /   spectrum   ·   每行为一个按时序排列的阶段，每列为一种方法。指标越大越好，按各阶段降序排名。
%   04  负载排名   /   fusion   ·   每行为一个按时序排列的阶段，每列为一种方法。指标越大越好，按各阶段降序排名。
%   05  站点排名   /   ember   ·   每行为一个按时序排列的阶段，每列为一种方法。指标越大越好，按各阶段降序排名。
%   06  噪声排名   /   bloom   ·   每行为一个按时序排列的阶段，每列为一种方法。指标越大越好，按各阶段降序排名。
% 参考入口  https://github.com/davidsjoberg/ggbump  ·  https://github.com/leeper/slopegraph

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
o.visible='on'; o.dpi=450; o.figsize=[926 490];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='rank_bump'; s=scenario;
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
[m,n]=size(D);ranks=zeros(m,n);
for j=1:m
    assert(numel(unique(D(j,:)))==n,'This rank template needs unambiguous ordering; resolve ties explicitly.');
    [~,idx]=sort(D(j,:),'descend');ranks(j,idx)=1:n;
end
steps=condNames(o.groups,m,'S');a.Position=[.046 .157 .91 .729];xx=linspace(.201,.799,m);
set(a,'XLim',[0 1],'YLim',[.45 n+.55],'YDir','reverse','XTick',xx,'XTickLabel',steps,'YTick',[],'TickLabelInterpreter','none','TickLength',[0 0]);
for i=2:2:n,patch(a,[0 1 1 0],i+[-1 -1 1 1]*.49,[240 244 248]/255,'EdgeColor','none');end
for k=1:n
    c=P(k,:);v=ranks(:,k);
    for j=1:m-1
        u=linspace(0,1,75);q=3*u.^2-2*u.^3;
        plot(a,xx(j)+u*(xx(j+1)-xx(j)),v(j)+q*(v(j+1)-v(j)),'Color',tint(c,.085),'LineWidth',2.4);
    end
end
for k=1:n
    c=P(k,:);v=ranks(:,k);
    plot(a,xx,v,'o','MarkerSize',13.1,'MarkerFaceColor',tint(c,.78),'MarkerEdgeColor',tint(c,-.18),'LineWidth',1.2);
    for j=1:m,centerLabel(a,xx(j),v(j),sprintf('%d',v(j)),8.05,'center',true);end
    centerLabel(a,.016,v(1),h{k},9.25,'left',true);centerLabel(a,.16,v(1),sprintf('%.1f',D(1,k)),9,'right');
    centerLabel(a,.837,v(end),sprintf('%.1f',D(end,k)),9,'left');centerLabel(a,.985,v(end),h{k},9.25,'right',true);
end
panelName(a,['Rank by stage   /   endpoint values in ' yl]);xlabel(a,xl);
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
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 分档排名
        h={'SVM','RF','KNN','LSTM','GRU','CNN','TCN'};
        xl='Stage'; yl='Accuracy (%)'; pal='fusion';
        D=[
        67.36 71.14 76.36 84.26 82.1 87.22 94.88;
        70.92 69.29 82.19 83.69 82.32 88.99 92.66;
        72.66 71.4 85.95 82.07 85.37 89.35 91.5;
        78.48 70.44 87.94 81.24 84.59 92.43 89.36;
        79.68 66.98 89.24 80.84 84.62 92.39 87.57;
        ];
    case 2  % 异域验证
        h={'North','West','South','East','Coast','Hills','Lake'};
        xl='Stage'; yl='Yield (%)'; pal='mineral';
        D=[
        67.51 70.97 79.84 79.72 79.95 86.77 91.57;
        69.75 71.65 79.83 82.8 81.12 85.45 90.84;
        75.72 69.57 81.89 85.89 81.18 82.86 91.53;
        83.17 66.95 84.55 82.6 83.69 81.66 91.48;
        89.44 66.62 86.99 81.3 87.1 80.09 91.41;
        92.59 67.16 87.19 80.3 86.9 76.82 89.51;
        ];
    case 3  % 阶段排名
        h={'PID','MPC','LQR','SMC','TD3','PPO','SAC'};
        xl='Stage'; yl='Success rate (%)'; pal='spectrum';
        D=[
        68.58 70.6 76.87 87.65 80.62 84.66 93.23;
        68.16 72.28 76.38 86.22 80.14 85.5 94.75;
        76.96 73.1 76.75 86.22 84.37 86.62 90.65;
        72.88 71.46 72.26 90.97 86.44 83.71 94.94;
        75.83 76.63 72.56 84.66 81.84 86.13 97.21;
        76.95 76.22 75.97 91.15 82.05 84.16 90.08;
        76.43 77.81 68.23 90.15 89.72 83.06 91.97;
        ];
    case 4  % 负载排名
        h={'SVM','RF','KNN','LSTM','GRU','CNN','TCN'};
        xl='Stage'; yl='Accuracy (%)'; pal='fusion';
        D=[
        68.41 72.73 78.6 85.36 80.13 87.91 93.38;
        70.99 71.02 83.48 83.76 83.81 90.23 92.29;
        73.69 69.94 83.78 84.16 82.17 89.57 89.52;
        76.48 68.87 86.56 80.74 84.39 91 88.52;
        77.38 68.06 89.02 82.15 83.99 95.73 87.29;
        ];
    case 5  % 站点排名
        h={'North','West','South','East','Coast','Hills','Lake'};
        xl='Stage'; yl='Recall (%)'; pal='ember';
        D=[
        67.77 72.32 81.34 81.66 79.19 83.1 93.7;
        72.2 76.06 79.9 84.14 82.6 86.43 93.08;
        77.2 74.22 83.22 82.74 82.89 84.28 91.13;
        84.85 69 88.56 81.16 85.52 81.89 90.14;
        89.88 68.01 86.65 82.02 82.72 82.45 88.95;
        93.56 67.61 90.45 79.57 88.06 78.33 87.87;
        ];
    case 6  % 噪声排名
        h={'PID','MPC','LQR','SMC','TD3','PPO','SAC'};
        xl='Stage'; yl='Success rate (%)'; pal='bloom';
        D=[
        69.98 73.6 81.97 88.03 83.28 86.74 96.3;
        70.35 73.84 81.23 84.92 77.68 87.38 91.35;
        74.66 79.22 72.01 89.93 82.74 81.68 92.22;
        73.29 79.56 72.74 84.33 83.74 84.27 94.51;
        76.64 72.43 76.92 86.11 81.93 84.22 96.21;
        80.55 75.8 79.26 94.73 84.23 84.93 89.56;
        83.41 76.09 65.13 93.45 83.93 90.11 94.75;
        ];
end
end
