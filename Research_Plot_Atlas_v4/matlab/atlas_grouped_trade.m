function f = atlas_grouped_trade(scenario, palette, source, output, options)
% 多目标筛选与平行坐标  /  Selection across objectives    ·   grouped_trade
% 在成本与精度平面选取前沿，回看各项指标
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_grouped_trade(2,'balance',[],'myplot.pdf');
% 例  f = atlas_grouped_trade(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  时延与精度   /   prism   ·   每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。
%   02  高精度饱和区   /   ember   ·   每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。
%   03  资源受限方案   /   mineral   ·   每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。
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
o.visible='on'; o.dpi=450; o.figsize=[896 624];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='grouped_trade'; s=scenario;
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
x=D(:,1);y=D(:,2);sel=frontIndex(D);n=size(D,1);
if strcmp(key,'efficiency')
    dx=max(max(x)-min(x),1e-6);dy=max(max(y)-min(y),1e-6);
    points=[x/dx y/dy];occupied=points;
    offsets=[.042 .056;.042 -.056;-.042 .056;-.042 -.056;0 .081;0 -.081;.065 0;-.065 0];
    for i=1:n
        scatter(a,x(i),y(i),39+6*D(i,4),P(i,:),o.markers{1+mod(i-1,numel(o.markers))},'filled','MarkerEdgeColor','w');
        probes=points(i,:)+offsets;
        distances=hypot((probes(:,1)-occupied(:,1)')/.06,(probes(:,2)-occupied(:,2)')/.056);
        [~,best]=max(min(distances,[],2)-(0:size(offsets,1)-1)'*.008);
        pos=probes(best,:);occupied=[occupied;pos];
        text(a,pos(1)*dx,pos(2)*dy,sprintf('M%d',i),'HorizontalAlignment','center','FontSize',9);
    end
    xlim(a,withPadding(x,.13,.15));ylim(a,withPadding(y,.15,.15));labelAxes(a,xl,yl,'Marker area increases with energy');
elseif strcmp(key,'ablation_board')
    aa=panels(f,1,3);a=aa(1);b=aa(2);c=aa(3);labs=compose('V%d',1:n);
    for i=1:n
        barh(a,i,y(i)-y(1),.55,'FaceColor',P(1+(y(i)<y(1)),:),'EdgeColor','none');
        barh(b,i,x(i),.55,'FaceColor',P(3,:),'EdgeColor','none');
        scatter(c,x(i),y(i),56,P(i,:),o.markers{i},'filled');
        text(c,x(i)+.29,y(i)+.55*(-1)^(i-1),labs{i},'FontSize',8);
    end
    for ax=[a b],ylim(ax,[.5 n+.5]);ax.YDir='reverse';tickText(ax,labs,true);end
    xlim(c,withPadding(x,.12,.2));ylim(c,withPadding(y,.2,.2));
    labelAxes(a,'Gain (pp)','','a)  vs V1');labelAxes(b,xl,'','b)  Cost');labelAxes(c,xl,yl,'c)  Trade-off');
else
    if strcmp(key,'grouped_trade'),aa=panels(f,1,2);a=aa(1);b=aa(2);end
    L=gobjects(1,2);L(1)=scatter(a,x,y,26,tint(P(1,:),.55),'filled','MarkerEdgeColor','w');
    L(2)=plot(a,x(sel),y(sel),'o-','Color',P(2,:),'MarkerFaceColor','w','MarkerSize',5.5,'LineWidth',1.5);
    labelAxes(a,xl,yl);lg=topLegend(a,L,{'Candidates','Pareto front'},2);
    if strcmp(key,'grouped_trade')
        U=(D-min(D,[],1))./max(max(D,[],1)-min(D,[],1),1e-12);
        U(:,[1 3 4])=1-U(:,[1 3 4]);
        plot(b,1:4,U','Color',tint(grey,.78),'LineWidth',.62);
        plot(b,1:4,U(sel,:)','Color',tint(P(2,:),.13),'LineWidth',1.15);
        tickText(b,h);xtickangle(b,24);labelAxes(b,'','Utility (scaled)');lg.Layout.Tile='north';
    end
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
function lim=withPadding(arr,lo,hi)
if nargin<2,lo=.06;end
if nargin<3,hi=.12;end
mn=min(arr,[],'all','omitnan');mx=max(arr,[],'all','omitnan');
sp=max(mx-mn,1e-8);lim=[mn-lo*sp mx+hi*sp];
end

function tickText(ax,lab,onY)
if nargin<3,onY=false;end
if onY,yticks(ax,1:numel(lab));yticklabels(ax,lab);
else,xticks(ax,1:numel(lab));xticklabels(ax,lab);end
end

function selection=frontIndex(X)
[~,idx]=sortrows(X,[1 -2]);selection=[];best=-Inf;
for j=idx(:)'
    if X(j,2)>best
        selection(end+1)=j;best=X(j,2);
    end
end
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 时延与精度
        h={'Latency','Accuracy','Memory','Energy'};
        xl='Latency (ms)'; yl='Accuracy (%)'; pal='prism';
        D=[
        1.82247699 81.9370244 5.80761976 6.92471982;
        2.08220491 83.3318682 11.4097325 6.50026251;
        2.17437365 82.8152614 10.8850288 4.419283;
        2.30701993 84.4992235 6.3172606 7.73999808;
        2.84173242 85.7197729 7.70906632 7.35427575;
        2.86442062 84.9800066 9.67661235 4.86689528;
        2.91659047 84.6450039 7.04222037 8.39374249;
        3.62477115 85.5264228 12.4914675 5.17560461;
        3.68162155 86.8253327 7.65828646 6.84061259;
        4.28997369 87.4565057 10.0762787 6.62722268;
        4.48904127 86.5650413 13.2955124 8.09354866;
        5.02956012 86.4261472 11.4480582 9.99510435;
        5.21437627 88.8548004 9.58619248 8.56698232;
        5.5632023 89.3201051 12.8251684 10.3846323;
        6.04493268 89.7468381 10.4520943 9.14867132;
        7.03056379 90.5429971 10.4333773 11.2437683;
        7.15449228 89.1480786 11.2790722 6.7260543;
        7.32653958 89.6231653 12.1862495 11.4277116;
        7.96120393 90.8642003 12.2724755 7.390611;
        7.98085557 89.2768445 10.5541161 9.96925891;
        8.82526172 90.2895628 16.2985492 9.59345722;
        8.92745064 91.350822 13.7496722 11.0396671;
        9.17790514 92.4336262 14.2458506 10.7808122;
        9.77702748 91.0661641 15.8399541 12.5104194;
        9.84996989 92.3299727 16.2081716 10.9620982;
        10.1059095 91.8796997 17.3230759 10.435027;
        10.2083278 91.6359966 13.7574667 9.66778337;
        10.4371225 92.9442771 17.3371957 13.0855127;
        10.6322362 93.1058768 16.3307529 8.68363913;
        10.7430813 93.2036089 16.2353369 10.1446802;
        10.752491 92.9534029 18.4728402 10.4983958;
        11.3668366 93.2875103 17.9376361 12.6887881;
        11.8913814 91.792448 19.1461322 10.4034942;
        12.4753109 94.1892857 16.6834743 10.5559636;
        12.7790358 92.7875785 16.6518989 10.5833957;
        13.5885761 93.3256307 19.3038398 10.8811466;
        13.7302294 92.6779627 19.0463306 14.0661818;
        14.2325874 93.0273242 19.8035939 14.2811896;
        14.2538502 94.8344379 18.2833483 14.4260187;
        14.9965681 94.0678759 20.8607366 13.0751962;
        15.3574591 93.5559935 17.4656393 12.3301243;
        15.5809998 93.78508 20.1756581 14.7208541;
        15.7166452 93.3548045 20.9769306 15.7581363;
        15.9120355 93.3802121 18.958024 14.9525249;
        15.9365033 94.5535301 20.1265915 15.5263654;
        15.9432257 93.3558594 18.1349719 14.8842833;
        16.4270923 94.6869125 21.9449683 14.5384595;
        16.5170117 94.8561899 18.769715 15.6406951;
        17.1210992 93.6007605 19.7552044 15.6820085;
        17.5099294 93.5269198 20.3098414 16.2844898;
        17.591679 94.6369976 22.8738992 13.6013667;
        17.7758756 95.7930578 20.2444254 12.008611;
        18.0288752 93.6964013 23.443653 16.2553399;
        18.8083445 95.804659 23.3950108 14.2183851;
        ];
    case 2  % 高精度饱和区
        h={'Latency','Accuracy','Memory','Energy'};
        xl='Latency (ms)'; yl='Accuracy (%)'; pal='ember';
        D=[
        1.57185927 84.4659502 11.0680455 6.5869176;
        2.00794707 86.7219011 7.43974392 6.43468024;
        2.27740043 88.7429533 10.1828004 7.48736687;
        2.35916451 89.1946488 10.193032 8.74631268;
        2.52382718 87.6503538 8.51892981 5.61190289;
        2.59153141 89.9419947 6.79439289 4.74210819;
        2.67488883 89.7228852 10.0604323 5.69993926;
        2.70043736 88.3089379 10.7961804 8.03946695;
        2.92709509 90.4063422 6.70810696 8.46641338;
        3.0160076 90.0538164 8.68412649 6.48380854;
        3.41239852 91.159334 10.5103413 6.56894465;
        3.53608535 91.454847 9.589011 8.32562255;
        4.61199415 93.092439 10.9911846 9.57229647;
        4.80560707 92.5108079 13.6204472 7.41649893;
        4.96793387 93.6111122 13.8808025 5.88154531;
        5.07896494 92.2854155 13.775895 8.0278045;
        5.24284234 92.8510024 11.1423684 5.96108308;
        6.4080724 94.8015977 9.94042628 10.3060943;
        7.5870066 92.4446445 11.6498948 7.52953894;
        7.83902719 95.7298352 14.338293 11.8131416;
        7.87960479 93.413922 14.4527134 9.86543842;
        8.33364726 93.7417647 15.9978044 12.1344108;
        8.55425517 95.6829531 13.5518406 11.3165425;
        8.6566016 93.149974 11.026553 10.5372698;
        8.79652904 92.8361679 11.1937431 7.67296157;
        9.01619319 95.2426471 15.5963169 10.3635197;
        9.38917 93.3919031 17.125534 11.4906283;
        9.46417693 94.3352206 15.2254349 10.1994151;
        10.2458017 94.912618 14.5516977 9.12332529;
        10.3812288 95.5258467 13.5077328 9.62677222;
        10.7858714 93.4217296 14.0019895 9.13643744;
        12.0833862 95.3946712 14.4538045 13.1033635;
        12.4423802 93.6142104 17.3917473 10.6318061;
        12.4476102 94.4268096 17.3938921 9.91049685;
        13.202062 96.2292758 15.746357 13.9692142;
        13.2908515 96.0075797 16.9957069 14.4410243;
        13.6496571 96.3337476 17.7823042 11.0900379;
        13.8371327 94.3270074 20.9701668 10.808269;
        14.4312272 96.3452876 19.235968 10.8613889;
        14.5717481 94.6826037 18.6073332 11.6928735;
        14.6312958 96.8236891 21.2777625 15.1121627;
        14.6964827 95.0919276 18.4237757 14.5807848;
        15.2818692 95.365251 21.6527122 14.2071492;
        15.379503 95.3771991 18.6082704 15.1654194;
        15.3946075 93.6283528 17.6506827 14.0282689;
        15.9352576 93.7209354 19.1629246 11.7983289;
        16.040506 94.1990819 17.3703694 12.4236428;
        16.6268893 93.8286633 22.4086838 12.2567216;
        16.7962786 96.3624481 19.3752944 12.4824065;
        17.7838839 95.3870729 23.3246308 13.7463925;
        18.0077615 95.4224343 18.6960507 16.641163;
        18.2029271 95.4882191 19.5914441 13.5715977;
        18.4990745 96.5749202 20.0271726 16.0011373;
        18.5522272 94.2635839 23.8257397 12.8933745;
        ];
    case 3  % 资源受限方案
        h={'Latency','Accuracy','Memory','Energy'};
        xl='Latency (ms)'; yl='Accuracy (%)'; pal='mineral';
        D=[
        1.36578846 80.0049233 5.69548014 6.99693626;
        1.63273231 79.6019925 10.7753206 4.86847315;
        1.82670527 80.591775 8.95072463 6.36592951;
        2.05781047 80.0439085 9.86541512 4.05343604;
        2.36342152 81.0106199 7.54250986 5.60650405;
        2.4779065 83.0588925 10.6289223 9.00076111;
        2.83257269 83.4606109 8.42813004 5.54442098;
        2.96759832 83.9266072 7.97859705 9.05147851;
        3.35860451 82.5439729 12.3757253 9.39444921;
        4.67191401 83.8505897 10.0933652 8.17136661;
        4.67420891 83.9269276 12.4314873 6.85926005;
        5.28080586 85.6266486 12.0801087 8.88022243;
        5.2923724 83.9429448 10.8490946 9.21760471;
        5.59976837 82.9035822 11.1145996 10.1960094;
        6.92313304 86.156864 14.3250229 11.3955118;
        7.18151841 85.2135255 13.2688241 8.51199342;
        7.30452564 86.4210205 10.3105771 6.97265022;
        7.33865846 87.4439685 11.9704366 9.3835939;
        7.63353234 88.610133 15.9169077 7.25797179;
        8.16209274 88.2021876 15.3107638 11.4529986;
        8.41356004 85.5530552 13.0536496 11.2615076;
        8.71098682 88.0629841 11.533349 10.1420222;
        8.7506936 89.806822 12.4195545 10.5735351;
        9.78835406 89.4429894 12.9719474 11.0622743;
        9.90992377 86.7603701 12.7689195 10.8656492;
        10.4165107 90.741485 16.6885452 10.3154367;
        10.5635337 88.6542037 12.9565291 12.9547228;
        11.3459919 89.7349587 18.2100914 9.84842896;
        11.6903461 88.3871804 13.3884573 13.1189183;
        11.7994557 90.0874323 19.2148347 10.5134999;
        11.8564129 90.9710224 15.5177581 10.884699;
        12.054422 88.616789 18.0252489 13.8858312;
        12.9905903 91.0039595 19.0323022 13.8795042;
        13.1078295 90.7299701 17.3407535 12.895818;
        13.3795388 88.975299 17.1315109 13.1436954;
        14.1997272 92.0371326 18.6200962 11.724644;
        14.313884 91.5682937 16.0327903 11.2382027;
        15.2016205 93.1008653 21.0792478 13.5714553;
        15.3024404 92.2523249 18.8017718 12.5408975;
        15.4219543 90.263748 20.1778577 14.1778333;
        15.6212859 92.8007939 19.330934 11.6247377;
        15.8390073 89.8547263 22.1146609 13.509382;
        16.0818926 92.9842464 20.3728743 13.893351;
        16.4172069 90.3165808 17.5457456 14.2132399;
        16.5144773 91.6508746 21.4779263 14.1194315;
        16.5261414 91.7425384 23.0610458 12.6805342;
        16.8909125 89.8417064 18.7883658 14.2811914;
        17.2746089 92.4964847 22.0956805 14.0878902;
        17.5733144 92.3070479 22.7752897 15.6800345;
        18.3255633 91.0273357 19.4865525 15.0310337;
        18.3511973 94.2630355 24.5964092 16.8101751;
        18.3650137 90.4242844 22.9622437 12.4782049;
        18.8309983 91.5161675 22.4000194 12.5958565;
        18.9395692 93.94739 19.2692249 12.5796591;
        ];
end
end
