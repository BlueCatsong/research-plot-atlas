function f = atlas_ridgeline(scenario, palette, source, output, options)
% 山脊图  /  Ridgeline plot    ·   ridgeline
% 多工况分布变化
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_ridgeline(2,'balance',[],'myplot.pdf');
% 例  f = atlas_ridgeline(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   tide   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   spectrum   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
% 参考入口  https://seaborn.pydata.org/examples/  ·  https://python-graph-gallery.com/all-charts/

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
key='ridgeline'; s=scenario;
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
q=linspace(min(D,[],'all')-.45,max(D,[],'all')+.45,240)';
if strcmp(key,'histogram')
    bars=histSeries(a,D(:,1),14,P(1,:));ylim(a,[0 1.10*max(bars.YData)]);labelAxes(a,yl,'Count');
elseif strcmp(key,'mirrored_hist')
    cuts=linspace(min(D,[],'all'),max(D,[],'all'),16);
    L=gobjects(1,2);
    for i=1:2
        counts=histcounts(D(:,i),cuts);L(i)=bar(a,(cuts(2:end)+cuts(1:end-1))/2,counts*(3-2*i),1,'FaceColor',P(i,:),'EdgeColor','w');
    end
    yline(a,0,'Color',ink);yt=yticks(a);yticks(a,yt);yticklabels(a,string(abs(yt)));
    topLegend(a,L,h);labelAxes(a,yl,'Count per bin');
elseif ismember(key,{'ridgeline','ridgeline_cdf'})
    cap='Scaled density by group';
    if strcmp(key,'ridgeline_cdf')
        aa=panels(f,1,2);a=aa(1);b=aa(2);cap='a)  Scaled density';
    end
    for i=1:size(D,2)
        z=D(:,i);y=sampleKde(z,q);y=y/max(y);
        band(a,q,i*ones(size(y)),i+.86*y,P(i,:),.47);
        plot(a,q,i+.86*y,'Color',P(i,:),'LineWidth',1.5);
        if strcmp(key,'ridgeline_cdf')
            [xx,v]=ecdfPoints(z);drawLine(b,xx,v,i,h{i},false);
        end
    end
    tickText(a,h,true);a.YGrid='off';labelAxes(a,yl,'',cap);
    if strcmp(key,'ridgeline_cdf'),labelAxes(b,yl,'Cumulative probability','b)  Empirical CDF');end
else
    m=2;if strcmp(key,'kde'),m=size(D,2);end
    cuts=linspace(min(D,[],'all'),max(D,[],'all'),15);L=gobjects(1,m);
    for i=1:m
        z=D(:,i);
        if strcmp(key,'hist_kde'),histSeries(a,z,cuts,P(i,:),true,.26);end
        L(i)=drawLine(a,q,sampleKde(z,q),i,h{i},false,'LineWidth',1.95);
        if strcmp(key,'rug'),plot(a,z,repmat(-.034-(i-1)*.065,size(z)),'|','MarkerSize',7,'Color',P(i,:),'LineWidth',1);end
    end
    topLegend(a,L,h(1:m));labelAxes(a,yl,'Probability density');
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
function y=sampleKde(x,q)
x=x(:);width=max(std(x)*numel(x)^(-.2),1e-10);
y=mean(exp(-.5*((q(:)-x')/width).^2),2)/(sqrt(2*pi)*width);
end

function hp=band(ax,x,lo,hi,c,alpha)
if nargin<6, alpha=.2; end
x=x(:);lo=lo(:);hi=hi(:);keep=isfinite(x+lo+hi);
x=x(keep);lo=lo(keep);hi=hi(keep);
hp=patch(ax,[x;flipud(x)],[lo;flipud(hi)],c,'FaceAlpha',alpha,'EdgeColor','none','HandleVisibility','off');
end

function tickText(ax,lab,onY)
if nargin<3,onY=false;end
if onY,yticks(ax,1:numel(lab));yticklabels(ax,lab);
else,xticks(ax,1:numel(lab));xticklabels(ax,lab);end
end

function [xx,yy]=ecdfPoints(y)
[val,~,ids]=unique(y(:));counts=accumarray(ids,1);
p=[0;cumsum(counts)/numel(y)];xx=repelem(val,2);pp=repelem(p,2);yy=pp(2:end-1);
end

function b=histSeries(ax,y,bins,c,density,opacity,horizontal)
if nargin<5,density=false;end
if nargin<6,opacity=.78;end
if nargin<7,horizontal=false;end
if isscalar(bins),bins=linspace(min(y),max(y)+eps(max(y)),bins+1);end
counts=histcounts(y,bins);q=(bins(1:end-1)+bins(2:end))/2;
if density,counts=counts./(sum(counts)*diff(bins));end
if horizontal,b=barh(ax,q,counts,1);else,b=bar(ax,q,counts,1);end
set(b,'FaceColor',c,'FaceAlpha',opacity,'EdgeColor','w','LineWidth',.65);
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 近正态组
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='balance';
        D=[
        4.246729 4.60358024 4.59723772 5.37017381;
        3.83901812 3.73353435 4.82848228 6.04940561;
        3.28381175 3.61559673 5.04294886 5.35354461;
        4.12673588 4.32497099 6.0859747 4.82273165;
        2.95620847 3.59440514 5.71489052 4.54775713;
        3.71224925 4.99434893 5.13641645 5.20808006;
        2.29872752 5.17710125 4.19738095 5.67299938;
        4.38583973 5.03775297 5.83736989 6.06198027;
        4.34465633 4.46459243 4.18551734 5.4608014;
        3.79185239 4.73863347 5.58575128 6.76315383;
        3.63095868 5.34058913 5.16764485 6.31962381;
        4.66398907 4.48451047 5.71342531 5.66131086;
        4.29055304 5.11818382 6.09864537 5.93727435;
        4.77853855 5.31821733 5.89709213 5.13230562;
        3.70271498 4.80398757 4.7401363 4.83146191;
        4.58294095 3.45222809 5.89895357 5.22155776;
        4.42733828 4.8317899 5.54686251 5.35248499;
        2.77596759 4.06306849 5.03781671 5.6667541;
        3.80846574 4.61498399 4.9240793 5.20531551;
        3.05898765 5.17597139 5.39046017 5.48281332;
        3.83479959 4.69140903 5.37370838 5.26558735;
        2.85451446 5.00557138 4.32598123 5.88470239;
        3.69317204 5.12543739 5.26962054 6.06343974;
        4.79670443 3.52246353 4.93236551 5.68323393;
        4.00919129 4.92336591 4.63223071 5.15258046;
        3.77001197 4.55332542 6.53100199 5.48729021;
        4.85082351 4.46231839 5.57481737 6.6316468;
        4.04424879 4.7518433 4.80991195 6.19386164;
        4.01242684 5.03154465 5.07210895 5.07072769;
        4.20462111 4.44120104 4.97182387 5.18879352;
        4.11114961 4.68500901 4.41843213 5.63284755;
        3.56607851 5.29013039 4.50963733 5.80197685;
        4.63285769 4.58459714 5.35034846 5.79724332;
        3.34013378 3.66667857 5.7116855 5.66536677;
        4.24687566 4.54679269 4.47425919 5.29494926;
        3.85059818 4.41452607 5.69809684 6.45788595;
        4.72754911 5.43392034 5.57438563 5.19039569;
        3.66289652 4.8299103 5.56342815 5.74941728;
        3.88572663 4.21006975 5.43677812 6.01633106;
        3.67747356 4.0996457 6.64686983 5.26795915;
        3.82320207 4.50482758 4.44180917 4.48982882;
        2.99617829 4.32841991 6.03253122 5.6533113;
        4.12330698 4.2632456 5.09250273 5.44008269;
        2.6766211 4.64826561 5.11722592 5.45953399;
        4.01577412 4.65636124 3.80952868 6.23817981;
        3.57511948 4.93867006 4.60860805 5.24688875;
        4.35739485 4.0122451 3.71783895 6.20148967;
        4.16570031 4.20283095 5.99217648 5.18235596;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='tide';
        D=[
        4.47582801 4.61127996 5.40181063 4.22515561;
        4.55164384 5.871998 3.9479926 4.37738276;
        3.51183015 4.16306054 3.90951461 3.66638656;
        4.56125556 5.74594249 5.00424343 4.79442485;
        5.34785874 2.95160645 3.52036676 6.57360531;
        3.54530591 4.1333473 3.65523354 3.04875329;
        4.12768002 3.99246851 4.19236986 3.98606206;
        3.95137704 2.95095076 4.58351785 4.82765702;
        4.48419829 3.97133734 4.49901098 4.03552142;
        3.96036272 4.42747037 4.81806277 5.43837147;
        5.35930988 4.01916905 4.23191462 3.75281744;
        5.18825058 3.56055523 4.36023927 4.55022372;
        3.2081873 2.95686773 3.64985136 5.03987131;
        4.03225555 3.15396074 3.62058242 6.79397091;
        3.74907079 3.55992164 3.93487638 5.72346437;
        3.97459722 4.24308607 4.64841964 5.47312753;
        3.30876552 4.89283838 4.57316963 3.92356495;
        3.72128015 3.53181087 4.24716676 4.43100287;
        4.24398967 3.97380861 4.3773129 2.99097336;
        4.58995867 3.95634714 4.67589292 3.92954769;
        4.1164178 4.52100675 4.71768948 4.0760992;
        3.14651361 3.91471775 5.35566738 3.65174938;
        4.14699609 4.64307292 4.92266283 3.75045404;
        3.75893247 5.09325069 4.7963636 4.73404435;
        3.68473585 4.62680144 3.37350475 3.54998612;
        3.90208722 3.95017276 3.95553522 5.65886864;
        4.12525314 5.33482302 3.2569685 4.38215753;
        3.72565952 5.75059858 4.65065336 3.46759145;
        4.09207149 4.28923574 4.8786226 4.66357626;
        4.73968257 3.69558349 4.54516674 3.15243542;
        3.24563843 3.26351303 4.09130545 4.23478727;
        4.13671874 3.75136471 4.12896103 5.78322917;
        3.58908288 4.10587954 4.90274194 4.81405994;
        4.96686207 5.04064356 3.67068165 4.9557088;
        5.28154944 3.82448244 4.46436343 4.70652736;
        4.27859717 4.42692625 4.86449354 3.57319582;
        2.88802561 3.24034147 5.36675476 3.16773848;
        3.86668447 4.10356756 3.99377322 5.61134827;
        4.09514286 3.62123058 4.4087332 3.90527286;
        4.34395014 3.38829131 4.1322286 3.74193508;
        4.20442409 4.94237112 4.62696438 4.81667722;
        3.93452037 3.21689143 5.84725021 3.94201444;
        4.15131258 4.40954371 4.45343125 5.48577752;
        3.69978319 3.70127534 5.06605058 4.6514213;
        4.17923377 3.28812845 5.05705033 3.59815842;
        4.96182572 4.42505987 5.65652116 3.15374813;
        4.55162996 4.98433806 3.60702946 7.13180723;
        4.10262767 4.20256239 4.53158631 3.87194719;
        3.38630278 5.1921725 4.61617935 3.9692091;
        3.30898983 3.7602264 4.99210754 4.70389432;
        5.11250229 4.62132696 4.76667883 3.59557359;
        3.15588844 4.0227685 4.69211393 5.14224583;
        4.3995575 3.39077614 3.57891448 3.74650474;
        3.75826984 3.17292461 3.85624937 4.27872692;
        3.09979374 6.34622587 3.80388102 5.63058982;
        3.67965696 5.91419107 3.80343589 3.30024615;
        4.09167063 3.86488115 3.77218469 3.85449931;
        4.91637535 6.22291744 4.46603618 4.65087298;
        4.3232022 4.13284121 5.83808981 4.52755413;
        3.69134817 4.80661038 4.79258492 5.38478743;
        3.49089631 5.26389724 4.48663657 4.42597485;
        4.64738078 5.20709365 3.91616969 4.97060503;
        4.12315593 4.98857467 3.97816777 4.82861043;
        3.64816878 2.94812063 4.93187077 5.01849601;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='spectrum';
        D=[
        4.54925049 6.55590546 6.34383228 4.82324125;
        4.30325976 5.96711336 4.54668226 5.14639316;
        4.64668749 4.91084461 6.58157096 6.86856773;
        5.16007105 6.07628427 4.51005878 4.91178498;
        5.94197692 3.91980059 5.24551781 4.88933821;
        4.49500723 5.82746946 5.03458963 5.11197325;
        5.50047856 6.12131658 7.2257998 6.34293685;
        4.14282321 6.22952202 4.98845388 6.69142798;
        4.41545638 4.81595484 4.93578981 4.72488847;
        4.49908672 4.86567519 4.12289866 5.46814077;
        5.79266282 4.47580325 4.40948009 6.55776119;
        3.88854779 5.71778462 3.77396638 6.74304701;
        4.88696257 6.75712045 4.46230968 4.76151012;
        4.33157531 5.8543632 4.8317738 6.42532574;
        4.59749495 5.93644326 5.39933519 6.31877248;
        4.25033455 6.21122367 6.07373099 6.086687;
        5.68916152 4.46984426 4.9316841 6.72659861;
        4.31780288 6.51572406 5.22742 4.96313514;
        5.95373405 6.82677822 5.87202321 4.83788074;
        4.1364099 4.58608528 5.16306556 6.45346004;
        3.85786633 5.89843602 3.64288031 5.39028784;
        4.72391926 6.14026041 5.9937628 4.98081241;
        5.53441149 4.01108276 5.17675275 6.52864305;
        4.97737285 4.44724474 5.37034184 6.53738945;
        5.67626698 5.82817014 5.89370455 5.12991267;
        4.031677 6.40522231 5.89805134 4.74563562;
        5.65203442 4.48742454 3.74241961 4.85297718;
        5.92490097 6.70509406 6.07685893 5.24440594;
        3.96936939 5.44447335 4.62354641 5.56145177;
        5.64235143 4.51667112 5.38484456 5.33858003;
        4.08912926 4.95113978 4.81625068 6.52354962;
        4.95072038 4.42309216 6.62460896 6.12417759;
        4.13363962 6.85782816 3.99696564 6.83795426;
        4.50386608 5.77100015 4.70914846 5.11834723;
        4.44168673 6.19332727 4.61927085 6.16995744;
        4.34736449 5.12201484 4.86518384 4.61051305;
        4.67973868 6.05276716 5.6289458 5.85938055;
        5.98900504 5.87736077 4.64496063 6.43384595;
        4.31644995 4.43144432 5.48235948 6.27022115;
        4.03071777 6.25392091 4.73827408 4.94831928;
        4.12407941 5.24656517 6.32272883 4.42486362;
        4.58100591 4.0644782 5.68856308 4.99895729;
        4.093682 4.79538481 4.15060257 6.34174062;
        5.38354863 6.51014712 6.49262515 6.21462323;
        4.20585881 3.61501838 4.33088877 6.59341186;
        5.84429156 3.98149777 4.44355326 6.03726462;
        3.7973398 5.81511058 6.23041531 6.12242194;
        4.9284208 5.44999186 5.55307225 6.73031409;
        4.19085592 5.97042612 5.87929492 6.48803773;
        4.37306808 4.00283123 4.68169874 6.54194685;
        5.51538708 4.7780805 6.35353994 5.26887267;
        4.49766957 4.24643146 4.88257724 4.35008246;
        4.27691922 4.62757052 4.95208189 5.06604454;
        3.67278172 4.61533027 4.90645767 6.69884697;
        5.44358549 4.5542423 4.97084002 5.1152972;
        5.41408036 6.89692247 6.53015825 4.91713221;
        3.98891333 5.61491582 5.21919646 5.31594162;
        4.72651184 4.30079285 3.92102885 5.24396713;
        4.45924804 4.81984756 5.45017049 4.76339281;
        5.3191521 4.59205524 5.41048349 4.60838801;
        6.05826174 4.30722731 6.46175674 6.50892921;
        4.24530693 4.21028976 4.6296583 6.34946101;
        3.73524571 6.48097437 4.84525437 5.26116988;
        5.73743971 4.36746763 6.97514399 5.27292556;
        4.39604367 4.43122582 4.07326289 7.04354324;
        6.18201876 5.89857452 6.866305 6.15730624;
        4.27128736 4.06841616 4.65692928 5.10900637;
        3.98013664 5.64995816 3.8288697 6.59831927;
        4.48968266 5.87585985 4.78993326 5.29519934;
        4.17799407 5.76902974 5.54506309 4.96474617;
        3.72419703 6.219601 5.60950783 6.951009;
        4.13717328 5.02198672 4.92162772 4.72984354;
        4.61506107 4.11753347 5.44760423 5.35947296;
        4.62727163 5.66899447 5.22285857 6.52403196;
        4.41879021 6.30693233 5.86455414 6.38635963;
        4.51803704 4.29253685 5.46879388 6.21395907;
        4.24971816 5.92367551 5.10202431 4.6479277;
        3.94334761 4.12652237 4.34363306 6.26483007;
        4.61052828 5.94483638 4.76841285 6.55616633;
        4.43324551 5.71098307 6.08626064 6.38321978;
        ];
end
end
