function f = atlas_hist_kde(scenario, palette, source, output, options)
% 直方图与密度曲线  /  Histogram + KDE    ·   hist_kde
% 密度形状与样本分布
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_hist_kde(2,'balance',[],'myplot.pdf');
% 例  f = atlas_hist_kde(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   coral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   wash   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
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
key='hist_kde'; s=scenario;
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
        xl='Group'; yl='Latency (ms)'; pal='coral';
        D=[
        3.78100484 4.27117514 4.74792011 5.42323581;
        4.69006936 4.70076489 5.40949649 5.36046172;
        4.28982636 4.0762125 5.28301114 5.35144135;
        5.06065741 5.19415653 5.03776838 5.44697468;
        3.72273193 5.24390793 4.60339616 5.19830924;
        3.94689284 5.29717993 5.14368188 6.15801605;
        4.02409446 4.40582075 4.87881305 5.72108397;
        3.46180997 4.80891577 6.13854178 7.14785859;
        3.51472445 4.28639494 6.82970374 6.20909971;
        4.35394847 3.80513957 7.32272958 5.61470397;
        3.19915964 3.67287887 5.86092487 5.54752373;
        3.77691298 4.40400878 5.00080194 5.09585946;
        4.54061163 4.64934059 5.20740251 5.32576368;
        4.2234963 4.32434419 5.06278097 5.19893796;
        4.32571456 4.44213257 3.8815121 6.15703497;
        3.87701732 4.11950496 5.19106016 5.13757087;
        4.03839857 4.47788001 5.27321399 6.20024378;
        3.63418229 4.68869062 4.96618446 5.93009922;
        4.16015274 4.41480298 4.85252299 6.0258793;
        3.35519663 4.26608437 4.50967539 6.27723137;
        3.52216525 3.91805844 5.20586021 4.34061858;
        4.10665077 4.39029668 5.22149004 5.83008187;
        2.97376618 4.33879155 6.08322569 5.42623712;
        4.89208089 4.12534549 4.64735751 6.2268863;
        3.03189702 4.31029308 3.17745159 5.85199841;
        4.16242458 4.3881492 4.33895739 5.20088982;
        4.21803677 3.94970519 6.26933152 5.07035607;
        3.72128965 4.78152677 6.2913316 5.53757302;
        3.72373967 4.35953914 5.41867663 6.24126062;
        3.37339625 5.12432985 4.54244742 5.33219278;
        3.04823508 5.17201243 3.92362256 5.25675254;
        4.7316736 4.6246915 4.92210158 5.08467009;
        3.63700136 4.33410124 6.13988662 4.95949022;
        4.61832638 4.10392273 4.30901257 5.32976509;
        4.78699707 4.50033308 4.84831194 6.25880581;
        4.02974504 3.78337347 4.05751998 5.0834522;
        4.21794514 3.58727383 5.1970582 5.35391364;
        2.85594418 4.64480251 6.42002974 5.73739231;
        3.84757187 4.43144298 5.62868701 5.19326065;
        4.34660229 4.75005643 6.2199031 6.0788399;
        4.33324971 4.33788866 5.56561512 5.49255444;
        3.75386568 4.51808145 4.92877984 6.070502;
        4.72920622 4.53549808 4.20310606 5.15721669;
        4.08108069 4.86948757 4.84851805 5.96023111;
        3.39006374 3.98914101 6.12526074 5.19782681;
        2.31930183 3.81952761 6.7760981 6.71211586;
        4.1161238 4.87096134 4.80668306 4.48927458;
        3.8415644 4.08060661 4.38710663 5.94711612;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='wash';
        D=[
        4.52626217 5.04876641 5.55073745 3.57658095;
        3.84803577 3.41270821 4.40204368 5.84338056;
        3.68106869 2.89387003 5.07750246 5.19186093;
        3.6222082 3.8437639 4.69100493 4.23938311;
        3.09025149 5.26972857 3.85964566 6.48658227;
        3.76615528 4.24277267 4.87304265 5.02845053;
        3.49993417 3.11511621 3.26094201 3.59912166;
        3.74037973 3.40816696 4.21888045 3.69157918;
        4.23442428 3.22698164 4.6789336 5.78480199;
        5.1221146 6.31427053 4.72497461 4.0668609;
        4.09484127 4.63826432 5.36086561 3.86676173;
        4.30423521 3.95396139 4.46592313 6.40230416;
        3.27462955 3.97307636 4.38866641 4.19832389;
        4.08081451 4.53980297 4.12136168 4.89634546;
        5.54404806 4.91917186 4.14046199 5.12873947;
        3.74204161 4.41239728 4.06368504 3.47383968;
        3.92895013 2.94674473 4.14865976 4.51783022;
        3.93051318 3.22541499 3.8204739 5.07274249;
        4.02026506 4.32734265 4.83808402 4.39395924;
        3.29439764 4.50490792 4.12609635 3.87945853;
        3.83617312 4.58191954 4.22449771 4.55517686;
        3.24754991 3.75532319 3.85488641 4.0555895;
        4.23210914 4.91482478 3.96224852 3.53338196;
        3.53114948 3.24566842 3.36716588 4.39438126;
        3.8354053 2.92075605 3.89034746 3.70642478;
        3.58377125 3.67642128 5.32171749 3.88954556;
        3.90189018 3.47368302 4.42185078 3.74704244;
        4.06964103 3.97623851 5.25154118 6.76146567;
        3.99726386 3.20532378 4.63683708 4.55421831;
        4.41278792 2.97706997 4.18033085 3.69086787;
        3.62414913 4.04971242 4.58168352 4.16248307;
        3.56022656 3.82513228 4.87634457 5.85114822;
        2.88174445 5.06135883 4.07449688 3.48295868;
        2.90207098 3.67688686 4.07249991 4.34555148;
        3.77069588 5.90538395 3.80597814 5.27177313;
        3.27213461 2.51158242 4.09888084 5.37199427;
        2.96556697 3.53439691 4.22579152 6.20526377;
        3.28907247 3.01791607 4.28335315 5.48943948;
        4.02494 5.35214849 5.36802576 4.04254054;
        3.25276382 4.51118059 4.22195546 4.47321998;
        4.03721785 5.28186521 4.71525008 4.89552252;
        3.54311112 4.49747467 6.09038278 5.03151638;
        4.38598281 6.31975421 4.73182641 4.73545506;
        4.02920026 5.17979165 4.00338429 4.48410303;
        3.80538713 4.27059083 5.46469692 4.47354304;
        3.57828592 4.66258585 3.68662446 3.62794095;
        3.2818953 4.94944448 4.84694624 3.44949771;
        3.49400291 4.07377389 4.01905959 4.01990708;
        4.5539387 5.55012206 3.61779724 4.06424365;
        4.7847621 3.85411013 4.51552339 3.95055263;
        3.60974566 3.64067848 3.97923837 3.94606843;
        3.58677736 8.40453673 3.78003814 5.24984258;
        3.43776319 3.25324253 5.20573463 3.9429641;
        3.43499478 5.49676737 4.04474804 4.8491992;
        3.56061592 5.68075416 4.20736593 5.89443121;
        4.3333564 5.59589924 4.22949643 3.99335205;
        4.59109902 5.42737369 4.75855152 5.75023342;
        5.42985678 4.44881933 3.59315697 4.83635748;
        3.83739767 3.93807698 4.16564613 4.47038903;
        3.4701062 4.70417176 3.62688437 4.19280647;
        4.40237461 2.71649294 4.78599412 5.09997083;
        3.33755024 5.02080374 5.17596722 5.64543564;
        3.70695332 4.33033576 4.84227726 5.5622386;
        4.14794452 3.59762959 3.20162103 5.40078097;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='balance';
        D=[
        5.59607581 4.56871119 6.21605662 6.55755019;
        4.43860786 5.54586486 4.82771466 6.6151106;
        4.35010968 6.29982796 5.41929581 5.09769983;
        4.59864763 4.84441379 4.44777117 6.34083411;
        4.27408396 4.13256128 4.59719207 6.62362294;
        6.36245263 4.50268924 7.14844155 6.45045881;
        4.08657932 4.79392992 5.04454598 6.70913016;
        4.07410692 4.97227082 4.13716662 6.69393865;
        4.38169433 4.27540812 7.0971875 4.90263078;
        4.25959796 6.52880638 5.59616997 5.01982125;
        3.84082266 4.67939246 5.71766833 6.62570988;
        4.43965038 5.99429653 4.92375939 6.47897468;
        4.67223518 5.43139342 5.97318101 6.76981798;
        4.46044771 5.05065488 6.50941158 6.68613628;
        3.89573104 4.34914992 6.22760564 4.71210928;
        3.98422521 3.88133858 5.48232139 5.1753556;
        4.29134823 4.82640311 4.58571731 6.69540855;
        4.22065866 5.61072484 5.66066995 5.15180152;
        4.97813125 5.29712709 4.84659919 4.40448373;
        3.64892779 5.79523168 4.42128923 6.42864576;
        4.77323912 5.29533895 4.29822242 5.11014341;
        4.03531437 6.12373 4.16222146 5.08469253;
        4.13682414 4.03038533 5.66703645 6.32681353;
        6.06911988 4.56988048 6.27009532 6.46185234;
        6.17172848 6.59346856 5.3092782 6.77286029;
        4.20655657 4.54408885 6.01104263 6.72781045;
        4.24765958 4.84435655 5.66284026 6.83575033;
        5.55963468 5.83152013 5.11069737 6.52377348;
        5.87740664 5.73467085 7.23633557 6.52726235;
        5.92026195 5.06577252 6.56261828 4.81963096;
        4.52001565 4.55700017 6.42613555 6.45951675;
        4.32350037 4.7624514 4.37010764 4.57141896;
        4.5202822 4.29480475 5.8084763 6.73503458;
        4.37037512 4.4980737 5.11135543 6.25431352;
        3.99671305 4.51506558 6.20027291 6.81941826;
        5.92617351 3.99262698 5.23372273 5.74212084;
        5.84086364 6.56128811 5.61004885 6.55240721;
        4.20897809 4.99090139 4.37368366 6.48984539;
        4.14558343 6.29333186 5.78186869 5.0715929;
        5.51564119 6.40814508 4.80172676 6.89368108;
        4.3740314 4.65866903 5.36430854 6.41958202;
        3.76717845 5.15445866 5.75046899 4.83357202;
        4.11685697 4.71770832 4.85389913 6.40526148;
        4.28119985 5.72522462 5.44886407 6.36812059;
        4.40014171 4.74063687 6.05308191 5.05116006;
        3.54065556 3.98249635 4.33817791 5.15831974;
        4.28408458 4.2475788 5.42582734 6.39248116;
        4.30059763 4.7536179 4.03293836 6.55296931;
        5.84838001 4.35167048 4.75706341 6.72815173;
        4.51999344 4.78021332 5.91809342 6.36437642;
        4.04583195 5.29588831 7.05646778 6.83973679;
        5.663656 4.41100734 6.51279617 5.11618698;
        4.00923913 4.77465731 4.83096162 6.73276346;
        4.43465393 5.85338915 4.34320595 6.27537099;
        4.095752 5.31932982 5.04147447 6.66229598;
        3.8630526 4.2886622 4.6371477 6.68538732;
        5.75774067 5.87680826 4.30551602 6.74937061;
        3.83994525 5.54803271 4.2217498 6.80699645;
        4.33979076 5.96285214 4.6361888 4.85775166;
        4.55406297 4.56757457 6.09025305 4.96448083;
        3.86490109 5.49703818 4.24607011 6.84495008;
        4.28976637 4.17607325 6.8430717 6.42014254;
        3.92899833 4.22518124 6.35789688 4.80050699;
        5.62556347 4.12011779 6.23397942 5.17648983;
        5.86645114 5.64295455 6.20058455 6.47869916;
        4.43752659 4.13760737 4.84220115 6.6538363;
        4.49180037 5.65241714 4.85379049 5.04835021;
        4.38177906 3.83505143 4.76030153 6.55492219;
        4.2829877 5.98700614 6.01558824 5.24019713;
        3.91739507 6.11524124 4.87728562 4.67702711;
        3.82252574 5.98579122 4.2760986 6.58718465;
        4.31386776 4.59979922 4.92295326 6.39699647;
        4.61701644 4.41997874 4.73831515 6.36189824;
        4.29622103 4.15916585 5.02294434 7.01796676;
        4.08013362 5.61881398 4.48801391 5.28408757;
        4.48945817 6.15613947 4.51615481 6.65703013;
        4.55246896 6.05595061 5.54211301 6.52517691;
        4.15988012 6.53710719 5.73158666 5.47724791;
        4.22714276 6.35556882 4.46233544 6.38791586;
        4.32758503 4.23023898 4.99193666 6.58443109;
        ];
end
end
