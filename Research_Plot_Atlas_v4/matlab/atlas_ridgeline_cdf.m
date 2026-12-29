function f = atlas_ridgeline_cdf(scenario, palette, source, output, options)
% 概率密度与分布函数联图  /  Density and cumulative panels    ·   ridgeline_cdf
% 对照密度与经验累积概率，区分高峰和长尾
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_ridgeline_cdf(2,'balance',[],'myplot.pdf');
% 例  f = atlas_ridgeline_cdf(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   bloom   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
% 参考入口  https://docs.scipy.org/doc/scipy/reference/stats.html  ·  https://matplotlib.org/stable/gallery/statistics/index.html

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
key='ridgeline_cdf'; s=scenario;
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
        xl='Group'; yl='Latency (ms)'; pal='thermal';
        D=[
        4.16720574 4.37937871 5.08395412 5.3700536;
        3.43075159 4.18022637 7.12634328 5.69856186;
        3.75056585 4.47093682 5.95694449 4.79870737;
        3.84774326 4.07300062 4.67892294 5.48213509;
        3.35909047 3.67306939 3.77576154 6.28074069;
        3.7541784 4.60280013 5.33997141 6.43402136;
        4.18110441 4.82190448 4.65783819 4.86926832;
        3.2361936 4.82545351 5.73382655 4.78525133;
        4.12968904 3.49514163 4.68939371 4.49602068;
        3.33043981 4.354994 5.15922156 5.75571445;
        3.98151387 4.29998666 7.00063704 6.13699539;
        3.57729247 4.33213178 4.93706151 4.83345911;
        3.6458393 5.13570734 5.44231905 5.3355161;
        5.29806736 4.53625416 4.9333185 5.26812112;
        3.75559238 4.69950325 5.80432727 5.5805515;
        4.28312268 3.72459295 5.34416875 5.63438553;
        3.80856792 3.95409475 3.70205435 6.07255619;
        2.95928314 4.94220496 4.82042018 5.90393366;
        3.0693378 4.01462432 4.92618108 5.54463845;
        3.52862674 5.10932495 5.72645728 6.08114149;
        4.66939298 4.23575927 4.5210822 5.97421505;
        3.62829733 3.99483164 5.67333722 4.96602217;
        4.17978789 3.7925333 6.4398127 5.73752262;
        4.50753614 5.50648224 5.88989036 6.17116619;
        3.44885868 4.68347859 5.59879692 4.65862355;
        3.71725463 4.32391506 5.66046283 5.32462837;
        3.592885 4.05985217 2.88153699 5.22686033;
        3.34789875 4.17796968 4.53375842 4.78643713;
        2.91662668 4.75064526 5.13721192 5.81343746;
        4.12688648 4.54900654 5.31212354 5.25844769;
        3.27325908 4.26364861 5.53785414 4.45330651;
        4.62435733 4.17099324 6.95716445 5.52914989;
        3.46357148 4.54872455 5.7523992 4.97912746;
        5.00591289 4.7440839 3.10561714 7.35011085;
        3.5916445 4.50254225 4.78779752 6.34676669;
        3.35890115 4.33150641 5.38851926 5.59597072;
        4.38367504 4.51544172 5.03057157 5.92341687;
        4.97057704 4.018007 5.06029625 6.016311;
        3.9685042 4.30833013 5.64696326 5.47981587;
        3.38557976 4.15806671 5.46320852 6.522852;
        3.51378382 4.41697781 5.336718 6.04127989;
        4.76174861 4.20917504 3.93060762 5.59915008;
        3.88744665 4.28638948 4.7128337 5.97565003;
        5.34226009 4.01805053 6.37678132 5.63545813;
        3.81054373 4.40884264 4.63291721 4.80097041;
        3.41455351 4.16678484 5.37223777 6.24324983;
        3.42271531 4.62455352 5.56972996 4.44000352;
        3.07638341 4.22084474 6.27525003 5.52178514;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='fusion';
        D=[
        3.4915801 4.05636288 4.81949208 3.83192944;
        3.44810044 4.95949245 4.34337849 3.48538714;
        4.04814025 3.53964349 3.88216192 3.82181618;
        4.40268595 3.42292823 4.82469914 3.77818805;
        3.67960187 3.24050569 3.90026182 4.88575324;
        3.32061046 5.17045191 4.02324922 4.65899475;
        3.24421195 3.92873469 4.69997392 4.92081657;
        3.53180726 3.92305279 4.28957623 3.97220371;
        3.54001645 3.82294754 3.71344459 5.06393786;
        3.53095667 4.20935927 4.50670293 4.63992475;
        2.98070303 6.12401402 4.90271573 3.83570798;
        4.30494013 2.88060113 5.26181594 4.6533973;
        5.27073484 3.33078691 5.17095342 4.37020285;
        4.27960566 3.93380913 5.55542846 7.74562322;
        3.86905125 4.07945323 4.62997049 3.90545927;
        3.14705939 2.68152327 4.49984426 4.52000071;
        3.37868326 4.57019833 5.46250522 3.68899687;
        4.12914328 4.15332909 4.6369097 4.1377;
        3.56295288 4.05849408 5.04399327 5.39957183;
        3.80437391 4.31348254 4.15032249 4.42278596;
        3.56451787 6.47506875 3.65973321 4.17099775;
        4.96673924 5.71045366 3.53938867 3.39846674;
        3.32407671 4.69204962 4.04632228 3.6722594;
        3.42823396 3.99544066 4.97949175 4.63510726;
        3.17082265 3.98291303 4.09020902 3.63435728;
        4.11452157 3.61074757 5.23786411 3.986687;
        3.55388671 3.83282387 4.37871995 4.4277176;
        4.55415333 7.15045109 3.83670117 4.35718318;
        3.65074468 3.11069756 5.73772759 4.43960388;
        4.76248627 3.6075334 5.27722988 4.75594182;
        3.962608 4.11967022 4.33379333 4.64386088;
        3.96017715 5.24323836 4.84101287 4.47903002;
        4.48271107 3.66732393 4.94686714 3.64877766;
        3.23415238 3.01204834 4.76919136 5.74357982;
        4.15942272 3.80351163 4.34319324 4.46702371;
        3.88808206 4.43595072 4.52862353 4.06375862;
        3.86181671 4.36031937 4.50604579 3.95058266;
        3.92960205 5.08952866 3.67977911 5.04728252;
        4.3432067 3.89153071 4.35202317 4.83960867;
        3.47924273 3.68249899 4.12873962 3.78753472;
        4.1267901 4.11758834 4.19881162 5.8653627;
        4.27011256 4.11509925 4.93136645 5.07364745;
        4.25055572 4.07655398 4.34625899 3.60404241;
        3.87965329 4.84015107 4.04954676 3.80970001;
        2.97991047 3.93756087 4.68992189 7.18673338;
        3.94569301 4.50037165 3.91225805 6.68767258;
        3.40456008 3.90918406 4.07480966 4.86943881;
        3.79863269 3.45748147 4.0543121 5.14119339;
        3.43458391 3.52157201 4.1831857 4.94168513;
        4.10215423 3.4329014 4.66398859 5.52166909;
        4.02128126 4.4162304 4.35766313 3.37788483;
        4.84345089 5.45844998 3.48101667 4.68416308;
        3.98497728 4.33895692 3.86842004 4.89142828;
        3.64603989 2.98235533 4.04227894 4.93920363;
        4.22357354 4.27080064 5.04193223 4.72219798;
        4.09005922 3.90368253 4.36300293 5.50202499;
        4.63244168 4.21272738 4.12421856 5.19819984;
        3.91565316 4.69826576 4.38307706 4.43220117;
        4.38755699 4.62921897 4.83125358 6.66712649;
        3.04453922 4.11410157 4.52066207 3.55612125;
        3.71934741 3.36075354 5.13705608 3.80427788;
        3.78495944 6.33975581 4.11858686 4.81609405;
        4.60733352 3.76811001 4.05578612 4.65782411;
        3.62244402 3.21371346 4.60404653 3.78781887;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='bloom';
        D=[
        5.7311641 6.40702541 6.19262624 4.61766834;
        4.20863374 5.55606501 4.05852254 4.89985668;
        3.88852027 4.45955348 6.47232613 4.5455856;
        5.58945267 4.23466797 5.89995999 5.24937507;
        4.60118241 6.28900246 5.80003764 6.50449332;
        4.09093091 3.82323385 5.04390057 6.33767299;
        4.40060685 5.95924498 6.41994279 6.34982399;
        3.90497373 4.55782689 4.83861411 5.04200492;
        3.69147092 5.83588593 4.3815052 6.64806725;
        3.71761867 4.95482533 6.74683238 4.52901932;
        4.07510404 4.9702311 4.20634491 6.78101356;
        4.18827454 3.83200987 4.49458046 7.0289739;
        4.24041108 4.2699341 4.34397552 6.73589014;
        4.36620519 4.79412336 4.61770619 6.22321753;
        4.69686309 5.86917852 4.94771503 5.39098631;
        4.6652745 6.33348735 3.92667668 6.22202325;
        4.02492334 4.39818731 6.00965952 5.9406597;
        4.54090025 4.18440262 4.60571887 6.75699847;
        4.47201267 5.08415252 4.94043129 4.70500934;
        4.47302859 4.52718146 4.58719166 6.44922039;
        3.88567915 4.55086912 5.09936739 6.50272119;
        4.28483391 4.81448205 6.55926603 6.38621762;
        4.168595 4.41418424 3.63534593 6.21963462;
        6.00977765 4.63991888 4.68300421 6.47957696;
        5.80371226 4.82200052 5.6678986 6.6582241;
        3.93867593 4.20010988 6.85862945 6.74266387;
        6.09739503 6.97641333 6.64530234 4.974496;
        4.61913496 3.5144113 3.57096359 6.21396498;
        4.22145284 4.63231386 6.65266558 6.35428753;
        4.70089061 4.41960037 4.59018985 6.38437357;
        4.29224379 4.72196812 6.11429055 5.33829054;
        4.30101565 3.6966314 6.2246704 5.93910612;
        4.16208665 5.59805165 6.10208961 6.4512971;
        6.25862999 4.36963566 5.85035482 6.63170125;
        5.06013056 4.7751037 3.83789315 6.95125365;
        3.95235498 4.5056619 6.38090634 6.47117664;
        4.37238769 4.98552913 5.5362277 6.61597623;
        4.0574399 4.76107222 4.59565828 6.60589627;
        4.80023275 5.65126491 6.67306347 4.71209534;
        4.33086919 5.35176618 6.19462251 6.8195175;
        4.41527854 4.5977778 5.45590861 5.20744745;
        3.97287501 5.65894965 4.47818017 4.71599313;
        4.64819189 4.42659341 6.52758578 5.29913343;
        4.7440959 6.38987298 4.49357416 4.95485868;
        4.00216654 4.76311906 3.20624941 6.9123616;
        4.00451611 6.23404989 5.68800135 6.34290213;
        5.0037202 4.11733221 4.52928797 6.34367477;
        4.12491282 5.60691028 5.36854915 6.02152762;
        5.71967618 6.3971385 7.16415008 6.69381949;
        4.36065566 6.33543212 5.30761389 5.10304056;
        4.06600989 4.1849998 5.61897356 6.22404526;
        4.50920304 5.74244494 4.22496704 5.8161944;
        4.32807017 4.43712033 7.04208402 6.69934524;
        5.53963127 5.86129231 4.97038793 6.30259707;
        4.11249734 6.20074075 5.23442063 5.017558;
        4.65566205 5.69036759 5.0538261 6.53826694;
        4.28681014 4.2363009 4.98649625 6.34986401;
        5.73727925 4.12100696 6.17501392 6.62562804;
        5.83250851 4.5504405 6.51455592 6.68310237;
        4.56662545 4.19129732 4.48488981 5.12837677;
        4.20971413 5.97571958 6.59640516 6.76970927;
        4.70593725 4.33700692 6.75204213 6.53280554;
        5.89892986 6.61295532 6.23565135 5.09372715;
        5.46004805 6.01102955 5.37222699 6.54179562;
        3.96063393 5.84139264 6.61868475 4.5945154;
        5.4776481 6.56520512 5.02216072 6.36537854;
        4.08958998 4.65349293 4.86437118 6.49875797;
        4.44184724 6.23619446 4.09877228 6.45127444;
        4.41050393 6.20117959 6.41595678 5.90285153;
        6.19600243 6.08121737 4.82367649 6.22772051;
        3.98535805 4.35277069 4.56203415 6.46877314;
        4.2248898 4.68371555 4.42253252 6.44231092;
        4.4109784 4.61322224 4.6590721 4.80844821;
        3.75044435 4.92970707 4.78421506 6.65299289;
        4.95516073 6.47680437 6.95268604 6.32614541;
        4.18781313 5.13370058 4.07059227 5.18054132;
        5.23958042 4.21392788 4.22042783 6.11308681;
        6.34855123 4.00014345 4.59422163 6.44127035;
        4.88051063 4.62207352 4.44680692 5.0254673;
        4.33893254 6.27458533 5.23835816 4.82439892;
        ];
end
end
