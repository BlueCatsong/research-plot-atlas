function f = atlas_kde(scenario, palette, source, output, options)
% 核密度图  /  Kernel density plot    ·   kde
% 连续分布估计
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_kde(2,'balance',[],'myplot.pdf');
% 例  f = atlas_kde(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   bloom   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
% 参考入口  https://seaborn.pydata.org/examples/  ·  https://matplotlib.org/stable/gallery/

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
key='kde'; s=scenario;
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
        3.50583595 5.31970787 6.23510441 4.7415243;
        3.74535216 3.96803137 4.47291734 5.41184096;
        3.8396478 4.51112025 5.97118538 5.53561847;
        3.89650765 4.01137366 5.9277876 5.07908761;
        3.71471705 3.81271625 5.79393666 6.53878248;
        3.76457812 4.71227569 6.09080199 5.22439746;
        3.42912012 4.5957659 4.56574845 5.50031799;
        3.72091404 4.81648829 6.12690574 5.79111705;
        3.46105957 5.36727576 4.87453098 6.11048831;
        3.804089 4.42361173 4.6378044 6.22855214;
        4.92102623 4.78147821 4.60700474 5.8149527;
        3.51025588 4.42632337 5.32333373 5.79565754;
        3.78821084 4.35565277 5.78514433 5.01193767;
        4.19963843 4.14853822 5.21234242 4.89104646;
        4.19993167 4.49297745 5.13786139 4.92625434;
        3.34099997 4.56949068 4.04675691 5.72386088;
        4.45690178 5.00169967 5.81624959 6.40499536;
        4.31616098 4.64733399 5.83976813 6.14358123;
        3.44339147 4.02431757 5.73178794 5.80635282;
        3.45898671 3.69618679 4.93776227 6.05461976;
        3.67092843 4.28581063 5.70695401 5.55516909;
        3.62103412 3.8928174 4.18636106 5.25098139;
        3.88277341 3.79934441 5.90521193 5.00280373;
        4.29217374 5.18874083 5.41541456 4.61273187;
        3.77659976 4.53693831 4.40631542 5.82778984;
        3.55689176 4.67512397 4.92257646 5.23701577;
        3.50906214 4.58020037 4.43935671 5.1666071;
        4.01820658 4.73068801 5.96135515 5.93442255;
        3.36638119 4.89224447 5.96481082 5.24859242;
        3.67680415 4.88423372 5.72266888 5.70765913;
        4.94344068 3.80813233 4.48491555 5.69427767;
        3.35544794 4.31956584 5.26255335 5.20840293;
        3.05446485 5.15750082 5.3001451 5.4120019;
        3.65812263 4.63357205 5.02494443 5.52342457;
        3.04269341 5.0527575 6.10747919 5.14068426;
        3.79281782 5.63468173 5.58619276 6.4396259;
        4.3864296 4.96414741 5.14117732 6.1234165;
        3.36791221 4.73940997 5.47535585 5.03770298;
        3.23723122 4.10239342 3.85353698 4.42925748;
        4.83896332 4.42297024 5.63180001 5.1691622;
        3.37515308 4.04383876 5.08458661 6.39235859;
        3.87737025 4.98181437 3.68928727 5.0835404;
        3.41855185 4.77202669 6.06544346 5.70431094;
        4.61589607 4.94685746 5.90881969 5.76092859;
        3.61523784 4.24178286 5.0278251 5.31995718;
        3.93654738 4.55254272 5.32792059 6.00564018;
        4.99971943 4.14620401 5.13058296 5.68645283;
        3.43170253 4.31554069 4.29114263 5.42839506;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='fusion';
        D=[
        4.0660758 4.19462936 4.69668015 4.3675751;
        3.82778791 4.3651161 5.16876597 4.35017902;
        4.32734322 4.61357797 4.01165187 5.04428983;
        3.79273877 4.87711582 4.46878149 5.40930332;
        4.14581218 2.91163816 5.14579111 3.3144662;
        4.82508756 3.27733671 4.02838985 3.30875079;
        3.2929484 4.9545333 5.03256925 5.97576511;
        4.31212721 3.84936585 3.96437022 4.60202799;
        4.11018139 3.62646729 4.75688673 4.42442619;
        4.13282763 5.78716014 4.56901508 3.48519177;
        3.26904251 5.58029646 3.91140742 3.34754452;
        4.66099849 4.3037034 4.57261518 5.02334622;
        4.26901484 5.10208374 5.07256718 5.13961372;
        4.29150475 4.00906525 5.04272831 3.41846425;
        3.18262947 3.55619299 4.50204298 4.21575035;
        4.07501578 4.71118742 5.08159641 4.01938797;
        5.31891022 4.00757874 4.52898254 5.90288681;
        4.51308843 3.67385068 4.68502011 6.0596809;
        4.06185393 4.24671177 4.57952006 5.49151823;
        3.6894922 4.48977633 5.57920524 4.1649579;
        3.50833884 3.66057929 4.3129974 5.57993709;
        3.67861283 4.65917272 3.36680584 5.06429042;
        4.3879931 5.58228236 3.45719296 6.4734619;
        4.57678932 3.59309633 4.09347967 3.97005961;
        3.79564069 3.88617312 4.45606962 3.2619736;
        4.12213541 4.17069318 3.7435638 4.16487344;
        3.78764396 3.31898824 4.89535508 4.13860077;
        3.71490344 5.78239031 4.8862206 5.19832009;
        4.86219669 4.42715698 4.97175937 4.28737222;
        4.13209424 4.29144956 4.39720232 3.99824667;
        4.03168915 4.41111359 4.46472601 4.17324168;
        3.57928428 3.59427681 4.12107237 3.95369029;
        4.02726228 4.59412198 4.56748642 5.42717806;
        3.64947501 4.2664411 3.83547774 5.199929;
        3.50081561 5.0027948 4.16336683 3.73947497;
        3.38250239 3.76455212 3.77474339 6.17926571;
        4.38890396 5.02702436 3.82556313 4.24787798;
        3.65498116 3.71650462 4.44892499 4.4744995;
        3.81753706 5.17223761 5.51488755 5.69540825;
        4.07205642 5.03965388 3.64264816 4.92536773;
        3.82105275 3.63841099 4.23823718 4.75399368;
        3.90391446 4.90168229 5.38631105 4.46118305;
        3.85202497 2.91712051 4.03387382 3.69507222;
        3.11836959 3.71801886 4.61873979 5.26558931;
        3.96805634 3.58881775 5.01925039 5.00233168;
        4.3281831 4.9540705 4.73887762 5.06114029;
        3.44645048 5.51468349 4.67183529 4.33175193;
        4.37983103 4.80510156 4.07583421 5.1442915;
        3.54833359 3.6106102 3.25089471 4.62496086;
        4.5029185 3.63431025 4.82631231 5.00560679;
        3.48062868 3.42425102 5.45360558 3.70490801;
        3.2474704 6.25984359 4.19059529 4.02777536;
        4.40229455 6.20028602 5.22306014 6.64597394;
        3.67594574 4.10163111 4.62706247 4.79157405;
        3.5254284 5.4389503 3.88325243 4.33993022;
        3.32410226 3.94358757 4.45703809 3.65442591;
        3.85050651 3.49784416 3.91627835 4.91069806;
        3.11989424 4.08257575 3.63444957 5.0276309;
        4.12497677 2.99690937 3.68461246 5.29390772;
        4.47067853 5.8342583 4.0870615 3.86525288;
        3.56458497 3.95690296 5.9868192 4.20703941;
        4.01037359 6.41176177 4.32167127 4.36342096;
        3.99392083 4.39491453 4.13069023 3.59618763;
        3.106969 3.42036289 4.3965538 4.9724237;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='bloom';
        D=[
        4.2938289 6.01542413 5.35470585 6.83454096;
        3.86972437 4.04076414 4.0713859 5.25651288;
        4.27165867 5.88165013 6.94097205 4.96592291;
        4.1736441 5.78607936 5.09788224 4.94983737;
        3.99740623 6.16444418 5.684077 4.94213728;
        3.93772337 6.29480594 4.74795741 6.3281158;
        4.36968728 5.98379391 4.1593497 6.85010526;
        4.13407507 4.23354587 6.26925822 6.39200833;
        4.6426335 4.78388949 3.95663814 6.64509906;
        3.39954494 4.68885319 6.07828627 6.56542218;
        4.4689369 5.81030124 5.04460614 6.11608653;
        5.62019737 6.30495214 7.09633199 4.73077177;
        4.00968505 5.03160421 4.95632225 4.86577476;
        4.10346277 4.08893642 4.69019653 6.05305412;
        4.31676493 3.7783965 4.69830498 4.82469991;
        6.01454157 6.52428426 4.09764365 5.50476918;
        4.88816251 5.82961507 5.97383717 6.26298705;
        4.34867436 5.44570081 6.8196538 4.63430568;
        6.01161311 4.94238709 6.111614 6.42536704;
        4.41303537 5.87047779 4.42279445 6.80315521;
        3.75772959 4.37505348 4.46674139 5.29029819;
        5.74197206 6.19584067 4.48273456 5.38859702;
        6.0638311 4.09121483 4.16055216 5.26829051;
        4.3789477 4.63744737 4.51143369 5.32766347;
        5.51135642 6.27217198 4.5399821 5.39510303;
        4.41588132 4.24330047 4.79907884 6.71050234;
        4.36506205 6.25634106 4.51337079 6.39092232;
        4.49124571 4.39538691 3.92836329 4.8905695;
        3.97423844 6.77933847 6.43943959 6.50020373;
        5.44875234 5.54242154 5.15230912 6.59679711;
        4.34338516 6.02272742 6.26190569 6.45936014;
        6.03805826 5.87022395 4.4733306 4.97486331;
        3.73867288 5.11392877 4.24126492 6.41541968;
        5.63577568 6.52720376 6.92588248 6.5895962;
        4.48562253 4.33541068 6.09585218 4.96551081;
        6.33403239 6.04704009 4.88383771 6.47343695;
        4.36701584 4.24973337 6.28190681 6.313264;
        5.66445213 5.59487808 6.67738303 4.96240331;
        3.97214296 5.00178494 5.09384136 5.42220873;
        4.27474994 5.08290918 4.6547603 4.48160924;
        4.48003029 4.50035849 5.05616006 5.28061237;
        5.2916154 5.74751886 4.33772802 6.66149811;
        4.33600278 5.04879188 4.72941951 6.89969412;
        4.21890891 5.82530217 5.99947165 6.78718257;
        4.58849831 4.47036697 6.53200171 6.46803681;
        4.51011318 4.55079352 6.61610373 6.58091318;
        4.14634558 5.61470186 6.84775598 5.04088869;
        4.32145021 4.52590653 4.07410505 6.25310765;
        4.13681822 6.56174392 5.28699655 6.41788877;
        3.9836283 5.13500977 4.23134478 6.66695422;
        5.71754671 4.80671355 5.97803515 5.38392185;
        4.4645979 6.71284924 5.03873536 6.57472498;
        5.90644392 5.51845354 6.12889596 5.09185108;
        4.30775197 6.37930367 4.17287546 6.66319385;
        4.08442468 4.41750263 4.17378253 7.12358091;
        5.52775992 6.22753609 6.39896153 5.96886495;
        6.41873121 6.10334175 6.14081403 6.48705035;
        4.52567851 6.6492482 4.31370566 5.26183912;
        5.42520966 6.13397386 5.20358715 6.32849692;
        4.69751276 6.13051286 6.31448078 6.53013328;
        5.93597717 5.73766125 4.71681301 6.36064334;
        4.31258586 3.72861143 4.21336049 6.25259214;
        4.61016074 6.36817229 5.04088601 6.28610982;
        4.5746637 4.06471298 5.3275689 6.49226822;
        6.01675411 6.15300859 5.18623013 6.70436069;
        4.01530192 4.66711242 5.23978484 6.53039051;
        5.75739129 5.96140547 5.39151561 4.72049715;
        4.28658496 4.39569124 4.46282542 6.36652322;
        4.16490805 5.24780496 3.97105934 6.39543052;
        4.0968638 6.97665487 5.99316595 5.45392181;
        5.64637207 6.26750226 6.68690611 6.57798423;
        5.42465391 4.74994565 4.88107525 6.08091806;
        4.53431888 5.1441232 4.12741284 6.70746301;
        4.39871104 4.33049647 5.87837852 4.94667703;
        4.69501921 6.49883063 6.0279046 6.94027303;
        5.58605012 5.95016793 5.96521215 4.95377356;
        4.12385858 4.35017954 5.08311935 6.49210046;
        4.29498235 5.09417239 5.07257349 5.06065795;
        4.57857209 4.66934802 6.05669117 5.43149936;
        4.59299612 4.67785681 6.20543188 5.28415623;
        ];
end
end
