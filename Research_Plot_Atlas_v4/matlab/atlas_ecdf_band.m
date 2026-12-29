function f = atlas_ecdf_band(scenario, palette, source, output, options)
% 经验分布与同时带  /  ECDF with DKW bands    ·   ecdf_band
% 使用 DKW 不等式为各组独立样本的分布函数构造同时带
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_ecdf_band(2,'balance',[],'myplot.pdf');
% 例  f = atlas_ecdf_band(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   coral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   wash   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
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
key='ecdf_band'; s=scenario;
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
if strcmp(key,'ecdf_delta')
    gridx=unique(D(:));cdf0=zeros(numel(gridx),2);
    for i=1:2,cdf0(:,i)=mean(D(:,i)'<=gridx,2);end
    delta=cdf0(:,1)-cdf0(:,2);[val,id]=max(abs(delta));
    [xx,yy]=stepCoords(gridx,delta);band(a,xx,zeros(size(yy)),yy,P(1,:),.13);
    plot(a,xx,yy,'Color',P(1,:),'LineWidth',1.7);yline(a,0,'Color',grey);
    scatter(a,gridx(id),delta(id),60,P(2,:),'filled');
    labelAxes(a,yl,'F(A) - F(B)',sprintf('Maximum absolute gap   /   D = %.3f',val));
else
    L=gobjects(1,size(D,2));lab='Cumulative probability';
    for i=1:size(D,2)
        [xx,yy]=ecdfPoints(D(:,i));
        if strcmp(key,'survival'),yy=1-yy;lab='Exceedance probability';end
        if strcmp(key,'ecdf_band')
            hw=sqrt(log(2/.05)/(2*numel(D(:,i))));
            band(a,xx,max(0,yy-hw),min(1,yy+hw),P(i,:),.17);
            lab='ECDF with 95% DKW band';
        end
        L(i)=drawLine(a,xx,yy,i,h{i},false);
    end
    topLegend(a,L,h);labelAxes(a,yl,lab);ylim(a,[-.03 1.03]);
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
function [xx,yy]=stepCoords(x,y)
xx=repelem(x(:),2);yy=repelem(y(:),2);xx=xx(2:end);yy=yy(1:end-1);
end

function hp=band(ax,x,lo,hi,c,alpha)
if nargin<6, alpha=.2; end
x=x(:);lo=lo(:);hi=hi(:);keep=isfinite(x+lo+hi);
x=x(keep);lo=lo(keep);hi=hi(keep);
hp=patch(ax,[x;flipud(x)],[lo;flipud(hi)],c,'FaceAlpha',alpha,'EdgeColor','none','HandleVisibility','off');
end

function [xx,yy]=ecdfPoints(y)
[val,~,ids]=unique(y(:));counts=accumarray(ids,1);
p=[0;cumsum(counts)/numel(y)];xx=repelem(val,2);pp=repelem(p,2);yy=pp(2:end-1);
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 近正态组
        h={'A','B'};
        xl='Group'; yl='Latency (ms)'; pal='coral';
        D=[
        4.6016212 5.35290533;
        3.53370588 4.79128875;
        3.10947592 4.2761642;
        2.87812242 4.2008355;
        3.62737231 4.40382696;
        4.01062232 4.34100498;
        3.49520813 3.91215128;
        4.30949879 4.99383474;
        4.05333711 4.00587685;
        4.81763555 4.27493776;
        4.88891996 3.93107993;
        2.83627542 4.55649328;
        3.51533973 4.44733633;
        3.45834873 4.83275961;
        3.51659389 4.6654799;
        4.22594934 3.91903223;
        5.22496598 5.28282497;
        3.84363097 4.24688542;
        3.98110304 4.05426888;
        4.58124639 3.86781143;
        3.8260506 3.87758702;
        4.73781774 3.9196982;
        2.93104841 4.41235193;
        4.11574238 4.61831942;
        3.78631373 4.88707487;
        4.07102884 4.67555315;
        3.92851021 4.34356437;
        4.32673797 4.47770992;
        4.76702819 3.52614348;
        4.13578064 4.06139173;
        4.05398041 3.5679039;
        4.56845884 4.62909347;
        3.02941349 4.78130516;
        3.98205395 4.0906418;
        4.3031582 5.1046033;
        4.3190478 4.7108597;
        4.15567255 5.51059137;
        5.05945312 4.03263399;
        4.2867688 4.56739475;
        3.19463018 4.67966176;
        3.18267793 4.39141415;
        4.11910706 4.09385381;
        4.01129933 4.75199302;
        4.65016396 4.71097711;
        4.66521112 4.43227314;
        4.87561848 4.49615436;
        3.49597423 5.40201876;
        3.46171796 5.23362701;
        ];
    case 2  % 偏态长尾
        h={'A','B'};
        xl='Group'; yl='Latency (ms)'; pal='wash';
        D=[
        5.58090756 4.23925625;
        3.63743794 4.75607132;
        3.97137588 6.4446903;
        3.107798 4.08042871;
        3.65723272 5.0758757;
        4.08990976 3.874971;
        3.3746287 3.09243643;
        4.36024593 3.64553522;
        3.17851428 4.96255419;
        4.89395393 4.55827805;
        3.60942703 4.20086996;
        3.55150541 4.42396198;
        3.47066655 4.29095832;
        4.0309141 3.41062576;
        3.8254303 4.24722349;
        3.71997287 4.35667149;
        4.41952933 4.26485778;
        3.64517107 3.44337316;
        3.91420065 2.85280872;
        3.22104659 4.7913945;
        5.06702822 5.4711514;
        4.51281627 3.46829227;
        4.55614355 5.81982388;
        3.96794223 5.46622072;
        5.25888949 2.56282694;
        3.9909329 2.97216855;
        4.61477859 4.38204011;
        3.31748251 3.64574053;
        4.01573468 4.08562429;
        4.10945785 3.81765625;
        3.1181991 4.39604647;
        4.54971891 3.43597567;
        3.8203571 5.30517165;
        4.19013709 4.69216015;
        5.06557571 4.5652123;
        3.54678038 5.05139564;
        3.97445445 4.05620921;
        3.19198004 3.21116024;
        3.26480373 4.54378015;
        5.3197664 4.35190228;
        3.95701931 3.89745158;
        3.93346081 3.33132767;
        3.03489982 3.53017808;
        4.12843103 7.56223199;
        3.73018754 3.52180741;
        3.24067948 4.61325962;
        3.96869042 4.47529054;
        3.7304008 2.81787077;
        3.88635626 3.7966377;
        3.19070421 4.35788839;
        4.09305598 4.9412541;
        4.9136478 4.69686969;
        3.98427693 5.46163203;
        4.21854102 3.41890187;
        3.74190013 4.95507404;
        4.00520314 7.59465645;
        3.73894093 3.55361444;
        3.88131352 5.13538297;
        3.50334541 6.193971;
        3.7086892 3.0379852;
        3.91849899 3.12894385;
        4.6626296 3.70531697;
        3.8641857 4.64641717;
        3.59312087 4.08659144;
        ];
    case 3  % 双峰混合
        h={'A','B'};
        xl='Group'; yl='Latency (ms)'; pal='balance';
        D=[
        3.94568878 5.13142019;
        4.40586825 4.79669504;
        4.57982703 4.43780499;
        4.35771689 4.90574573;
        4.26605482 6.07250425;
        4.16375457 5.87433215;
        4.08587169 5.66028958;
        4.01453432 3.84061723;
        4.29185161 6.03850319;
        4.53457231 4.28164771;
        4.50241017 4.62637889;
        4.2264304 6.04692216;
        3.80872825 5.67134489;
        5.6585654 5.41608661;
        4.0574379 4.98265124;
        4.36857009 4.76061014;
        4.40821754 3.65243551;
        4.52868076 4.20382937;
        4.35158621 5.78802784;
        5.81921184 5.0167169;
        5.74541637 5.71846575;
        4.10984565 6.18162051;
        4.38296433 4.47541255;
        5.39395718 6.14103738;
        4.11008052 6.59261262;
        5.49364219 6.26367516;
        5.58191511 4.75865669;
        5.84304539 4.520764;
        4.41041698 4.44384248;
        3.9123609 5.82868818;
        5.70591637 4.93583729;
        4.45462779 4.71248795;
        4.60443203 6.0365958;
        3.90292769 6.77390232;
        4.21622274 4.23283561;
        4.31247465 5.83244432;
        4.20809696 5.878085;
        3.94799565 6.04758091;
        3.9187511 6.32820223;
        3.95637898 4.72547932;
        4.00298456 6.84982162;
        4.57567492 5.854893;
        5.79831839 5.97072494;
        5.6899584 4.70564227;
        5.40076045 6.71074114;
        3.79017255 5.98100124;
        4.42690827 4.50809761;
        3.72351253 6.18152636;
        4.27639432 4.06989985;
        4.23234769 4.28527442;
        4.31679589 4.17598232;
        4.67478019 4.29912027;
        5.45826844 4.72067107;
        4.40460262 6.35025354;
        4.15685256 4.64901576;
        4.7668349 6.57473319;
        3.97691296 4.91836909;
        4.69338115 5.95903483;
        5.91194199 4.58888329;
        4.22355607 5.30786067;
        4.13414604 3.97443763;
        4.06045184 5.9300685;
        4.62664379 4.12389299;
        6.27304593 6.45924691;
        4.5327101 4.51391061;
        4.40421552 5.13969558;
        4.44433206 4.66068224;
        5.40959775 5.5567564;
        4.4468772 4.22023303;
        4.24601373 4.27094713;
        4.80867216 4.64578173;
        4.30077943 4.84417312;
        4.471432 6.07596042;
        4.64543173 5.03848698;
        3.6992012 4.11887343;
        4.99073284 5.98528059;
        5.98237958 4.70104106;
        4.15223261 4.37732995;
        4.347788 4.35982233;
        3.90891114 4.90662469;
        ];
end
end
