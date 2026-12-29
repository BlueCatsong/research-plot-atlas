function f = atlas_ecdf(scenario, palette, source, output, options)
% 经验累积分布图  /  ECDF    ·   ecdf
% 误差或延迟累计概率
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_ecdf(2,'balance',[],'myplot.pdf');
% 例  f = atlas_ecdf(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   tide   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   spectrum   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   prism   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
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
key='ecdf'; s=scenario;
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
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='tide';
        D=[
        3.10201676 3.85495538 4.62133216 5.56803241;
        3.76858671 5.3452102 4.37908334 5.20685715;
        4.98366055 3.75927584 4.93093001 5.99734003;
        3.81848174 4.47295696 5.16976952 5.27541692;
        3.35477439 4.56524532 5.04633748 6.13971287;
        4.00246365 5.43196258 4.78860917 5.32289197;
        4.05242137 4.43567926 5.17587402 6.38463179;
        4.45332582 3.40339355 5.34243221 5.48609868;
        3.63113913 4.41624882 5.98646574 5.13991998;
        3.72444968 4.21661061 6.18733634 4.91649911;
        4.57483129 5.58194149 6.39140511 5.01810571;
        4.00822742 3.93064043 3.83597118 6.14664581;
        4.49049607 4.21327411 4.80725026 5.807225;
        3.01030551 4.71548367 5.62930642 4.84250693;
        3.26258147 4.65668731 3.90468384 5.97492444;
        4.04975213 4.5065268 4.72985115 5.30448684;
        4.7214428 4.45809814 5.56301333 4.02614214;
        4.45735028 4.50351914 5.30943294 5.07769099;
        4.437213 4.66164025 4.88339286 5.7765179;
        3.91589748 4.56891899 5.14456777 5.76887463;
        3.94858975 4.57308698 5.63585835 4.95586112;
        3.62519551 4.00929448 5.43402242 6.14597969;
        4.13663324 4.45430366 4.60815724 5.24553316;
        4.40756372 4.67289872 4.33903969 5.76619117;
        3.63833846 5.15686512 4.26091204 5.40845244;
        3.7379958 4.64732275 5.24549718 5.41893662;
        3.19141004 3.61034484 5.57819516 6.2150158;
        4.21016383 4.85289841 5.06330951 5.664342;
        2.81604044 4.17667261 5.37383881 5.02072612;
        2.73566502 4.66910795 6.35172722 5.93197608;
        4.11063903 3.88707827 4.67718709 5.28467292;
        4.34440974 4.84294305 4.33965516 5.65061417;
        4.57881413 4.5639246 4.95716705 6.29032966;
        4.38007498 4.51215271 5.40994198 5.88328673;
        4.36816958 4.64107988 5.00787991 5.92070749;
        3.79332283 4.39717756 4.86204456 4.71998946;
        4.88147694 5.58091936 5.02958008 4.9200887;
        3.80006566 4.21753065 3.4146581 6.47518031;
        4.74355243 4.95049222 5.04839957 5.68136895;
        4.06361102 4.58391568 5.27065138 5.30591934;
        2.85493189 5.09130242 3.94866318 5.05248447;
        4.99808327 4.76362989 4.84183037 5.45155299;
        4.32035304 4.36674035 5.016216 5.93353331;
        3.66850603 5.04806144 4.7125821 5.02536788;
        3.71071522 4.83744356 5.11010802 5.36552111;
        3.23927306 4.60812426 5.54458511 5.32188121;
        3.73390217 4.48264233 4.45040039 5.49617348;
        3.899473 3.83844422 5.98753619 5.08954841;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='spectrum';
        D=[
        3.83765865 6.56461171 3.60634407 5.72077833;
        3.60069831 2.81529445 4.02184424 3.76576989;
        3.55566943 3.68407465 4.80993773 4.61350679;
        3.4300266 4.19267089 3.84218538 5.53434449;
        4.10173661 4.33219767 4.57786727 4.48196605;
        3.32718677 4.35021795 4.2644956 4.88361285;
        3.58933925 4.53809182 3.69140086 4.83065749;
        4.50674242 4.8445441 4.45694756 4.82783756;
        3.00323084 4.85873111 3.71363822 3.66282684;
        3.19226889 2.61559574 3.59310099 4.17351798;
        3.99293252 4.84099486 3.83484919 4.63376954;
        3.93173588 5.15095271 3.92170294 5.32772746;
        3.56803575 3.14288541 4.1962529 5.29866281;
        3.58278183 4.46307946 5.28093028 3.40159308;
        3.46133194 3.40074071 4.19771623 3.85232172;
        3.45098376 4.54498036 4.00403605 4.17122188;
        3.51124177 4.88605844 3.47434396 4.87869884;
        3.54710177 5.06381366 4.27854833 4.62818607;
        3.78006369 4.41488903 4.56229261 4.14873891;
        3.62894475 3.12371307 4.29299448 5.3175206;
        3.84920327 3.58139883 3.94969453 4.54325904;
        4.48660093 3.3820264 3.85162835 4.33901341;
        3.79175887 3.35441848 4.56920219 5.24822954;
        4.51649036 4.77041637 3.99146324 5.68737656;
        3.87307097 4.42808665 4.21879542 4.2068763;
        4.0266937 3.68390159 4.05915552 5.22771556;
        3.21361492 3.93905123 3.88237578 3.25795392;
        3.41587848 3.2536533 3.73868655 3.48212463;
        4.11129555 5.87456623 4.40320504 5.14820937;
        4.06360747 3.45566952 4.74556754 5.98144198;
        4.2874915 5.34406439 4.04299777 4.14807648;
        3.42709031 6.18145482 4.85607725 4.3350109;
        4.22191455 4.71545467 3.72257566 5.28723165;
        3.93297189 3.17069201 4.53741817 4.87688196;
        5.23889489 3.3796455 4.94880253 4.75730573;
        3.76153782 3.40543203 4.86464519 3.66126105;
        3.76887371 3.23178249 4.48138424 5.29361991;
        4.59975621 3.21942917 3.86158812 3.90629523;
        3.8821967 6.73802525 4.286592 4.19098036;
        3.74033125 3.79520573 4.24986158 4.97005428;
        2.64294923 5.6588775 4.22568555 4.42927966;
        3.2123645 4.38507122 3.89807615 6.11262422;
        4.00892846 3.9054119 5.38855905 3.97353014;
        3.50979127 3.64092935 4.30367226 4.47592803;
        3.57634296 4.79229329 5.08041636 3.5494533;
        3.17498583 3.84966169 3.98147552 4.24755353;
        3.47362681 3.99024401 4.36151964 4.42660807;
        4.25024588 4.09037948 4.72452437 4.09570292;
        4.6055236 3.82580417 3.92319483 5.20503709;
        3.59792897 5.22791124 3.27442814 4.03675563;
        4.39324415 4.62271629 4.20828571 3.72801137;
        4.74606643 6.88714455 3.39015345 3.8691759;
        4.46676472 4.00047856 4.72607002 4.90411089;
        3.28345538 4.4397017 5.28696504 4.36673217;
        3.51501392 4.27654602 4.69405644 3.70932828;
        3.37169007 3.99023907 3.63429872 5.10029188;
        3.71946496 3.33139408 4.51893766 4.94213283;
        4.00942782 3.29898475 3.72642788 4.04102388;
        3.24997478 5.54603694 3.86733196 3.76830387;
        4.14046678 3.91064931 3.5126169 3.57706829;
        3.72746387 3.72864286 6.33151646 3.97559697;
        3.56716823 4.76506622 4.54331981 4.01042822;
        4.38815873 4.60694364 3.97598219 3.14208879;
        3.5479543 4.98053487 6.17120802 3.40120279;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='prism';
        D=[
        5.80620234 5.69703775 6.90154073 5.11315437;
        4.3484531 5.8146874 4.88297222 5.30496862;
        4.27136582 5.08556642 5.11811813 5.0983355;
        4.24992007 5.55614459 4.40563592 4.98779645;
        4.24054031 5.7398322 4.09959087 6.56857497;
        4.49136155 5.93579554 4.74432624 6.66814146;
        4.47951822 4.65789363 5.04986191 6.48318698;
        4.56280076 4.71264938 3.82995206 6.62440896;
        5.70024453 6.14050558 4.55693874 4.95306012;
        3.92522473 4.82846904 6.03945959 6.3683455;
        4.42639551 6.74679366 3.85259435 5.03395815;
        5.85390464 6.03854689 3.97706154 6.60258436;
        5.36633869 5.69581515 6.43341294 4.81536401;
        4.53336891 4.67450349 5.66733942 6.25289597;
        5.62523376 5.80616262 6.98820392 6.34326032;
        3.9691149 5.10974899 4.83348996 4.5837325;
        4.71795753 4.49036421 6.19577499 6.21642653;
        4.61521059 4.35277843 6.07123086 7.04030951;
        4.39243105 5.86179484 5.06437925 6.42021895;
        4.06945683 5.19834389 4.84269276 5.13520802;
        4.43555369 4.17258444 4.60917441 4.93511425;
        4.37860926 5.65638162 4.65844948 4.72113054;
        4.4122965 4.50983901 4.33363129 6.51093443;
        5.78223669 5.95998319 6.03054047 4.97404865;
        5.66111001 4.77893018 3.73934601 6.34863707;
        5.69506211 4.59667468 4.758828 4.75774608;
        5.76157219 4.15344913 5.49353602 4.8566597;
        4.32283669 6.21848233 6.86273962 6.26931834;
        5.12566651 6.23237357 4.13859317 5.0423556;
        4.15382739 6.89622959 5.0710332 4.7196661;
        3.85918505 6.16708274 4.89558232 6.350924;
        4.16981059 4.30219945 5.07504556 6.58564924;
        4.18139193 5.23029505 6.723972 6.04267921;
        5.7198952 6.86688461 5.06950261 6.70318038;
        6.20475687 6.37547958 5.09840037 6.43029722;
        5.09440451 3.99219824 4.90554156 6.8125256;
        4.36778652 5.83602162 3.90904477 6.76216391;
        4.39792755 3.97430289 5.58606853 6.29149527;
        3.76379253 4.42510745 3.86146124 5.03868417;
        6.17306935 5.60176714 4.00662651 6.4216261;
        4.70183078 5.77027375 5.28721383 6.14336232;
        5.84374146 4.50439427 7.71806508 6.25548569;
        5.23597685 4.64583128 4.24802958 6.56822416;
        4.83699346 5.92802857 4.28647906 5.07623918;
        4.66322644 5.95859054 6.68643758 6.36727403;
        4.23342136 4.2963642 5.27804749 4.85380685;
        4.50518039 5.4957158 4.10551284 5.4033113;
        5.71103713 5.00794912 4.07091455 6.8042934;
        5.43722503 4.47913816 4.2976274 7.05476932;
        4.17231812 5.91326296 5.89495871 6.60458699;
        4.80972449 4.46911967 5.06020387 4.864221;
        4.49873101 6.33631124 5.37357069 6.52699589;
        4.01368599 5.88886676 5.1063706 6.26811271;
        5.87593933 6.18967441 4.77325839 5.25528562;
        3.99461318 4.49005901 4.07926153 6.35765798;
        3.88880653 4.13077125 6.56277034 5.34267925;
        4.14782941 4.03320872 4.93848258 6.3496854;
        4.39616739 6.06951245 4.10847364 5.29843418;
        4.5935333 6.34799283 6.42535437 4.97573542;
        4.40048714 3.96885808 3.54809619 6.42290876;
        4.28852851 6.06134051 4.15499743 6.50593242;
        4.74551508 6.63258003 4.32064822 6.19078443;
        4.08369882 4.53882845 4.86272282 6.44488478;
        5.82947721 5.99497621 6.1525934 6.65967617;
        5.8662045 4.05923338 4.24127212 4.82844272;
        3.96077625 5.97827735 5.77533592 6.50002577;
        3.63500306 3.86131857 3.99887202 6.95478286;
        5.72870694 4.83447822 5.44663824 5.26200535;
        4.30331206 4.29918505 5.18293745 4.8970211;
        4.35702567 6.80616407 5.81456094 6.72962047;
        4.54699773 6.10209822 6.24330285 4.8055681;
        4.6761993 5.99424335 4.49731994 6.54045338;
        4.0950115 6.00919213 5.84078067 4.75021883;
        4.130279 3.99719481 5.26068192 6.52974036;
        3.87778575 4.87970585 5.10947062 5.35549661;
        4.16958674 5.87512369 4.32406851 5.04839732;
        3.57516273 4.28232786 4.87728252 6.2018637;
        4.05705666 5.20373433 5.0086335 6.40963715;
        6.14118468 4.58354359 6.27268903 6.04428899;
        6.05726254 5.56698843 5.90138566 6.49109779;
        ];
end
end
