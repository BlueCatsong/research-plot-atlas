function f = atlas_pi_ci(scenario, palette, source, output, options)
% 回归置信带与预测带  /  Confidence and prediction bands    ·   pi_ci
% 区分均值估计和单次新观测的 95% 区间
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_pi_ci(2,'balance',[],'myplot.pdf');
% 例  f = atlas_pi_ci(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  同方差噪声   /   tide   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
%   02  随输入增加的噪声   /   spectrum   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
%   03  少量异常值   /   prism   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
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
key='pi_ci'; s=scenario;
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
x=D(:,1);y=D(:,2);
[fit,e,lev,sd,q,mu,se]=regressFit(x,y);
if ismember(key,{'regression','pi_ci'})
    t=tcrit(numel(x)-1);
    scatter(a,x,y,22,P(1,:),'filled','MarkerFaceAlpha',.48,'MarkerEdgeColor','w');
    L=gobjects(1,0);labs={};
    if strcmp(key,'pi_ci')
        delta=t*sd*sqrt(1+se.^2);
        L(end+1)=band(a,q,mu-delta,mu+delta,P(1,:),.115);L(end).HandleVisibility='on';labs{end+1}='95% prediction';
    end
    delta=t*sd*se;
    L(end+1)=band(a,q,mu-delta,mu+delta,P(2,:),.30);L(end).HandleVisibility='on';labs{end+1}='95% mean CI';
    L(end+1)=plot(a,q,mu,'Color',P(2,:),'LineWidth',2);labs{end+1}='OLS fit';
    topLegend(a,L,labs,3);labelAxes(a,xl,yl);
elseif strcmp(key,'parity')
    pred=y;
    scatter(a,x,pred,24,P(1,:),'filled','MarkerFaceAlpha',.66,'MarkerEdgeColor','w');
    lim=withPadding([x;pred],.03,.03);plot(a,lim,lim,'--','Color',P(2,:),'LineWidth',1.5);
    axis(a,'square');xlim(a,lim);ylim(a,lim);labelAxes(a,'Measured','Predicted');
elseif strcmp(key,'residual_model')
    scatter(a,fit,e,26,P(1,:),'filled','MarkerFaceAlpha',.73,'MarkerEdgeColor','w');
    yline(a,0,'--','Color',P(2,:),'LineWidth',1.2);labelAxes(a,'Fitted response','Observed - fitted');
else
    aa=panels(f,2,2);a=aa(1);b=aa(2);c=aa(3);d=aa(4);
    scatter(a,x,y,18,P(1,:),'filled','MarkerFaceAlpha',.65);plot(a,q,mu,'Color',P(2,:),'LineWidth',1.65);
    labelAxes(a,xl,yl,'a)  Linear fit');
    scatter(b,fit,e,18,P(1,:),'filled','MarkerFaceAlpha',.67);yline(b,0,'Color',P(2,:),'LineWidth',1);
    labelAxes(b,'Fitted value','Residual','b)  Residuals');
    if strcmp(key,'residual_board')
        rs=e./(sd*sqrt(1-lev));cook=rs.^2.*lev./(2*(1-lev));[~,j]=max(cook);
        scatter(c,lev,rs,18,P(1,:),'filled','MarkerFaceAlpha',.59);
        scatter(c,lev(j),rs(j),54,'MarkerEdgeColor',P(2,:),'LineWidth',1.45);
        yline(c,0,'Color',grey);labelAxes(c,'Leverage','Std. residual','c)  Influence');
        stem(d,1:numel(e),cook,'Color',P(1,:),'Marker','none','LineWidth',1.05);scatter(d,j,cook(j),35,P(2,:),'filled');
        yline(d,4/numel(e),'--','Color',P(2,:));labelAxes(d,'Observation','Cook distance',sprintf('d)  Maximum at #%d',j));
    else
        v=sort(e);z=sqrt(2)*erfinv(2*((1:numel(e))'-.5)/numel(e)-1);
        scatter(c,z,v,15,P(1,:),'filled');plot(c,z,polyval(polyfit(z,v,1),z),'Color',P(2,:),'LineWidth',1.25);
        labelAxes(c,'Normal quantile','Residual','c)  Q-Q plot');histSeries(d,e,15,P(3,:));labelAxes(d,'Residual','Count','d)  Residual distribution');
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
function hp=band(ax,x,lo,hi,c,alpha)
if nargin<6, alpha=.2; end
x=x(:);lo=lo(:);hi=hi(:);keep=isfinite(x+lo+hi);
x=x(keep);lo=lo(keep);hi=hi(keep);
hp=patch(ax,[x;flipud(x)],[lo;flipud(hi)],c,'FaceAlpha',alpha,'EdgeColor','none','HandleVisibility','off');
end

function q=tcrit(n)
assert(n>1,'Need at least two independent observations.');
v=n-1;u=betaincinv(.05,v/2,.5);q=sqrt(v*(1-u)/u);
end

function lim=withPadding(arr,lo,hi)
if nargin<2,lo=.06;end
if nargin<3,hi=.12;end
mn=min(arr,[],'all','omitnan');mx=max(arr,[],'all','omitnan');
sp=max(mx-mn,1e-8);lim=[mn-lo*sp mx+hi*sp];
end

function [fit,e,lev,sigma,q,pred,se]=regressFit(x,y)
n=numel(x);v=x-mean(x);S=v'*v;
b=(v'*(y-mean(y)))/S;intercept=mean(y)-b*mean(x);
fit=intercept+b*x;e=y-fit;sigma=sqrt((e'*e)/(n-2));lev=1/n+v.^2/S;
q=linspace(min(x),max(x),181)';pred=intercept+b*q;se=sqrt(1/n+(q-mean(x)).^2/S);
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
    case 1  % 同方差噪声
        h={'Input','Response'};
        xl='Input'; yl='Response'; pal='tide';
        D=[
        7.52899444 9.28322906;
        7.37877649 9.67544592;
        5.80780523 7.59787096;
        3.75968604 5.01129102;
        1.56583808 1.82784446;
        8.95799945 11.4011047;
        7.56400325 10.8022355;
        4.58019164 6.83630163;
        5.23641937 6.57263012;
        8.0443251 10.3497987;
        0.340219014 1.37012412;
        1.31573228 1.46199158;
        8.378855 9.46298391;
        6.12428456 6.46607157;
        7.74037799 10.0493455;
        7.77257409 10.3618921;
        9.74092798 12.591783;
        8.6967797 9.86494867;
        6.18687883 7.60551621;
        4.74093637 6.73714763;
        7.47819409 9.86669718;
        4.7949132 6.59837114;
        2.25896837 3.73744413;
        1.29954518 2.69645365;
        3.46104817 4.13426983;
        9.00734979 11.8084013;
        5.9798023 8.73953883;
        1.39262063 2.48939649;
        4.20169537 6.61081883;
        5.21845755 6.92370336;
        0.6150316 1.27517207;
        8.45733239 9.60467898;
        3.16748467 4.81007023;
        1.79484329 2.97470724;
        4.3282978 5.57949854;
        4.70995418 4.34986991;
        9.68750412 12.3349944;
        7.28649599 8.49721698;
        8.91400888 11.3263319;
        3.67192254 4.88246653;
        9.47334127 11.7980615;
        8.08859794 10.886504;
        1.04959211 1.62348598;
        6.64615974 8.3223435;
        7.30337369 9.23746995;
        4.56591357 5.98263225;
        6.78123152 8.90921373;
        0.797800519 1.41339178;
        5.47117897 7.46364584;
        1.54964984 2.95932134;
        3.5663006 3.53349329;
        7.48579683 8.61706949;
        7.45288861 9.09478692;
        8.66806108 11.3155001;
        7.74766377 9.85369514;
        4.96471317 6.45014652;
        2.02947055 2.72600608;
        8.38144967 10.094349;
        4.10575614 5.5870751;
        6.98630091 10.657382;
        2.77819549 4.48265205;
        7.72732663 8.25990479;
        7.08189658 9.58003242;
        2.36386145 1.86399898;
        8.66444174 10.6542022;
        3.17149874 5.5766578;
        2.34174227 2.53738539;
        6.09408381 7.60841807;
        5.26100382 6.59453908;
        6.44904711 8.04698719;
        1.05531395 2.4571446;
        0.817668524 2.40213174;
        8.72762978 11.2082299;
        3.01372293 4.76911839;
        8.4896322 10.793034;
        4.77650449 7.6515055;
        2.59353696 4.16413838;
        1.06870314 2.97397447;
        7.89127179 10.0210239;
        3.38592345 4.64199257;
        6.0458217 7.65347794;
        7.69643759 9.57565933;
        4.59566845 6.47825133;
        6.85286812 9.40545829;
        3.45593809 4.32003686;
        8.99240403 11.566632;
        9.35315184 11.4389387;
        4.49824992 5.46360036;
        6.56091053 9.46096279;
        2.35009247 3.87917248;
        5.45604474 6.89474599;
        3.24168482 5.24544054;
        8.02801573 11.1037529;
        2.42117302 3.5575235;
        2.57342593 4.69438932;
        5.94653363 8.31778927;
        5.88879726 8.63191345;
        9.10728835 11.2155185;
        7.22969032 10.3104776;
        0.418697646 3.71540747;
        4.28436135 4.03658205;
        9.77215963 11.0327527;
        6.04495668 6.92046658;
        5.99007122 7.39260345;
        5.47436834 6.20653248;
        5.700811 6.43197356;
        1.71771446 3.44944021;
        0.322111874 1.09277121;
        6.76528814 7.76873323;
        8.85385322 11.4239726;
        7.94117003 10.6527828;
        3.10406451 4.6358599;
        2.0275949 2.94210242;
        3.26937963 2.8607778;
        5.46665779 8.3399578;
        7.04051144 8.11190291;
        3.44420224 4.92324073;
        1.14286097 1.46637198;
        6.0840338 7.1892838;
        0.519861007 0.837885299;
        3.27799201 5.75969339;
        4.76404318 6.32529107;
        4.75073012 6.53731967;
        5.60539661 6.23496104;
        4.62187406 4.92226752;
        ];
    case 2  % 随输入增加的噪声
        h={'Input','Response'};
        xl='Input'; yl='Response'; pal='spectrum';
        D=[
        9.74379048 12.202713;
        6.16014376 7.42767081;
        5.41079738 7.86109211;
        8.2427707 9.67749729;
        7.55262378 9.90781739;
        6.75256077 8.03823845;
        5.42007048 6.36485065;
        5.13697374 6.60182097;
        7.91600147 10.4492954;
        2.60609008 3.44373155;
        1.11980134 2.83069751;
        9.82905303 11.3358909;
        2.92281512 3.6606994;
        9.26221052 9.30786019;
        4.26418392 5.81460366;
        5.42063617 8.73737139;
        5.56353127 8.94647496;
        4.15136151 5.06411913;
        1.8892111 3.45958114;
        3.54642922 4.11032886;
        8.17456234 9.6257824;
        8.88919572 12.2718705;
        2.55139786 3.37453856;
        5.45912388 7.56907988;
        2.49823369 3.6836198;
        3.77937721 4.10616887;
        3.80058392 3.91775743;
        1.96186048 2.36524358;
        0.802779854 1.80510682;
        5.85543396 10.0048574;
        5.03346512 6.18926886;
        2.72600711 4.1541358;
        3.1994162 3.94652477;
        3.18141805 4.43689006;
        3.38620915 4.97199431;
        7.13419404 6.05126095;
        9.06972122 11.4668374;
        4.63124778 4.96669347;
        7.58450252 9.88947154;
        3.45622647 5.77751184;
        9.50714116 12.1976055;
        4.91734795 6.29791319;
        4.30931912 6.03769544;
        6.37947968 6.12339444;
        2.6329587 4.24093222;
        0.26263383 1.00283756;
        5.09885066 7.0716411;
        3.4187625 4.28190472;
        5.31624669 6.44733941;
        2.80949551 3.24691972;
        6.88865722 6.43388808;
        0.23751797 0.686288451;
        3.19005845 4.86285803;
        4.63162399 6.58169365;
        2.13485795 3.28570399;
        2.04027954 2.55229263;
        7.98089478 9.95402443;
        3.67394186 4.60642488;
        1.16154094 2.8905991;
        7.82931261 9.17909968;
        0.813070519 1.97047457;
        8.82225475 7.07006058;
        9.96323788 16.0941988;
        3.71991717 5.81293083;
        7.67826808 8.07947139;
        4.28103322 4.77206358;
        2.39227743 2.2527306;
        1.76421139 2.79420434;
        4.79248603 6.41106778;
        8.91471531 11.7141666;
        8.74392851 10.0235418;
        7.42751616 6.9284132;
        1.21402396 1.61374985;
        4.19805895 5.95332706;
        3.15032877 5.19915738;
        8.33237108 9.89081131;
        3.93428545 6.05554505;
        9.70082454 9.73702123;
        2.24961032 2.84834258;
        9.89876474 14.6725936;
        1.78921783 3.24430415;
        3.29852251 4.01363356;
        6.15549108 8.49039611;
        3.55400058 5.47099063;
        5.68327372 8.1194425;
        4.52641367 5.57126061;
        0.323507474 1.01474777;
        1.45065924 2.7440256;
        4.92424566 7.31505492;
        4.15328477 6.00645971;
        2.24881853 3.39404482;
        1.18178222 1.87988359;
        9.23079515 10.8668419;
        4.7594021 4.97683695;
        1.26513839 2.24190532;
        1.45086009 1.73755745;
        5.2105047 5.87188336;
        6.25909662 9.03808775;
        6.33506103 8.56503409;
        9.95407372 13.2077936;
        9.94283454 13.3690727;
        2.64081737 3.49931591;
        7.25652401 9.62149838;
        2.53335505 3.44138016;
        4.03889599 5.90104297;
        7.29301981 8.97160981;
        7.08234063 9.64323314;
        2.15718816 2.86630225;
        2.48351389 3.36259896;
        7.40118652 9.6325766;
        4.30994957 6.11728348;
        1.89025589 2.8505351;
        7.97287702 9.9270458;
        9.79337094 14.8677873;
        4.08123072 3.76557673;
        3.34482602 4.66795934;
        7.88918591 9.33773422;
        3.00672633 4.07076051;
        1.94340732 2.49453113;
        5.25373734 7.8196162;
        0.268666182 1.18430413;
        9.96330219 14.4800225;
        0.816173953 1.4566014;
        5.53348444 7.43949652;
        4.74273931 4.08463853;
        2.4204647 3.39062867;
        1.2496198 1.84906494;
        8.43734044 11.7162036;
        1.20627737 2.34106227;
        7.15827235 8.99301947;
        7.39209541 10.5100116;
        9.32498524 10.7555952;
        5.42564831 5.85346709;
        6.94269823 7.44810352;
        4.08845121 4.73218351;
        5.62078403 7.63743416;
        0.589151158 1.33675912;
        1.84405356 3.09551361;
        8.84650384 9.81261217;
        0.71644475 1.66517168;
        7.20471615 8.90836679;
        2.49106132 3.37591831;
        7.43034786 9.76410587;
        2.12058191 2.76575312;
        8.76609281 11.6602979;
        8.75177826 9.56486823;
        4.86514005 6.3575021;
        8.87738708 12.4031736;
        4.60101264 6.00169345;
        1.20909975 1.63501445;
        0.0788042715 0.654543098;
        3.01699109 3.92207755;
        9.92373014 9.93618306;
        2.79749152 5.08777973;
        6.33203007 6.84195177;
        1.52128784 2.52102056;
        6.3937744 7.67687771;
        2.93745645 4.40652885;
        1.40499936 2.19565732;
        1.8775296 3.455503;
        9.34883353 11.0336738;
        9.88001832 9.0972407;
        1.08653805 1.70161527;
        4.36027782 4.68763704;
        8.87735419 13.4387406;
        5.05453403 5.41597629;
        3.2043245 6.4009493;
        2.41163129 3.04974214;
        6.09379475 7.21910863;
        7.99963005 9.32347316;
        2.22316938 3.41048686;
        8.4566432 10.9499555;
        2.31198338 3.05856777;
        8.85565531 11.4304802;
        9.36844263 11.9158072;
        5.72791769 7.03988112;
        2.49319041 3.65888792;
        3.63666908 5.4700696;
        2.50770865 4.38979273;
        4.37643907 5.81525104;
        ];
    case 3  % 少量异常值
        h={'Input','Response'};
        xl='Input'; yl='Response'; pal='prism';
        D=[
        3.4964841 4.94316687;
        0.439224683 1.11091435;
        4.59866209 5.30059042;
        4.91119855 5.37453062;
        8.00102143 14.2344792;
        0.966058005 1.37152798;
        1.51307056 2.32724536;
        3.70059964 4.72419162;
        1.53727826 -2.21332793;
        0.489423992 1.21626371;
        5.70033126 7.8280994;
        1.80721158 4.16027563;
        0.143632375 0.746057668;
        5.61540348 6.59550335;
        7.23837688 9.42047611;
        6.03471362 7.82261741;
        1.59662751 1.68242335;
        2.12842649 2.85097218;
        4.39628087 8.44973901;
        5.19760085 7.64020746;
        1.99242517 2.90930715;
        5.96217315 7.18339922;
        8.02513928 9.39504203;
        1.57299308 3.04220543;
        5.78410194 7.64078323;
        9.10755653 10.2879357;
        8.95563751 10.138021;
        5.72631729 7.28075101;
        6.65902869 9.94831188;
        3.45758253 4.01658678;
        5.983914 6.89880977;
        6.12522657 8.69098524;
        9.96852138 12.3997653;
        7.69884717 10.608453;
        5.51727842 7.38418422;
        6.85981206 8.58813569;
        8.71055955 9.94726945;
        0.420626233 1.16015728;
        0.947594968 1.60645182;
        0.308358361 1.11574515;
        9.15027642 10.2313843;
        4.65003845 7.22585536;
        8.39947738 8.91213073;
        0.254254909 1.68395042;
        5.32039104 6.43144696;
        6.22253845 7.92847898;
        5.723668 8.2830705;
        2.65709268 3.39612155;
        1.57460044 2.60925442;
        6.80680727 9.24901193;
        5.06767064 6.34501682;
        0.31553439 0.836929679;
        1.0697993 1.68113609;
        0.858907903 1.70751508;
        4.85446103 6.22656283;
        5.23153671 7.37122493;
        9.53344302 11.6152948;
        5.71898832 8.54130787;
        3.60222362 5.97646912;
        4.20770019 4.70681445;
        7.68593231 9.12612608;
        9.37693919 10.0479431;
        8.09849545 9.95719929;
        1.94687975 2.89102956;
        7.19063104 8.6348055;
        8.41218444 11.1862663;
        0.439698253 0.592315511;
        2.28020777 3.24001534;
        3.09922324 5.37560822;
        7.72917418 9.33904094;
        5.19768872 6.69803937;
        5.41543625 6.35577009;
        6.65902675 8.22709079;
        8.48180204 10.5415445;
        5.93013193 7.08704682;
        6.66291209 7.77658352;
        0.093441274 -0.150972844;
        8.63779954 11.0860278;
        3.98501803 5.50949298;
        1.20316127 2.67641526;
        0.738194655 2.24014402;
        7.35917924 8.48900402;
        5.03044825 6.51210601;
        2.57585419 4.61276577;
        4.62105067 6.33394984;
        4.07698542 4.65244993;
        0.329902991 1.00954754;
        5.53044212 7.07802784;
        6.8866832 7.55575967;
        5.88278994 6.60359376;
        3.90130995 5.50528689;
        9.8262514 13.908132;
        4.15980847 4.95403788;
        8.55195983 10.1017602;
        4.15484162 5.41478099;
        0.0742936888 -0.44506741;
        6.13289569 6.71747539;
        2.32555405 3.55642016;
        7.42256195 8.98581198;
        3.26937611 3.84427982;
        1.18132563 1.3277945;
        7.57993816 9.00109479;
        4.77529347 5.24911408;
        6.37725003 8.55478258;
        2.37328606 3.05545458;
        7.6311948 8.79278071;
        1.93900572 4.3881637;
        8.17121574 9.51506466;
        5.36960769 7.68941972;
        1.15818939 0.788864419;
        9.62037161 12.4633163;
        4.87364218 6.16824506;
        8.97180137 10.5696895;
        8.05354645 10.708968;
        8.46456124 10.7806959;
        6.26292247 8.73076121;
        6.52730937 7.99666241;
        9.89794046 12.1728832;
        0.417548961 1.80208948;
        8.09571028 9.83879646;
        2.6993086 4.2715156;
        6.26605026 6.52526997;
        5.82900357 7.48291026;
        6.90758295 9.45271393;
        8.70305379 9.80898577;
        9.8332645 12.399414;
        7.51409083 9.99097204;
        6.39576685 8.46574764;
        6.33042227 8.06005594;
        7.95808654 10.8560142;
        2.74900045 3.3579528;
        0.475012212 1.82825915;
        7.4109447 8.87498909;
        6.29792005 8.24625611;
        7.44639001 9.54013634;
        2.01582365 2.69915223;
        1.87237392 4.15953465;
        9.84167341 11.7625534;
        2.42741457 3.44397087;
        0.869247092 2.59834323;
        7.22276273 8.47866209;
        8.34208619 11.3643835;
        7.00854527 8.27734078;
        1.0157758 1.76350923;
        7.96002269 8.47936061;
        3.73510795 3.99986889;
        5.7298461 7.03037308;
        0.099204959 1.18570819;
        6.95390774 7.64091936;
        6.41728871 8.53979925;
        ];
end
end
