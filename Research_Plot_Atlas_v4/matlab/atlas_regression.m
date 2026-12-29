function f = atlas_regression(scenario, palette, source, output, options)
% 回归区间与残差诊断  /  Regression and residual checks    ·   regression
% 回归直线与均值 95% 置信带，另列残差和样本量，检查趋势与拟合偏离
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_regression(2,'balance',[],'myplot.pdf');
% 例  f = atlas_regression(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  同方差噪声   /   tide   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
%   02  随输入增加的噪声   /   spectrum   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
%   03  少量异常值   /   prism   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
% 参考入口  https://www.statsmodels.org/stable/examples/notebooks/generated/linear_regression_diagnostics_plots.html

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
o.visible='on'; o.dpi=450; o.figsize=[940 475];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='regression'; s=scenario;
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
x=D(:,1);y=D(:,2);n=numel(x);
assert(n>=4 && max(x)>min(x) && max(y)>min(y),'Use at least four varying pairs.');
[fit,e,lev,sigma,q,pred,se]=regressFit(x,y);
rmse=sqrt(mean(e.^2));rsq=1-sum(e.^2)/sum((y-mean(y)).^2);
side=strcmp(key,'regression');
if side
    a.Position=[.094 .155 .431 .711];b=axes('Parent',f,'Position',[.644 .155 .325 .711]);hold(b,'on');
    delta=tcrit(n-1)*sigma*se;
    patch(a,[q;flipud(q)],[pred-delta;flipud(pred+delta)],tint(P(2,:),.71),'EdgeColor','none');
    scatter(a,x,y,18,'MarkerFaceColor',tint(P(1,:),.44),'MarkerEdgeColor',tint(P(1,:),-.08),'LineWidth',.42);
    plot(a,q,pred,'Color',P(2,:),'LineWidth',1.8);labelAxes(a,xl,yl);xlim(a,spanPad(x,.05));
    panelName(a,sprintf('OLS and 95%% mean CI    /    R² = %.3f',rsq));u=b;
else
    a.Position=[.103 .16 .582 .706];b=axes('Parent',f,'Position',[.723 .16 .243 .706]);hold(b,'on');u=a;
end
scatter(u,fit,e,19,'MarkerFaceColor',tint(P(1,:),.38),'MarkerEdgeColor',tint(P(1,:),-.16),'LineWidth',.5);
bound=max(1e-10,max(abs(e)))*1.07;xlim(u,spanPad(fit));ylim(u,[-bound bound]);
plot(u,xlim(u),[0 0],'--','Color',[.12 .15 .19],'LineWidth',1.2);
labelAxes(u,['Fitted ' yl],'Residual');panelName(u,sprintf('RMSE = %.3g    /    n = %d',rmse,n));
if ~side
    bins=linspace(-bound,bound,18);counts=histcounts(e,bins);
    barh(b,(bins(1:end-1)+bins(2:end))/2,counts,.97,'FaceColor',tint(P(2,:),.39),'EdgeColor','w','LineWidth',1);
    ylim(b,[-bound bound]);yticks(b,[]);xlim(b,[0 max(counts)*1.1]);
    plot(b,xlim(b),[0 0],'--','Color',[.12 .15 .19],'LineWidth',1);
    xlabel(b,'Count');panelName(b,'Residuals');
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
function q=tcrit(n)
assert(n>1,'Need at least two independent observations.');
v=n-1;u=betaincinv(.05,v/2,.5);q=sqrt(v*(1-u)/u);
end

function [fit,e,lev,sigma,q,pred,se]=regressFit(x,y)
n=numel(x);v=x-mean(x);S=v'*v;
b=(v'*(y-mean(y)))/S;intercept=mean(y)-b*mean(x);
fit=intercept+b*x;e=y-fit;sigma=sqrt((e'*e)/(n-2));lev=1/n+v.^2/S;
q=linspace(min(x),max(x),181)';pred=intercept+b*q;se=sqrt(1/n+(q-mean(x)).^2/S);
end

function lim=spanPad(v,pad)
if nargin<2,pad=.08;end
lo=min(v(:));hi=max(v(:));d=hi-lo;
if d==0,d=max(.1,abs(lo)*.1);end
lim=[lo-pad*d hi+pad*d];
end

function panelName(ax,txt)
title(ax,txt,'FontSize',11,'FontWeight','bold','Interpreter','none');
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 同方差噪声
        h={'Input','Response'};
        xl='Input'; yl='Response'; pal='tide';
        D=[
        8.14268176 9.73818889;
        1.53930581 2.48294099;
        2.90981874 4.94198581;
        0.871501274 0.573392161;
        8.33801094 9.54074576;
        6.69359217 9.26930108;
        2.32324656 3.90012067;
        6.41471282 9.16678431;
        2.56056997 3.38286325;
        0.828060066 2.4701413;
        4.61453504 6.72372144;
        0.534118063 1.94343708;
        5.60106774 8.63840656;
        3.96005873 5.09558031;
        5.72777554 8.29071123;
        2.63978272 3.03385587;
        0.925011114 0.333528321;
        0.586638494 0.780891296;
        7.44692144 8.81547109;
        5.21749583 6.97180942;
        1.09497045 1.54388952;
        8.44467691 10.1904229;
        5.74576804 8.55947618;
        9.74169537 13.029783;
        0.00302976941 0.383858432;
        5.31487035 7.63922625;
        6.22782495 7.43625015;
        8.28036036 10.0868225;
        2.62934568 3.86671624;
        9.34584284 10.4439523;
        3.9238 4.99532408;
        8.10486145 10.2989542;
        9.5616106 11.9237441;
        1.26656565 2.45450444;
        9.88125954 12.929962;
        8.79907788 11.2803777;
        5.04751994 6.46179566;
        2.16355099 4.64228758;
        4.58953217 6.14325716;
        6.76430914 8.20542212;
        6.49784246 9.99534421;
        8.10514742 9.95502368;
        2.40010959 3.27083324;
        1.66798704 2.02247646;
        7.48742336 9.63652448;
        5.77890467 8.98628646;
        0.381128625 1.79414633;
        0.941102449 2.57935323;
        9.34629992 11.556849;
        1.55698272 3.91175943;
        1.15291482 1.42464947;
        2.81853628 4.16601622;
        3.63199475 5.06496331;
        5.5993382 7.17115429;
        7.92472833 9.96147423;
        2.62276779 2.86331647;
        3.90196419 5.03877751;
        0.778834677 1.89103433;
        5.99007371 7.10322958;
        7.12254228 10.1965548;
        2.97923071 4.77410091;
        2.7160232 2.24780667;
        2.3563179 3.18829707;
        9.10753446 10.7460811;
        1.84291886 2.51672493;
        1.91883992 3.4111575;
        8.59966392 10.5100495;
        8.65036534 9.69633377;
        4.6382364 6.78135962;
        8.80803862 10.2985059;
        3.07065758 6.06615251;
        6.02269839 8.27824881;
        6.8704094 9.00510936;
        4.88063931 5.14867583;
        2.77645011 4.49487706;
        8.28112026 10.8677656;
        8.7934531 9.47906436;
        4.85665368 5.620183;
        5.84506711 7.65606559;
        8.03925639 9.847606;
        8.04853465 9.97445908;
        8.46409607 10.1621791;
        0.420716298 0.938125779;
        2.50881882 2.63158048;
        4.18072898 5.08847222;
        6.34180787 8.10969426;
        3.57852874 5.1050187;
        1.77119591 3.37942159;
        0.062100328 0.364210315;
        4.80356081 6.53153888;
        5.31760548 7.24384819;
        9.99289512 12.6400106;
        2.94099591 4.0335362;
        2.40500458 3.41215498;
        9.42228736 11.5309884;
        1.95894063 3.70785304;
        7.90128239 9.35183032;
        2.37551249 4.06820085;
        5.40826795 6.73468615;
        6.25299191 7.17552072;
        4.629577 6.56871134;
        4.42745002 5.69637036;
        6.55845577 9.23160109;
        9.46249918 12.0866187;
        5.13253626 5.86548006;
        5.23918461 7.24276317;
        3.73087032 4.08180283;
        2.87190134 2.67808522;
        9.81599795 13.0500486;
        3.24784143 4.20632014;
        8.210906 10.6875659;
        2.81965163 3.25218832;
        0.111862004 1.40254183;
        8.15284233 10.7140499;
        9.36259424 13.420726;
        9.17468304 10.3160371;
        4.45633859 6.76620929;
        9.50374223 12.9140589;
        0.586381381 1.2303154;
        5.7674516 6.56287376;
        2.65660418 2.73578261;
        5.87901981 7.87966259;
        4.91242513 6.67810377;
        0.955085555 1.14847305;
        6.95097936 8.03655103;
        ];
    case 2  % 随输入增加的噪声
        h={'Input','Response'};
        xl='Input'; yl='Response'; pal='spectrum';
        D=[
        2.94129452 4.20700803;
        8.76808649 9.09334238;
        5.07924891 7.05970364;
        6.07541585 6.673446;
        2.24877629 3.177761;
        4.95439621 7.16830191;
        1.9705459 1.99922157;
        0.132828869 0.74826252;
        2.45408067 3.45196298;
        6.4056503 8.00583405;
        5.32137916 3.77898626;
        5.63111415 8.06109078;
        8.20096342 13.0916484;
        3.25601691 4.44027085;
        2.50162536 3.44487464;
        4.92042166 6.33604573;
        4.24992951 4.97587597;
        6.96263875 9.24139057;
        6.88181984 8.16139468;
        8.28258438 11.7319206;
        8.37722388 10.0696358;
        5.2148782 6.29232467;
        4.86843711 5.49500667;
        9.25654264 12.243237;
        1.20375124 2.05138745;
        5.65887927 6.83462815;
        2.84097523 4.11066288;
        3.38135065 5.72115775;
        3.88421934 5.53821008;
        1.34447204 2.00754448;
        1.39750635 2.12194597;
        1.64340762 2.12950876;
        5.62120869 6.34316661;
        3.18185113 5.09608134;
        2.37009781 3.11534782;
        7.42667775 9.38923289;
        5.47357552 7.59919874;
        0.35330815 0.797036967;
        0.289516601 1.03085197;
        6.99006811 6.37363168;
        5.33929648 7.57546594;
        6.4143341 7.3666156;
        0.766847545 1.74494589;
        6.8354225 5.95230946;
        6.20615582 8.70916395;
        2.5436119 3.30673905;
        5.9888697 9.5515263;
        2.07350192 3.38818;
        3.10018254 3.29568973;
        7.78012208 9.73032642;
        8.25880005 11.2431732;
        2.96416906 3.48462751;
        7.84921472 9.3952863;
        0.272671953 0.817329432;
        5.27698291 6.16554676;
        7.48494641 9.94719688;
        5.83425478 7.83029711;
        6.21046705 6.00061533;
        2.74639652 3.88375013;
        2.45890894 3.62818475;
        7.12733859 9.49241183;
        6.46828806 6.59116964;
        4.77804827 6.32230866;
        0.704619283 1.51693319;
        1.63300141 2.68991857;
        1.84398802 2.96953662;
        7.01866429 8.61383169;
        8.76612283 12.0790233;
        1.87437458 2.98473913;
        0.393307042 0.936861963;
        7.75820072 9.84665504;
        8.0377417 12.0221554;
        3.91015899 5.82923107;
        9.9149384 12.6664821;
        5.68040732 6.24171515;
        4.88774637 6.73742265;
        1.53447268 1.99067859;
        0.707233156 1.34505675;
        8.10979449 8.01501507;
        2.74155586 3.84719552;
        2.83083913 2.66577605;
        1.01759828 2.24172526;
        3.59402173 4.66158114;
        5.32611529 6.60871837;
        5.06459044 6.07102809;
        6.41119995 8.54254334;
        9.30746105 13.0238121;
        9.22354993 12.8560161;
        8.6929783 9.45137866;
        2.49664213 3.72207978;
        3.90565191 3.84357862;
        4.41629666 6.53566685;
        7.04680507 10.8485891;
        3.21194188 4.60750787;
        7.90978499 9.78854827;
        4.80045447 6.52940021;
        0.190990082 1.03104702;
        4.02296907 3.77286881;
        3.11369338 4.53322765;
        7.4426844 10.7461865;
        7.16396269 9.29288313;
        3.43610149 4.41322686;
        7.31220277 8.60167866;
        8.6308268 10.5151088;
        9.8520061 12.6305826;
        6.78541818 7.9426462;
        8.23135784 9.61975793;
        7.73285672 10.1328956;
        2.92366162 5.30143788;
        6.39215375 8.73765346;
        1.47874059 1.94517878;
        2.43640044 3.52687541;
        8.7442876 9.90919412;
        2.16004742 2.05586172;
        2.73458484 3.42397356;
        2.52090261 3.15698965;
        2.35625321 3.70657714;
        8.39143641 9.86982203;
        1.09630541 1.25501786;
        7.21491865 8.79399658;
        6.54358757 9.00297875;
        1.5328047 1.94620154;
        5.50232619 6.93002164;
        4.95484341 6.2537516;
        8.28703373 9.28060467;
        1.94044901 3.1160271;
        3.77547229 6.20032956;
        6.61139426 7.55730289;
        4.26638478 7.00504476;
        1.2851673 1.58547671;
        3.45930787 5.65873936;
        1.21422277 1.50031326;
        2.39228826 3.54507623;
        2.84084128 4.29296597;
        6.07788413 7.66928362;
        1.334032 2.15949718;
        2.58347816 3.63423664;
        6.98272473 7.65882606;
        0.303631903 1.20023042;
        2.96774375 3.20029093;
        8.46277775 11.6467703;
        7.09044932 8.86607657;
        5.57659171 6.71575611;
        6.08715571 8.37725487;
        5.95692596 7.35719803;
        1.64827628 2.59748522;
        3.42363303 4.04667032;
        0.709154578 1.55088289;
        0.529164427 1.46926733;
        0.251784647 1.01103677;
        1.00908921 2.06317877;
        2.87754573 3.78202363;
        6.35135453 7.31742548;
        9.50983521 7.10314521;
        8.75302303 11.0183297;
        9.83739572 10.9095709;
        7.3600897 8.25383253;
        6.50458652 8.35339363;
        4.08117064 6.06065904;
        5.13517391 5.61711426;
        8.70894277 12.7795008;
        2.59034845 4.83415738;
        5.41389332 5.65740132;
        2.94871383 4.73019242;
        0.387784976 1.44884507;
        1.42057291 2.42899287;
        8.42122976 11.1865953;
        8.22272736 10.3339596;
        6.92402397 10.4711966;
        4.3737475 4.41434421;
        7.74232653 10.763107;
        8.67589343 12.6358948;
        9.36647934 14.1799304;
        1.29627806 1.87447884;
        3.28547574 4.7590085;
        2.70109176 2.62944332;
        0.413498129 1.31932373;
        8.69955994 8.67886379;
        2.3517552 3.29433471;
        4.66566618 5.65858628;
        ];
    case 3  % 少量异常值
        h={'Input','Response'};
        xl='Input'; yl='Response'; pal='prism';
        D=[
        5.85382759 7.91144493;
        0.757000747 1.61784176;
        9.13600673 11.3032244;
        3.46378081 4.65726411;
        3.57091377 8.41986323;
        5.05180178 6.2360118;
        6.51204687 8.33700638;
        2.44651186 3.3046728;
        0.443993213 -3.67576652;
        3.87232505 5.47140316;
        0.116960993 2.03129706;
        4.36041682 6.08617202;
        8.18477846 10.2984897;
        5.30861729 6.62419386;
        0.465830438 1.37402549;
        7.77325414 10.0340071;
        5.34006471 5.84443825;
        3.45386383 4.47891202;
        9.18326258 15.5434003;
        4.32393352 5.29314831;
        3.7438002 5.7252829;
        3.59975185 5.57522638;
        1.55114592 1.81021862;
        5.57645679 6.31955922;
        2.34844576 2.92781792;
        6.68982321 6.24028063;
        8.87891762 11.8894598;
        7.6719985 9.10957313;
        9.07996687 11.8446857;
        6.3229679 7.93448598;
        1.88347503 3.14179591;
        5.06574681 7.81551844;
        2.15981085 3.47471866;
        0.254431584 1.44807344;
        1.18177291 2.13833212;
        7.03567706 8.85815193;
        5.40242747 8.20400265;
        4.22845422 5.69584842;
        1.37528018 0.679598043;
        3.59063982 5.97768379;
        4.34504097 5.68448412;
        0.154864115 0.883429252;
        2.69103216 4.37532537;
        0.490073543 0.471511132;
        7.24968936 9.33274328;
        9.95498223 12.3772707;
        8.96734274 11.3867074;
        7.51712039 9.88577849;
        9.70748459 12.0109625;
        5.20345319 5.88454797;
        3.73565657 4.41807252;
        5.75582366 7.59699183;
        2.86243961 4.0042097;
        6.75330398 8.23960667;
        4.69395978 7.58861446;
        6.59557992 8.61567796;
        3.64455755 5.52987548;
        7.77560432 9.55492569;
        3.93814026 5.62556152;
        4.80139558 7.41745752;
        8.18629602 10.3553443;
        1.28812184 0.765405344;
        6.14216562 7.7875567;
        9.63626888 11.6543987;
        0.68795746 2.69355761;
        0.14752566 0.769595848;
        9.98562044 12.095607;
        0.771445128 1.60481692;
        5.185679 7.70570394;
        1.27795119 2.40092188;
        1.28982441 2.76818631;
        4.56605971 6.47010341;
        9.9403123 12.842513;
        1.25113337 1.9530978;
        3.96150442 4.55442575;
        4.34013359 5.54169083;
        3.53226567 6.40482732;
        1.07215862 2.1767304;
        0.354733607 1.51340082;
        1.79045697 2.32287097;
        6.22380753 8.03226829;
        2.25804178 3.1538417;
        1.87291804 2.56742488;
        9.67539388 12.4193292;
        7.52704639 8.63783632;
        2.72508781 3.84864414;
        5.72448674 6.19329472;
        8.66422678 10.1060438;
        6.95261577 9.08386149;
        9.48985358 12.3286977;
        2.58716397 4.00012889;
        1.54047864 1.96447462;
        3.3560205 4.46036192;
        6.85090643 8.84886094;
        2.5472169 4.57081323;
        1.37231995 2.79677801;
        2.39819786 4.7831433;
        9.69664672 11.9124717;
        9.60327979 12.0503784;
        9.57568274 11.4153429;
        5.24475262 7.58575738;
        4.12794925 5.8997154;
        6.47228923 8.3072823;
        8.74088325 10.9306669;
        8.35426299 11.0604031;
        1.34809301 2.74671609;
        1.74862968 2.77690005;
        9.0562017 11.1713642;
        2.94419108 4.89469056;
        2.47631895 4.2061347;
        0.422540257 0.91488551;
        5.16496865 6.48448046;
        8.84306816 10.4496928;
        0.61506387 1.4254965;
        8.45700017 9.83905293;
        4.89113596 6.37705899;
        0.531000489 2.61224306;
        7.61917511 9.72409954;
        9.86603813 12.7570357;
        3.46573522 5.03272939;
        6.93393625 7.92727819;
        2.34739207 3.02697437;
        9.89644276 11.9629269;
        0.892134652 1.86507191;
        0.00513638826 1.97702282;
        7.15699498 9.47205294;
        2.76705116 3.45749912;
        9.07454624 10.5490062;
        0.445752471 0.928907444;
        0.651727352 1.57743062;
        4.54855873 6.22443658;
        5.84790431 6.95681148;
        7.24412778 8.41698912;
        2.79134139 3.88158959;
        3.01669925 4.34149685;
        9.67799865 11.0401888;
        9.68761068 12.1030471;
        1.47190545 2.72697206;
        6.28079288 8.58605867;
        6.44888051 8.12386646;
        1.25963866 1.76988964;
        8.33330636 9.84526553;
        1.90930745 4.26499579;
        7.6648724 10.6411707;
        2.89077405 3.96097626;
        2.30021149 2.66311641;
        2.81754993 4.55485323;
        2.93917783 4.57423471;
        6.35058206 8.51530188;
        3.12137359 4.31172972;
        ];
end
end
