function f = atlas_residual_model(scenario, palette, source, output, options)
% 回归残差与边际分布  /  Residuals with a marginal histogram    ·   residual_model
% 用共同纵轴对齐拟合残差与样本直方图，标出零线和均方根误差
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_residual_model(2,'balance',[],'myplot.pdf');
% 例  f = atlas_residual_model(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  同方差噪声   /   fusion   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
%   02  随输入增加的噪声   /   bloom   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
%   03  少量异常值   /   coral   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
% 参考入口  https://www.statsmodels.org/stable/examples/notebooks/generated/linear_regression_diagnostics_plots.html  ·  https://seaborn.pydata.org/generated/seaborn.rugplot.html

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
o.visible='on'; o.dpi=450; o.figsize=[871 460];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='residual_model'; s=scenario;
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
        xl='Input'; yl='Response'; pal='fusion';
        D=[
        6.81214746 8.30601162;
        6.24859017 8.03248006;
        9.42745297 11.2298079;
        2.52335234 3.30868239;
        3.93836061 5.59180151;
        8.82703706 11.4284617;
        7.97369857 8.54736936;
        8.61071616 10.4598671;
        0.809910945 1.64959876;
        8.43814909 10.959284;
        0.177868461 -0.0944832173;
        6.36091622 7.9125401;
        6.76391957 8.66610858;
        4.52884743 5.25048018;
        7.97629154 10.9366548;
        1.10155592 1.76903529;
        5.48083594 6.69638634;
        8.79887948 11.3404348;
        6.82341631 9.38854755;
        1.65633945 2.84442571;
        6.22001953 7.22449372;
        8.50206342 9.74757566;
        5.67988242 6.69329696;
        5.43862444 6.45139505;
        2.31700472 3.90034919;
        3.11496193 3.90725513;
        0.133224377 0.615710843;
        5.33104034 6.4904807;
        8.97065826 10.3003554;
        3.23854705 5.13028423;
        0.863628918 1.20837767;
        2.20667541 3.85308385;
        2.11196299 3.71859841;
        7.18344212 9.30418606;
        6.20534487 7.23507485;
        2.42811973 3.74580887;
        9.62194038 12.4825691;
        2.00825188 2.97205657;
        2.65407399 4.53581816;
        5.30004236 6.85325895;
        7.54361702 8.96362107;
        5.12681306 6.42798529;
        9.1147633 10.5459246;
        4.36627762 4.74785928;
        7.31930789 9.44874763;
        3.95967765 4.30885891;
        9.69133088 13.3923345;
        0.035915831 0.0944803677;
        2.54302546 2.40524324;
        0.241838829 1.57257021;
        0.0602845408 1.4694404;
        6.31115538 8.1197622;
        5.97707309 7.21054508;
        2.68420532 4.85964252;
        1.40303566 1.09935148;
        8.87318795 11.5382024;
        8.60130319 10.8305744;
        9.63466751 10.7614021;
        9.44304054 10.7468843;
        1.36143483 3.14785307;
        6.37711749 7.68530683;
        6.53783477 8.43773415;
        2.44906015 3.36220568;
        0.507927255 0.608861522;
        9.22749162 11.3594568;
        9.20666024 11.2431801;
        2.51991698 4.18274188;
        6.79803303 7.99056652;
        8.81629288 10.5408944;
        0.551653247 0.788502044;
        5.92688993 8.31204088;
        0.181864471 1.10148439;
        0.87876857 1.58045529;
        8.94662095 11.6022521;
        5.95763594 7.61213585;
        6.02173002 8.79208907;
        5.65805092 7.24072307;
        2.72593739 3.62900843;
        6.28262981 6.97785173;
        0.159653778 0.00326846231;
        5.93245505 7.19708432;
        8.51409399 9.70636148;
        2.34709172 3.38613533;
        2.92596568 4.31249055;
        4.66939087 5.97871024;
        2.29570292 3.76959855;
        7.42896675 8.89986902;
        7.87748069 8.52088203;
        3.5756668 4.89963931;
        4.80775546 6.3991101;
        9.95556345 11.340985;
        5.78367221 8.14097977;
        0.10212546 0.989859234;
        2.91156439 3.7766539;
        7.24068801 9.54026735;
        2.32388399 3.65240092;
        5.82464158 7.74554079;
        3.09171561 3.79335513;
        0.475530612 2.38456667;
        8.03545283 9.58903322;
        3.03009091 3.41748319;
        5.32944586 6.46492299;
        4.38809547 5.47795635;
        2.21584735 2.01229332;
        2.32358323 2.16898736;
        5.85944326 7.96850686;
        0.407496864 0.623322387;
        1.14482493 2.54168892;
        8.21857176 9.99886961;
        0.220585703 1.17716362;
        5.72165744 6.49885248;
        5.23842436 6.10477025;
        0.635895863 1.42669492;
        5.68428638 6.78864972;
        7.29076398 9.00096781;
        8.56980531 10.7620922;
        5.4643857 6.60817718;
        9.1082954 11.33888;
        4.68932227 7.51144078;
        7.23313187 9.00264543;
        6.16907174 7.86287648;
        3.49196215 4.2280865;
        7.0786234 9.08561242;
        8.99667391 10.9802228;
        1.9730433 2.65247188;
        ];
    case 2  % 随输入增加的噪声
        h={'Input','Response'};
        xl='Input'; yl='Response'; pal='bloom';
        D=[
        6.09827099 7.19983019;
        4.03280494 5.50401308;
        8.2238696 8.6352465;
        5.24939756 7.30438985;
        8.47207301 9.82195848;
        8.89409398 11.5835077;
        1.75178776 2.38002962;
        3.59401205 4.26078023;
        7.20242685 9.29042738;
        5.55418271 6.79669615;
        5.78356761 8.05609664;
        7.36105223 7.90400012;
        0.00266417904 0.793379485;
        5.61686945 6.90228296;
        4.56646388 5.23571647;
        5.51652015 5.84153319;
        9.17339119 11.1486426;
        8.4968746 10.4360328;
        2.34741117 3.29416333;
        8.98836597 11.2294028;
        5.87236992 7.73526903;
        9.20474641 10.7712243;
        2.37444998 3.50820679;
        9.53319239 12.5149918;
        8.69511666 10.7666861;
        0.119644612 0.681744395;
        9.29095885 14.0308796;
        6.42493259 9.51513037;
        5.89715776 7.06425848;
        8.70531042 10.6021131;
        5.06509502 7.9874933;
        8.32455979 9.79440174;
        8.85797889 9.99453055;
        3.64650242 4.66389973;
        0.841342349 1.48870597;
        2.54247801 3.92827132;
        4.19539491 4.96478737;
        2.107098 2.91648047;
        5.18519467 7.41483712;
        6.55775027 7.97271584;
        5.64158916 7.72797289;
        5.36723596 6.15548586;
        2.71612355 3.6016002;
        2.17614351 3.15555474;
        4.10198849 6.03005301;
        5.68094894 5.81763227;
        7.77717242 7.22786111;
        5.0966638 6.63723744;
        3.95618274 5.70621783;
        1.88720823 2.579846;
        4.97010427 5.04304137;
        4.62940051 5.86544429;
        6.86687736 8.87476155;
        6.21528981 8.36097988;
        9.42219982 12.3656032;
        1.78798704 1.57858077;
        3.34291627 4.13174898;
        1.66004759 2.40599161;
        1.26130968 1.88559796;
        0.370034511 1.02372505;
        6.73023634 9.95262168;
        2.06847501 3.28826549;
        7.10697155 8.36432682;
        6.25545427 8.27429911;
        2.6352492 4.0311307;
        0.619767116 1.58974534;
        5.52782346 6.03789003;
        0.576195458 1.5682619;
        8.17903129 10.977563;
        9.19540731 12.3322847;
        2.97493431 5.64544504;
        8.16705157 9.27545716;
        3.56530775 5.25216057;
        8.39963884 11.161183;
        8.66221845 9.03206404;
        3.52018561 5.3876002;
        1.43743452 1.96907168;
        2.59351451 3.45915058;
        6.81020066 7.80451462;
        5.00739975 7.17345569;
        6.66388958 8.76523065;
        6.09411424 8.10067193;
        1.77675626 2.9760986;
        4.1088152 5.32023828;
        7.65860194 10.063967;
        4.74844791 6.60712892;
        3.59913177 5.28075274;
        8.27166049 8.88232316;
        8.84001907 8.97713573;
        8.06593017 10.0833333;
        6.44625984 10.1823603;
        1.4598327 2.22174118;
        9.17682787 11.0025604;
        4.5671624 6.45787731;
        1.27052183 2.04497814;
        7.08056303 9.12956611;
        2.84894559 4.0528489;
        5.06908685 4.90859761;
        1.73217548 3.04033026;
        0.0358684066 0.909117172;
        0.489208628 1.47888986;
        7.67627279 10.6581849;
        8.50578549 10.7820797;
        0.980712815 2.15402236;
        4.27735446 5.95011247;
        1.98688407 3.13732866;
        6.72729635 9.7070751;
        6.51964958 8.74219588;
        8.65006053 10.7618935;
        7.57427609 9.11725895;
        2.88734984 4.06009017;
        6.84106111 6.54198722;
        1.26535136 2.23388869;
        4.52269136 6.56350521;
        6.90960271 8.12071606;
        3.12477202 4.57153724;
        1.64831396 2.57651751;
        6.98718312 8.69558895;
        3.18164216 4.81925305;
        0.613442518 1.44120121;
        7.16335706 11.0829827;
        9.94548718 12.627312;
        7.14670963 10.4716882;
        2.28762752 3.09592329;
        1.97809398 3.23276438;
        7.21355642 11.5874949;
        7.45318135 6.37728665;
        3.45571741 4.81507442;
        2.07412712 3.35022923;
        6.49850888 6.3996604;
        3.83973171 4.93139323;
        6.32410221 8.32813741;
        0.678995963 1.91454333;
        6.83311458 10.867889;
        3.14073112 5.14711702;
        6.66150593 8.40615064;
        8.92100778 8.98387407;
        1.62034052 2.66307234;
        6.87844669 8.05053701;
        9.54008741 11.3573321;
        6.09562087 8.58223277;
        1.01526155 1.77214254;
        8.92457051 12.7939057;
        9.85039314 9.80723752;
        6.48751903 7.8781993;
        6.30763523 8.22564813;
        4.79349288 6.47795867;
        7.65154836 8.27244473;
        2.05446577 3.16243784;
        5.64479781 7.57963576;
        5.78893905 7.95206276;
        6.60842011 9.78297898;
        3.527225 4.15844175;
        9.24827562 11.266581;
        6.96092686 8.87033333;
        6.43392736 8.81144308;
        5.0552738 7.42132775;
        0.587677354 1.26537874;
        3.84870136 5.23420475;
        2.83738961 4.90301839;
        9.95465311 11.9187944;
        2.51859331 2.93384512;
        3.31090626 4.46846122;
        1.82702942 1.98100829;
        8.51012509 10.2559551;
        7.28223425 8.9757332;
        3.52552091 4.53996568;
        9.28886765 10.1649196;
        8.14174964 7.46386675;
        1.19312563 1.60644393;
        7.7635194 9.1214819;
        8.14087337 10.5712696;
        4.95250583 5.57788191;
        4.932551 7.3556801;
        6.2303541 8.25428363;
        0.194477593 0.996680337;
        4.08209525 6.32073773;
        0.489689747 1.11244747;
        5.1730602 6.15436168;
        8.85288206 10.7878358;
        ];
    case 3  % 少量异常值
        h={'Input','Response'};
        xl='Input'; yl='Response'; pal='coral';
        D=[
        7.30588486 8.94574661;
        6.27472121 8.66013759;
        3.08305057 4.92288147;
        1.63005239 2.91572875;
        2.59675848 6.81603651;
        7.50917232 8.36406715;
        5.30345996 6.35398019;
        0.948717294 1.71474701;
        9.65476469 7.21462018;
        1.47820327 2.03093379;
        8.56670938 10.0954174;
        7.40288671 9.20804326;
        2.61327273 4.05758075;
        4.41008339 5.56172627;
        3.91533019 4.22409654;
        9.72551128 11.3489909;
        0.477310356 0.939134048;
        5.45540365 7.69230807;
        1.01471434 6.04394458;
        6.02536483 7.95176465;
        4.85535358 6.43989373;
        7.61418734 10.5153406;
        4.22693212 6.15061558;
        4.50306011 5.92627784;
        7.62376807 10.3580405;
        4.4781699 6.54100923;
        5.26753267 7.07408357;
        8.74660873 10.4701564;
        9.9984249 12.5836449;
        8.98388945 11.7059577;
        9.3757804 12.0371916;
        8.14645196 10.154206;
        1.07562042 2.05197169;
        0.325411789 1.02135309;
        9.57640075 12.0280975;
        1.440914 1.73534032;
        6.77585811 7.68444371;
        9.79296129 11.1405389;
        6.88275717 9.43367469;
        1.91817069 3.11514732;
        5.11591865 6.91028761;
        9.45896085 12.1137321;
        1.92788185 2.79661622;
        0.188187971 2.12225352;
        4.13629232 4.11065155;
        9.17656617 11.3230786;
        9.57262251 11.4551881;
        3.0640128 4.99680352;
        2.25450204 2.55471487;
        5.23828614 7.76642273;
        3.71940083 4.90833747;
        3.55615995 5.14271604;
        1.62370783 2.42618269;
        2.59753784 3.87020198;
        7.01010826 9.14345337;
        3.52631246 4.05469642;
        2.19388307 2.1616666;
        4.86219601 6.28715606;
        8.03817793 11.4687464;
        4.7332469 5.84142698;
        2.58414073 3.50846187;
        4.53244949 5.7153012;
        3.97921698 5.2829299;
        2.58959079 4.26431333;
        9.19750879 10.7519749;
        6.0839835 6.79445019;
        5.55003831 8.97744578;
        6.43347824 7.78915044;
        0.282226011 1.14800716;
        7.24329829 9.93877186;
        2.62091268 3.69007042;
        6.99305316 8.8543218;
        4.55440218 5.87935749;
        1.8533736 2.93007929;
        7.03823152 8.7829817;
        4.22588667 6.35420906;
        0.891884131 1.71505513;
        9.70202249 11.2583706;
        0.584877404 1.92113032;
        1.48468024 2.28137394;
        3.31694953 5.02019849;
        3.44934086 4.7723153;
        4.12587845 5.15292814;
        5.39916746 7.25228726;
        4.5711189 5.85008023;
        4.10807317 4.98456397;
        3.75699835 5.9201784;
        7.5361872 10.1760519;
        8.18457499 10.1361646;
        3.71489487 4.26531888;
        8.56978774 9.35827652;
        5.85793018 7.81189262;
        6.13634094 6.46537027;
        2.97235282 3.77623735;
        1.8971021 2.68676609;
        8.43986331 11.2383799;
        3.85133019 5.6931981;
        2.8578397 4.59703676;
        3.51722947 5.33165577;
        8.65961744 10.2498179;
        7.21660823 8.68316621;
        2.22361343 2.85447686;
        6.48252614 8.46369611;
        5.53550292 8.64761502;
        8.94482845 10.5172279;
        5.13036092 6.9932166;
        0.535652826 2.7832731;
        6.5423989 8.50048339;
        7.41524024 8.62468903;
        6.20157827 8.54006508;
        5.75993732 7.21680721;
        8.3106988 10.0908275;
        7.68957911 10.0573847;
        1.15720223 2.74059962;
        1.68330519 2.9354956;
        8.35844676 11.2660391;
        2.80007444 3.72559969;
        7.17076289 8.67873064;
        4.05323641 4.82845889;
        3.52727267 4.71066604;
        5.42222557 8.85941519;
        5.79799784 7.20508354;
        9.54545218 11.2328918;
        6.07789403 7.18947808;
        8.65252073 11.2014329;
        9.0123659 10.3800462;
        7.59750183 8.68788457;
        6.62791551 7.09124412;
        1.22035912 2.03121132;
        4.26846239 4.76589753;
        7.99303543 9.60243678;
        9.20047929 11.1954339;
        4.744995 6.68607157;
        8.8004773 11.8374313;
        6.42338897 7.97142602;
        0.126592451 1.24547052;
        0.334608074 1.66277695;
        4.74359405 6.82888513;
        9.87596953 11.9044101;
        3.04607715 3.85422109;
        5.46460476 6.55139424;
        1.43542303 3.01450128;
        8.10902646 9.91664056;
        9.24724126 11.6333756;
        2.86493152 3.74979531;
        6.64359249 9.68314448;
        3.97973544 5.16161562;
        2.79351631 3.65947469;
        9.21395883 11.0285471;
        6.04586862 8.5321087;
        ];
end
end
