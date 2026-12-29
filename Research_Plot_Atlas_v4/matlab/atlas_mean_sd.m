function f = atlas_mean_sd(scenario, palette, source, output, options)
% 标准差与组内波动  /  Means and sample variation    ·   mean_sd
% 均值 ± 1 个样本标准差，原始点与组内波动并列，保留数值读数
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_mean_sd(2,'balance',[],'myplot.pdf');
% 例  f = atlas_mean_sd(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   mineral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
% 参考入口  https://github.com/mjskay/ggdist  ·  https://github.com/RainCloudPlots/RainCloudPlots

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
o.visible='on'; o.dpi=450; o.figsize=[891 480];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='mean_sd'; s=scenario;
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
[n,m]=size(D);ci=strcmp(key,'mean_ci_raw');assert(n>=2,'At least two trials per group.');
mu=mean(D,1);e=std(D,0,1);if ci,e=intervalWidth(D);end
a.Position=[.102 .158 .432 .71];b=axes('Parent',f,'Position',[.632 .158 .333 .71]);hold(b,'on');
xlim(a,[.45 m+.55]);ylim(a,spanPad(D,.092));xticks(a,1:m);xticklabels(a,h);
if m>6||max(cellfun(@numel,h))>5,xtickangle(a,30);end
set(a,'YGrid','on','GridColor',[215 223 231]/255,'GridAlpha',.78);
xlim(b,spanPad([mu-e mu+e],.18));rowFrame(b,h,m);
for i=1:m
    v=D(:,i);c=P(i,:);edge=tint(c,-.2);
    if max(v)>min(v)
        q=linspace(min(v),max(v),185)';den=sampleKde(v,q);bound=i+.085+.32*den/max(den);
        patch(a,[bound;(i+.085)*ones(size(q))],[q;flipud(q)],tint(c,.63),'EdgeColor','none');
        plot(a,bound,q,'Color',edge,'LineWidth',1.17);
    end
    scatter(a,i-.153+swarm(v,.167),v,15,'MarkerFaceColor',tint(c,.36),'MarkerEdgeColor',edge,'LineWidth',.46);
    plot(a,[i-.34 i+.17],[mu(i) mu(i)],'Color',edge,'LineWidth',1.66);
    errorbar(b,mu(i),i+.074,e(i),'horizontal','d','MarkerFaceColor',c,'MarkerEdgeColor',edge,'Color',edge,'LineWidth',1.8,'CapSize',9,'MarkerSize',6.5);
    if m<=6
        label=sprintf('%.2f ± %.2f',mu(i),e(i));
        if ci,label=sprintf('%.2f   [%.2f, %.2f]',mu(i),mu(i)-e(i),mu(i)+e(i));end
        centerLabel(b,mean(xlim(b)),i-.237,label,9.25);
    end
end
panelName(a,sprintf('All observations   /   n = %d per group',n));
label='Mean ± 1 SD';if ci,label='Mean and 95% CI';end
panelName(b,label);labelAxes(a,xl,yl);xlabel(b,yl);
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

function z=swarm(v,amp)
if nargin<2,amp=.18;end
[~,k]=sort(v);z=zeros(size(v));
z(k)=amp*(2*mod((0:numel(k)-1)*.61803398875+.5,1)-1);
end

function rowFrame(ax,labels,n,bands)
if nargin<4,bands=true;end
set(ax,'YLim',[.5 n+.5],'YDir','reverse','YTick',[],'TickLabelInterpreter','none');
if ~isempty(labels),set(ax,'YTick',1:n,'YTickLabel',labels);end
if bands
    xlim(ax,xlim(ax));bound=xlim(ax);
    for j=2:2:n
        patch(ax,bound([1 2 2 1]),j+[-.49 -.49 .49 .49],[241 244 248]/255,'EdgeColor','none','HandleVisibility','off');
    end
end
set(ax,'XGrid','on','YGrid','off','GridColor',[215 223 231]/255,'GridAlpha',.68);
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

function t=centerLabel(ax,x,y,txt,sz,ha,bold)
if nargin<5,sz=9.4;end
if nargin<6,ha='center';end
if nargin<7,bold=false;end
t=text(ax,x,y,txt,'Color','k','FontSize',sz,'VerticalAlignment','middle','HorizontalAlignment',ha,'Interpreter','none');
if bold,t.FontWeight='bold';end
end

function err=intervalWidth(D)
n=size(D,1);assert(n>=2,'At least two independent observations per group.');
err=tcrit(n)*std(D,0,1)/sqrt(n);
end

function q=tcrit(n)
assert(n>1,'Need at least two independent observations.');
v=n-1;u=betaincinv(.05,v/2,.5);q=sqrt(v*(1-u)/u);
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 近正态组
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='mineral';
        D=[
        3.43499977 4.92712852 6.07758086 6.03113585;
        3.43068973 4.71531521 4.34274799 5.80411441;
        3.20760465 4.82414813 3.7593455 5.63815719;
        4.36920026 4.8976112 5.90187031 5.76913346;
        4.54606788 4.29846498 5.4226645 6.64484572;
        4.15649342 4.80523742 6.01422679 5.20969071;
        5.07384351 4.56898929 4.52468101 4.05723705;
        4.02744563 4.47704379 4.7561667 4.76196201;
        4.54200518 4.51016663 4.44366689 5.66542798;
        4.4846968 4.0948525 5.31736782 5.8707831;
        4.56918145 4.06841748 4.61703607 5.21503793;
        3.59112785 4.67807512 6.46634079 4.849939;
        4.7045737 4.71370322 6.36880726 5.36303571;
        3.81253468 5.24680749 6.06241068 6.73165695;
        4.36499648 4.83687285 5.29245693 5.49569675;
        3.84343972 4.79553948 5.21463717 5.4842402;
        3.40217637 4.06842662 4.08258403 5.47109806;
        4.281032 4.14384334 6.44979194 5.46428249;
        4.83972111 5.08213404 5.90035639 6.74647897;
        3.85547182 5.08188257 5.45036118 5.46257805;
        3.44552257 4.39668309 5.17170161 5.07480325;
        4.58416175 4.92283794 5.67872133 5.17781216;
        4.30643425 4.18916331 4.70141802 6.16460481;
        3.14772426 4.41005216 5.32534949 6.05291035;
        4.58002911 5.14397038 5.16768717 5.54757677;
        3.39038694 3.96877685 5.84534686 4.85007715;
        3.33949314 5.30705272 3.78272417 5.06674413;
        3.88598297 3.9921843 4.8022605 5.36540313;
        4.72288368 4.09453465 6.74592552 5.30156499;
        3.7060486 4.32021702 5.97967267 5.59838489;
        4.51876517 4.85050656 5.03880763 4.27495313;
        3.22527317 4.2798509 5.15232244 5.81324437;
        2.91796594 4.90068482 4.73668633 6.10018929;
        3.20979551 4.03595599 5.66759371 5.46106247;
        4.05195658 4.1254312 4.75081141 5.26586984;
        4.26257054 5.06828505 5.07735388 5.11329515;
        5.14512655 4.3632722 5.21132848 5.65618923;
        3.89769065 4.42522567 4.44833891 4.27859264;
        4.82926237 3.73831212 7.4953895 4.90934111;
        3.41621839 4.76693301 3.6389876 5.65299487;
        4.75043196 4.24860365 4.8974067 5.27531653;
        4.27453502 5.25994422 5.91666777 4.93322618;
        5.24433687 4.94042592 5.23897248 5.97251904;
        3.77369832 4.61142735 5.41225389 5.81616096;
        4.12755082 4.03827626 5.05362955 6.15813313;
        3.20077155 4.54772442 6.01926957 5.56234011;
        3.15365157 4.56972172 6.07271016 6.08527311;
        3.62000507 4.40139854 5.2631953 5.47366412;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='thermal';
        D=[
        4.14313569 5.47355469 4.07296995 7.0140682;
        3.6133277 3.74663773 5.09754372 5.34363052;
        3.57459063 5.00388439 4.60123445 5.69666426;
        3.59352027 4.26770758 5.1960245 4.94098638;
        3.23760553 3.83033693 4.31243772 3.76363015;
        4.28028288 4.72956183 3.93157949 4.68352109;
        3.92947323 4.65376967 4.6087944 5.64603552;
        4.98728336 5.34710794 4.30785361 5.36315963;
        3.31868088 3.29955895 4.86379333 3.66359634;
        4.03233251 4.57564273 4.27979026 5.59995893;
        4.52167679 3.75800708 4.37290749 4.28901858;
        3.16504401 4.78953692 3.52434992 5.20716872;
        4.60072026 3.48030025 5.31840797 4.07059376;
        4.62281104 3.94026221 4.00905296 3.89367163;
        3.65125654 4.24381632 3.83312347 6.39459306;
        4.80254362 3.8412201 4.16469941 6.11050147;
        4.00670607 3.48780906 4.61218164 4.58662191;
        3.94016532 5.50063357 4.6969266 5.96422419;
        3.85578846 4.24259139 4.33581884 5.94847375;
        3.86920281 2.94982817 3.88509111 4.63529168;
        4.12052598 4.00476811 4.26205068 4.40302692;
        4.05947623 3.50580833 3.87490363 4.97192265;
        3.56071001 4.34952951 3.57885431 3.65223648;
        3.38658362 3.14236793 3.68590961 3.80975381;
        4.72236471 3.54301085 3.76711515 4.69392098;
        3.49254864 3.91645698 4.35734034 4.67907201;
        3.1699618 3.21865628 4.52540064 4.92537186;
        4.40470417 3.91303971 4.82112993 4.00316398;
        4.8312791 4.14259469 4.24338975 5.88649979;
        3.48811154 3.08706337 4.03312741 3.57782828;
        3.60073216 3.83366768 4.49074925 4.30372634;
        4.22515399 4.04500656 4.42728778 3.91996555;
        4.36550768 5.05658978 4.97231526 5.37263257;
        3.96086295 2.98930666 4.9708237 4.42863132;
        3.24273948 2.7616018 3.91516762 5.20190886;
        3.93584244 8.24409611 4.24544141 4.83372493;
        2.87678018 3.56417303 4.7899766 3.47693153;
        3.3359171 3.76090505 5.85797165 4.3202194;
        2.99286685 3.66465712 4.51706262 4.76715121;
        3.36077371 4.92458093 4.19911993 5.60916598;
        4.0497109 5.42079396 4.08395785 4.57559095;
        4.56171478 3.51589133 4.63688404 4.12192382;
        3.98104233 6.1362184 4.08473827 4.360516;
        4.34978277 5.36466489 4.20301797 3.96357516;
        3.94228246 4.67106749 4.32087749 6.65992689;
        3.92106941 3.62954641 4.34236346 6.94464413;
        3.6312145 7.32750264 3.75812767 3.38518466;
        3.66045344 3.91087132 4.75707916 4.20809792;
        4.47483742 4.34198043 4.22881571 3.86470921;
        4.13344004 3.79836721 4.81096541 5.07227277;
        4.95745666 3.23993384 4.22895698 3.81960462;
        4.08676875 2.5714256 3.31463128 4.88761144;
        4.30215726 4.32501496 4.37558392 3.95552872;
        4.1737926 4.73905796 4.32203855 5.60712927;
        3.17853908 4.27659002 3.86589731 4.77081214;
        4.14911556 4.25388514 5.05840933 4.99102089;
        4.39559921 3.71211305 3.33109778 4.59275107;
        3.42931539 3.02928514 3.91712973 3.90528046;
        3.74872472 3.60849512 4.37372668 4.30503447;
        4.15683564 3.94963578 3.67895281 3.54210225;
        3.47449585 4.168007 3.90681091 4.73085683;
        3.5452703 4.77044527 4.40367137 4.37801568;
        3.97818434 3.11231492 5.21801395 4.59251982;
        3.69033558 3.87531017 4.36363067 3.01694659;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='fusion';
        D=[
        5.81842159 4.51301014 5.94530948 6.29571662;
        4.47217362 5.53310625 5.10063939 4.92373901;
        4.48029884 4.09140493 5.28751506 6.49093942;
        4.3672314 4.44912669 4.54769681 6.55929453;
        6.07547343 4.64201598 6.66304906 4.83853337;
        4.19274674 4.54760645 6.021982 4.75432293;
        4.63300047 5.97503238 6.48329973 4.76877251;
        5.87947048 4.81975038 5.05455484 4.84185987;
        5.29595137 4.81108019 4.41269166 6.9849586;
        5.61706848 6.13085708 6.28777318 6.79351362;
        4.35048926 4.72794874 4.88495547 4.82547639;
        5.61670888 4.0351396 5.12593416 6.81505808;
        4.36581136 4.71373634 6.39799633 6.19704177;
        4.82699922 6.08542634 4.64277464 5.0550794;
        5.43448204 4.92326153 4.09769888 6.88038737;
        4.52197106 6.4954536 5.70197374 4.99327056;
        5.34057038 5.52247748 5.40777996 6.69580683;
        3.73680559 5.69408587 5.45198488 6.27616192;
        4.76976374 4.91167203 6.23946221 6.46637555;
        4.30635823 5.05426063 4.36575459 6.59182338;
        4.23617461 6.5204098 5.07836542 4.96617189;
        3.8551312 6.62429751 4.76020559 6.30360008;
        5.83206166 4.58076719 4.41872802 4.8344544;
        4.17547153 5.05470461 6.10277361 5.04149847;
        4.38393561 4.8163284 4.62407307 6.64077589;
        4.08558407 4.27527419 5.26643414 6.52046039;
        5.97994028 4.22980187 7.0766358 6.74504516;
        4.23980317 4.6250948 3.69575795 4.83132278;
        4.30114299 5.55020588 5.37575852 6.55524859;
        4.67091744 5.91395431 6.67527056 6.81364979;
        5.8220253 5.71669801 4.31362426 6.75226322;
        4.19980221 6.20881452 4.36705931 6.41165454;
        4.42345136 6.26491328 5.30026784 6.53188958;
        5.48854396 4.06407296 4.79923632 4.80865296;
        4.56149287 4.11299538 4.18650825 6.52512452;
        4.03904799 4.79571487 3.49896359 5.9625057;
        4.47530057 4.52052241 4.08078052 5.38831607;
        4.98384387 6.4252141 4.72657607 6.32688597;
        4.23925473 6.79145263 6.84387535 6.45453109;
        4.15843251 4.55221377 6.19477025 5.06833771;
        4.58146358 4.44226631 5.13675045 6.20368362;
        5.60562483 4.75321267 5.42949607 5.21994632;
        4.16795772 4.70562064 5.5007982 6.73056371;
        4.03336986 6.60882759 5.6579162 5.14388027;
        5.671429 4.62244662 4.98225964 5.11132217;
        4.41992156 4.64768238 5.85145599 5.15578592;
        3.86199244 4.15122165 5.98762916 5.05899253;
        5.29448306 4.62364533 4.5711552 6.35417537;
        4.19817209 6.09083647 4.57967906 6.33384699;
        5.02216874 5.75452031 4.61979248 6.29158015;
        4.17437536 5.8654763 4.84430285 5.03770736;
        3.75060065 6.23146422 4.59983593 6.40217383;
        4.72983244 6.15114165 4.06631523 5.05935848;
        4.11967285 5.58896442 6.68824313 6.87028428;
        4.32241036 4.29691288 5.01563839 5.01407073;
        5.68535631 6.72412055 5.23329702 4.65190734;
        4.89774458 5.76642608 4.88982192 4.73048049;
        4.47314131 4.86458141 6.32523204 5.4938665;
        3.83933419 4.83719773 4.31433703 6.78219045;
        4.3883846 5.87995134 6.96610537 7.01214148;
        4.43759774 6.26190087 3.40474361 6.02927856;
        5.29430078 6.09079735 5.00088221 5.43814101;
        4.61175876 5.93595839 5.24543528 5.36575397;
        4.29846918 6.68966282 6.67781114 6.55695967;
        6.05924956 4.34270268 5.34114651 6.36884237;
        4.42829254 3.99757925 5.8953334 6.64852608;
        4.39321429 6.19790206 4.61111601 6.59418893;
        4.59068525 6.77690615 6.53966826 4.80402515;
        4.12604206 3.84404466 3.88245784 4.92801144;
        4.39721406 6.19451793 4.69844035 6.67022096;
        4.01517888 4.06636699 6.23168787 6.42027553;
        4.00590093 4.82162321 6.26003683 4.85744153;
        4.38098348 4.26418116 6.09391077 5.06383258;
        5.98074168 6.02296536 5.2881148 6.45658324;
        4.20537382 5.56277867 4.82594959 6.12971102;
        4.12233089 4.97645476 5.17002141 6.18321402;
        4.77764427 4.96335917 6.29100685 6.60907183;
        6.18282595 4.8900036 4.86226943 5.42721996;
        5.85108303 6.28341932 5.1610045 6.59069089;
        4.26849996 4.03247873 5.99764907 6.37958226;
        ];
end
end
