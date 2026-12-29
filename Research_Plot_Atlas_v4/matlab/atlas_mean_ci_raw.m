function f = atlas_mean_ci_raw(scenario, palette, source, output, options)
% 组均值区间与试验分布  /  Means with confidence limits and raw trials    ·   mean_ci_raw
% 并排展示各组实测值、分布与样本均值的双侧 95% t 置信区间
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_mean_ci_raw(2,'balance',[],'myplot.pdf');
% 例  f = atlas_mean_ci_raw(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   prism   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   ember   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   mineral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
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
o.visible='on'; o.dpi=450; o.figsize=[886 475];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='mean_ci_raw'; s=scenario;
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
        xl='Group'; yl='Latency (ms)'; pal='prism';
        D=[
        4.06458649 4.70359501 4.79982279 5.63628449;
        3.22053775 4.2482913 4.79859853 5.89573742;
        4.12174026 4.83590052 5.87144805 6.4763957;
        4.22025124 3.05519267 5.60778981 6.11270399;
        3.44892939 4.33139312 5.58669591 6.15638017;
        3.88042765 3.90377994 5.06157454 5.45401827;
        4.53543044 4.35451314 5.98233272 5.60153441;
        4.75723265 4.13550465 5.70067597 5.87068532;
        3.24912024 4.19289012 4.89611363 5.32934063;
        4.03327427 4.81746135 5.3159398 5.5605319;
        3.44611351 4.38338438 5.33657893 5.77344656;
        3.51034543 4.53972956 5.09730731 5.5768309;
        3.05679234 4.66208359 4.96741833 4.97017521;
        3.7886308 4.54071107 4.99644727 4.85580998;
        3.59005898 4.54668019 5.92270053 5.13850586;
        3.82370177 4.16912455 3.93204412 5.84935447;
        3.38491644 4.54035765 6.23078693 5.22406517;
        4.23359292 4.53673778 5.12430169 5.22561335;
        3.25744104 3.97556461 5.99491128 5.29969632;
        4.41852664 3.53117529 3.85300283 5.21619206;
        3.87313817 4.1732895 6.74700478 5.97021268;
        3.81983597 4.50786948 4.17012575 5.40174787;
        4.57807976 3.80970615 6.44857052 5.18298034;
        3.37527643 4.16414611 7.14241508 5.19753871;
        3.52341867 4.02273072 5.55480806 5.71347367;
        4.4805951 5.23740961 3.67883636 5.8373976;
        3.98571831 4.16723568 5.80339044 5.21988557;
        3.62368876 4.96082621 6.4272938 6.18503902;
        4.23679443 4.82545951 5.27493674 6.40286183;
        4.36295501 4.53920252 3.99855777 5.50191004;
        3.81210557 4.4645218 4.24496845 5.78061263;
        4.16606722 4.24167348 5.31510189 5.97969671;
        3.86996532 4.61252809 5.1461976 5.89547387;
        3.9286178 4.62757573 4.82520852 6.11082768;
        3.18059295 4.29953735 4.23009628 6.11942491;
        3.50900168 4.38297749 6.01393931 5.52536955;
        3.1539401 3.95174887 5.86499809 5.48890402;
        4.10257892 3.2529677 5.21917871 4.97041964;
        5.16837486 4.43200505 4.16618557 4.76860602;
        3.87592892 4.71045163 6.19220269 6.77362393;
        3.76204976 3.89417891 6.05653474 5.61887923;
        4.53358892 4.41680233 6.4671133 6.15765686;
        4.92596051 4.47551257 5.03265678 5.34268351;
        4.64777799 4.75961542 4.61382949 6.01271577;
        3.74766913 5.29422167 4.6035204 5.83650428;
        4.27814403 4.74087502 5.29092521 5.91560984;
        3.4317358 4.74111428 4.14316651 5.39607955;
        4.61509731 3.80109257 4.87647417 5.15487592;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='ember';
        D=[
        3.74767297 3.39277179 4.49392832 3.60626838;
        3.29556692 6.30754087 4.55457368 4.53544194;
        4.22765177 3.64718567 3.56640529 4.31297116;
        3.97155253 4.2506044 4.68228155 3.60383176;
        3.28277743 4.18087237 4.61120486 4.36810732;
        4.8061032 4.05205841 5.66187219 4.03767941;
        3.15260574 5.64107863 5.33981301 3.70860777;
        3.84495535 5.82230282 4.40061049 4.93174515;
        3.96965197 3.65293677 4.61084709 4.32554398;
        3.33393072 4.20547141 4.80308389 3.99577656;
        3.89596802 2.91272278 3.71585678 5.9296759;
        3.64191393 6.06748126 4.69768953 4.9685812;
        4.74923362 5.37244924 3.78204566 4.57513022;
        3.46727456 4.94169049 4.33424318 3.20382373;
        4.10322498 4.40118104 4.50185883 5.81716195;
        4.26500138 3.30860313 3.85344279 4.45919745;
        4.02066548 3.73266958 4.62048598 3.55296984;
        3.43877107 4.95115323 3.88963768 4.31614272;
        4.96179711 5.09280095 5.52676738 4.21889688;
        4.43114036 4.28089203 4.63947053 4.47245003;
        4.05862792 3.39901439 4.99639013 4.28331975;
        3.02970267 3.5650007 3.81466101 4.3881167;
        4.03382873 3.87148629 4.71506461 6.56514654;
        4.55052995 3.27092667 4.4241051 5.00358542;
        4.6885741 3.75546942 3.99527004 4.48558688;
        4.31999353 3.50303703 3.7840553 5.49604732;
        4.52113067 3.97097494 4.67890116 4.31046932;
        4.31660352 4.03225148 5.13491321 3.15090221;
        3.76815039 3.5307455 3.41825683 5.30939472;
        3.85432491 5.6591632 3.70910846 5.1209442;
        3.763568 6.06752248 4.00883217 3.98125246;
        3.28952364 4.82837884 5.66422554 4.11494973;
        3.2357806 4.07697594 5.14784802 3.59797079;
        3.6563066 3.46882903 4.10270445 4.09987964;
        3.67646941 4.66033179 4.29084851 4.27347714;
        4.27640525 3.79360771 4.43444536 4.7891348;
        4.1436573 3.53121727 4.02483134 4.93312543;
        3.45250316 4.35543986 4.73161825 4.50955055;
        3.4676556 4.76529129 4.43960565 5.71593174;
        4.1143055 4.23266791 4.09146674 4.00082394;
        3.70541965 3.66690226 4.30154896 3.76470208;
        3.26215961 4.09544284 3.68110676 3.47560854;
        3.36157109 3.99490375 3.70248867 6.36825883;
        4.20137983 5.25537224 4.25255567 4.23154969;
        3.50370656 3.91759086 4.16025094 4.06409654;
        4.34120642 3.6815442 3.91309288 4.40821233;
        3.86182887 4.57063897 4.7970939 3.47884782;
        3.0161811 3.74308975 4.61133046 3.78427684;
        3.17570655 5.37979794 3.97329954 5.78265543;
        3.50429748 4.71371064 4.68374452 5.46865238;
        3.89087952 3.8280529 4.358274 4.76814427;
        4.2611948 4.06541872 3.93442433 4.81126159;
        3.24234674 3.45898312 4.41293599 2.91575095;
        3.28531304 5.24349134 4.02150092 5.34671227;
        3.50689169 4.67290269 3.27363932 3.89901848;
        3.81808215 4.87138461 4.31778366 4.20860707;
        4.37821106 5.47104776 3.4636811 4.49156519;
        4.25321724 5.65677551 3.58308771 4.4076545;
        3.11515503 4.92374343 4.94802409 4.87368975;
        4.12184035 3.26016097 4.11126675 5.22252586;
        3.54058901 5.17692193 3.96251451 4.60623937;
        2.98276246 4.33533054 4.69912188 3.75601329;
        4.43708657 4.32983265 4.71039325 4.58583061;
        4.13562321 3.27549434 4.32759013 6.67810971;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='mineral';
        D=[
        5.2745485 3.9394069 4.69643836 5.20180706;
        3.76502845 4.06660398 5.16216833 6.09220546;
        5.45213919 6.94517028 5.34815665 5.41645288;
        4.46668182 4.799331 3.56669109 6.36757586;
        3.97968849 4.27225847 5.27749003 6.86757678;
        4.15222325 5.47288125 4.91628598 6.18368247;
        4.01087574 4.31725441 4.6897339 6.32939821;
        5.06911333 5.3953694 4.923178 6.11715014;
        3.99338882 4.64428604 6.13215425 6.30606383;
        5.90435868 6.04455122 5.70692788 6.85267674;
        4.41836388 5.06647639 3.47020654 6.63283988;
        4.01386567 4.79586997 4.91286027 6.80938088;
        4.61183881 5.64047101 4.92026125 6.54093419;
        4.40273491 5.85660742 5.10652647 6.85627851;
        5.69821963 5.81338107 5.37888359 6.11699927;
        3.99180347 4.97950192 6.12445647 6.39981015;
        4.42809705 3.86445459 4.79483888 6.7326558;
        4.83127515 6.20357214 6.73583616 6.90489086;
        4.06363081 6.17296538 4.37545709 6.69885842;
        4.01904152 5.77210804 4.94548856 5.14558796;
        4.0014573 5.96706401 6.27324342 4.77858389;
        4.60141596 4.93725455 4.87888681 6.73732559;
        4.25863778 6.83137192 4.88770164 6.38108502;
        3.9767037 4.59231946 4.30218629 6.56245614;
        4.46077727 5.67338951 6.48293567 6.57590349;
        4.33196532 4.21712684 5.01790322 6.35794846;
        4.47239258 4.59985417 5.37008395 6.43768931;
        4.64749184 5.22832324 4.03567987 6.56862985;
        4.52240064 4.87496535 4.55973328 6.13846748;
        4.0965807 3.54686194 5.41046248 4.85638392;
        4.17802045 4.54730715 4.46429524 6.09374027;
        4.29459883 6.6294303 4.989254 4.8063372;
        3.80630101 6.95967017 5.31971071 5.10172568;
        4.23862204 6.52803523 4.75164446 4.76511259;
        4.23337387 4.86250533 5.84572437 6.29041052;
        4.05338953 3.90026891 5.28833065 6.42704195;
        5.60703294 5.73891957 4.71838146 5.10096259;
        4.58851601 4.84461847 5.57913189 5.88777899;
        4.46331023 5.57988363 5.38020632 7.26808803;
        4.3903943 4.81608881 5.02095138 5.52317294;
        4.61462115 5.26918355 4.89039134 6.73258964;
        4.12733485 5.28586969 5.26172466 5.07007831;
        4.29496753 5.31913947 5.22048265 6.8513663;
        4.61231463 4.59641562 6.31484882 6.26357315;
        3.93983244 6.0064679 6.37632612 5.20281405;
        3.77143878 4.53792189 4.64371288 6.64963945;
        4.28656813 5.6826578 4.87725438 4.96448179;
        5.5844982 5.68732939 4.5033522 4.79002599;
        4.60610462 6.06169927 4.12973149 7.08380281;
        6.13359897 5.38822255 5.62429498 6.43414973;
        4.46704417 5.29277208 4.74085502 6.40702742;
        4.32830055 6.04191993 6.62548533 6.45754463;
        4.12670572 3.53728681 4.08290617 6.20613251;
        4.27458906 6.21762397 6.36583422 5.20661757;
        6.29553778 4.58303781 5.80339041 6.19113784;
        5.99537316 7.11323554 4.96539276 4.91613226;
        6.14068626 6.08870139 4.42784342 6.22295684;
        5.08898631 4.27400297 6.62974302 6.86416925;
        4.18879746 5.90848144 4.04054665 6.05234812;
        4.31828552 5.94904275 5.12636583 5.18209838;
        4.50042942 6.67959991 4.63906007 6.43046356;
        4.31494476 6.57026991 5.13271137 6.60492341;
        4.35459624 3.90007867 5.82592345 6.82570812;
        4.51930947 6.15361802 5.99965595 4.7060749;
        4.47655171 6.10179085 6.52847955 6.63192006;
        4.61172677 4.17716664 4.69313825 5.57438165;
        4.29003951 5.88844503 4.49785497 4.98272786;
        4.87263808 5.76792929 4.59893178 4.93844858;
        4.49369844 6.53741138 4.791492 6.37115012;
        4.66032755 4.05549282 5.04105307 5.91953493;
        4.1177418 5.62582289 5.0907943 5.11420624;
        4.27426675 4.48473089 7.36891684 6.8523;
        5.76493647 3.95804415 4.19788362 6.69169659;
        4.11364428 6.0010602 4.57956191 6.44585833;
        4.62532815 5.7335616 4.37999159 6.43855491;
        5.74065748 3.95854756 5.30508961 4.56949417;
        4.52669107 5.07664541 4.55612402 6.217306;
        4.22290546 6.43400391 6.07572781 4.52025264;
        4.08084296 5.4965327 5.56853653 4.90871481;
        4.46350971 4.26235793 4.99720205 6.39278454;
        ];
end
end
