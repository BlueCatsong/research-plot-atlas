function f = atlas_shift_function(scenario, palette, source, output, options)
% 分位数位移图  /  Quantile shift function    ·   shift_function
% 对比两个独立样本在 10% 至 90% 分位处的差异和点区间
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_shift_function(2,'balance',[],'myplot.pdf');
% 例  f = atlas_shift_function(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   spectrum   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
%   02  偏态长尾   /   prism   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
%   03  双峰混合   /   ember   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
% 参考入口  https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html  ·  https://docs.scipy.org/doc/scipy/reference/stats.html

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
key='shift_function'; s=scenario;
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
[n,m]=size(D);B=3000;
if strcmp(key,'shift_function')
    q=.1:.1:.9;delta=sampleQuant(D(:,2),q)-sampleQuant(D(:,1),q);
    z=D(:,1);y=D(:,2);
    boot=sampleQuant(y(randi(n,n,B)),q)-sampleQuant(z(randi(n,n,B)),q);
    ci=sampleQuant(boot',[.025 .975]);
    band(a,q,ci(1,:),ci(2,:),P(1,:),.18);yline(a,0,'--','Color',grey,'LineWidth',.95);
    drawLine(a,q,delta,1,'',true);
    labelAxes(a,'Quantile','B - A (ms)','Pointwise 95% bootstrap intervals');
elseif strcmp(key,'simultaneous_rank')
    samples=zeros(B,m);
    for j=1:m,z=D(:,j);samples(:,j)=mean(z(randi(n,B,n)),2);end
    [~,order]=sort(samples,2);[~,rank0]=sort(order,2);M=zeros(m);
    for j=1:m,M(:,j)=mean(rank0==j,1)';end
    displayHeat(a,M,cm,'Probability',[0 1],'%.2f');tickText(a,h,true);xticks(a,1:m);
    labelAxes(a,'Rank (1 = lowest mean)','Group','Bootstrap rank frequencies');
elseif strcmp(key,'bootstrap_dist')
    z=D(:,1);means=mean(z(randi(n,B,n)),2);q=sampleQuant(means,[.025 .975]);
    histSeries(a,means,35,P(1,:));vspan(a,q(1),q(2),P(2,:));xline(a,mean(z),'Color',P(2,:),'LineWidth',2);
    xline(a,q,'--','Color',P(2,:),'LineWidth',1.15);
    labelAxes(a,'Bootstrap mean (ms)','Count',sprintf('3,000 draws   /   95%% percentile interval [%.2f, %.2f]',q(1),q(2)));
else
    pool=D(:);obs=mean(D(:,2))-mean(D(:,1));null0=zeros(B,1);
    for j=1:B
        z=pool(randperm(2*n));null0(j)=mean(z(n+1:end))-mean(z(1:n));
    end
    p=(1+sum(abs(null0)>=abs(obs)))/(B+1);
    histSeries(a,null0,36,P(1,:));xline(a,obs,'Color',P(2,:),'LineWidth',2.1);xline(a,-obs,'--','Color',P(2,:),'LineWidth',1.15);
    labelAxes(a,'Mean difference B - A (ms)','Count',sprintf('Permutation null   /   observed %.2f ms   /   two-sided p = %.3g',obs,p));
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
function z=sampleQuant(data,p)
% 采用与 NumPy 默认一致的线性插值顺序统计量，观测按行排列。
if isvector(data),data=data(:);end
X=sort(data,1);idx=1+(size(X,1)-1)*p(:);
a=floor(idx);b=ceil(idx);w=idx-a;
z=(1-w).*X(a,:)+w.*X(b,:);
end

function im=displayHeat(a,M,cmap,label,lim,fmt,barFlag,reverse)
if nargin<5 || isempty(lim),lim=[min(M,[],'all','omitnan') max(M,[],'all','omitnan')];end
if nargin<6,fmt='';end
if nargin<7,barFlag=true;end
if nargin<8,reverse=true;end
if diff(lim)<=0,lim(2)=lim(1)+1;end
im=imagesc(a,M,lim);im.AlphaData=isfinite(M);colormap(a,cmap);clim(a,lim);
xlim(a,[.5 size(M,2)+.5]);ylim(a,[.5 size(M,1)+.5]);
if reverse,a.YDir='reverse';else,a.YDir='normal';end
grid(a,'off');a.TickLength=[0 0];
if barFlag,cb=colorbar(a);cb.Label.String=label;end
if ~isempty(fmt)
    for ii=1:size(M,1)
        for jj=1:size(M,2)
            v=M(ii,jj);if ~isfinite(v),continue;end
            idx=max(1,min(size(cmap,1),1+floor((v-lim(1))/diff(lim)*size(cmap,1))));
            color=[1 1 1];if cmap(idx,:)*[.299;.587;.114]>.56,color=[.08 .15 .22];end
            text(a,jj,ii,sprintf(fmt,v),'Color',color,'HorizontalAlignment','center','FontSize',10);
        end
    end
end
end

function hp=band(ax,x,lo,hi,c,alpha)
if nargin<6, alpha=.2; end
x=x(:);lo=lo(:);hi=hi(:);keep=isfinite(x+lo+hi);
x=x(keep);lo=lo(keep);hi=hi(keep);
hp=patch(ax,[x;flipud(x)],[lo;flipud(hi)],c,'FaceAlpha',alpha,'EdgeColor','none','HandleVisibility','off');
end

function hp=vspan(ax,lo,hi,c,q)
if nargin<5,q=.12;end
lim=ylim(ax);ylim(ax,lim);
hp=patch(ax,[lo hi hi lo],lim([1 1 2 2]),c,'FaceAlpha',q,'EdgeColor','none','HandleVisibility','off');
uistack(hp,'bottom');
end

function tickText(ax,lab,onY)
if nargin<3,onY=false;end
if onY,yticks(ax,1:numel(lab));yticklabels(ax,lab);
else,xticks(ax,1:numel(lab));xticklabels(ax,lab);end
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
        h={'A','B'};
        xl='Group'; yl='Latency (ms)'; pal='spectrum';
        D=[
        4.08434169 4.26257965;
        3.1895188 4.87676621;
        3.37841342 5.04725087;
        4.81168353 4.70730665;
        3.52241685 4.22152844;
        3.32000304 5.22378259;
        3.68018839 4.11412575;
        4.02183732 4.04454458;
        3.78040778 4.89801983;
        3.64064043 4.74451619;
        3.9962511 4.164779;
        4.52848488 4.66459685;
        4.30601744 4.84429465;
        3.28153642 4.07838185;
        3.45114623 4.24443861;
        3.36717569 4.93710688;
        3.80010126 4.7448042;
        3.58150804 4.21261714;
        2.87771249 3.57015123;
        4.68642801 4.59178749;
        3.95272189 4.19967137;
        3.3447041 4.48146522;
        3.01796578 4.55907216;
        4.47217339 4.04392741;
        3.34176734 3.96399289;
        3.48407771 5.47092448;
        3.62009445 5.25822215;
        3.54539871 4.65495619;
        3.56688432 5.3841385;
        4.5986317 4.94751683;
        3.68065305 4.21486609;
        3.47138099 3.96902884;
        4.39060616 3.70255955;
        5.20577915 4.71014759;
        4.31235026 5.23165377;
        3.8171671 3.66615152;
        3.22971077 4.6124175;
        4.53122799 4.81633093;
        3.61320325 4.51711618;
        4.06761986 4.63707584;
        4.09848502 4.89601902;
        3.9413553 3.97238594;
        3.68751394 5.03954491;
        4.10578124 4.79359838;
        3.64808821 4.45971937;
        4.42934312 4.60997626;
        3.99521646 4.41003522;
        3.32293024 4.72353414;
        ];
    case 2  % 偏态长尾
        h={'A','B'};
        xl='Group'; yl='Latency (ms)'; pal='prism';
        D=[
        4.48575454 4.06003914;
        4.18785696 3.72749195;
        3.57681779 3.48427821;
        3.17493978 3.69692006;
        4.45505692 4.07928401;
        4.34021694 5.05845043;
        4.2703307 4.78488014;
        4.14549077 3.6456306;
        3.86937097 2.84488802;
        4.00398352 5.03397361;
        2.94631972 4.36373868;
        4.37516171 3.55819825;
        4.62786694 4.60939259;
        3.02042425 3.26287846;
        3.54861361 3.53211984;
        4.02814343 3.84626373;
        3.21028851 5.09535376;
        3.48601695 3.54442599;
        4.77000963 4.56457272;
        3.88846166 4.98430156;
        4.74167038 3.27933179;
        4.29016547 3.45407017;
        3.77016318 4.72605548;
        4.14714829 4.65676215;
        3.8014867 4.09130739;
        3.70793191 5.67704985;
        4.42312955 5.10425733;
        4.05768773 3.68198719;
        3.37892227 4.65110151;
        4.2768868 4.71021399;
        3.73677243 3.01248892;
        3.03116992 4.09886368;
        2.83945327 3.22372193;
        4.29908675 3.84442884;
        4.19997175 3.57235843;
        5.11207709 3.02821202;
        4.40645407 5.09334923;
        3.18366357 4.62634397;
        4.48053257 5.7748631;
        3.80000446 2.78969832;
        4.16794194 4.2936841;
        3.77280581 4.46085113;
        4.89277799 3.93686918;
        3.19164366 3.84183562;
        4.15345466 7.29046658;
        4.04733962 4.77001085;
        4.556619 3.63023514;
        5.24130769 4.48595927;
        3.78440262 3.44389926;
        3.76215769 3.6199171;
        3.65512891 3.75355703;
        3.63601645 5.5084203;
        4.20331478 4.05990742;
        3.86876997 5.96255189;
        5.21413081 4.09467878;
        3.80989631 3.62364188;
        4.28798904 3.9144669;
        3.92286296 3.59349795;
        3.47235961 6.63039098;
        4.85877502 4.0555692;
        5.18474919 3.34282896;
        3.97832364 4.05063558;
        3.15076941 4.271239;
        4.95383058 5.21282145;
        ];
    case 3  % 双峰混合
        h={'A','B'};
        xl='Group'; yl='Latency (ms)'; pal='ember';
        D=[
        4.87709868 5.55540906;
        5.61024316 4.35890146;
        4.44717785 6.38027551;
        4.34899463 5.07270699;
        3.90677112 4.80447134;
        4.13660559 4.72452017;
        5.65001144 5.83092061;
        4.1271722 5.37717537;
        4.5505337 4.92238203;
        4.43442421 4.27553676;
        3.68711877 6.37740641;
        3.72614664 4.69961791;
        4.33589086 6.31035551;
        5.21963362 4.35440847;
        3.90713296 4.23923198;
        4.0522942 6.49624542;
        3.87171706 5.85762939;
        4.11326696 5.67985186;
        4.28188956 4.32795578;
        4.27591919 5.48166411;
        5.75900339 6.21310871;
        4.65852024 4.53625517;
        4.27382433 5.14470381;
        4.9629233 4.7672318;
        4.37559357 6.36862899;
        4.28823911 6.45157426;
        4.05245057 6.18229083;
        3.89478249 5.46199375;
        4.23894945 4.60968777;
        4.4297378 4.79635249;
        5.8074991 4.51449529;
        5.90163203 4.42687361;
        4.46661123 5.89702751;
        4.244591 4.46848611;
        4.15663523 4.22944595;
        4.28812451 4.32920915;
        4.64102214 4.2469233;
        3.9560809 6.14549587;
        5.64540701 4.3998568;
        6.23434 5.43418414;
        4.55878446 5.9945673;
        4.25521836 6.03348913;
        4.73881859 4.57523576;
        4.42848185 5.036863;
        5.0309058 4.36555112;
        4.59343751 5.02522106;
        4.00099349 4.91088541;
        4.45089005 4.14551686;
        6.04803589 4.71532402;
        5.86390659 4.22198598;
        5.6832307 6.56295332;
        3.97877483 3.97098851;
        5.53010481 5.01938393;
        4.7931104 5.95981707;
        5.7750896 6.26463843;
        4.13891107 4.02583138;
        3.87844745 4.04988251;
        4.48083608 4.4209567;
        6.16720898 6.48405106;
        4.09882961 5.83627153;
        4.14028304 4.77067064;
        4.13817259 5.78334116;
        4.48006006 5.69456433;
        4.28971109 5.96100525;
        5.37898395 5.03962321;
        4.3268465 4.66234095;
        4.25694867 5.22148296;
        4.34142756 5.74856651;
        4.02927644 4.4966572;
        3.72225667 5.74827206;
        5.64620845 5.10363121;
        3.67804766 3.84014486;
        4.23138171 4.51682661;
        4.08291189 4.00195548;
        3.86219806 4.50532435;
        3.71926127 5.88847553;
        3.83685352 6.43379829;
        3.91008702 6.2936109;
        4.600393 4.61216885;
        4.23591409 4.09287824;
        ];
end
end
