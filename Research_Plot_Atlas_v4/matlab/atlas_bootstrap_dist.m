function f = atlas_bootstrap_dist(scenario, palette, source, output, options)
% 自助法抽样分布  /  Bootstrap sampling distribution    ·   bootstrap_dist
% 显示自助法均值的分布、原估计和百分位区间
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_bootstrap_dist(2,'balance',[],'myplot.pdf');
% 例  f = atlas_bootstrap_dist(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   wash   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
%   02  偏态长尾   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
%   03  双峰混合   /   tide   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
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
key='bootstrap_dist'; s=scenario;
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
        h={'Latency'};
        xl='Group'; yl='Latency (ms)'; pal='wash';
        D=[
        4.16805229;
        3.33456871;
        4.11649542;
        3.93554239;
        4.24571525;
        4.7906925;
        3.44660904;
        3.91089166;
        3.51766535;
        4.19116419;
        3.96889632;
        4.50481201;
        3.18386775;
        3.97720825;
        3.85255603;
        4.73013869;
        3.80413442;
        3.30108748;
        3.91991505;
        3.4047439;
        4.22774279;
        2.93412906;
        4.10380349;
        4.0391494;
        3.72241523;
        4.26207921;
        4.02289628;
        4.07996902;
        4.38623844;
        3.4256912;
        4.55087259;
        4.19474652;
        4.27115203;
        3.55967973;
        3.12906245;
        3.86874963;
        3.23310872;
        4.13277119;
        3.47868286;
        4.84912088;
        4.4728059;
        5.24114807;
        4.14853676;
        4.87635798;
        4.13105048;
        4.04136408;
        3.6537944;
        3.99301383;
        ];
    case 2  % 偏态长尾
        h={'Latency'};
        xl='Group'; yl='Latency (ms)'; pal='balance';
        D=[
        3.93129094;
        3.44163673;
        4.45402905;
        4.75046977;
        4.0955465;
        4.47820651;
        3.26878917;
        3.73300423;
        4.28012858;
        4.30379028;
        3.73003474;
        3.84566774;
        3.29901884;
        5.01395362;
        3.25006269;
        5.42925468;
        4.01723863;
        3.53532532;
        4.88485619;
        3.57054591;
        3.34423588;
        3.13515674;
        3.88451196;
        3.38404913;
        4.05168076;
        3.2401776;
        4.44675657;
        3.69093563;
        4.11414241;
        3.9939905;
        4.39441715;
        4.20996861;
        4.30498132;
        4.49281223;
        4.20573053;
        3.26778383;
        3.73225401;
        5.82579985;
        4.37607373;
        3.00148403;
        4.44970527;
        4.64022442;
        3.99620617;
        3.83277065;
        3.69876859;
        3.55151338;
        5.35187784;
        3.56488675;
        4.25714032;
        3.68889376;
        3.21189026;
        3.6908837;
        4.02295086;
        5.11865667;
        3.88738602;
        3.76235885;
        3.92260959;
        3.83277471;
        5.32245434;
        4.51327;
        3.79646679;
        3.08524009;
        3.27153702;
        3.54415186;
        ];
    case 3  % 双峰混合
        h={'Latency'};
        xl='Group'; yl='Latency (ms)'; pal='tide';
        D=[
        6.29173799;
        4.61327416;
        4.39741559;
        4.86571329;
        4.15779707;
        6.08742649;
        4.48153842;
        4.31812114;
        4.30863589;
        4.54960663;
        4.34148429;
        4.0407078;
        4.08586622;
        4.38243761;
        4.44881487;
        5.89098224;
        3.94360161;
        4.16509084;
        5.28784471;
        4.37319418;
        4.54032393;
        5.63364166;
        4.57723634;
        5.43113764;
        4.12233872;
        4.11332535;
        4.86705206;
        5.85894575;
        4.57378026;
        4.39881713;
        4.39229155;
        4.51383984;
        6.44660909;
        4.38464981;
        4.41747873;
        4.29009641;
        4.80379408;
        4.57281204;
        4.36609645;
        4.34226296;
        4.15665644;
        3.97344089;
        5.65288479;
        5.93761394;
        4.64082432;
        4.32054022;
        4.02932267;
        5.34138132;
        4.11590193;
        4.18840777;
        4.55452447;
        4.4478559;
        5.85711789;
        4.07222902;
        4.15600922;
        4.61089659;
        4.18956066;
        4.51359696;
        5.69873206;
        4.76695204;
        3.99977;
        5.72684258;
        4.33199164;
        4.10376375;
        4.63001099;
        4.178936;
        4.51738615;
        4.17738053;
        4.77921716;
        4.39866355;
        4.31024896;
        4.40417375;
        4.02017259;
        4.57970399;
        4.61289669;
        4.51184481;
        3.81927781;
        4.50559876;
        4.33413113;
        3.73947538;
        ];
end
end
