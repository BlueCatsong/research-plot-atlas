function f = atlas_permutation(scenario, palette, source, output, options)
% 置换零分布图  /  Permutation null    ·   permutation
% 比较独立可交换样本的观测均值差与双侧置换零分布
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_permutation(2,'balance',[],'myplot.pdf');
% 例  f = atlas_permutation(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   mineral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
%   02  偏态长尾   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
%   03  双峰混合   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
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
key='permutation'; s=scenario;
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
        xl='Group'; yl='Latency (ms)'; pal='mineral';
        D=[
        4.29237125 4.97049478;
        4.20875304 3.9350565;
        3.90325967 4.34627784;
        5.18836157 4.01393976;
        4.37903444 4.29191842;
        4.38512838 4.33127291;
        4.84616546 3.58455853;
        4.10311707 4.17273265;
        4.3653122 5.15006235;
        4.10635454 4.10870372;
        4.43322206 4.87250325;
        4.56654363 3.92828454;
        3.68297306 3.54133855;
        4.17020117 4.44249985;
        3.71523634 4.49014415;
        3.80887436 4.26331286;
        3.51204036 3.9162426;
        3.60251028 4.40425116;
        3.92160336 4.8876833;
        4.76379036 5.09624754;
        3.25515317 4.23929438;
        4.95826325 4.5544973;
        3.73048116 4.40261816;
        4.62656219 3.71862631;
        4.22415693 4.54111898;
        3.87809314 4.22053199;
        3.97449837 4.55934771;
        4.43648727 3.88125948;
        3.70126657 4.49402349;
        3.60780982 3.98244767;
        3.9871738 4.80677306;
        4.23226229 4.87471056;
        3.99147967 3.93899921;
        2.2480967 4.27836466;
        3.77011214 4.65694191;
        4.55624681 4.52999853;
        3.96346772 4.53297474;
        5.15911149 4.91861646;
        4.76873472 4.40407765;
        4.0409824 4.28142884;
        4.20610784 5.19827406;
        3.90255706 4.62238916;
        4.99874182 4.81999685;
        3.56549202 3.5793292;
        4.12251431 4.54366214;
        5.11790091 4.10341233;
        4.19359818 4.68515037;
        3.54940218 4.47952915;
        ];
    case 2  % 偏态长尾
        h={'A','B'};
        xl='Group'; yl='Latency (ms)'; pal='thermal';
        D=[
        3.98380959 3.33393367;
        3.45544794 3.13608186;
        3.6564834 3.65072153;
        4.16800883 4.44821691;
        3.86440766 3.70322598;
        3.83775957 3.88553991;
        4.70278866 4.32873114;
        3.68048481 3.49936515;
        4.13246175 4.516168;
        3.70589718 5.22440792;
        3.90545655 3.80994059;
        3.40335682 5.51037622;
        4.30976089 5.00108541;
        4.56872626 4.09288311;
        4.75550687 3.72741732;
        4.01416277 4.83102761;
        4.33429081 3.80741902;
        4.30925028 3.44860661;
        3.86833683 4.4452261;
        4.09347065 3.57870504;
        3.60793103 3.32477835;
        3.45621797 4.08133952;
        3.3471079 3.99977855;
        3.05564593 3.86678349;
        3.41136906 4.27949704;
        3.79499845 5.17229551;
        3.78436818 5.26923604;
        3.84514222 2.98390961;
        3.82989085 3.90822892;
        3.63981658 2.7896871;
        4.15383991 3.07983352;
        3.40903224 3.10293763;
        4.33582605 3.24771165;
        5.07458691 4.08726558;
        4.65209429 4.14230314;
        3.57830749 3.36740906;
        4.09656894 3.79863602;
        4.33278708 6.08649953;
        4.19009891 3.90797278;
        4.63845134 3.71700147;
        3.24172347 4.08272721;
        3.99323814 4.27414365;
        4.24552779 3.00263723;
        4.16871914 4.4431425;
        4.15242012 7.37648942;
        3.92794404 2.99363792;
        4.47652714 6.34425521;
        3.68154355 4.1090732;
        4.17108798 3.72003557;
        4.03963833 3.68105794;
        3.69587833 4.77629725;
        4.51847559 4.27467523;
        3.67595101 3.50883576;
        3.78028349 4.99865741;
        4.47003345 4.38560323;
        3.65574406 3.51992248;
        4.85172201 4.54731805;
        3.96436844 4.36448166;
        3.35132033 4.26280696;
        3.60203612 4.90631658;
        3.89038943 4.2414188;
        3.73997586 3.9032582;
        3.48747732 4.83092845;
        5.59886813 3.53311022;
        ];
    case 3  % 双峰混合
        h={'A','B'};
        xl='Group'; yl='Latency (ms)'; pal='fusion';
        D=[
        4.43679767 5.82946923;
        5.31204737 4.41620933;
        5.82839501 6.21932213;
        6.01979766 5.60978108;
        4.61683462 4.10062024;
        4.34744949 4.47914306;
        4.03823729 6.29023903;
        4.01896543 4.93027634;
        4.27679784 4.78232646;
        4.23129581 4.57689825;
        4.63433873 4.52753362;
        6.2039817 4.51976717;
        4.11963128 6.16562093;
        4.12397045 5.9290345;
        4.56376182 6.21921365;
        6.11350629 6.5860363;
        4.64756219 6.42225152;
        4.3007059 6.50225612;
        4.45878084 5.67028314;
        4.28192567 6.56205328;
        5.42621684 6.70366129;
        3.84726844 4.27579768;
        4.3375753 4.84675107;
        4.09674579 5.75304181;
        4.79441303 6.88208649;
        4.03633472 5.75235673;
        4.43355532 5.71952447;
        4.46769254 6.43189636;
        4.55128409 5.11933267;
        4.35764999 6.06888511;
        4.4594959 4.23489869;
        4.50554451 4.78936638;
        4.21076254 5.02664541;
        3.93303526 5.88425882;
        4.57839588 5.92150531;
        3.83399482 5.09467349;
        4.43610036 6.03827863;
        4.07925547 6.0475505;
        4.48275598 5.94119627;
        4.05649222 4.2134636;
        3.90561077 4.10885791;
        4.56566651 6.01370283;
        6.10340011 6.40417272;
        5.53432673 6.52658305;
        3.95339849 6.79897026;
        5.8066299 4.66020561;
        4.11053417 6.7029542;
        4.77969645 5.14954135;
        6.36589836 6.0932854;
        4.55930022 6.04588943;
        4.88410325 5.99084421;
        4.35047428 4.07176894;
        4.48076398 6.08042434;
        5.5699088 3.98990841;
        4.92602385 4.14179926;
        3.98448385 5.92548455;
        4.68116233 5.33785692;
        4.33181337 5.09274854;
        4.00191913 5.31514745;
        4.7758951 4.49625545;
        4.38447406 4.13754491;
        4.46849892 6.28167031;
        3.99445137 4.08872214;
        4.60441544 4.62664541;
        4.53745467 6.30465179;
        6.1862508 4.18847218;
        4.4477108 6.20500801;
        4.88308052 4.67984064;
        5.76464156 5.78694627;
        4.5899729 4.38138518;
        5.96089496 5.18523319;
        5.72005177 5.84520403;
        3.87158204 4.57663174;
        4.42612221 6.16400234;
        4.65540117 4.74502924;
        3.81978978 5.81345151;
        4.25002504 4.3131131;
        4.44559035 5.29756473;
        4.44586344 4.90856461;
        4.09780313 6.66574671;
        ];
end
end
