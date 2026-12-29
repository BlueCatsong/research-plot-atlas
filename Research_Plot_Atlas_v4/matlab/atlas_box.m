function f = atlas_box(scenario, palette, source, output, options)
% 箱线图  /  Box plot    ·   box
% 中位数和四分位数
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_box(2,'balance',[],'myplot.pdf');
% 例  f = atlas_box(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   bloom   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
% 参考入口  https://seaborn.pydata.org/examples/  ·  https://matplotlib.org/stable/gallery/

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
key='box'; s=scenario;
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
[n,m]=size(D);
if strcmp(key,'grouped_box')
    L=gobjects(1,2);
    for i=1:m
        j=1+mod(i-1,2);
        L(j)=boxGlyph(a,ceil(i/2)+.17*(2*j-3),D(:,i),P(j,:),.285);
    end
    topLegend(a,L,{'Condition 1','Condition 2'},2);
    tickText(a,regexprep(h(1:2:end),'_1$',''));m=m/2;
else
    for i=1:m
        z=D(:,i);
        if ismember(key,{'box','significance','box_jitter'})
            boxGlyph(a,i,z,P(i,:),.47,false,~strcmp(key,'box_jitter'));
        end
        if ismember(key,{'box_jitter','mean_sd','beeswarm','mean_ci_raw'})
            if strcmp(key,'beeswarm')
                z=sort(z);dx=swarm(z,max(D,[],'all')-min(D,[],'all'));op=.89;
            else
                dx=(rand(n,1)-.5)*.39;op=.68;
            end
            scatter(a,i+dx,z,24,P(i,:),'filled','MarkerEdgeColor','w','MarkerFaceAlpha',op,'LineWidth',.5);
        end
        if ismember(key,{'mean_sd','mean_ci_raw'})
            w=std(z);if strcmp(key,'mean_ci_raw'),w=w*tcrit(n)/sqrt(n);end
            errorbar(a,i,mean(z),w,'d','Color',ink,'MarkerFaceColor','w','LineWidth',2,'CapSize',13,'MarkerSize',7);
        end
    end
    tickText(a,h);
end
if strcmp(key,'significance')
    [~,~,p]=welchCI(D(:,1),D(:,end));span=max(D,[],'all')-min(D,[],'all');q=max(D,[],'all')+.112*span;
    plot(a,[1 1 m m],q+[-.045 0 0 -.045]*span,'Color',ink,'LineWidth',1.2);
    text(a,(1+m)/2,q+.017*span,sprintf('Welch test   /   p = %.3g',p),'HorizontalAlignment','center','VerticalAlignment','bottom');
    ylim(a,withPadding(D,.07,.295));
end
if strcmp(key,'mean_sd'),yl=[yl '  /  mean ± SD'];end
if strcmp(key,'mean_ci_raw'),yl=[yl '  /  mean and 95% CI'];end
xlim(a,[.4 m+.6]);a.XGrid='off';labelAxes(a,xl,yl);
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

function lim=withPadding(arr,lo,hi)
if nargin<2,lo=.06;end
if nargin<3,hi=.12;end
mn=min(arr,[],'all','omitnan');mx=max(arr,[],'all','omitnan');
sp=max(mx-mn,1e-8);lim=[mn-lo*sp mx+hi*sp];
end

function tickText(ax,lab,onY)
if nargin<3,onY=false;end
if onY,yticks(ax,1:numel(lab));yticklabels(ax,lab);
else,xticks(ax,1:numel(lab));xticklabels(ax,lab);end
end

function hg=boxGlyph(ax,x,y,c,w,horizontal,outliers)
if nargin<5,w=.48;end
if nargin<6,horizontal=false;end
if nargin<7,outliers=true;end
v=y(:);q=sampleQuant(v,[.25 .50 .75]);gap=1.5*(q(3)-q(1));
lo=min(v(v>=q(1)-gap));hi=max(v(v<=q(3)+gap));
u=[x x NaN x-w*.22 x+w*.22 NaN x-w*.22 x+w*.22];
z=[lo hi NaN lo lo NaN hi hi];
b=x+[-1 1 1 -1]*w/2;d=q([1 1 3 3]);out=v(v<lo | v>hi);
if horizontal
    plot(ax,z,u,'Color',c,'LineWidth',1.15);
    hg=patch(ax,d,b,tint(c,.69),'EdgeColor',c,'LineWidth',1.35);
    plot(ax,q([2 2]),b(1:2),'Color',tint(c,-.4),'LineWidth',1.95);
    if outliers,plot(ax,out,repmat(x,size(out)),'o','Color',c,'MarkerSize',4,'LineWidth',1);end
else
    plot(ax,u,z,'Color',c,'LineWidth',1.15);
    hg=patch(ax,b,d,tint(c,.69),'EdgeColor',c,'LineWidth',1.35);
    plot(ax,b(1:2),q([2 2]),'Color',tint(c,-.4),'LineWidth',1.95);
    if outliers,plot(ax,repmat(x,size(out)),out,'o','Color',c,'MarkerSize',4,'LineWidth',1);end
end
end

function u=swarm(y,width)
height=max(.029*width,1e-9);u=zeros(size(y));slots=[0 reshape([1:24;-(1:24)],1,[])]'*.058;
for j=2:numel(y)
    sel=find(abs(y(j)-y(1:j-1))<height);
    if isempty(sel),continue;end
    dist=((slots-reshape(u(sel),1,[]))/.056).^2+((y(j)-reshape(y(sel),1,[]))/height).^2;
    u(j)=slots(find(all(dist>1,2),1));
end
end

function [d,half,p]=welchCI(z1,z2)
v1=var(z1)/numel(z1);v2=var(z2)/numel(z2);se=sqrt(v1+v2);
d=mean(z2)-mean(z1);df=(v1+v2)^2/(v1^2/(numel(z1)-1)+v2^2/(numel(z2)-1));
p=betainc(df/(df+(d/se)^2),df/2,.5);half=tcrit(df+1)*se;
end

function z=sampleQuant(data,p)
% 采用与 NumPy 默认一致的线性插值顺序统计量，观测按行排列。
if isvector(data),data=data(:);end
X=sort(data,1);idx=1+(size(X,1)-1)*p(:);
a=floor(idx);b=ceil(idx);w=idx-a;
z=(1-w).*X(a,:)+w.*X(b,:);
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 近正态组
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='bloom';
        D=[
        4.1900555 3.98213933 5.55855608 6.20561092;
        4.1645149 4.74123988 4.50270137 5.67607655;
        4.56976641 4.33093465 5.76049115 6.26877746;
        3.69008119 5.25408583 5.17118156 5.6713094;
        4.16183056 4.87905499 6.23656083 5.54814498;
        3.69794139 4.57911672 4.49301577 4.84047385;
        4.88256368 4.44683344 5.68205324 5.10117898;
        4.85762319 4.4908938 6.17548811 6.22146985;
        2.8508776 5.01560961 5.3839573 5.17912447;
        4.32800817 5.32366949 5.32271288 6.05843667;
        4.42725378 4.40324743 4.9513194 5.61958763;
        4.19986047 4.12396632 5.42061684 5.57774129;
        3.91088614 3.7548926 4.3849215 6.49154994;
        3.43814437 5.07742342 5.37487204 4.72717832;
        3.98618005 4.36561633 5.44186765 5.38546753;
        3.07494904 5.04002028 4.33616787 6.79011733;
        3.88364379 3.9139174 4.96700462 5.86118697;
        2.71058377 3.76742273 4.14481799 5.41583361;
        3.58518771 3.47689923 5.47891413 4.81153124;
        4.5126154 3.85066906 5.32636433 5.6728212;
        3.52876429 4.91910212 7.09319821 5.86398673;
        3.62958772 5.17769401 6.52125171 5.0092651;
        3.74929305 3.9531393 5.15909973 4.85857539;
        3.92198589 4.0188988 5.6550829 5.38765315;
        5.19661752 4.27695737 6.20843278 5.53038863;
        2.98220231 4.50163602 5.25027628 5.26936063;
        3.39784997 4.00105648 4.37418061 5.41007955;
        4.73130425 3.8350662 6.40471305 5.55468131;
        4.1620248 4.3182436 4.35170959 6.00156305;
        3.46067866 4.2796735 3.35370104 5.86063856;
        4.56189311 4.80069106 4.69513859 5.94363235;
        3.70853437 4.58111388 5.37712589 5.95644466;
        3.91196952 4.61177908 5.12680476 6.07269596;
        4.4094093 3.8908373 5.30012518 5.34623006;
        3.12747342 4.64614919 6.13293679 4.61085083;
        4.04915653 4.89223049 6.47546302 5.78978365;
        4.28654101 4.60504297 5.03137965 5.80303393;
        4.41791382 4.69018942 5.78619072 5.26838872;
        3.84808679 5.28358606 4.3830343 6.12120393;
        3.72477761 5.00726409 5.51206509 5.33235227;
        4.08897664 3.53487354 5.54034187 5.70082862;
        4.47771232 4.67475108 4.83405446 5.88046363;
        4.45315601 5.18802522 4.77601374 5.87539806;
        3.74489599 5.00959486 5.64955105 5.20531103;
        3.81288703 4.06581837 5.2472985 5.17784919;
        4.30991037 4.12704514 5.48848207 5.69795086;
        4.29059144 4.31331916 4.91975268 5.58403485;
        2.89249462 3.65728959 5.0860675 5.5830664;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='fusion';
        D=[
        4.04890076 4.94495136 4.25532163 4.25345484;
        2.76587825 4.43639799 5.91744014 3.82429817;
        3.17105122 3.20513974 4.70237848 5.01458655;
        3.98812065 4.132443 4.46159591 5.974008;
        5.37356282 5.9761813 3.89793818 5.40840278;
        3.34802346 3.7827705 4.32732609 5.17455963;
        3.81492512 4.05602783 4.74817718 4.62556625;
        3.4657182 3.69509932 3.59224262 3.11686313;
        3.75166829 3.11698272 3.68937449 6.38014782;
        4.08378946 3.2323996 5.40002723 4.20016096;
        4.5782757 3.42199782 4.01137105 4.25925851;
        3.33562202 4.32135345 5.70030837 3.83012161;
        4.35197366 4.01906337 4.44222568 3.58707695;
        4.9326049 4.76815716 3.77729967 3.14615931;
        4.8081056 4.81594963 4.37190906 5.14287907;
        3.61412517 3.52704794 4.03537393 3.94040767;
        4.24627198 3.83937442 4.35334678 4.64081354;
        3.91562914 3.6650367 4.85147053 4.4030784;
        3.70696929 5.06481048 4.79124499 3.77698723;
        3.40855645 4.41226629 4.71396702 4.60903708;
        4.41157028 4.50271814 3.95994658 3.97426566;
        3.5873486 5.86529167 4.78795276 4.24442011;
        4.29022624 3.46988893 3.69861752 4.20853412;
        3.88491895 3.3859177 3.52596991 4.02729027;
        3.57446834 4.2036174 4.16971353 4.01434144;
        3.5087119 4.17551176 5.36639209 4.18415099;
        3.71861229 3.95252061 4.14298154 4.95178807;
        3.12406081 4.73472559 4.30550546 4.23623824;
        3.90854819 4.48491543 4.26437151 3.7636144;
        4.52059267 3.84356666 3.76491437 3.68358029;
        3.23112843 3.74068429 5.91416904 3.69501611;
        4.46121708 4.02709377 4.27767729 4.85705547;
        3.75395319 3.47129788 4.75384827 3.51452288;
        4.03904498 3.62883101 4.14441804 4.12142622;
        4.59481669 3.30288659 4.09153945 4.22932978;
        3.55228636 4.67192764 4.83658237 5.25353318;
        4.13971572 3.34156317 4.3979383 5.19449925;
        4.56741643 3.73531592 3.84724968 4.97498673;
        3.58981166 3.86128074 6.05215632 4.52769381;
        3.86844686 4.87399901 5.28747755 4.50399092;
        5.90494443 3.07223647 4.68664329 3.57866659;
        4.11649718 3.50507329 4.80498667 3.37924459;
        4.23571674 4.95209623 5.2143917 4.9007396;
        3.67096128 3.51862463 4.7698553 4.05263778;
        3.71771403 4.49926989 5.16899896 5.66924301;
        4.72813856 5.30189113 4.05700393 3.54876682;
        4.1897723 3.58971302 3.76955717 4.91832634;
        3.29628899 3.07894988 5.27093676 3.63019692;
        4.23828681 3.48242037 4.34375969 3.27400183;
        3.65228195 3.46427911 4.2024904 4.44175008;
        3.87885708 2.93939687 4.04306604 4.74424598;
        3.84335192 4.03213305 4.65149147 4.41317335;
        4.16662611 7.9608326 5.36596914 5.88635973;
        3.97242866 2.7065553 4.19492365 4.08428268;
        4.2620433 3.76545433 3.93055272 4.07160702;
        4.58570371 3.26437002 4.71403753 4.08023458;
        4.54660993 3.25933961 3.89849732 4.63014182;
        3.25651299 4.64614526 4.47615399 4.37091926;
        3.25395182 3.84769072 4.27431494 4.61522559;
        4.60461999 3.65483254 4.2608785 5.15008452;
        3.31499847 4.41755923 5.03607881 3.59930635;
        4.1536569 4.60129767 3.71411776 5.41675166;
        3.74296474 3.4029415 4.2281366 4.31155496;
        3.97029667 4.44692682 4.42875939 5.16341627;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='balance';
        D=[
        5.86175487 6.45376326 6.05112819 4.93367793;
        4.56408238 3.9419518 6.39936523 6.40104294;
        3.90346781 4.67508559 6.35786014 6.45774023;
        4.06964016 6.42460551 6.05632224 6.26830146;
        4.08720778 6.28754493 3.97034416 6.44307109;
        4.87480586 4.435137 4.24824413 4.8335206;
        4.41201129 5.71203291 7.01784089 6.7314924;
        4.0781533 4.95238599 4.38678075 6.58775658;
        5.81397723 4.84864686 4.9788327 5.02517256;
        5.60229103 4.15316457 6.76887662 6.07195615;
        6.40547349 6.09497421 5.42039349 4.87519354;
        4.61866756 4.84472226 4.09071036 6.61141029;
        4.316987 5.96433512 6.10915839 6.52521025;
        4.1758508 6.84504687 5.41137559 5.22405739;
        3.87567938 6.4934642 5.42823627 6.26186853;
        5.28518005 4.45859512 5.2067681 6.03337516;
        4.09783351 6.37845126 6.0938412 6.82419353;
        6.06264313 3.70018516 4.94271287 6.47842528;
        4.19804291 6.47908123 5.42544922 6.24116818;
        6.07065461 4.15618348 4.79134904 6.57652175;
        5.26457017 4.24480413 6.16049986 6.18300969;
        4.14441374 6.34528589 6.42051954 6.46077822;
        4.01968826 4.14162966 5.12948302 6.81486856;
        5.10772341 5.64557717 6.01807468 4.79991687;
        4.50088147 6.31410692 5.47148215 6.27826;
        5.69028929 5.77931297 4.24707626 6.49898279;
        5.68414504 6.0741244 4.40229646 6.78851037;
        4.49988225 5.95789191 4.92926255 6.50575201;
        5.54545017 4.37222545 4.53281049 6.26224839;
        4.56530967 5.02436226 5.92849188 4.82926101;
        4.1246035 5.04557507 5.40463253 5.06277946;
        4.27788233 4.43474105 5.03778694 5.31393901;
        3.925233 5.92408501 5.07207296 6.27044993;
        4.3931317 6.31225489 5.46313172 6.57928403;
        3.89933946 5.81362999 6.40866023 6.41327314;
        3.86836861 4.61337023 5.25762092 6.88347451;
        4.54855205 4.47962174 5.03684022 4.80142517;
        4.49431842 4.7270791 4.81329493 6.55026954;
        5.38848247 6.35597621 5.26082787 6.35188977;
        4.18247921 4.33470563 4.41634487 5.28399143;
        4.31168901 4.90829736 6.30570022 6.67579061;
        4.06054256 6.93281708 4.84387391 6.16010919;
        4.35412692 6.01629929 4.08822349 4.93020241;
        3.66141712 6.00652963 4.03121182 6.21028001;
        4.63936775 4.67356721 5.45112343 6.27562885;
        4.26901714 4.78006235 4.07025508 5.18107352;
        3.89401594 5.7900423 5.08131489 4.7283808;
        4.04329433 4.48052116 6.28297691 4.75885151;
        4.01634346 4.07188527 4.03243214 4.93040273;
        4.35598168 4.46986484 5.73746516 5.02426676;
        5.5277422 4.25072127 4.84979239 6.32793879;
        3.98798398 6.21321837 4.48311303 5.06191724;
        4.46142867 4.28733971 6.72440013 4.84735605;
        4.08129772 4.6051988 6.56460131 4.84455517;
        4.68138987 4.81873629 4.61488843 6.36477254;
        4.32585825 6.34932084 5.33019424 4.82210199;
        4.32223871 6.13704871 5.48996089 6.66306532;
        4.33442032 5.87730574 4.93355232 6.72852743;
        4.31518295 4.68144003 4.22451545 5.11081054;
        6.59159795 5.56575025 4.90088397 6.43480318;
        4.32369839 5.66868881 5.12836584 4.538558;
        6.32196936 6.77653758 4.49572914 6.34060831;
        4.63223506 5.42481977 6.00597608 5.17864184;
        4.62276254 3.72752992 3.82137536 4.61889331;
        4.46193458 6.10252941 6.2517723 6.57304232;
        3.94176737 6.41492678 4.96633767 6.41941897;
        4.27305397 5.79698019 5.3554235 6.67783916;
        5.81812462 6.22596177 5.85377294 6.60779526;
        5.69145962 4.34169717 4.08344556 4.56987114;
        4.05793978 4.59400879 6.23857218 6.52260713;
        4.46140162 4.28739918 3.98501846 6.79678641;
        4.15188777 6.07210959 4.3432656 6.84639017;
        4.38353094 6.38685551 4.50161344 6.6479257;
        4.30877911 4.28763088 3.99838329 5.00432552;
        3.93294105 4.85661002 6.17908922 4.96558866;
        4.04048966 4.03112514 5.21246648 6.54609135;
        5.73613382 3.80229264 4.65993181 5.26728376;
        4.38513692 4.73316975 5.81296899 5.12685662;
        4.30910912 3.71622889 5.63673502 4.79915062;
        4.20645606 5.84992813 6.43031859 6.04011019;
        ];
end
end
