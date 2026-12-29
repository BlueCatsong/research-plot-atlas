function f = atlas_box_jitter(scenario, palette, source, output, options)
% 箱线图与散点  /  Box + jitter    ·   box_jitter
% 显示小样本原始观测
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_box_jitter(2,'balance',[],'myplot.pdf');
% 例  f = atlas_box_jitter(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   spectrum   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
% 参考入口  https://seaborn.pydata.org/examples/  ·  https://github.com/raacampbell/notBoxPlot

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
key='box_jitter'; s=scenario;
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
        xl='Group'; yl='Latency (ms)'; pal='fusion';
        D=[
        3.45296072 4.99649595 3.4458626 4.85683128;
        3.7044579 4.59496579 5.28002223 5.60194427;
        3.51659303 4.99880451 4.52463388 7.10236677;
        3.76995116 5.07231601 5.54090084 4.8911473;
        3.80961699 4.53280167 4.60094703 5.72014389;
        3.94818919 4.2545728 6.34242366 5.79471781;
        3.47015204 4.00377876 3.79111441 6.40745059;
        3.53306282 4.04438061 5.7313393 5.46172027;
        4.9153128 4.85115201 4.79734114 5.04737438;
        3.75450251 4.69936668 5.87158759 5.16107638;
        4.37858403 4.15046437 4.07484511 5.25374668;
        3.71764177 4.40802514 4.46131317 4.24931416;
        3.76708141 4.93071148 4.84563748 5.92736925;
        3.89479383 4.33327436 4.94757444 5.61338251;
        3.73664768 4.57878547 4.71045274 5.74918055;
        4.13635744 4.47956929 5.03027127 6.10446664;
        4.24705198 4.51672729 5.25003027 6.24135057;
        4.26647811 4.86567006 5.84200738 6.00629071;
        3.53190662 4.39271937 5.84764079 5.63370372;
        3.56617327 5.21102528 6.0362888 5.38947677;
        3.58457396 4.71622622 4.42269064 6.20820375;
        5.12926477 5.13769218 4.92028764 6.33197532;
        4.30933261 3.82841388 5.28880655 5.05936994;
        3.20696006 3.97283107 6.32397767 5.42569094;
        3.51000253 4.1010463 7.21701167 5.44285187;
        4.63940841 4.23102561 5.7305098 4.67218764;
        4.10684823 4.47440578 5.98673077 5.26940876;
        4.43369504 4.91549165 5.73997012 5.85326324;
        3.97398961 4.5725213 5.45973386 4.01489052;
        4.51489274 4.73434949 5.40770115 5.6311452;
        3.51067382 3.76879582 6.66924887 4.76975825;
        4.29470239 4.57482363 4.52049913 5.04182758;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='balance';
        D=[
        4.11347413 5.99200233 3.74870147 3.95855273;
        4.56676238 4.66472992 4.53445203 4.83842269;
        3.94129407 4.33359331 4.03219785 3.84083182;
        3.18149734 3.47181769 5.25156573 5.73436574;
        3.32214684 3.82149522 4.41323076 3.67801618;
        3.24927434 2.95107536 5.00608214 3.64488063;
        4.27963365 3.70352314 3.95266889 7.71106016;
        3.42989443 4.52808986 4.72750154 4.83266245;
        3.92337469 5.1260754 4.42659414 4.3100096;
        3.70787958 5.18392268 4.63566141 3.82486368;
        3.28668771 4.01735089 4.13406544 4.15902856;
        4.1788132 3.44047538 3.9143271 5.36057134;
        4.11862808 3.36097577 4.4644883 4.76545666;
        3.56108397 3.53693542 4.68199032 4.26189135;
        4.06650881 5.29085953 4.07865167 3.76537944;
        4.42613236 3.0194534 4.48463264 4.90684271;
        4.50850591 4.53338849 4.28595267 4.15811583;
        4.20260014 6.16787043 4.81648299 4.11020952;
        3.72435864 3.50370603 5.23481144 4.33981965;
        3.57229773 3.3677213 4.92350092 5.27004218;
        4.46000819 4.01372068 4.74301805 3.8527567;
        4.77116271 3.37625458 4.71107945 3.99602791;
        4.14012351 6.61112105 5.1872633 4.09729294;
        4.08874994 3.5663041 5.15685898 3.47013693;
        4.53489264 4.11847164 4.74004361 4.15530855;
        3.89518253 5.94345148 4.49735253 5.31261917;
        3.72410115 3.14887986 4.20243333 4.06782057;
        3.90571931 3.45525403 4.93300347 4.3718847;
        4.22084635 3.69102839 5.26797321 5.43578744;
        4.69258162 4.68671661 4.34912998 3.85967683;
        4.18283122 4.04207181 4.09185993 3.94527015;
        3.98523964 4.40567869 3.82998243 3.35072645;
        3.5725276 4.55207371 5.19091615 3.34838115;
        3.82470468 5.0310878 4.54280421 3.55709164;
        4.43279514 3.97216035 3.97190414 4.08085599;
        5.15754498 3.92102842 5.32884225 5.44766202;
        4.03026219 7.51080936 3.74991012 5.45128024;
        3.62459306 3.36598366 4.46598419 4.73592113;
        3.40367252 3.2122721 4.63853188 3.8431325;
        4.13538639 4.04026832 4.28763347 6.18931618;
        3.12989351 4.8909675 4.13277996 3.84128792;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='spectrum';
        D=[
        5.41286297 5.74597543 4.73241694 6.74092046;
        4.31002733 5.61471171 6.43210831 5.212718;
        6.29153493 4.50797931 4.66411193 6.35745001;
        4.35248768 4.24369209 4.5968436 6.63875595;
        5.45079306 5.08576787 3.91850582 6.60145135;
        4.29582441 5.70980526 5.45689325 6.17044399;
        5.52735927 5.84887635 6.35078589 6.2623587;
        4.42322778 5.87804674 5.49767144 6.59095046;
        4.29384732 6.01598266 4.46621586 4.85699025;
        4.69194363 6.04647963 5.02862301 4.86594396;
        5.60466419 5.40336093 4.76206626 6.44313273;
        3.97613636 4.92112682 5.0329856 4.8260153;
        4.44248805 4.94538823 5.78170147 6.15642864;
        4.39129561 6.66199613 4.43733075 6.07275612;
        4.1233616 5.69926516 5.03846958 6.81628377;
        5.50148086 6.35358958 6.37922074 6.77776492;
        5.57868334 4.07349849 5.46291432 4.73968204;
        5.28306669 4.87663492 5.99485355 4.98952975;
        4.15433657 4.60920847 3.88493149 6.56698584;
        4.49296911 4.62199654 4.72001591 5.24164284;
        5.5892264 5.62013589 6.43019673 6.17708629;
        4.02543285 6.45818794 4.36956125 6.72850624;
        6.22341444 4.9349082 6.63814971 6.15116051;
        4.21749529 5.63809207 6.36326676 5.12033373;
        3.98286174 6.66291172 6.1672511 4.81790159;
        5.88599927 5.98963606 4.77800001 4.63630028;
        4.53656946 4.82152995 6.2865918 4.86346415;
        4.51762516 4.40688236 5.54292275 6.69099833;
        4.53808199 4.49275193 5.23865266 4.73717409;
        4.48056445 3.93568664 4.98694013 6.26738512;
        4.51322906 5.78267025 4.56935703 5.00460709;
        4.3003116 5.37472947 4.90212983 6.8596771;
        3.99696438 5.37715814 5.10148209 5.51585399;
        4.36204847 5.17792154 5.63139486 6.50810664;
        4.27485721 6.32536344 3.78629854 4.97031654;
        4.2330849 6.13265269 4.03474371 6.91350353;
        4.35216382 4.37286084 4.70061255 6.70322323;
        4.21395269 5.01412777 4.45250545 6.64135346;
        5.9121664 6.43410176 4.75090379 6.52553606;
        4.70099856 6.18964064 6.40067947 6.22178243;
        5.00879804 4.64022423 5.52657494 5.16991669;
        4.23946127 6.88090142 3.99086029 5.21281969;
        4.65276615 5.83143204 5.70309463 5.04837693;
        4.22251878 5.26536354 4.44811675 4.80971094;
        4.32404061 5.13325818 6.22101735 5.08942068;
        4.53080801 5.84303952 4.45288848 6.86659999;
        4.70910475 4.45863444 5.13731391 4.91343672;
        3.96513302 5.99033468 5.52397096 4.93051218;
        ];
end
end
