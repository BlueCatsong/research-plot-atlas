function f = atlas_significance(scenario, palette, source, output, options)
% 带统计显著性标注箱线图  /  Annotated box plot    ·   significance
% 两独立样本 Welch 双侧检验，在括号处标明实际 p 值
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_significance(2,'balance',[],'myplot.pdf');
% 例  f = atlas_significance(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   tide   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   spectrum   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
% 参考入口  https://github.com/trevismd/statannotations  ·  https://seaborn.pydata.org/examples/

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
key='significance'; s=scenario;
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
        xl='Group'; yl='Latency (ms)'; pal='balance';
        D=[
        3.09418022 4.20564379 4.19521864 5.38496898;
        4.78658534 4.78816362 4.66946359 5.85546508;
        3.40146694 4.65820797 5.15583484 5.37588984;
        3.75903933 4.97957763 4.73167721 5.92300813;
        4.06052732 3.89450172 4.02515607 5.19420784;
        3.61414083 4.36956555 4.94928656 6.38110727;
        3.81114292 3.56790655 4.99083842 4.69062563;
        5.33756107 4.60344729 5.27648268 6.56990307;
        4.42615053 3.9265597 5.90021925 5.23935957;
        3.73624126 4.55350171 5.5962261 5.65571383;
        4.3811396 4.39332076 6.85873749 5.87954542;
        4.26724575 4.56504715 4.50405894 6.23804412;
        3.65173063 4.97305083 6.01883831 4.80521142;
        4.29039246 4.49787366 4.51053508 5.33523706;
        3.36996573 4.35575861 6.11269696 5.49724732;
        3.40149812 4.50320324 4.94647864 5.73007796;
        3.54904457 5.13675351 4.67477331 6.0495632;
        2.90313998 4.44348566 3.78088313 6.19596792;
        4.40027846 4.2614838 5.3491019 5.34303763;
        4.15773848 4.75631453 5.54585704 6.1021174;
        4.57557829 4.32916549 3.85439073 5.93938946;
        4.02187127 4.5675224 5.85739987 6.69691245;
        4.51139959 4.63430483 4.90280171 5.40586465;
        3.48559671 4.21176468 6.87967973 5.6232181;
        4.09919478 4.64352559 5.66146728 5.36910842;
        4.27284131 4.95025275 5.02148054 6.49332563;
        4.0800124 3.97631289 5.86429009 5.98021522;
        3.1756156 4.43778078 5.86674929 5.69883513;
        3.56989743 3.99906293 5.23571388 5.73577544;
        4.54346794 4.15227526 4.9950433 6.56106978;
        3.36188354 4.66407846 5.5721217 5.82568351;
        3.49497892 4.03739193 5.12463852 5.450125;
        4.44171709 3.96554161 6.18234906 6.54499774;
        3.76708025 4.90827168 4.48477985 5.74023408;
        5.03400706 5.21729329 4.01150736 5.59033232;
        4.3016247 4.88810081 6.05049909 4.85608914;
        4.35114018 5.14646684 5.91725617 5.3567925;
        4.97458876 4.76002988 4.96495306 5.58936965;
        4.48287677 5.33889977 4.45244451 5.3418237;
        3.67602533 3.53129956 4.95752998 4.66237128;
        4.8961315 4.11334682 3.69378324 5.03716659;
        3.79261493 4.61877387 4.93391766 5.07501793;
        3.65575326 4.148175 5.336247 5.9540707;
        4.66453895 4.15290068 6.27234098 5.06243049;
        4.57632095 4.67815771 5.53097079 5.51533618;
        4.02619577 4.79206669 4.03064921 6.10808671;
        3.24476664 4.09830047 6.95151449 6.00890535;
        4.96500289 3.81837339 4.39994595 5.27879772;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='tide';
        D=[
        4.06873744 4.11097284 3.62736408 5.56294791;
        3.56203941 3.42656765 3.8898726 4.61274844;
        3.82305421 4.1580031 4.50984547 4.12143545;
        4.10332325 2.61420564 4.31391496 5.98291686;
        3.99488686 4.36363966 4.76639764 3.46956342;
        3.66386858 3.40533125 4.79551562 4.01503385;
        3.64078984 3.4653538 5.19523369 7.14590258;
        3.89791841 2.95842261 4.54774634 3.71995742;
        4.17075017 3.17750505 4.68346803 4.15215595;
        3.6628179 3.39111387 4.45393113 3.77238806;
        3.8480904 4.91487512 5.52072036 5.20180357;
        3.05647028 4.12793423 4.51379284 4.19802228;
        3.62551489 5.02253854 4.90971497 4.58775528;
        3.45841848 4.39689184 3.31614027 3.63150809;
        3.45187446 5.09831646 4.42845664 3.95667534;
        4.73782059 4.55991189 4.45565629 4.56717457;
        3.76797225 4.34393826 4.26671712 4.48883595;
        3.44604807 3.94514556 3.72583058 4.2964819;
        3.76504249 3.47236696 4.31512935 5.87739853;
        3.98633229 4.5451271 4.70332328 5.03227034;
        3.83946756 5.49394047 3.84403709 3.6806385;
        3.65728875 3.95132692 4.42653601 4.62843916;
        4.43356358 3.61808343 4.09588863 4.6660601;
        3.37108981 3.19288402 4.16365414 4.92598249;
        3.51819829 4.73019922 3.82895434 4.82814208;
        3.25563413 3.92090159 3.61289033 4.75386655;
        4.05348704 4.03889601 5.2541011 3.62489086;
        3.89321201 7.75966452 3.61659179 4.74169447;
        3.63822463 4.65172335 4.30339178 4.50143246;
        3.25208818 3.95917051 5.46636607 4.63121303;
        3.18179159 5.35359683 5.26828501 4.05392686;
        3.27088499 5.47244831 4.48940066 4.57391865;
        4.12289614 5.37967873 4.13523413 7.19589429;
        3.0302338 4.45078034 4.11122933 5.0152473;
        3.88812679 3.89395556 4.67195812 3.59065617;
        3.51373804 4.91365181 4.42295316 4.03891081;
        3.07382723 4.94973502 4.69033417 4.92846789;
        4.34571259 4.08818541 3.9800703 5.18703332;
        3.61310847 3.15887132 3.51384487 6.02092323;
        3.78769315 3.66600574 4.01265268 3.68641514;
        3.49917308 5.31576949 4.19469323 7.15875652;
        3.46071315 3.6041454 4.33319674 4.2836539;
        3.66679945 5.44025502 4.09487235 4.86715089;
        4.01416073 4.46264233 4.51383196 4.34847511;
        3.20230008 3.23148137 4.02117837 5.91501635;
        3.79548234 3.68141203 3.74600884 4.69076283;
        3.67244884 4.68452448 4.0070214 3.65888388;
        3.83290509 4.41833793 3.73797415 5.12239043;
        3.89766308 4.47388635 4.07314899 3.27611559;
        3.9174403 3.56410393 4.24640196 3.78995562;
        4.21909322 4.66239488 3.59542269 4.34265173;
        4.49287307 3.85026056 3.16069147 3.38641434;
        3.35129014 4.10233398 4.38661573 3.39469241;
        3.70982084 3.7025253 4.53618869 4.91778586;
        4.16257915 3.77582852 4.59267644 3.41492557;
        3.66967444 2.81723455 4.34839863 3.88916243;
        4.30794027 6.25033586 4.21717452 4.53759234;
        3.9527347 5.27752898 4.59005832 3.88364757;
        3.53572716 4.07573897 4.71658825 5.5092153;
        3.36642322 5.73726466 5.08361445 3.2055154;
        4.13470665 4.71418928 3.61293505 4.97157462;
        3.53686608 4.14206834 5.16607886 6.12710176;
        3.69205336 4.45471521 4.51341599 3.93891112;
        3.92021236 2.94243153 4.78170105 3.16619699;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='spectrum';
        D=[
        4.53443185 4.10917173 4.48950917 6.52660806;
        4.3292857 5.83906676 4.83349749 6.53286167;
        4.40071142 4.83263578 4.64081624 6.40277026;
        5.68169258 5.2706615 5.86284389 5.0044007;
        5.57753 6.1428119 4.39581936 4.84822225;
        4.46320599 4.26730119 4.88294525 6.75447172;
        3.94205761 4.57537072 4.6267967 6.44435492;
        4.38198029 6.29858958 5.37675115 6.69752549;
        3.97745406 6.41458006 5.2675373 6.49226002;
        5.35889399 5.51456589 4.46288677 4.6806591;
        4.64666322 6.34493917 6.98001609 6.93868221;
        4.26878163 5.54072263 4.71575615 6.86750388;
        4.28959748 4.47517438 5.52946605 6.31659362;
        4.32513251 5.76707703 5.66737112 6.52581169;
        4.43266135 5.77629469 5.30714245 5.23815462;
        5.68952429 6.00737497 5.96838989 5.13070705;
        3.97811251 4.32047567 5.5227706 6.27545753;
        5.4284746 4.49431546 6.59290449 6.6183043;
        4.29182746 6.40377933 5.79059636 5.24131395;
        5.55904315 6.14098024 4.58136238 4.86901734;
        5.45230414 4.50240381 5.18102243 5.10676539;
        4.52599312 4.42377595 5.83466821 6.80712508;
        4.8833122 6.51539306 5.67907545 6.55511349;
        4.15554166 4.84203626 6.17583077 6.61941182;
        4.59068651 4.88429287 5.52649923 5.01526874;
        5.89196455 4.85847972 6.21226437 6.7592002;
        4.48544201 6.14790549 5.17204112 6.27000775;
        4.67661587 6.25248698 4.40866994 6.62719138;
        3.62090572 4.91979824 4.64860779 6.52553485;
        5.65602451 4.78930876 5.08034757 5.99285148;
        4.45514371 4.35046977 5.43389434 4.72589558;
        3.86676047 5.07888774 4.67624983 6.77918621;
        5.60513138 6.4811948 6.12063625 6.63579439;
        3.98818986 5.52100582 6.25113089 5.44119967;
        6.29687675 4.91258314 3.80675657 6.73490023;
        4.02173339 4.96633295 5.07735308 6.03577424;
        5.90421987 4.1571476 5.16232259 6.3955458;
        4.29887769 5.88250536 3.63551744 6.61292809;
        5.31323602 5.26106784 5.28086784 6.76261107;
        4.56776219 5.84162172 5.45970922 4.70822628;
        5.44106851 4.42541752 6.49912281 4.85214989;
        4.00232197 4.22961517 4.49376043 5.18520383;
        6.07071892 4.64607027 4.7450049 6.61898164;
        4.09951372 4.2880865 4.83048095 4.6495485;
        4.24432783 6.84311613 5.04848708 6.67815892;
        4.86692703 5.89858971 6.02980128 4.60969975;
        4.17103131 5.81156459 5.74271526 6.75367219;
        4.09862597 4.00845678 6.44206921 6.71271828;
        4.41894737 5.96009113 5.40663557 4.82988286;
        4.30378167 5.05685504 5.90183046 6.5241777;
        4.05247101 6.46502487 4.61031181 6.37630799;
        5.80681373 5.1257444 4.97348725 4.72025912;
        4.38649452 4.20102077 3.37358999 5.2523696;
        4.06043268 6.55276962 4.78831254 6.83202448;
        4.4634966 4.890999 5.76516509 4.83561883;
        4.2642004 5.48260311 4.3419148 4.86866246;
        4.10187178 4.37573331 4.47536166 5.0004118;
        4.09931112 4.59223657 5.26476675 5.83824403;
        4.0060344 3.95586538 5.10630752 4.82002599;
        5.49695863 4.13709452 3.91827259 6.72121455;
        4.73124464 4.94629657 6.72257053 6.49907261;
        3.5789064 5.95807579 5.69071084 6.70178115;
        4.8678797 6.74743089 4.24418261 6.3061781;
        4.3728008 3.92700143 6.37197639 6.87122608;
        5.2879024 6.18250828 4.25701009 5.99694674;
        4.13868987 6.42134818 5.69064907 6.36582989;
        5.96612538 4.1934853 5.41358637 6.20176311;
        5.90336244 4.49949744 3.78479548 6.61116052;
        4.55950687 6.58088605 6.38886581 6.38393976;
        4.10863641 4.42083991 5.30387424 5.09259587;
        3.82661912 4.49406063 5.60798233 6.75947464;
        3.89083008 4.10891046 4.7520577 6.68871809;
        4.17571892 6.22710024 4.94551755 6.56782289;
        4.09678614 5.95265497 6.27984302 6.63309405;
        4.69346013 5.85410015 4.73670362 4.494658;
        5.75911113 4.56826699 5.87390019 6.35222085;
        5.99307063 4.52176014 5.99834336 6.02937628;
        4.33278843 4.80653029 5.47297267 6.74903104;
        6.06923172 4.62275056 6.24962557 4.91773998;
        4.19896239 5.45545191 6.76369001 4.8003386;
        ];
end
end
