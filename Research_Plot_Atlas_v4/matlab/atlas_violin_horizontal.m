function f = atlas_violin_horizontal(scenario, palette, source, output, options)
% 横向小提琴与区间  /  Horizontal violins    ·   violin_horizontal
% 横向并置核密度、四分位数及中位数
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_violin_horizontal(2,'balance',[],'myplot.pdf');
% 例  f = atlas_violin_horizontal(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   tide   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   spectrum   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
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
key='violin_horizontal'; s=scenario;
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
horizontal=strcmp(key,'violin_horizontal');split0=strcmp(key,'split_cloud');m=size(D,2)/(1+split0);
L=gobjects(1,2);
for i=1:size(D,2)
    z=D(:,i);pos=ceil(i/(1+split0));
    if split0
        j=1+mod(i-1,2);side=2*j-3;c=P(j,:);
        L(j)=kdeShape(a,pos,z,c,side,.33);
        scatter(a,pos+side*(.08+.195*rand(size(z))),z,14,c,'filled','MarkerEdgeColor','w','MarkerFaceAlpha',.75);
        plot(a,[pos pos+side*.19],median(z)*[1 1],'Color',ink,'LineWidth',1.9);
    elseif strcmp(key,'raincloud')
        kdeShape(a,pos+.055,z,P(i,:),1,.315);
        boxGlyph(a,pos-.04,z,P(i,:),.112,false,false);
        scatter(a,pos-.345+.2*rand(size(z)),z,20,P(i,:),'filled','MarkerEdgeColor','w','MarkerFaceAlpha',.8);
    else
        side=strcmp(key,'half_violin');
        kdeShape(a,pos,z,P(i,:),side,.35,horizontal);
        q=sampleQuant(z,[.25 .50 .75]);loc=pos+.042*side;
        u=loc*ones(3,1);v=q;if horizontal,u=q;v=loc*ones(3,1);end
        plot(a,u,v,'Color',tint(P(i,:),-.37),'LineWidth',3.4);
        scatter(a,u(2),v(2),32,'w','filled','MarkerEdgeColor',ink,'LineWidth',.85);
    end
end
labs=h;
if split0
    labs=regexprep(h(1:2:end),'_1$','');topLegend(a,L,{'Condition 1','Condition 2'},2);
end
tickText(a,labs,horizontal);
pad=.19*std(D,0,1);
limits=withPadding([min(D,[],1)-pad max(D,[],1)+pad],.052,.052);
if horizontal
    xlim(a,limits);
    ylim(a,[.45 m+.55]);a.YDir='reverse';labelAxes(a,yl,xl);a.YGrid='off';
else
    xlim(a,[.45 m+.55]);ylim(a,limits);labelAxes(a,xl,yl);a.XGrid='off';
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

function hh=kdeShape(ax,i,z,c,side,w,horiz)
if nargin<5,side=0;end
if nargin<6,w=.38;end
if nargin<7,horiz=false;end
q=linspace(min(z)-.19*std(z),max(z)+.19*std(z),160)';
d=sampleKde(z,q);offset=w*d/max(eps,max(d));
u=i-offset*(side<=0);v=i+offset*(side>=0);
p=[u;flipud(v)];t=[q;flipud(q)];
if horiz,hh=patch(ax,t,p,tint(c,.52),'EdgeColor',c,'LineWidth',1.15);
else,hh=patch(ax,p,t,tint(c,.52),'EdgeColor',c,'LineWidth',1.15);end
end

function y=sampleKde(x,q)
x=x(:);width=max(std(x)*numel(x)^(-.2),1e-10);
y=mean(exp(-.5*((q(:)-x')/width).^2),2)/(sqrt(2*pi)*width);
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 近正态组
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='balance';
        D=[
        4.05813753 4.63265381 5.17699209 5.54456496;
        3.68215288 4.79384537 3.85069526 5.45572494;
        3.76709795 4.26795038 5.53500132 5.55489277;
        3.34634455 4.68770703 5.62766004 5.38586984;
        3.17792429 3.85794281 4.00156969 4.56187646;
        3.7491439 5.18204908 3.85457714 6.22413743;
        4.39498753 5.28419841 5.89046575 5.39840772;
        3.87714318 5.80555341 5.66506737 6.23777857;
        3.59940564 4.08086816 4.99944363 5.35976114;
        3.11041014 4.22298319 6.78914863 5.81191275;
        3.84835024 5.01733083 5.84043965 5.35476767;
        3.72337598 4.32973655 5.10386395 5.55441724;
        3.68618045 5.19215164 5.97718039 5.03817677;
        4.46593819 4.29997016 4.92633039 6.11415921;
        4.26389815 4.16502068 4.89880856 5.15879094;
        3.57133337 4.12920014 4.26059197 6.13755072;
        3.5859692 5.38715895 4.7726907 4.50413734;
        4.01837054 3.9669794 5.25559817 5.38292983;
        4.40307353 4.65029114 4.8420156 4.73284093;
        3.90927035 3.88162353 4.11088696 5.61152808;
        3.59337102 4.76157148 4.45950922 5.55358844;
        4.37719032 4.38795276 4.81714488 5.66408435;
        4.32507537 5.17939776 3.89979078 5.60366339;
        3.57447282 4.54635036 5.82560931 6.02088187;
        3.95781294 4.33232166 5.2370887 5.65758039;
        4.69671807 4.5165877 5.13854788 5.74370676;
        4.21356587 4.05171217 4.8581501 6.22604766;
        3.4654595 3.69390129 5.62534361 5.23376003;
        4.41916886 5.27341756 5.69278339 5.63594119;
        3.8624933 5.12864833 5.13107493 4.78194773;
        3.79585947 4.727195 4.86983457 6.31287318;
        4.36690243 4.53675292 4.21478743 5.10450571;
        4.36662787 4.24195684 5.00033893 5.78778708;
        4.04175641 5.14581631 4.12913067 5.35797911;
        3.73449271 3.99295101 4.93693236 4.83078597;
        3.95975904 4.95888038 6.48310597 4.18819351;
        3.47217698 4.3036611 4.88170211 5.638293;
        3.56469263 4.44607199 4.80342521 5.06523459;
        4.37848627 4.8342775 4.69590403 6.03363887;
        4.31824543 4.87219619 5.09795722 6.37396895;
        4.11878143 4.64480241 4.85951172 5.04985358;
        4.43363958 5.5418899 5.62303961 5.31691184;
        4.73621675 4.36699701 5.12593313 5.76281499;
        3.54369581 4.23493762 5.77507485 5.6014149;
        3.6524643 4.45708258 5.6893531 5.17752277;
        4.20916996 4.34549243 6.04629121 5.38517009;
        3.87972762 4.40396113 5.86697997 5.30415845;
        2.81594678 4.39039212 6.49349021 5.31370998;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='tide';
        D=[
        3.99213657 3.3117004 5.38073512 4.21402662;
        3.81489914 8.32334165 3.96684434 3.94313386;
        4.79457162 3.32963333 4.67825401 3.39094671;
        3.18975289 4.6583413 4.96658532 5.18453644;
        4.50842324 3.39296784 3.95351611 3.73273655;
        3.64125989 4.66881112 4.11966177 5.08348526;
        4.51652839 3.39378727 4.40660924 4.88298446;
        5.10966296 3.90850609 4.56771383 4.63564157;
        4.80218343 5.05778128 5.19138864 3.8961812;
        4.34137462 5.24938688 4.15676228 3.88400956;
        3.18230569 4.94297751 4.73851064 3.41769372;
        3.80336414 5.61118974 4.25448006 3.47610296;
        3.58811136 3.31021315 4.12732884 6.48981248;
        3.97226763 4.59036546 4.44342138 4.18176043;
        5.07539329 2.97779959 4.04445892 4.89840109;
        3.24128952 4.84588621 4.08391376 3.86891151;
        4.19111055 4.13244544 4.60755866 4.2154822;
        4.04110411 3.00572997 4.25716258 3.59474307;
        4.2816169 3.62826162 4.19327451 4.97355157;
        3.20452495 6.42893834 4.10318067 3.30167958;
        5.08520777 4.29095174 4.74083881 4.6915301;
        3.68294265 3.61317684 4.31679992 5.94566037;
        3.20113492 5.22438746 4.00388982 4.11712156;
        3.45110943 3.95783052 4.79024078 5.48804174;
        3.71028388 3.53949261 5.12853703 4.49868998;
        3.98276375 4.32840199 4.37377139 4.98651371;
        3.15331527 8.15448257 4.45739942 5.66739031;
        3.4156236 3.86401098 4.45542396 5.07240695;
        4.66353317 5.85568098 5.16441939 5.8994314;
        4.26021198 6.56832581 4.38575274 4.89312182;
        5.2683504 4.95767747 3.65345728 3.71296496;
        4.8753089 3.71422559 3.58352844 5.11726823;
        4.6327829 4.58086488 4.03385631 4.3418468;
        4.99635857 5.00064295 4.50365056 5.48399135;
        3.24969714 4.22322412 3.64276818 5.61792982;
        4.55015399 5.96954234 4.23856474 4.65505324;
        3.91508265 3.14637508 3.66899745 6.31217536;
        4.79212567 3.57280722 3.51540409 4.32488453;
        3.26972395 3.59340927 4.4989867 5.66978155;
        4.13873892 3.37318864 4.1621895 5.52550909;
        3.98279466 3.95946758 4.85364496 6.07105508;
        3.50988433 4.26896507 4.2177768 5.20890721;
        4.06153638 3.68921062 5.79003784 4.02592567;
        4.69924592 5.3077814 3.70964501 4.53078848;
        4.1681314 4.87011872 4.47423179 4.13187793;
        5.06661646 4.31357354 4.60436971 4.06152837;
        3.67747083 4.98639987 4.05204253 4.42850741;
        3.91195384 3.22198365 4.12722965 4.45975249;
        3.87573118 5.19064543 5.16016169 4.4770317;
        4.60297931 4.63554768 4.81380008 4.53841718;
        3.93495588 3.76480194 4.11915774 4.08920723;
        3.77979714 3.96716758 4.47312767 4.31276247;
        3.6184782 4.55350778 4.31368276 3.91303804;
        4.09676291 4.59697595 4.72772836 5.00346919;
        3.53807402 4.29890509 4.69197379 4.11308495;
        4.07770642 3.24351592 3.47262772 3.68917712;
        3.87278075 4.36568255 4.19958907 5.11167553;
        4.35407677 9.49546072 4.73728255 4.21332387;
        3.71055754 3.46138848 3.24756644 4.93530479;
        3.8139894 4.42375243 3.9637602 5.16998691;
        3.35583764 4.58362449 4.15266802 4.99095904;
        4.1685459 5.37617786 3.84201053 4.13858289;
        4.04001266 4.50025296 3.73401078 4.80840497;
        4.4518203 3.61673938 4.64947218 5.02653744;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='spectrum';
        D=[
        4.36190146 5.80298542 5.66870629 6.55868337;
        5.8203378 6.22579098 5.14818956 6.51439397;
        4.51865867 3.75320855 4.18979558 6.24917101;
        4.64194868 6.03178493 5.51014032 6.49690575;
        4.04550775 4.6243262 6.38976071 7.22212722;
        4.28547132 4.88641534 4.62250325 6.51653925;
        5.7030182 5.73288694 5.51780983 6.55458665;
        3.93376876 5.87900156 4.94957215 6.68322993;
        4.71253702 6.75002697 5.99639299 6.90287166;
        4.32201679 4.11652668 4.41155013 6.47053597;
        4.10122414 4.45479408 4.73029611 6.60451378;
        5.99190733 4.20342985 3.9509744 5.09457547;
        4.1345822 5.72954949 4.85558223 6.49115394;
        5.77760756 4.90896413 4.734907 5.25690504;
        4.10854862 3.77073432 5.41169686 5.12087477;
        3.92215096 5.77509461 6.95794049 6.73834131;
        4.14920808 4.98487124 4.95139405 6.73833337;
        4.35307558 5.67852681 4.17848364 5.07708572;
        6.30497639 6.51855374 4.94262347 5.00585419;
        4.18603529 5.94124403 6.1333435 6.16835884;
        4.26086593 3.71024458 3.86874731 5.00605349;
        4.62927331 5.1176406 6.72874716 6.90206101;
        4.54812978 4.78780021 4.99630377 6.67442046;
        6.06786594 4.94119842 5.11243858 6.41534252;
        4.53361526 5.29833154 4.15517689 4.76797129;
        4.4240968 5.6166334 4.69537469 6.56124495;
        4.07550097 4.90433859 5.97893559 4.97205333;
        5.73675636 4.7539993 4.24590269 6.78333191;
        4.10580175 4.13787596 4.67918966 6.5426772;
        4.58311872 4.30395094 5.27133169 6.43020518;
        4.41070731 6.05327584 4.66514747 6.48109977;
        5.90638758 4.68283675 6.60255191 6.59952788;
        5.60206517 6.18147193 3.6310531 6.52059289;
        4.27417262 4.34352934 4.89647933 6.57771749;
        5.95008915 4.30523453 4.07835957 4.823243;
        4.08854116 4.84906077 6.35330596 4.6839614;
        4.5623103 4.83560321 6.23835325 4.68315505;
        4.71353776 4.69988325 6.3043828 6.51597281;
        5.74423557 4.65747478 5.16918157 4.91859695;
        4.35084894 5.32801917 4.74583064 4.7733834;
        4.48753971 5.7106191 3.90431389 5.37817995;
        4.17674882 6.18909991 6.80779475 4.84570925;
        4.29347583 5.26612724 4.31736174 4.87352976;
        4.2645308 6.12870412 6.46307907 4.95784572;
        5.78430094 4.52819455 6.52631327 6.09485553;
        4.43193333 4.83867658 4.81443583 4.34919308;
        4.18556823 6.64825632 4.12799878 6.97833112;
        4.86519737 5.99530545 4.43829648 5.40104261;
        4.24837244 4.64957316 4.43592696 6.84913608;
        4.60943986 5.87298188 5.98038955 6.61594273;
        3.99394564 4.12775905 4.60531907 6.33115069;
        3.93235951 4.69471289 4.76551926 6.47585289;
        4.46456298 4.05097824 4.64305977 6.53523174;
        4.01384232 5.07642345 5.14429059 6.23723274;
        4.39511884 4.8882219 5.67270571 6.61279384;
        4.37565732 4.87514753 5.25013624 5.05550636;
        4.22242288 4.24758913 7.46748675 6.38784851;
        4.6048795 6.47565674 5.21328158 4.84547913;
        4.75172006 6.11262936 4.95862833 6.71470664;
        4.11288206 4.46524272 5.37124092 4.72931251;
        3.95891209 4.54303471 3.98784147 6.88906063;
        3.84587626 4.52990335 4.73381306 6.59736872;
        4.78847345 4.88994789 4.41464666 6.55406732;
        4.82930225 6.00045071 4.15324257 4.70788203;
        4.02064714 5.31658809 7.08162703 6.86791899;
        4.73253587 5.07188034 4.9344873 6.43047436;
        4.44761841 3.78111358 6.62436449 6.32456736;
        4.65854435 4.76148252 6.42792502 5.37391962;
        4.48757997 4.36158805 4.97329907 5.06808231;
        4.46661688 6.28521309 6.2811642 6.38436721;
        5.3540647 5.03593027 5.98362172 4.8690254;
        5.77029793 5.07911537 4.4990778 6.60110845;
        4.76814391 6.07852174 6.12935912 4.8908623;
        4.29044372 4.77846569 4.57013823 5.12917968;
        6.09074687 6.30920312 4.67653343 4.68351174;
        4.35777646 4.82987166 4.87522104 6.84859253;
        4.50145106 4.76799283 6.23236493 6.9782054;
        3.87320484 5.17992715 5.61411224 6.68143846;
        4.36472458 4.23844848 6.16003293 6.31116271;
        4.27014002 4.13886933 4.04685447 5.08928048;
        ];
end
end
