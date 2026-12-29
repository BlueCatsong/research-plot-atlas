function f = atlas_rank_trace(scenario, palette, source, output, options)
% 动态排名与原始读数  /  Rank traces and measured values    ·   rank_trace
% 各时刻按数值从大到小排序，附同时间轴的信号读数
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_rank_trace(2,'balance',[],'myplot.pdf');
% 例  f = atlas_rank_trace(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  冲击与回稳   /   fusion   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。
%   02  双峰载荷   /   tide   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。
%   03  缓变温升   /   duo   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。
%   04  周期振动   /   tide   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。
%   05  阻尼振荡   /   tide   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。
%   06  短时脉冲   /   tide   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。
% 参考入口  https://github.com/davidsjoberg/ggbump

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
o.visible='on'; o.dpi=450; o.figsize=[965 574];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='rank_trace'; s=scenario;
assert(isscalar(s) && s>=1 && s<=6 && fix(s)==s,'Unknown case.');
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
x=D(:,1);Y=D(:,2:end);m=size(Y,2);ranking=strcmp(key,'rank_trace');
a.Position=[.113 .465 .841 .374];b=axes('Parent',f,'Position',[.113 .137 .841 .279]);hold(b,'on');
if ranking
    [~,idx]=sort(Y,2,'descend');[~,Z]=sort(idx,2);
    set(a,'YTick',1:m,'YLim',[.6 m+.4],'YDir','reverse');ylabel(a,'Rank (1 = highest)');ylabel(b,yl);U=Y;o.marks=numel(x);
else
    Z=Y;U=[zeros(1,m);diff(Y,1,1)];
    plot(b,spanPad(x,.046),[0 0],'-','LineWidth',.91,'Color',[.33 .37 .42]);ylabel(a,yl);ylabel(b,'Change');
end
handles=gobjects(1,m);
for i=1:m
    v=Z(:,i);
    if ranking
        handles(i)=drawLine(a,x,v,i,h{i+1},true,'LineWidth',1.65,'MarkerSize',5.25);
        drawLine(b,x,U(:,i),i,'',true,'LineWidth',1.46,'MarkerSize',4.1);
    else
        [xx,yy]=stepCoords(x,v);handles(i)=drawLine(a,xx,yy,i,h{i+1},false);
        changes=find(U(:,i)~=0);
        scatter(a,x(changes),v(changes),30,'MarkerFaceColor','w','MarkerEdgeColor',P(i,:),'LineWidth',1.45);
        gap=.55*min(diff(x))/m;
        for j=reshape(changes,1,[])
            pt=x(j)+(i-(m+1)/2)*gap;patch(b,pt+[-1 1 1 -1]*gap*.459,[0 0 1 1]*U(j,i),tint(P(i,:),.22),'EdgeColor',P(i,:),'LineWidth',.88);
        end
    end
end
for ax=[a b],xlim(ax,spanPad(x,.046));set(ax,'YGrid','on','GridColor',[.84 .88 .92]);end
xticklabels(a,{});xlabel(b,xl);doubleLegend(a,handles,h(2:end),min(m,5));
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
function [xx,yy]=stepCoords(x,y)
xx=repelem(x(:),2);yy=repelem(y(:),2);xx=xx(2:end);yy=yy(1:end-1);
end

function lim=spanPad(v,pad)
if nargin<2,pad=.08;end
lo=min(v(:));hi=max(v(:));d=hi-lo;
if d==0,d=max(.1,abs(lo)*.1);end
lim=[lo-pad*d hi+pad*d];
end

function lg=doubleLegend(ax,handles,labels,k)
if nargin<4,k=3;end
p=ax.Position;lg=topLegend(ax,handles,labels,k);lg.ItemTokenSize=[18 12];lg.FontSize=9.7;
ax.Position=p;lg.Units='normalized';q=lg.Position;
lg.Position=[p(1)+(p(3)-q(3))/2 p(2)+p(4)+.011 q(3:4)];
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 冲击与回稳
        h={'Time','S01','S02','S03','S04','S05'};
        xl='Time (s)'; yl='Force (N)'; pal='fusion';
        D=[
        0 11.9659077 15.9827217 9.44485123 9.89214975 18.237339;
        1.11111111 12.5297193 7.3137213 1.29598556 9.50483932 17.6288029;
        2.22222222 10.2622644 2.39882677 4.30575144 16.5621635 19.497519;
        3.33333333 24.2277372 21.7409675 35.1690107 47.2129287 48.6864308;
        4.44444444 17.8312877 23.7109808 38.9959284 39.9559998 34.4507994;
        5.55555556 14.8344873 26.5885629 35.1095902 28.9044055 26.5536705;
        6.66666667 19.3190479 33.5356505 32.7161151 24.4400321 28.6195741;
        7.77777778 29.4892698 38.5555464 31.1571929 30.3821895 42.8611426;
        8.88888889 30.6136223 29.9993417 21.3868465 29.0666862 38.8022261;
        10 31.0329599 21.1341296 18.7274912 32.1244667 36.5856883;
        ];
    case 2  % 双峰载荷
        h={'Time','S01','S02','S03','S04','S05','S06'};
        xl='Time (s)'; yl='Load (N)'; pal='tide';
        D=[
        0 32.8504646 42.0879146 34.1085409 25.99403 32.4352326 43.8385677;
        0.833333333 37.4721434 35.7682953 22.7010531 20.0814826 33.3705397 45.7498604;
        1.66666667 29.9018086 20.5334779 10.8343267 19.0950744 37.1133466 43.8774284;
        2.5 45.1927824 33.7830152 31.3675715 47.7657168 62.1649513 62.8087562;
        3.33333333 51.4350513 44.8900818 56.1080508 78.3337639 89.2237221 88.9240569;
        4.16666667 19.6340185 23.0068783 45.2514432 63.6495249 64.4775343 58.6042358;
        5 8.88191704 20.9970596 42.0079709 49.1254875 38.3991067 32.3649259;
        5.83333333 8.59122758 26.6228648 42.9660562 38.8838638 27.78344 28.073669;
        6.66666667 26.6347161 47.582226 54.7854891 42.0077681 34.8249587 43.1284259;
        7.5 41.2519424 60.0078364 57.0943877 43.7533923 48.2326993 65.5303286;
        8.33333333 34.8145713 44.9726447 34.8423299 27.7947306 40.7923816 58.3732802;
        9.16666667 36.4819296 33.4835875 18.8781609 20.096892 37.7156499 48.298956;
        10 40.2537103 25.0053731 12.5647158 25.1579636 44.3857658 47.4338896;
        ];
    case 3  % 缓变温升
        h={'Time','S01','S02','S03','S04'};
        xl='Time (s)'; yl='Temperature (C)'; pal='duo';
        D=[
        0 24.5345534 25.9965692 21.750674 27.5495171;
        0.714285714 29.1739363 25.7277777 23.9700876 30.9003843;
        1.42857143 30.6364586 25.0002061 27.7551965 34.3272795;
        2.14285714 31.9693418 26.5352225 33.3328612 37.6376633;
        2.85714286 33.2991441 29.4708722 38.8284707 41.3397178;
        3.57142857 31.7676373 32.6112842 44.0560985 43.991175;
        4.28571429 30.4717638 36.2161293 45.2895962 41.6441971;
        5 31.376176 39.9178277 43.1659572 38.5509908;
        5.71428571 32.2599398 41.9290194 41.1470823 38.6739987;
        6.42857143 33.987575 43.9468271 39.7187189 40.3177212;
        7.14285714 34.0826426 42.1088499 35.9082805 40.8446519;
        7.85714286 38.9787007 42.6444338 37.2930424 45.9163878;
        8.57142857 42.5660631 42.2518185 40.1541163 49.2300544;
        9.28571429 44.5435749 39.5748204 40.4054272 47.4472846;
        10 44.088224 36.5595666 41.9196264 47.4704775;
        ];
    case 4  % 周期振动
        h={'Time','S01','S02','S03','S04','S05','S06','S07','S08'};
        xl='Time (s)'; yl='Velocity (m/s)'; pal='tide';
        D=[
        0 0.823160433 1.11413221 1.16861308 0.962458678 0.824267024 0.914500215 1.18933211 1.47401581;
        0.909090909 0.897433857 0.874933712 0.550605409 0.275849457 0.17700268 0.408802447 0.701115617 0.826276023;
        1.81818182 0.125296441 -0.0280717085 -0.323191612 -0.38162827 -0.158364926 0.233073497 0.557884476 0.642423629;
        2.72727273 0.710234871 0.456352441 0.331559567 0.509043017 0.955966371 1.33268255 1.48838036 1.51277849;
        3.63636364 0.316777976 0.161676022 0.280367993 0.73102529 1.17626803 1.40676752 1.39172073 1.27344179;
        4.54545455 -0.463984687 -0.375316662 0.00455810705 0.441915781 0.737559916 0.747703828 0.536990149 0.395755061;
        5.45454545 -0.0679734015 0.216241258 0.732292205 1.08594849 1.12808906 0.938261543 0.765717757 0.778246269;
        6.36363636 0.430991948 0.851538133 1.19644065 1.24842772 1.02220694 0.73537792 0.602387704 0.716977277;
        7.27272727 -0.379634667 0.083538086 0.259018019 0.0935942077 -0.181377621 -0.294120477 -0.116438454 0.273604748;
        8.18181818 0.98321285 1.34660902 1.34111197 1.0877013 0.966913828 1.13344701 1.53701006 1.92125;
        9.09090909 0.914681532 0.878459352 0.538257832 0.186703547 0.0995529936 0.381428436 0.659245037 0.79809196;
        10 0.0585815401 -0.171716215 -0.506276297 -0.562797587 -0.252445543 0.232417482 0.56608998 0.659510473;
        ];
    case 5  % 阻尼振荡
        h={'Time','S01','S02','S03','S04','S05'};
        xl='Time (s)'; yl='Displacement (mm)'; pal='tide';
        D=[
        0 3.04391996 3.66563377 2.80378581 2.79872684 4.01928189;
        1.25 3.1263744 2.28023573 1.58475662 2.85777289 3.94432723;
        2.5 2.57620765 1.55263743 2.21191313 3.94542456 4.3093874;
        3.75 0.218522794 0.0863127383 2.11639861 3.18477888 2.67225411;
        5 0.137129245 1.55344429 3.36597446 2.86755365 2.28587732;
        6.25 0.568614169 2.69274782 3.46062018 2.61920287 3.0354344;
        7.5 2.254932 4.03669484 3.3906069 3.27108992 5.20019892;
        8.75 2.79621136 3.11448151 2.2540109 3.61071444 5.26260769;
        10 3.07746871 1.87085453 1.81575221 3.99735868 4.84383263;
        ];
    case 6  % 短时脉冲
        h={'Time','S01','S02','S03'};
        xl='Time (s)'; yl='Current (A)'; pal='tide';
        D=[
        0 1.11553851 0.91065183 1.5502342;
        0.666666667 1.21515657 0.529659786 1.54189837;
        1.33333333 1.05400001 0.195164038 1.4880938;
        2 0.999540938 0.447993261 1.72463333;
        2.66666667 0.845380558 0.674581548 1.77563017;
        3.33333333 0.577680837 1.35991323 2.5273428;
        4 0.145329978 1.58184065 1.71618254;
        4.66666667 0.0351909672 1.71378414 1.24390239;
        5.33333333 0.0723096132 1.67899187 0.969746151;
        6 0.0301632381 1.46277256 0.860349075;
        6.66666667 0.419262043 1.43115739 1.18862711;
        7.33333333 1.90051711 2.11058599 2.28226107;
        8 0.930262533 0.860961584 1.9600654;
        8.66666667 1.14257418 0.678290197 1.98314384;
        9.33333333 1.36464711 0.333384199 1.65560469;
        10 1.34224714 0.383717817 1.72737849;
        ];
end
end
