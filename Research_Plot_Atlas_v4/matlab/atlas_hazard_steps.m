function f = atlas_hazard_steps(scenario, palette, source, output, options)
% 累积风险与在险人数  /  Cumulative hazard with risk counts    ·   hazard_steps
% Nelson–Aalen 阶梯估计，另表逐组对齐各时点前仍在险的样本数
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_hazard_steps(2,'balance',[],'myplot.pdf');
% 例  f = atlas_hazard_steps(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  较少删失   /   prism   ·   每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。
%   02  集中事件   /   ember   ·   每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。
%   03  早期风险   /   mineral   ·   每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。
% 参考入口  https://lifelines.readthedocs.io/en/latest/lifelines.plotting.html  ·  https://lifelines.readthedocs.io/en/latest/fitters/univariate/NelsonAalenFitter.html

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
o.visible='on'; o.dpi=450; o.figsize=[856 530];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='hazard_steps'; s=scenario;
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
times=D(:,1);ev=D(:,2);g=D(:,3);groups=unique(g);m=numel(groups);
assert(min(times)>=0 && max(times)>0 && all(ismember(ev,[0 1])),'Nonnegative follow-up and 0/1 event indicators required.');
stop=max(times)*1.02;last=max(times);if last>=1,last=floor(last);end;ticks=linspace(0,last,6);
a.Position=[.123 .423 .802 .439];b=axes('Parent',f,'Position',[.056 .123 .936 .195]);hold(b,'on');
xlim(a,[0 stop]);xticks(a,ticks);set(a,'XGrid','on','GridAlpha',.25);
xlim(b,[-stop/12 stop*13/12]);xticks(b,[]);rowFrame(b,cellstr(compose('G%g',groups)),m);
handles=gobjects(1,m);names=cell(1,m);
for j=1:m
    k=groups(j);v=times(g==k);events=ev(g==k);t=unique(v);
    risk=arrayfun(@(u)sum(v>=u),t);cnt=arrayfun(@(u)sum(events(v==u)),t);
    H=[0;cumsum(cnt./risk)];[xx,yy]=stepCoords([0;t],H);
    names{j}=sprintf('G%g    %d/%d events',k,sum(events),numel(v));
    handles(j)=drawLine(a,xx,yy,j,names{j},false);
    cens=v(events==0);[~,ii]=ismember(cens,t);plot(a,cens,H(ii+1),'+','MarkerSize',5.45,'LineWidth',1,'Color',P(j,:));
    for z=ticks,centerLabel(b,z,j,sprintf('%d',sum(v>=z)),10.05,'center',j==1);end
end
limits=ylim(a);ylim(a,[0 limits(2)]);ylabel(a,'Cumulative hazard');
doubleLegend(a,handles,names,min(3,m));xlabel(b,['Number at risk just before each time   /   ' xl],'FontSize',10.15);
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

function t=centerLabel(ax,x,y,txt,sz,ha,bold)
if nargin<5,sz=9.4;end
if nargin<6,ha='center';end
if nargin<7,bold=false;end
t=text(ax,x,y,txt,'Color','k','FontSize',sz,'VerticalAlignment','middle','HorizontalAlignment',ha,'Interpreter','none');
if bold,t.FontWeight='bold';end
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
    case 1  % 较少删失
        h={'Time','Event','Group'};
        xl='Time (h)'; yl='Probability'; pal='prism';
        D=[
        7.37553458 0 1;
        9.54749396 1 1;
        4.46504728 1 1;
        3.94283387 1 1;
        10.1615141 1 1;
        2.42593339 1 1;
        7.85748375 1 1;
        23.6856168 1 1;
        3.18500989 1 1;
        24.1038265 1 1;
        3.81954785 1 1;
        6.19674214 1 1;
        1.54808711 1 1;
        6.20633845 1 1;
        24.3049318 1 1;
        3.13496109 1 1;
        1.91648349 1 1;
        5.21332041 1 1;
        6.91837899 1 1;
        4.37720523 1 1;
        8.62078441 1 1;
        14.5301544 0 1;
        2.89515118 1 1;
        1.60399983 1 1;
        6.28876241 1 1;
        6.00598754 1 1;
        2.96670083 1 1;
        17.9522737 1 1;
        5.63744664 0 1;
        6.92670266 1 1;
        3.74710747 1 1;
        9.85047875 1 1;
        8.24055545 1 1;
        8.60148213 1 1;
        6.55341709 1 1;
        11.0415087 1 1;
        17.3293829 1 1;
        1.78852907 1 1;
        6.80248442 1 1;
        9.49964825 1 1;
        7.12577716 1 1;
        27.5311997 0 1;
        3.76403928 1 1;
        5.84970793 0 1;
        4.14520965 1 1;
        4.51853186 1 1;
        0.828707608 1 1;
        1.27737128 1 1;
        7.77533072 1 1;
        5.47403989 1 1;
        2.77140346 1 1;
        1.50189156 1 1;
        4.43212811 1 1;
        4.26116685 1 1;
        6.62501268 1 1;
        15.8015636 1 1;
        4.32769897 1 1;
        3.63524283 1 1;
        0.261430993 1 1;
        7.22849127 1 1;
        1.66025689 1 1;
        17.721709 1 1;
        1.77700871 1 1;
        11.1055628 0 1;
        0.209387735 1 1;
        14.6347487 1 1;
        2.03789699 1 1;
        4.80518129 1 1;
        9.4974449 0 1;
        5.64714651 1 1;
        16.6535443 1 2;
        0.696065318 1 2;
        5.08640861 1 2;
        15.0596697 1 2;
        15.7491203 1 2;
        2.54090381 1 2;
        5.51763952 0 2;
        3.50171312 1 2;
        5.71317764 1 2;
        0.0978276182 1 2;
        2.35547249 1 2;
        2.51484752 1 2;
        27.8861117 0 2;
        23.686982 0 2;
        16.1311885 0 2;
        4.94492484 1 2;
        6.07552651 1 2;
        1.34827238 1 2;
        3.5648279 1 2;
        7.07512523 1 2;
        8.76408808 1 2;
        2.71671193 1 2;
        20.4292227 1 2;
        4.82253575 1 2;
        12.5061313 1 2;
        7.33314022 0 2;
        4.69882691 1 2;
        0.557694407 1 2;
        9.3555076 0 2;
        1.19546367 1 2;
        15.1946619 0 2;
        8.65338167 0 2;
        9.31297835 1 2;
        25.9485238 0 2;
        4.97874182 1 2;
        5.8192596 0 2;
        0.590103174 1 2;
        11.9987872 1 2;
        14.2834448 1 2;
        16.7539183 1 2;
        5.99793232 1 2;
        14.7745077 1 2;
        18.485981 1 2;
        2.7426568 1 2;
        8.27407544 1 2;
        10.5453689 0 2;
        1.59353677 1 2;
        0.58549979 1 2;
        4.16321935 1 2;
        7.38012319 0 2;
        6.75296087 0 2;
        10.6148152 1 2;
        21.4528357 1 2;
        3.76515876 1 2;
        19.1039717 1 2;
        9.58171831 1 2;
        3.09634776 1 2;
        27.0265343 1 2;
        6.37255145 1 2;
        1.52498754 1 2;
        4.91701313 1 2;
        11.8003554 1 2;
        12.0847302 1 2;
        15.709528 0 2;
        6.54324046 0 2;
        36.4228607 0 2;
        15.6194951 1 2;
        7.12601845 1 2;
        9.46867481 1 2;
        8.83800941 0 2;
        11.4921645 1 3;
        9.32887058 0 3;
        36.9470831 0 3;
        6.98273325 0 3;
        27.2465984 0 3;
        22.6315702 0 3;
        2.65017165 1 3;
        7.70035327 0 3;
        26.3251417 1 3;
        5.19258038 0 3;
        0.813092303 1 3;
        9.31498556 1 3;
        6.58265539 1 3;
        8.55974825 0 3;
        29.5395552 0 3;
        17.0493461 1 3;
        5.9597691 0 3;
        19.8600744 1 3;
        13.4697734 1 3;
        12.9427835 1 3;
        5.97006258 1 3;
        4.34293363 1 3;
        6.23325995 1 3;
        23.4564054 1 3;
        6.91408108 1 3;
        16.0186603 0 3;
        13.5225624 1 3;
        2.41341421 1 3;
        3.6898919 1 3;
        5.94543004 1 3;
        3.03036324 1 3;
        20.8048622 1 3;
        3.77903171 1 3;
        5.47691168 1 3;
        14.0663985 1 3;
        29.6462384 1 3;
        9.64069526 1 3;
        15.657832 1 3;
        9.23516658 1 3;
        6.82286297 1 3;
        11.7348262 1 3;
        8.08815956 0 3;
        11.4437167 0 3;
        7.33922818 1 3;
        2.23174209 1 3;
        35.7363296 0 3;
        7.5612734 1 3;
        26.1880038 0 3;
        4.16130825 1 3;
        5.46563022 1 3;
        26.5624478 0 3;
        33.8616102 0 3;
        7.19255802 1 3;
        1.82179183 1 3;
        17.2487561 0 3;
        26.5330039 1 3;
        8.54349677 0 3;
        6.3764973 1 3;
        5.89240021 1 3;
        18.9260409 0 3;
        16.3507386 1 3;
        11.1793339 1 3;
        33.9254614 0 3;
        25.1899737 1 3;
        18.384303 1 3;
        15.9055994 1 3;
        24.1212992 0 3;
        21.9974958 1 3;
        3.96673716 1 3;
        7.41038342 1 3;
        ];
    case 2  % 集中事件
        h={'Time','Event','Group'};
        xl='Time (h)'; yl='Probability'; pal='ember';
        D=[
        7.22664254 1 1;
        1.88953449 1 1;
        5.89830762 1 1;
        9.89535355 1 1;
        11.2078398 1 1;
        10.4797939 1 1;
        9.89817074 1 1;
        0.8457779 1 1;
        5.30060944 1 1;
        1.12395214 1 1;
        4.06679768 1 1;
        7.40085375 1 1;
        4.83805611 1 1;
        12.6305533 0 1;
        13.312796 0 1;
        5.10378425 0 1;
        5.60521155 0 1;
        6.50684586 1 1;
        9.8662389 1 1;
        6.0056168 1 1;
        4.79310581 1 1;
        1.68818913 1 1;
        10.9596359 1 1;
        3.67465442 1 1;
        4.70206532 1 1;
        6.2975158 0 1;
        1.05736374 1 1;
        6.43589306 1 1;
        2.0823704 1 1;
        5.04598257 1 1;
        10.0348161 0 1;
        4.49371558 1 1;
        0.977500118 1 1;
        8.70363059 1 1;
        5.65374015 1 1;
        10.3247361 1 1;
        3.99333783 1 1;
        1.34829186 1 1;
        6.25249857 1 1;
        8.70243288 0 1;
        7.05455911 0 1;
        7.1791541 0 1;
        5.6441221 1 1;
        4.99445187 1 1;
        9.92282645 1 1;
        3.02679629 1 1;
        10.7568487 1 1;
        4.39212851 1 1;
        7.09776694 1 1;
        5.51819443 1 1;
        8.19664479 1 1;
        13.6796879 0 1;
        7.16426084 0 1;
        10.8261785 1 1;
        4.85380783 1 1;
        4.5927824 1 1;
        14.827449 1 1;
        6.25540867 1 1;
        5.56746499 1 1;
        7.20374686 1 1;
        11.6891109 1 1;
        12.7270657 1 1;
        1.62706491 1 1;
        5.61871741 1 1;
        9.58159893 0 1;
        4.25028363 1 1;
        8.87502473 1 1;
        7.78321807 1 1;
        3.04632607 1 1;
        11.5608283 1 1;
        14.0614254 1 2;
        6.15437147 1 2;
        12.2442442 1 2;
        7.73860192 1 2;
        5.61158396 1 2;
        4.83161317 1 2;
        9.63577641 1 2;
        5.72551 1 2;
        4.57332135 1 2;
        8.1196032 0 2;
        16.889221 0 2;
        5.78760043 0 2;
        6.04233077 0 2;
        7.95233278 1 2;
        3.32769313 1 2;
        8.7439376 0 2;
        5.61428334 0 2;
        6.20051708 0 2;
        5.10514382 1 2;
        6.58618012 1 2;
        7.88193245 0 2;
        6.80212147 0 2;
        8.06130249 0 2;
        3.25217629 1 2;
        6.08832611 1 2;
        15.1511395 0 2;
        8.20963144 1 2;
        11.500407 0 2;
        4.49738989 1 2;
        13.6347458 0 2;
        10.7434005 1 2;
        17.4263554 0 2;
        2.29115759 1 2;
        9.33668672 1 2;
        2.50776601 1 2;
        6.71893529 0 2;
        19.6808522 0 2;
        17.2452608 0 2;
        11.2936609 1 2;
        9.64057286 1 2;
        6.33806853 0 2;
        9.84802332 1 2;
        13.7961403 1 2;
        7.30848529 1 2;
        10.8254304 1 2;
        3.87841883 1 2;
        9.31608511 1 2;
        7.62277017 1 2;
        9.08109881 1 2;
        9.36678975 1 2;
        7.86101554 1 2;
        7.39048964 0 2;
        4.35724633 1 2;
        12.6979845 1 2;
        3.12553605 1 2;
        10.3985911 0 2;
        7.53218481 0 2;
        9.19639417 1 2;
        6.88410185 1 2;
        8.87235901 1 2;
        9.76860436 1 2;
        15.3089302 0 2;
        7.80222653 0 2;
        15.0556933 0 2;
        9.12004989 0 2;
        5.25335274 0 2;
        0.80721534 1 2;
        12.6435473 0 2;
        17.1953975 0 2;
        6.46640595 1 2;
        5.83785942 1 3;
        16.1671857 1 3;
        10.947193 1 3;
        11.392563 0 3;
        7.72791054 0 3;
        5.17327151 1 3;
        8.16815968 0 3;
        1.69643018 1 3;
        18.7853646 0 3;
        16.3895262 1 3;
        5.33159372 0 3;
        16.8032391 0 3;
        7.58612529 0 3;
        13.5395179 0 3;
        5.21032257 0 3;
        20.141885 0 3;
        8.40072822 1 3;
        15.4143933 0 3;
        18.2827255 1 3;
        9.8563762 1 3;
        6.2171187 0 3;
        6.78829682 0 3;
        12.632656 1 3;
        10.9182054 0 3;
        7.20151915 1 3;
        15.0048007 1 3;
        4.85957814 1 3;
        11.5361446 0 3;
        3.10933183 1 3;
        12.5001565 0 3;
        7.68094611 1 3;
        10.1109292 1 3;
        16.0417653 0 3;
        7.62298436 0 3;
        16.9570898 0 3;
        13.01927 1 3;
        10.60172 0 3;
        14.3419025 0 3;
        16.6976308 0 3;
        8.09501185 0 3;
        6.43329762 1 3;
        11.5600314 0 3;
        7.4103943 0 3;
        2.94826742 1 3;
        6.53717757 1 3;
        10.7305658 1 3;
        7.25011388 0 3;
        7.54816715 0 3;
        12.0284058 1 3;
        15.4126151 0 3;
        7.62118306 0 3;
        6.20395029 0 3;
        1.80405004 1 3;
        6.78025992 0 3;
        17.1035975 1 3;
        4.73360847 1 3;
        3.76542987 1 3;
        7.76906615 1 3;
        9.44736857 1 3;
        7.55697291 0 3;
        9.59230011 0 3;
        8.15540231 1 3;
        6.42469223 1 3;
        13.1049701 0 3;
        13.8406438 0 3;
        10.4250961 1 3;
        10.4388932 0 3;
        9.47148654 0 3;
        15.3776546 0 3;
        16.257616 1 3;
        ];
    case 3  % 早期风险
        h={'Time','Event','Group'};
        xl='Time (h)'; yl='Probability'; pal='mineral';
        D=[
        2.41521436 1 1;
        15.3166977 0 1;
        0.144992636 1 1;
        0.544167613 1 1;
        7.33168483 0 1;
        10.8469045 0 1;
        11.9032562 0 1;
        1.93439794 1 1;
        4.08046288 1 1;
        0.517028921 1 1;
        2.00767338 1 1;
        2.78357865 1 1;
        0.981915196 1 1;
        15.2134599 0 1;
        5.46807996 0 1;
        6.79629401 0 1;
        2.92524846 1 1;
        6.83168847 1 1;
        7.68361624 0 1;
        0.0662401184 1 1;
        1.55341478 1 1;
        7.30356615 1 1;
        1.41586653 1 1;
        2.38810456 1 1;
        12.0525321 0 1;
        7.82668577 0 1;
        0.753221124 1 1;
        0.388006523 1 1;
        5.08615075 0 1;
        6.52117868 0 1;
        13.038675 0 1;
        2.31791982 1 1;
        1.67542189 1 1;
        0.985167246 1 1;
        1.19816862 1 1;
        5.03851795 1 1;
        10.9276577 1 1;
        0.720774574 1 1;
        5.87561664 1 1;
        5.81382718 0 1;
        9.78226265 1 1;
        0.786632262 1 1;
        10.6579049 1 1;
        0.701912901 1 1;
        0.0535014438 1 1;
        1.18252964 1 1;
        0.029441919 1 1;
        14.2852824 0 1;
        10.6023537 0 1;
        3.67440322 1 1;
        3.78395166 1 1;
        9.77431442 0 1;
        2.30789391 1 1;
        1.11401167 1 1;
        7.51819269 1 1;
        11.4367145 0 1;
        1.29157405 1 1;
        9.01492624 1 1;
        15.5834734 0 1;
        8.54265766 0 1;
        8.21306772 0 1;
        0.248733401 1 1;
        5.5912971 1 1;
        4.08671658 1 1;
        0.402035278 1 1;
        9.03553639 0 1;
        9.38052335 0 1;
        7.1605143 0 1;
        5.12939115 0 1;
        12.0142584 0 1;
        3.35354876 1 2;
        12.0100915 1 2;
        9.96423981 1 2;
        5.53472967 1 2;
        7.15555715 0 2;
        0.63100539 1 2;
        9.11030057 1 2;
        3.05255448 1 2;
        5.92316807 0 2;
        12.2494737 0 2;
        6.78789639 1 2;
        4.11814846 1 2;
        5.8137181 0 2;
        4.46393176 1 2;
        5.29081138 0 2;
        9.95655185 0 2;
        14.9336466 0 2;
        2.09134124 1 2;
        4.17733664 1 2;
        3.1153426 1 2;
        4.52333356 1 2;
        3.68030262 1 2;
        1.71341416 1 2;
        1.30618007 1 2;
        13.0474434 0 2;
        5.71549809 1 2;
        0.725650183 1 2;
        4.57043067 1 2;
        6.35528834 0 2;
        12.6953409 0 2;
        0.625538252 1 2;
        4.33148226 1 2;
        1.37551113 1 2;
        3.36174917 1 2;
        5.94197023 1 2;
        4.51203063 1 2;
        10.5951024 0 2;
        4.38012197 1 2;
        9.05826132 0 2;
        4.32605996 1 2;
        9.46108795 0 2;
        6.48319744 0 2;
        5.7281373 0 2;
        4.5163507 1 2;
        13.5016672 1 2;
        6.73518006 0 2;
        1.20935878 1 2;
        5.63456399 1 2;
        3.24982742 1 2;
        6.36550985 0 2;
        8.65871312 0 2;
        3.26905403 1 2;
        8.78883255 0 2;
        5.15006205 1 2;
        2.55769756 1 2;
        13.9002676 0 2;
        1.37709015 1 2;
        6.4820827 0 2;
        7.1565361 1 2;
        7.93933768 0 2;
        13.5309849 0 2;
        1.38353184 1 2;
        6.95091196 0 2;
        0.0326030254 1 2;
        12.6680826 0 2;
        7.69989389 0 2;
        11.4572163 0 2;
        7.59634041 0 2;
        13.8274083 0 2;
        9.70658033 0 2;
        8.87149274 1 3;
        15.5028126 0 3;
        2.2156604 1 3;
        0.579549268 1 3;
        15.0263414 0 3;
        0.520022195 1 3;
        1.50516528 1 3;
        4.02087847 1 3;
        0.816938815 1 3;
        8.22885844 0 3;
        6.91327802 0 3;
        10.2551271 0 3;
        7.84181103 0 3;
        14.324496 0 3;
        9.70103786 0 3;
        2.28481771 1 3;
        14.652732 0 3;
        10.2811934 0 3;
        7.96187394 0 3;
        9.1096833 1 3;
        14.1961996 0 3;
        6.68907533 0 3;
        8.3076022 0 3;
        6.94148724 1 3;
        7.57131415 1 3;
        6.61756892 1 3;
        6.74973089 1 3;
        4.77753752 1 3;
        2.52943447 1 3;
        13.5712257 1 3;
        0.0371584648 1 3;
        8.05443549 1 3;
        1.33698612 1 3;
        6.54111584 0 3;
        0.415330972 1 3;
        3.65300867 1 3;
        0.149485868 1 3;
        7.22187018 0 3;
        12.7023054 0 3;
        7.13540013 0 3;
        0.00507472403 1 3;
        3.54750145 1 3;
        9.68851723 0 3;
        11.3302841 1 3;
        6.07797631 0 3;
        12.0682526 0 3;
        0.908463017 1 3;
        2.86288421 1 3;
        11.4719863 0 3;
        7.69054301 1 3;
        14.9800904 0 3;
        10.7349414 0 3;
        12.682295 0 3;
        7.10265725 1 3;
        7.90350501 1 3;
        9.78857649 1 3;
        6.18850974 0 3;
        12.824659 0 3;
        8.75250562 0 3;
        0.0767419322 1 3;
        7.69352097 0 3;
        14.0490325 0 3;
        9.79242777 0 3;
        12.589943 0 3;
        9.42902554 0 3;
        12.472631 0 3;
        2.2928178 1 3;
        5.69622567 0 3;
        8.41383938 1 3;
        5.66387837 0 3;
        ];
end
end
