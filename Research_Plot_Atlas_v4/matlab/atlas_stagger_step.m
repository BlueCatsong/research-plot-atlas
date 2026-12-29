function f = atlas_stagger_step(scenario, palette, source, output, options)
% 错时阶跃与变化量  /  Staggered steps and increments    ·   stagger_step
% 阶梯触发时刻及各次指令跳变量
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_stagger_step(2,'balance',[],'myplot.pdf');
% 例  f = atlas_stagger_step(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  4 路 · 10 个指令时刻   /   mineral   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
%   02  4 路 · 13 个指令时刻   /   thermal   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
%   03  4 路 · 15 个指令时刻   /   fusion   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
%   04  4 路 · 12 个指令时刻   /   bloom   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
%   05  4 路 · 9 个指令时刻   /   coral   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
%   06  3 路 · 16 个指令时刻   /   wash   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
% 参考入口  https://matplotlib.org/stable/gallery/lines_bars_and_markers/step_demo.html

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
o.visible='on'; o.dpi=450; o.figsize=[931 540];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='stagger_step'; s=scenario;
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
    case 1  % 4 路 · 10 个指令时刻
        h={'Time','S01','S02','S03','S04'};
        xl='Time (s)'; yl='Command (a.u.)'; pal='mineral';
        D=[
        0 0 4.5 9 13.5;
        1.11111111 45 4.5 9 13.5;
        2.22222222 45 50.4 9 13.5;
        3.33333333 45 50.4 55.8 13.5;
        4.44444444 45 50.4 55.8 61.2;
        5.55555556 45 50.4 55.8 61.2;
        6.66666667 15.75 21.15 55.8 61.2;
        7.77777778 15.75 21.15 26.55 31.95;
        8.88888889 15.75 21.15 26.55 31.95;
        10 15.75 21.15 26.55 31.95;
        ];
    case 2  % 4 路 · 13 个指令时刻
        h={'Time','S01','S02','S03','S04'};
        xl='Time (s)'; yl='Command (a.u.)'; pal='thermal';
        D=[
        0 0 8.2 16.4 24.6;
        0.833333333 0 8.86763952 17.735279 26.6029186;
        1.66666667 90.9785798 9.09785798 18.195716 27.2935739;
        2.5 87.3982187 97.886005 17.4796437 26.2194656;
        3.33333333 80.281077 89.9148062 99.5485354 24.0843231;
        4.16666667 74.2901315 83.2049473 92.119763 101.034579;
        5 73.350503 82.1525634 90.9546238 99.7566841;
        5.83333333 78.0778132 87.4471508 96.8164884 106.185826;
        6.66666667 29.8811954 40.1261767 105.864807 116.109788;
        7.5 31.6612659 42.5165571 53.3718483 64.2271395;
        8.33333333 31.5011875 42.3015946 53.1020018 63.9024089;
        9.16666667 29.5058396 39.6221275 49.7384154 59.8547032;
        10 26.9825254 36.2336769 45.4848285 54.73598;
        ];
    case 3  % 4 路 · 15 个指令时刻
        h={'Time','S01','S02','S03','S04'};
        xl='Time (s)'; yl='Command (a.u.)'; pal='fusion';
        D=[
        0 0 2.7 5.4 8.1;
        0.714285714 0 2.99400121 5.98800243 8.98200364;
        1.42857143 27.8334693 2.78334693 5.56669386 8.35004079;
        2.14285714 24.2962696 27.2118219 4.85925392 7.28888087;
        2.85714286 25.4000453 28.4480507 31.4960562 7.62001359;
        3.57142857 29.2501564 32.7601752 36.2701939 39.7802127;
        4.28571429 29.2378556 32.7463983 36.2549409 39.7634836;
        5 25.3842573 28.4303682 31.4764791 34.5225899;
        5.71428571 24.3040946 27.220586 30.1370773 33.0535687;
        6.42857143 9.74801648 13.0901936 34.5358298 37.8780069;
        7.14285714 10.4780521 14.0705271 17.6630021 40.7147168;
        7.85714286 9.44342786 12.6811746 15.9189213 19.1566679;
        8.57142857 8.42008474 11.3069709 14.1938571 17.0807433;
        9.28571429 9.16459962 12.3067481 15.4488965 18.5910449;
        10 10.3990066 13.9643803 17.529754 21.0951277;
        ];
    case 4  % 4 路 · 12 个指令时刻
        h={'Time','S01','S02','S03','S04'};
        xl='Time (s)'; yl='Command (a.u.)'; pal='bloom';
        D=[
        0 0 0.24 0.48 0.72;
        0.909090909 0 0.250627782 0.501255564 0.751883345;
        1.81818182 2.20542863 2.47008007 0.441085726 0.66162859;
        2.72727273 2.64993967 2.96793243 3.28592519 0.794981902;
        3.63636364 2.13698666 2.39342506 2.64986346 2.90630186;
        4.54545455 2.63158005 2.94736965 3.26315926 3.57894887;
        5.45454545 2.23904107 2.507726 2.77641093 3.04509586;
        6.36363636 0.862085152 2.75867249 3.05424454 3.34981659;
        7.27272727 0.855902557 1.14935486 1.44280717 1.73625947;
        8.18181818 0.788800756 1.05924673 1.3296927 1.60013868;
        9.09090909 0.917832027 1.23251729 1.54720256 1.86188783;
        10 0.748705878 1.00540504 1.26210419 1.51880335;
        ];
    case 5  % 4 路 · 9 个指令时刻
        h={'Time','S01','S02','S03','S04'};
        xl='Time (s)'; yl='Command (a.u.)'; pal='coral';
        D=[
        0 0 0.64 1.28 1.92;
        1.25 5.72491731 0.572491731 1.14498346 1.71747519;
        2.5 6.01700914 6.73905023 1.20340183 1.80510274;
        3.75 6.85780264 7.68073896 8.50367527 9.32661159;
        5 7.04271346 7.88783907 8.73296469 9.5780903;
        6.25 2.20738853 7.06364329 7.82046222 8.57728114;
        7.5 1.99654901 2.6810801 3.36561118 4.05014227;
        8.75 2.13449579 2.86632292 3.59815005 4.32997717;
        10 2.42359588 3.25454304 4.0854902 4.91643736;
        ];
    case 6  % 3 路 · 16 个指令时刻
        h={'Time','S01','S02','S03'};
        xl='Time (s)'; yl='Command (a.u.)'; pal='wash';
        D=[
        0 0 0.35 0.7;
        0.666666667 0 0.342663133 0.685326267;
        1.33333333 3.64404822 0.364404822 0.728809645;
        2 3.29055187 3.6854181 0.658110374;
        2.66666667 3.76717134 4.2192319 4.67129246;
        3.33333333 3.18489781 3.56708554 3.94927328;
        4 3.85148392 4.31366199 4.77584006;
        4.66666667 3.12501693 3.50001897 3.875021;
        5.33333333 3.88473833 4.35090693 4.81707553;
        6 3.11960782 3.49396076 3.8683137;
        6.66666667 1.35173636 1.81518883 4.78900882;
        7.33333333 1.10930968 1.48964443 1.86997918;
        8 1.325404 1.77982823 2.23425245;
        8.66666667 1.14356233 1.53564084 1.92771936;
        9.33333333 1.28448649 1.72488186 2.16527723;
        10 1.18964499 1.59752327 2.00540155;
        ];
end
end
