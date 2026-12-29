function f = atlas_chord(scenario, palette, source, output, options)
% 弦图与连接权重  /  Chord view and weighted degree    ·   chord
% 对称非负连接的弦图与节点强度排名
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_chord(2,'balance',[],'myplot.pdf');
% 例  f = atlas_chord(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  7 个有序节点   /   spectrum   ·   输入对称邻接矩阵，对角元为 0。正权重映射为连接宽度。
%   02  9 个有序节点   /   tide   ·   输入对称邻接矩阵，对角元为 0。正权重映射为连接宽度。
%   03  11 个有序节点   /   duo   ·   输入对称邻接矩阵，对角元为 0。正权重映射为连接宽度。
% 参考入口  https://github.com/jokergoo/circlize  ·  https://github.com/networkx/networkx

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
o.visible='on'; o.dpi=450; o.figsize=[906 505];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='chord'; s=scenario;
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
n=numel(h);assert(isequal(size(D),[n n]) && min(D(:))>=0 && max(abs(D-D'),[],'all')<1e-8 && all(diag(D)==0),'Use a symmetric nonnegative matrix with zero diagonal.');
strength=sum(D,2);mx=max(1e-9,max(D(:)));[left,right]=find(triu(D,1)>0);
t=linspace(0,1,101)';links=numel(left);
if strcmp(key,'arc_links')
    a.Position=[.095 .491 .864 .391];b=axes('Parent',f,'Position',[.095 .139 .864 .263]);hold(b,'on');
    set(a,'XLim',[.4 n+.6],'XTick',[],'YTick',[]);
    for k=1:links
        i=left(k);j=right(k);x=linspace(i,j,120);y=sqrt(max(0,(x-i).*(j-x)));
        plot(a,x,y,'Color',tint(P(mod(i+j-2,5)+1,:),.22),'LineWidth',.48+2.6*D(i,j)/mx);
    end
    ylim(a,[-.28 max([.65;(right-left)*.54])+.15]);
    scatter(a,1:n,zeros(1,n),70,P(1:n,:),'filled','MarkerEdgeColor','w','LineWidth',1.05);
    bar(b,1:n,strength,.625,'FaceColor',tint(P(1,:),.42),'EdgeColor',P(1,:),'LineWidth',.9);
    set(b,'XLim',[.4 n+.6],'XTick',1:n,'XTickLabel',h,'YLim',[0 max(max(strength),1e-9)*1.29],'TickLabelInterpreter','none');
    for i=1:n,centerLabel(b,i,strength(i)+.095*max(strength),sprintf('%.2f',strength(i)),9.3);end
    ylabel(b,'Weight sum','FontSize',10);panelName(a,sprintf('%d nodes   /   %d undirected links',n,links));
else
    ring=strcmp(key,'chord');
    a.Position=[.022 .133 .455 .757];b=axes('Parent',f,'Position',[.566 .133 .402 .757]);hold(b,'on');
    set(a,'DataAspectRatio',[1 1 1],'XLim',[-1.253 1.253],'YLim',[-1.253 1.253],'XTick',[],'YTick',[]);
    ang=pi/2-(0:n-1)'*2*pi/n;xy=[cos(ang) sin(ang)];
    for k=1:links
        i=left(k);j=right(k);c=P(1,:);z=.94*((1-t)*xy(i,:)+t*xy(j,:));
        if ring,z=.9*((1-t).^2*xy(i,:)+t.^2*xy(j,:));c=P(i,:);end
        plot(a,z(:,1),z(:,2),'Color',tint(c,.68-.44*D(i,j)/mx),'LineWidth',.42+2.62*D(i,j)/mx);
    end
    for i=1:n
        if ring
            theta=rad2deg(ang(i));phi=linspace(theta-145/n,theta+145/n,40);
            patch(a,[cosd(phi) .897*fliplr(cosd(phi))],[sind(phi) .897*fliplr(sind(phi))],P(i,:),'EdgeColor','w','LineWidth',.92);
            centerLabel(a,1.119*xy(i,1),1.119*xy(i,2),h{i},9.3,'center',true);
        else
            plot(a,.94*xy(i,1),.94*xy(i,2),'o','MarkerFaceColor',tint(P(1,:),.94-.49*strength(i)/max(1e-9,max(strength))),'MarkerEdgeColor',tint(P(1,:),-.25),'MarkerSize',24,'LineWidth',1.15);
            centerLabel(a,.94*xy(i,1),.94*xy(i,2),h{i},8.75,'center',true);
        end
    end
    panelName(a,'Weighted connections');xlabel(a,sprintf('%d nodes   /   %d undirected links',n,links),'FontSize',10);
    if ring
        [~,idx]=sort(strength,'descend');xlim(b,[0 max(1e-8,max(strength))*1.32]);rowFrame(b,h(idx),n,false);
        for i=1:n
            j=idx(i);patch(b,[0 1 1 0]*strength(j),i+[-1 -1 1 1]*.2745,tint(P(j,:),.31),'EdgeColor',tint(P(j,:),-.115),'LineWidth',.8);
            centerLabel(b,strength(j)+.045*max(strength),i,sprintf('%.2f',strength(j)),9.4,'left');
        end
        panelName(b,'Node strength');xlabel(b,'Sum of incident weights','FontSize',10);
    else
        set(b,'XTick',1:n,'YTick',1:n,'XTickLabel',h,'YTickLabel',h,'XLim',[.5 n+.5],'YLim',[.5 n+.5],'YDir','reverse','TickLength',[0 0],'FontSize',8.75,'TickLabelInterpreter','none');
        for i=1:n
            for j=1:n
                v=D(i,j);col=tint(P(1,:),.965-.53*v/mx);
                rectangle(b,'Position',[j-.5 i-.5 1 1],'EdgeColor','w','FaceColor',col,'LineWidth',.85);
                if v>0,centerLabel(b,j,i,sprintf('%.2f',v),min(9.4,84/n));end
            end
        end
        panelName(b,'Adjacency weights');xlabel(b,'Empty cells = no link','FontSize',10);
    end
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

function panelName(ax,txt)
title(ax,txt,'FontSize',11,'FontWeight','bold','Interpreter','none');
end

function t=centerLabel(ax,x,y,txt,sz,ha,bold)
if nargin<5,sz=9.4;end
if nargin<6,ha='center';end
if nargin<7,bold=false;end
t=text(ax,x,y,txt,'Color','k','FontSize',sz,'VerticalAlignment','middle','HorizontalAlignment',ha,'Interpreter','none');
if bold,t.FontWeight='bold';end
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 7 个有序节点
        h={'N1','N2','N3','N4','N5','N6','N7'};
        xl='Node'; yl='Weight'; pal='spectrum';
        D=[
        0 0 0 0 0 0 0;
        0 0 0.88 0 0 0.75 0;
        0 0.88 0 0 0.78 0.58 0;
        0 0 0 0 0 0.53 0.91;
        0 0 0.78 0 0 0 0;
        0 0.75 0.58 0.53 0 0 0.61;
        0 0 0 0.91 0 0.61 0;
        ];
    case 2  % 9 个有序节点
        h={'N1','N2','N3','N4','N5','N6','N7','N8','N9'};
        xl='Node'; yl='Weight'; pal='tide';
        D=[
        0 0.89 0 0.75 0.88 0 0.69 0.81 0.53;
        0.89 0 0 0 0.73 0.7 0.98 0 0;
        0 0 0 0.86 0.88 0.89 0 0.8 0.84;
        0.75 0 0.86 0 0 0 0.67 0 0.53;
        0.88 0.73 0.88 0 0 0 0.59 0.93 0.55;
        0 0.7 0.89 0 0 0 0.59 0.98 0.73;
        0.69 0.98 0 0.67 0.59 0.59 0 0.96 0;
        0.81 0 0.8 0 0.93 0.98 0.96 0 0.53;
        0.53 0 0.84 0.53 0.55 0.73 0 0.53 0;
        ];
    case 3  % 11 个有序节点
        h={'N1','N2','N3','N4','N5','N6','N7','N8','N9','N10','N11'};
        xl='Node'; yl='Weight'; pal='duo';
        D=[
        0 0.96 0.85 0 0.97 0 0.85 0 0.52 0 0.79;
        0.96 0 0 0 0 0.93 0.62 0.7 0.64 0 0.77;
        0.85 0 0 0 0 0 0 0 0.77 0 0;
        0 0 0 0 0 0.81 0.77 0 0 0 0;
        0.97 0 0 0 0 0.67 0 0 0.88 0.92 0;
        0 0.93 0 0.81 0.67 0 0 0.62 0.55 0.6 0;
        0.85 0.62 0 0.77 0 0 0 0.55 0 0.63 0;
        0 0.7 0 0 0 0.62 0.55 0 0.59 0.95 0.81;
        0.52 0.64 0.77 0 0.88 0.55 0 0.59 0 0 0.91;
        0 0 0 0 0.92 0.6 0.63 0.95 0 0 0;
        0.79 0.77 0 0 0 0 0 0.81 0.91 0 0;
        ];
end
end
