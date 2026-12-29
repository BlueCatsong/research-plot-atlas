function f = atlas_dendrogram(scenario, palette, source, output, options)
% 树状聚类图  /  Dendrogram    ·   dendrogram
% 层次聚类结构
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_dendrogram(2,'balance',[],'myplot.pdf');
% 例  f = atlas_dendrogram(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  弱分群   /   prism   ·   十二个样本各有四项特征，使用欧氏距离和平均链接聚类。
%   02  中等分群   /   ember   ·   十二个样本各有四项特征，使用欧氏距离和平均链接聚类。
%   03  明显分群   /   mineral   ·   十二个样本各有四项特征，使用欧氏距离和平均链接聚类。
% 参考入口  https://seaborn.pydata.org/examples/  ·  https://github.com/slandarer/matlab-special-heatmap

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
key='dendrogram'; s=scenario;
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
if strcmp(key,'dendrogram')
    [T,order]=treeOrder(D);plotTree(a,T,order,P(1,:));tickText(a,compose('S%d',order));
    a.XGrid='off';labelAxes(a,xl,yl);
elseif ismember(key,{'calendar_heatmap','matrix_heatmap','matrix_tracks','hyperparam'})
    if strcmp(key,'calendar_heatmap')
        displayHeat(a,D',cm,'Count');tickText(a,h,true);xticks(a,1:size(D,1));
    elseif strcmp(key,'hyperparam')
        displayHeat(a,D(:,2:end),cm,'Validation',[.68 .96],'%.2f');
        tickText(a,h(2:end));tickText(a,string(D(:,1)),true);
    else
        track=strcmp(key,'matrix_tracks');
        if track
            a.Position=[.113 .148 .637 .58];
            top=axes('Parent',f,'Position',[.113 .749 .637 .142]);hold(top,'on');
            side=axes('Parent',f,'Position',[.763 .148 .16 .58]);hold(side,'on');
            bar(top,1:size(D,2),sum(D,1),.77,'FaceColor',P(1,:),'EdgeColor','none');xlim(top,[.5 size(D,2)+.5]);
            barh(side,1:size(D,1),sum(D,2),.77,'FaceColor',P(2,:),'EdgeColor','none');ylim(side,[.5 size(D,1)+.5]);
            side.YDir='reverse';top.XTickLabel=[];side.YTickLabel=[];grid(top,'off');grid(side,'off');
            title(top,'Column sums');title(side,'Row sums');
        end
        displayHeat(a,D,cm,'Count',[],'%.0f',~track);tickText(a,h);tickText(a,compose('C%d',1:size(D,1)),true);
    end
    labelAxes(a,xl,yl);
else
    F=D;labs=h;
    if strcmp(key,'feature_corr'),F=D(:,2:7);labs=h(2:7);end
    M=corrcoef(F);m=size(M,1);lab='Pearson r';
    if strcmp(key,'partial_corr')
        Q=pinv(M);M=-Q./sqrt(diag(Q)*diag(Q)');M(1:m+1:end)=1;lab='Partial r';
    end
    if strcmp(key,'triangular_heatmap'),M(triu(true(m),1))=NaN;end
    if strcmp(key,'bubble_corr')
        [ii,jj]=find(tril(true(m)));idx=sub2ind(size(M),ii,jj);
        scatter(a,jj,ii,44+1110*abs(M(idx)),M(idx),'filled','MarkerEdgeColor',grey,'LineWidth',.45);
        colormap(a,div);clim(a,[-1 1]);cb=colorbar(a);cb.Label.String='Pearson r';
        for it=1:numel(idx)
            v=M(idx(it));if abs(v)<=.54,continue;end
            clr=ink;rgb=div(max(1,min(256,round((v+1)*127.5)+1)),:);
            if rgb*[.299;.587;.114]<.56,clr=[1 1 1];end
            text(a,jj(it),ii(it),sprintf('%.1f',v),'Color',clr,'FontSize',9,'HorizontalAlignment','center');
        end
        xlim(a,[.5 m+.5]);ylim(a,[.5 m+.5]);axis(a,'square');a.YDir='reverse';grid(a,'off');
    else
        clustered=strcmp(key,'clustermap');
        if clustered
            [T,order]=treeOrder(F');M=M(order,order);labs=labs(order);
            a.Position=[.25 .185 .545 .574];a.YAxisLocation='right';
            top=axes('Parent',f,'Position',[.25 .771 .545 .159]);hold(top,'on');
            left=axes('Parent',f,'Position',[.09 .185 .152 .574]);hold(left,'on');
            plotTree(top,T,order,P(1,:));plotTree(left,T,order,P(1,:),true);axis(top,'off');axis(left,'off');
        end
        displayHeat(a,M,div,lab,[-1 1],'%.2f',~clustered);
    end
    tickText(a,labs);tickText(a,labs,true);xtickangle(a,24);a.TickLength=[0 0];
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

function tickText(ax,lab,onY)
if nargin<3,onY=false;end
if onY,yticks(ax,1:numel(lab));yticklabels(ax,lab);
else,xticks(ax,1:numel(lab));xticklabels(ax,lab);end
end

function [T,order]=treeOrder(X)
% 平均链接凝聚层次聚类。避免依赖 Statistics Toolbox。
n=size(X,1);groups=num2cell(1:n);ids=1:n;T=zeros(n-1,3);dist=zeros(n,n);
for i=1:n,dist(i,:)=sqrt(sum((X-X(i,:)).^2,2))';end
for k=1:n-1
    best=Inf;
    for i=1:numel(groups)-1
        for j=i+1:numel(groups)
            d=mean(dist(groups{i},groups{j}),'all');
            if d<best,best=d;u=i;v=j;end
        end
    end
    T(k,:)=[ids(u) ids(v) best];
    newGroup=[groups{u} groups{v}];groups([u v])=[];ids([u v])=[];
    groups{end+1}=newGroup;ids(end+1)=n+k;
end
order=groups{1};
end

function plotTree(ax,T,order,c,side)
if nargin<5,side=false;end
n=numel(order);pos=zeros(1,2*n);pos(order)=1:n;level=zeros(1,2*n);
for j=1:size(T,1)
    left=T(j,1);right=T(j,2);d=T(j,3);
    u=pos([left left right right]);z=[level(left) d d level(right)];
    if side,plot(ax,z,u,'Color',c,'LineWidth',1.55);else,plot(ax,u,z,'Color',c,'LineWidth',1.55);end
    pos(n+j)=mean(pos([left right]));level(n+j)=d;
end
if side
    ylim(ax,[.5 n+.5]);xlim(ax,[0 max(level)*1.05]);ax.YDir='reverse';ax.XDir='reverse';
else
    xlim(ax,[.5 n+.5]);ylim(ax,[0 max(level)*1.07]);
end
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 弱分群
        h={'A','B','C','D'};
        xl='Sample'; yl='Linkage distance'; pal='prism';
        D=[
        -0.276267667 0.784016475 0.0750735487 0.409077192;
        -1.62730924 1.27235011 -1.52611122 -0.335935465;
        1.77643386 0.579540476 -0.839120753 1.20814141;
        0.032971503 0.0534224766 -0.663181773 -0.47939629;
        1.24580481 -1.23793511 -1.21570944 1.55521691;
        2.51518663 -0.162910554 1.0648767 0.217933346;
        1.53877061 -0.638268482 1.23357961 1.71506369;
        2.17535031 0.732911159 0.488772201 0.189989203;
        1.90600534 -0.550109135 1.12299771 1.19020012;
        -1.33183552 -1.51362501 -0.248400952 0.956221678;
        0.251723941 -1.78583257 -0.0163416132 1.11973122;
        1.22818085 -0.189444073 1.10325812 0.664030252;
        ];
    case 2  % 中等分群
        h={'A','B','C','D'};
        xl='Sample'; yl='Linkage distance'; pal='ember';
        D=[
        -3.18112282 0.493904758 -0.443859782 0.534534867;
        -2.27113621 2.06089568 -0.668172837 -0.576192382;
        -0.875945637 -0.760448358 -0.12832616 0.20360606;
        -0.561938186 1.04976154 -2.91080145 -1.61636124;
        3.14875091 0.0220277872 -0.30264347 1.37384481;
        0.424371123 -1.31246196 1.70750969 1.48726947;
        0.980475929 -0.768831988 0.336738493 1.99817502;
        3.06076138 0.85778367 0.687525714 0.443442865;
        -0.299921647 -1.68141886 2.80906358 1.51033995;
        0.397634758 -0.54764166 2.0276327 1.90706171;
        0.551301933 -2.81563921 1.92318127 0.899551862;
        -0.247068822 0.146795893 0.151594745 1.4870036;
        ];
    case 3  % 明显分群
        h={'A','B','C','D'};
        xl='Sample'; yl='Linkage distance'; pal='mineral';
        D=[
        -3.30444293 1.27046156 -0.903243137 0.0784570686;
        -0.96093769 2.6972106 -1.31244698 0.618977948;
        -1.58394126 1.86515895 -1.29253302 1.56163561;
        -2.168374 1.85481513 -2.34322264 1.13380476;
        2.43433482 1.14611415 2.56048212 3.76128753;
        1.34522933 -0.852907032 1.05367822 2.00036465;
        3.06293551 0.996935592 0.835192963 2.71892023;
        0.458998217 0.457962167 0.463903154 4.34497335;
        -0.926556726 -2.01562308 1.03092557 2.4808611;
        0.760441498 -4.11069408 0.595879371 3.01258562;
        1.46384891 -1.03210141 1.20120886 2.78056824;
        0.919054732 -0.976996461 2.08472901 0.268109126;
        ];
end
end
