function f = atlas_robustness_board(scenario, palette, source, output, options)
% 噪声鲁棒性与相对退化  /  Robustness profiles    ·   robustness_board
% 跨噪声等级比较多个模型得分与相对基线的下降
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_robustness_board(2,'balance',[],'myplot.pdf');
% 例  f = atlas_robustness_board(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  线性退化   /   mineral   ·   首列是噪声强度，首行给出无噪声基准，后续各列为模型得分。
%   02  高噪声突降   /   thermal   ·   首列是噪声强度，首行给出无噪声基准，后续各列为模型得分。
%   03  低噪声敏感   /   fusion   ·   首列是噪声强度，首行给出无噪声基准，后续各列为模型得分。
% 参考入口  https://www.mathworks.com/help/matlab/ref/tiledlayout.html  ·  https://matplotlib.org/stable/gallery/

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
o.visible='on'; o.dpi=450; o.figsize=[837 579];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='robustness_board'; s=scenario;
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
x=D(:,1);Y=D(:,2:end);
if strcmp(key,'cv_folds')
    plot(a,1:size(Y,2),Y','o-','Color',tint(grey,.46),'LineWidth',1.03,'MarkerSize',4.3);
    L=drawLine(a,1:size(Y,2),mean(Y,1),1,'Fold mean',true,'LineWidth',2.6,'MarkerSize',7);
    tickText(a,h(2:end));topLegend(a,L,{'Fold mean'});labelAxes(a,xl,yl);
elseif strcmp(key,'learning')
    band(a,x,Y(:,2)-Y(:,3),Y(:,2)+Y(:,3),P(2,:),.19);
    for i=1:2,L(i)=drawLine(a,x,Y(:,i),i,'',true);end
    labelAxes(a,xl,yl);topLegend(a,L,{'Training','Validation ± SD'});
elseif strcmp(key,'robustness_board')
    aa=panels(f,1,2);a=aa(1);b=aa(2);
    L=lineSet(a,x,Y,h,true,false);lineSet(b,x,100*(1-Y./Y(1,:)),h,true,false);
    labelAxes(a,xl,yl,'a)  Scores');labelAxes(b,xl,'Relative drop (%)','b)  Noise sensitivity');
    lg=topLegend(a,L,h(2:end));lg.Layout.Tile='north';
else
    if strcmp(key,'learn_board')
        aa=panels(f,3,1);a=aa(1);b=aa(2);c=aa(3);a.XTickLabel=[];b.XTickLabel=[];
    else,xlabel(a,xl);end
    L=gobjects(1,3);
    for i=1:2,L(i)=drawLine(a,x,Y(:,i),i,'',false,'LineWidth',1.55);end
    [~,j]=min(Y(:,2));scatter(a,x(j),Y(j,2),118,P(2,:),'p','filled','MarkerEdgeColor','w');
    L(3)=xline(a,x(j),':','Color',ink,'LineWidth',.95);
    topLegend(a,L,{'Train','Validation',sprintf('Minimum at %g',x(j))});ylabel(a,yl);
    if strcmp(key,'learn_board')
        for i=1:2,drawLine(b,x,Y(:,i+2),i,'',false,'LineWidth',1.55);end
        gap=Y(:,3)-Y(:,4);band(c,x,zeros(size(gap)),gap,P(3,:),.22);drawLine(c,x,gap,3,'',false,'LineStyle','-','LineWidth',1.4);
        for ax=[b c],xline(ax,x(j),':','Color',ink,'LineWidth',.98);end
        labelAxes(b,'','Accuracy');labelAxes(c,xl,'Train - val.');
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
    function handles0=lineSet(ax0,x0,Y0,h0,marks0,show0)
        if nargin<5,marks0=true;end
        if nargin<6,show0=true;end
        n0=size(Y0,2); handles0=gobjects(n0,1);
        for jj0=1:n0
            handles0(jj0)=drawLine(ax0,x0,Y0(:,jj0),jj0,h0{jj0+1},marks0);
        end
        xlim(ax0,[x0(1) x0(end)]);
        if show0
            nc0=6;if n0>=7,nc0=4;end
            topLegend(ax0,handles0,h0(2:end),nc0);
        end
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
function hp=band(ax,x,lo,hi,c,alpha)
if nargin<6, alpha=.2; end
x=x(:);lo=lo(:);hi=hi(:);keep=isfinite(x+lo+hi);
x=x(keep);lo=lo(keep);hi=hi(keep);
hp=patch(ax,[x;flipud(x)],[lo;flipud(hi)],c,'FaceAlpha',alpha,'EdgeColor','none','HandleVisibility','off');
end

function tickText(ax,lab,onY)
if nargin<3,onY=false;end
if onY,yticks(ax,1:numel(lab));yticklabels(ax,lab);
else,xticks(ax,1:numel(lab));xticklabels(ax,lab);end
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 线性退化
        h={'Noise','LDA','SVM','RF','MLP'};
        xl='Noise level'; yl='Score'; pal='mineral';
        D=[
        0 0.938971499 0.945869068 0.954001128 0.979710312;
        0.25 0.863769352 0.896542714 0.898531267 0.94293919;
        0.5 0.774875983 0.824126885 0.859023565 0.907586484;
        0.75 0.708677332 0.777431332 0.816521187 0.865637333;
        1 0.620543822 0.73474046 0.773743757 0.841778136;
        ];
    case 2  % 高噪声突降
        h={'Noise','LDA','SVM','RF','MLP'};
        xl='Noise level'; yl='Score'; pal='thermal';
        D=[
        0 0.937683713 0.935114373 0.95315991 0.961198914;
        0.142857143 0.930572137 0.943305765 0.958860835 0.987709664;
        0.285714286 0.924832024 0.945582669 0.941265063 0.9649179;
        0.428571429 0.887230473 0.901945805 0.934505648 0.940292883;
        0.571428571 0.831891911 0.881892619 0.900362149 0.930128968;
        0.714285714 0.78276446 0.835303728 0.86349635 0.902874948;
        0.857142857 0.717434585 0.789770048 0.808682077 0.875839368;
        1 0.62958801 0.718114839 0.767259337 0.821613179;
        ];
    case 3  % 低噪声敏感
        h={'Noise','LDA','SVM','RF','MLP'};
        xl='Noise level'; yl='Score'; pal='fusion';
        D=[
        0 0.931464126 0.953573926 0.961937494 0.984336933;
        0.111111111 0.867657787 0.888404954 0.908799951 0.958015439;
        0.222222222 0.825995774 0.861934746 0.890808639 0.913671592;
        0.333333333 0.777120535 0.835531317 0.872621366 0.917033614;
        0.444444444 0.749279717 0.818377055 0.84168594 0.896833034;
        0.555555556 0.742652414 0.801606829 0.837670284 0.874236208;
        0.666666667 0.717787757 0.779661879 0.821398113 0.872712207;
        0.777777778 0.673599302 0.762489298 0.783107936 0.853028233;
        0.888888889 0.650474413 0.743595559 0.774985725 0.840087542;
        1 0.626078066 0.739431924 0.766064426 0.842907452;
        ];
end
end
