function f = atlas_paired(scenario, palette, source, output, options)
% 配对轨迹与变化分布  /  Paired observations and changes    ·   paired
% 同一对象连线、两个边缘分布和配对变化
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_paired(2,'balance',[],'myplot.pdf');
% 例  f = atlas_paired(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  固定正偏移   /   fusion   ·   每行对应同一对象的前后测量。差值为后测减前测，配对重抽样按对象抽取。
%   02  比例偏差   /   bloom   ·   每行对应同一对象的前后测量。差值为后测减前测，配对重抽样按对象抽取。
%   03  负向偏移   /   coral   ·   每行对应同一对象的前后测量。差值为后测减前测，配对重抽样按对象抽取。
% 参考入口  https://github.com/ACCLAB/DABEST-python  ·  https://github.com/RainCloudPlots/RainCloudPlots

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
o.visible='on'; o.dpi=450; o.figsize=[881 446];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='paired'; s=scenario;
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
assert(size(D,2)==2,'Use matched observations in two columns.');
change=D(:,2)-D(:,1);n=size(D,1);
a.Position=[.092 .16 .455 .715];b=axes('Parent',f,'Position',[.66 .16 .311 .715]);hold(b,'on');
set(a,'XTick',[1 2],'XTickLabel',h,'TickLabelInterpreter','none','XLim',[.56 2.44],'YLim',spanPad(D,.086),'YGrid','on','GridColor',[.84 .88 .92]);
for i=1:n
    c=P(1+(change(i)<0),:);
    plot(a,[1 2],D(i,:),'LineWidth',1.13,'Color',tint(c,.6));
end
for j=1:2
    v=D(:,j);scatter(a,j*ones(n,1),v,23,'MarkerEdgeColor','w','MarkerFaceColor',P(j,:),'LineWidth',.63);
    hi=max(D(:));if hi==min(D(:)),hi=hi+1;end
    edges=linspace(min(D(:)),hi,10);cnt=histcounts(v,edges);sg=2*j-3;
    for k=1:numel(cnt)
        xv=j+.06*sg+[0 1 1 0]*cnt(k)/max(cnt)*.32*sg;
        yv=edges(k)+[.05 .05 .95 .95]*(edges(k+1)-edges(k));
        patch(a,xv,yv,tint(P(j,:),.53),'EdgeColor','none');
    end
end
plot(a,[1 2],mean(D,1),'-d','Color',[.08 .12 .17],'MarkerFaceColor',[.08 .12 .17],'LineWidth',2.25,'MarkerSize',6.35);
v=mean(change);
plot(b,[.53 1.94],[0 0],'--','Color',[.38 .42 .47],'LineWidth',1.15);
scatter(b,1+swarm(change,.27),change,33,P(1+(change<0),:),'filled','MarkerEdgeColor','w','LineWidth',.6);
q=sampleQuant(change,[.25 .5 .75]);plot(b,[1.58 1.58],q([1 3]),'Color',tint(P(1,:),.55),'LineWidth',12);
plot(b,[1.48 1.68],[q(2) q(2)],'k-','LineWidth',1.4);
plot(b,1.58,v,'d','MarkerFaceColor','w','MarkerEdgeColor','k','MarkerSize',6.5);
set(b,'XLim',[.53 1.94],'YLim',spanPad([change;0],.115),'XTick',[1 1.58],'XTickLabel',{sprintf('n = %d',n),'IQR'});
ylabel(a,yl);ylabel(b,['Change in ' yl],'FontSize',10);
panelName(a,'Paired observations and means');panelName(b,sprintf('Mean change   %+.3g',v));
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

function z=swarm(v,amp)
if nargin<2,amp=.18;end
[~,k]=sort(v);z=zeros(size(v));
z(k)=amp*(2*mod((0:numel(k)-1)*.61803398875+.5,1)-1);
end

function lim=spanPad(v,pad)
if nargin<2,pad=.08;end
lo=min(v(:));hi=max(v(:));d=hi-lo;
if d==0,d=max(.1,abs(lo)*.1);end
lim=[lo-pad*d hi+pad*d];
end

function panelName(ax,txt)
title(ax,txt,'FontSize',11,'FontWeight','bold','Interpreter','none');
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 固定正偏移
        h={'Before','After'};
        xl='Condition'; yl='Latency (ms)'; pal='fusion';
        D=[
        4.16747311 4.42025822;
        4.27678882 4.91287606;
        4.96872165 5.87309794;
        3.95914086 4.63488655;
        4.78992989 5.47380289;
        4.26662219 5.02086176;
        3.13005165 3.02389309;
        4.11329664 5.23613301;
        2.52180349 2.96613163;
        5.87734686 7.26781211;
        4.78636008 5.33438716;
        2.78023815 4.00739802;
        3.81283576 3.13698858;
        4.42436426 4.35643561;
        4.50157941 4.97618447;
        3.33365972 3.3869028;
        3.82037735 4.10712118;
        4.87433647 5.68411039;
        4.97679406 5.9659991;
        4.78968407 5.82807877;
        4.88711785 5.45018233;
        3.45026984 3.70021748;
        4.11826712 4.20808339;
        4.86021587 5.7094491;
        ];
    case 2  % 比例偏差
        h={'Before','After'};
        xl='Condition'; yl='Latency (ms)'; pal='bloom';
        D=[
        5.54075172 6.44692515;
        4.02757473 3.62162591;
        4.96474929 5.29067057;
        3.96519607 4.48410735;
        4.16064273 4.49972816;
        2.73084429 2.75919648;
        4.76869003 5.00845936;
        4.86232946 4.78461551;
        3.28144395 3.42745875;
        5.40167069 5.76437154;
        4.09101668 4.23924107;
        4.04841039 3.45085582;
        3.80829767 4.09402901;
        4.26355661 4.77724867;
        3.97746674 3.80250278;
        4.73830304 5.61693668;
        5.84469413 6.88239235;
        4.62879455 3.94496145;
        5.67649622 5.77382176;
        3.78784188 4.51242793;
        3.56474507 3.13425882;
        4.13301424 4.73075526;
        7.31702503 9.03147116;
        3.89729098 3.91427586;
        3.93266637 3.70289063;
        4.90494054 4.93272884;
        5.33694116 5.35937749;
        4.77196144 4.66023309;
        4.29432144 4.64574001;
        3.72321609 4.55253114;
        ];
    case 3  % 负向偏移
        h={'Before','After'};
        xl='Condition'; yl='Latency (ms)'; pal='coral';
        D=[
        4.5974423 4.36003274;
        3.41367308 3.29092231;
        4.85846375 4.82114496;
        5.68494991 4.67013106;
        4.79264487 4.53834752;
        5.01056087 4.76232596;
        4.71597236 3.95588791;
        4.44373092 3.69633061;
        4.66606864 3.96365076;
        5.21091657 4.70810374;
        5.08701108 4.57153122;
        3.85671279 3.51153669;
        3.59504958 2.85845616;
        3.74046224 3.86696977;
        4.33592638 3.2364327;
        4.95397444 4.0757771;
        4.45462808 3.98945823;
        4.15263265 4.47563417;
        4.23465665 3.78196656;
        4.95851829 4.38865921;
        5.06644859 4.52594416;
        5.84379695 5.29785069;
        5.17957014 4.70374039;
        5.20272485 4.47162497;
        3.40197752 2.51453595;
        4.28201667 4.25923256;
        4.9885825 4.85140784;
        5.06142423 4.52075084;
        4.85731354 3.68439286;
        4.84067674 4.00553734;
        5.33097245 4.84986342;
        5.2815912 4.49665578;
        3.44793001 2.55937648;
        3.69057073 3.81135113;
        4.88564779 4.47570392;
        4.84641812 4.02250753;
        4.42061287 3.97505864;
        5.33077991 4.45587302;
        ];
end
end
