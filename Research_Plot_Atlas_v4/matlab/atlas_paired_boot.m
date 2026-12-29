function f = atlas_paired_boot(scenario, palette, source, output, options)
% 配对差值估计图  /  Paired estimation plot    ·   paired_boot
% 保留配对连线，用自助法展示均值差和百分位区间
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_paired_boot(2,'balance',[],'myplot.pdf');
% 例  f = atlas_paired_boot(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  固定正偏移   /   tide   ·   每行对应同一对象的前后测量。差值为后测减前测，配对重抽样按对象抽取。
%   02  比例偏差   /   spectrum   ·   每行对应同一对象的前后测量。差值为后测减前测，配对重抽样按对象抽取。
%   03  负向偏移   /   prism   ·   每行对应同一对象的前后测量。差值为后测减前测，配对重抽样按对象抽取。
% 参考入口  https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html  ·  https://docs.scipy.org/doc/scipy/reference/stats.html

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
key='paired_boot'; s=scenario;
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
delta=D(:,2)-D(:,1);
if ~strcmp(key,'paired')
    aa=panels(f,1,2);a=aa(1);b=aa(2);cap='a)  Matched observations';
else
    cap=sprintf('Mean change   /   %+.2f ms',mean(delta));
end
pairedLines(a,D,P,ink);labelAxes(a,'',yl,cap);
if strcmp(key,'paired_slope')
    [z,ix]=sort(delta);v=bar(b,z,.8,'FaceColor','flat','EdgeColor','none');v.CData=P(1+(z<0),:);
    yline(b,0,'Color',ink);pick=1:max(1,floor(numel(ix)/6)):numel(ix);
    xticks(b,pick);xticklabels(b,string(ix(pick)));labelAxes(b,'Subject ID (sorted)','After - before (ms)','b)  Individual change');
elseif strcmp(key,'paired_boot')
    n=numel(delta);boot=mean(delta(randi(n,3000,n)),2);q=sampleQuant(boot,[.025 .975]);
    histSeries(b,boot,34,P(1,:),true,.66);vspan(b,q(1),q(2),P(2,:),.12);
    xline(b,mean(delta),'Color',P(2,:),'LineWidth',2);
    xline(b,q,'--','Color',P(2,:),'LineWidth',1.3);
    labelAxes(b,'Mean paired change (ms)','Density',sprintf('b)  95%% CI   [%.2f, %.2f]',q(1),q(2)));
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

function hp=vspan(ax,lo,hi,c,q)
if nargin<5,q=.12;end
lim=ylim(ax);ylim(ax,lim);
hp=patch(ax,[lo hi hi lo],lim([1 1 2 2]),c,'FaceAlpha',q,'EdgeColor','none','HandleVisibility','off');
uistack(hp,'bottom');
end

function pairedLines(ax,D,P,ink)
plot(ax,[1 2],D','Color',[.76 .8 .83],'LineWidth',.95);
for j=1:2
    scatter(ax,repmat(j,size(D,1),1),D(:,j),33,P(j,:),'filled','MarkerEdgeColor','w','MarkerFaceAlpha',.78);
end
plot(ax,[1 2],mean(D,1),'d-','Color',ink,'LineWidth',2.3,'MarkerFaceColor',ink,'MarkerSize',7);
xticks(ax,[1 2]);xticklabels(ax,{'Before','After'});xlim(ax,[.67 2.33]);ax.XGrid='off';
end

function b=histSeries(ax,y,bins,c,density,opacity,horizontal)
if nargin<5,density=false;end
if nargin<6,opacity=.78;end
if nargin<7,horizontal=false;end
if isscalar(bins),bins=linspace(min(y),max(y)+eps(max(y)),bins+1);end
counts=histcounts(y,bins);q=(bins(1:end-1)+bins(2:end))/2;
if density,counts=counts./(sum(counts)*diff(bins));end
if horizontal,b=barh(ax,q,counts,1);else,b=bar(ax,q,counts,1);end
set(b,'FaceColor',c,'FaceAlpha',opacity,'EdgeColor','w','LineWidth',.65);
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 固定正偏移
        h={'Before','After'};
        xl='Condition'; yl='Latency (ms)'; pal='tide';
        D=[
        5.53860507 6.20853589;
        4.94761032 5.67956036;
        3.31950763 3.60244671;
        4.26696958 5.09019573;
        5.36393091 5.9475678;
        5.85333272 6.27917195;
        4.09450611 4.54334928;
        4.98205156 5.36377678;
        5.89042102 6.44879912;
        3.9842425 4.40237999;
        3.91359068 4.67312421;
        4.49965612 5.48146809;
        5.08335633 5.76825578;
        3.67080569 4.01684028;
        6.03830811 6.6465475;
        4.18566083 3.97141061;
        4.46043747 5.02223123;
        4.04799105 4.53171902;
        4.62110803 5.46069513;
        4.98360703 5.82877575;
        3.8560843 4.44860811;
        3.02719344 3.28386296;
        3.44292622 3.74719806;
        3.37264387 3.55948809;
        ];
    case 2  % 比例偏差
        h={'Before','After'};
        xl='Condition'; yl='Latency (ms)'; pal='spectrum';
        D=[
        4.96884842 4.44052832;
        4.77587402 5.70793186;
        3.69991302 3.98664878;
        4.3994856 4.13902517;
        3.38648076 2.20717404;
        4.39628967 3.4340951;
        4.1842041 4.24637808;
        5.06990457 4.76802871;
        4.66256535 4.37591224;
        3.093157 2.51786621;
        6.05196168 5.98746102;
        4.01496347 3.87898431;
        3.42553631 2.72506548;
        5.76357984 7.35911226;
        5.0509298 4.88941157;
        5.56173993 6.24356135;
        4.2502901 4.09244845;
        5.52443699 6.34135;
        4.36745664 4.76959491;
        3.23838938 3.17117962;
        4.32304101 4.65278149;
        5.12681868 5.60797561;
        1.66978113 1.18439545;
        3.63913164 3.92822342;
        4.25157134 4.8873404;
        5.15847457 5.02576806;
        3.68066131 4.20351109;
        4.6098473 5.08662408;
        5.22048228 5.30910863;
        3.15044521 3.25113964;
        ];
    case 3  % 负向偏移
        h={'Before','After'};
        xl='Condition'; yl='Latency (ms)'; pal='prism';
        D=[
        4.61348421 4.2328393;
        3.78175172 3.53986041;
        4.36648933 3.85394592;
        2.87250903 2.31196797;
        3.55569654 3.2044432;
        3.74336834 3.96229754;
        4.71375604 4.08316046;
        5.10649354 3.74863813;
        5.02412634 4.49351678;
        5.13130919 4.97408744;
        3.11146955 2.91055902;
        4.59354359 3.75072632;
        4.56370421 3.72509109;
        3.26172144 3.35322117;
        2.89003002 2.26533794;
        4.58636675 3.40301611;
        6.2712927 5.78791027;
        3.07958803 3.30413743;
        3.44159136 2.91620461;
        5.32924599 4.62075482;
        4.7384732 4.84103507;
        5.06962598 4.76969436;
        4.76767071 4.14014939;
        4.10656409 3.6746807;
        4.11368857 3.90680027;
        3.44058926 3.06487504;
        3.10565297 3.01272767;
        2.51002238 2.7955618;
        3.18195578 3.10775725;
        4.25664608 3.55335074;
        5.46596277 4.94303097;
        4.50373719 4.33639722;
        4.05265497 3.92606667;
        4.79490955 4.48186557;
        1.99193336 1.67472553;
        4.21045454 4.17545396;
        3.22586759 3.07601506;
        4.36067603 4.48922353;
        ];
end
end
