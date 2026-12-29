function f = atlas_event_raster(scenario, palette, source, output, options)
% 事件栅格与边际频数  /  Event raster and counts    ·   event_raster
% 时间直方图和各试次计数对应到单个事件
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_event_raster(2,'balance',[],'myplot.pdf');
% 例  f = atlas_event_raster(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  6 次试验   /   balance   ·   每行一个事件，首列为试次编号，次列为发生时间。
%   02  9 次试验   /   tide   ·   每行一个事件，首列为试次编号，次列为发生时间。
%   03  12 次试验   /   duo   ·   每行一个事件，首列为试次编号，次列为发生时间。
% 参考入口  https://matplotlib.org/stable/gallery/lines_bars_and_markers/eventplot_demo.html  ·  https://github.com/thomasp85/patchwork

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
o.visible='on'; o.dpi=450; o.figsize=[871 505];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='event_raster'; s=scenario;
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
G=unique(D(:,1));n=numel(G);x=D(:,2);bound=spanPad(x,.035);
a.Position=[.088 .146 .622 .516];b=axes('Parent',f,'Position',[.746 .146 .219 .516]);hold(b,'on');
c=axes('Parent',f,'Position',[.088 .708 .622 .214]);hold(c,'on');
xlim(a,bound);rowFrame(a,cellstr(compose('%g',G)),n);
tot=arrayfun(@(g)sum(D(:,1)==g),G);xlim(b,[0 1.33*max(tot)]);rowFrame(b,{},n);
for i=1:n
    z=x(D(:,1)==G(i));rgb=P(mod(i-1,4)+1,:);
    plot(a,[z z]',repmat(i+[-.295;.295],1,numel(z)),'Color',rgb,'LineWidth',1.48);
    patch(b,[0 1 1 0]*numel(z),i+[-1 -1 1 1]*.265,tint(rgb,.23),'EdgeColor',rgb,'LineWidth',.8);
    centerLabel(b,numel(z)+.053*max(tot),i,sprintf('%d',numel(z)),9.25,'left');
end
histogram(c,x,linspace(bound(1),bound(2),19),'FaceColor',tint(P(1,:),.35),'FaceAlpha',1,'EdgeColor','w','LineWidth',.8);
xlim(c,bound);xticks(c,[]);ylabel(c,'Count','FontSize',9.6);
labelAxes(a,xl,yl);xlabel(b,'Count per trial','FontSize',10);
text(b,.5,1.218,sprintf('%d events',numel(x)),'Units','normalized','HorizontalAlignment','center','VerticalAlignment','middle','FontWeight','bold','FontSize',12.1);
text(b,.5,1.107,sprintf('%.1f per trial',mean(tot)),'Units','normalized','HorizontalAlignment','center','VerticalAlignment','middle','FontSize',10.2);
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

function lim=spanPad(v,pad)
if nargin<2,pad=.08;end
lo=min(v(:));hi=max(v(:));d=hi-lo;
if d==0,d=max(.1,abs(lo)*.1);end
lim=[lo-pad*d hi+pad*d];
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
    case 1  % 6 次试验
        h={'Trial','Time'};
        xl='Time (s)'; yl='Trial'; pal='balance';
        D=[
        1 1.16780464;
        1 1.53422121;
        1 2.06546656;
        1 4.37796389;
        1 6.74472796;
        1 7.0746985;
        1 8.92850749;
        2 0.994717207;
        2 1.29653226;
        2 3.36332849;
        2 3.50145602;
        2 4.02474534;
        2 5.87097739;
        2 6.12136522;
        2 7.27402037;
        3 1.53892006;
        3 1.79816802;
        3 3.06495759;
        3 3.30876352;
        3 4.72187009;
        3 6.06504031;
        3 8.09360088;
        3 9.24633494;
        3 9.68698024;
        4 0.622384416;
        4 2.4356675;
        4 3.60792896;
        4 3.61550638;
        4 4.43815228;
        4 5.39912702;
        4 6.32477125;
        4 8.02537081;
        4 8.62059704;
        4 9.29942619;
        5 0.619131178;
        5 1.5639833;
        5 2.20442682;
        5 2.58039213;
        5 3.58852704;
        5 3.70263795;
        5 6.00209448;
        5 7.33330575;
        5 8.03749522;
        5 8.55047796;
        5 8.86461741;
        6 1.24309856;
        6 1.64640416;
        6 3.76446129;
        6 6.71618349;
        6 7.03680813;
        6 8.24307735;
        6 9.80790818;
        ];
    case 2  % 9 次试验
        h={'Trial','Time'};
        xl='Time (s)'; yl='Trial'; pal='tide';
        D=[
        1 0.424385988;
        1 0.554764785;
        1 1.4329413;
        1 6.2607092;
        1 6.83515162;
        1 6.98897052;
        1 8.10363594;
        2 0.381428207;
        2 2.6921759;
        2 3.51439622;
        2 4.62719663;
        2 5.36949166;
        2 5.82685657;
        2 6.43826271;
        2 6.45668292;
        3 0.0223739691;
        3 0.57808995;
        3 1.2880274;
        3 1.64082678;
        3 1.64504385;
        3 5.0029746;
        3 5.32237212;
        3 6.61004416;
        3 6.8814047;
        4 0.914825276;
        4 1.12828724;
        4 1.46240352;
        4 1.4872688;
        4 2.17361292;
        4 4.94851731;
        4 6.15437027;
        4 6.83259021;
        4 9.28016182;
        4 9.31257697;
        5 0.762075884;
        5 1.45491222;
        5 1.71004727;
        5 2.62162761;
        5 4.6923844;
        5 5.31803194;
        5 6.36973841;
        5 6.54644846;
        5 8.30960753;
        5 8.55257195;
        5 9.80716364;
        6 1.28516551;
        6 1.36620137;
        6 2.37361032;
        6 4.74371528;
        6 5.181974;
        6 8.53145293;
        6 9.63738271;
        7 3.28626852;
        7 3.36012602;
        7 3.86263587;
        7 6.40809218;
        7 7.01116086;
        7 7.18282239;
        7 7.41806135;
        7 7.89812209;
        8 1.94177575;
        8 4.264318;
        8 4.38678916;
        8 5.97897466;
        8 6.58080643;
        8 6.75214048;
        8 7.43287286;
        8 8.24388027;
        8 8.54072975;
        9 0.419578236;
        9 0.866779586;
        9 1.43547164;
        9 1.45391573;
        9 1.86380996;
        9 2.95651798;
        9 3.29056649;
        9 5.89118565;
        9 6.66003331;
        9 7.94989386;
        ];
    case 3  % 12 次试验
        h={'Trial','Time'};
        xl='Time (s)'; yl='Trial'; pal='duo';
        D=[
        1 0.645177563;
        1 1.12144011;
        1 1.75056031;
        1 4.9081067;
        1 6.86661591;
        1 7.3550815;
        1 9.84232026;
        2 0.512301237;
        2 1.48278711;
        2 2.39863229;
        2 2.63487049;
        2 5.68645967;
        2 8.36296555;
        2 9.13559191;
        2 9.73432178;
        3 1.20415327;
        3 1.78492261;
        3 4.49740035;
        3 5.17688253;
        3 5.2354998;
        3 5.59282407;
        3 6.48501226;
        3 6.70913282;
        3 8.70055218;
        4 0.56048244;
        4 2.39246612;
        4 3.51251702;
        4 5.85618482;
        4 6.0118231;
        4 6.35695441;
        4 7.12651985;
        4 7.62672011;
        4 7.74478196;
        4 8.091347;
        5 1.3138253;
        5 1.48787165;
        5 4.22042635;
        5 4.47558053;
        5 4.92077606;
        5 5.90443081;
        5 6.24755063;
        5 6.62848117;
        5 7.67329788;
        5 8.50970531;
        5 9.46347833;
        6 4.48664853;
        6 4.99324227;
        6 5.24158114;
        6 5.98438004;
        6 5.98700177;
        6 7.89030154;
        6 9.48656004;
        7 0.288964274;
        7 0.39252653;
        7 3.48260898;
        7 4.13719161;
        7 5.00492695;
        7 8.30561758;
        7 8.3996792;
        7 9.58113262;
        8 0.689556012;
        8 1.56525121;
        8 1.80711089;
        8 4.28255157;
        8 5.04411912;
        8 6.43714356;
        8 6.956887;
        8 8.39239011;
        8 9.04733361;
        9 0.595404649;
        9 1.64181162;
        9 1.70288644;
        9 2.16436961;
        9 4.46170737;
        9 4.60756278;
        9 5.48597697;
        9 6.20575324;
        9 6.27038379;
        9 9.3767422;
        10 0.293073727;
        10 0.667334386;
        10 1.72205407;
        10 2.49378508;
        10 3.11291509;
        10 3.24769507;
        10 4.94294544;
        10 6.39664665;
        10 6.39731531;
        10 6.7197459;
        10 8.62618656;
        11 0.21114379;
        11 5.544816;
        11 6.29752973;
        11 7.77094205;
        11 8.13460609;
        11 8.54807853;
        11 9.21478387;
        12 1.26268606;
        12 2.19808036;
        12 2.47017884;
        12 5.57449014;
        12 6.4117286;
        12 6.82217866;
        12 8.71506789;
        12 9.36598272;
        ];
end
end
