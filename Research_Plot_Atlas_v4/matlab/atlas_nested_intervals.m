function f = atlas_nested_intervals(scenario, palette, source, output, options)
% 多层区间与观测分布  /  Nested intervals with trials    ·   nested_intervals
% 原始点、中位数、中央 50% 与 90% 经验区间
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_nested_intervals(2,'balance',[],'myplot.pdf');
% 例  f = atlas_nested_intervals(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   bloom   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
% 参考入口  https://github.com/mjskay/ggdist  ·  https://github.com/LSYS/forestplot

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
o.visible='on'; o.dpi=450; o.figsize=[950 431];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='nested_intervals'; s=scenario;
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
n=numel(h);b=rowPair(f,a,n,.074,.541,.047);xlim(a,spanPad(D));rowFrame(a,h,n);
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n);
for i=1:n
    z=D(:,i);q=sampleQuant(z,[.05 .25 .5 .75 .95]);c=P(i,:);
    plot(a,q([1 5]),[i i]-.107,'LineWidth',2,'Color',tint(c,.25));
    plot(a,q([2 4]),[i i]-.107,'LineWidth',8.25,'Color',c);
    plot(a,q(3),i-.107,'o','MarkerFaceColor','w','MarkerEdgeColor',tint(c,-.25),'MarkerSize',6.7,'LineWidth',1.46);
    scatter(a,z,i+.204+swarm(z,.104),10,'MarkerFaceColor',tint(c,.55),'MarkerEdgeColor',tint(c,-.03),'LineWidth',.48);
    for j=1:5,centerLabel(b,.1+.2*(j-1),i,sprintf('%.2f',q(j)),9.38,'center',j==3);end
end
for v=[.2 .4 .6 .8],plot(b,[v v],[.5 n+.5],'Color',[201 209 220]/255,'LineWidth',.59);end
panelName(a,'Median and central 50% and 90% intervals');panelName(b,'P5       P25       P50       P75       P95');xlabel(a,yl);xlabel(b,'Sample percentiles');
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

function b=rowPair(f,a,n,left,width,space)
if nargin<4,left=.115;end
if nargin<5,width=.535;end
if nargin<6,space=.043;end
base=.148;tp=.885;
if n<=5
    base=.189;tp=.85;
    ff=.78;if n<4,ff=.69;end
    f.Position(4)=round(f.Position(4)*ff);
end
a.Position=[left base width tp-base];cut=left+width+space;
b=axes('Parent',f,'Position',[cut base .968-cut tp-base]);hold(b,'on');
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
    case 1  % 近正态组
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='thermal';
        D=[
        4.2100854 4.1366554 5.57076711 5.27581603;
        4.35314959 4.83765644 4.87212054 6.00985191;
        3.85263817 4.1045536 4.45979732 5.64296522;
        4.57548521 4.44660255 5.65912686 4.85013757;
        2.99683644 4.30333232 3.8687753 5.81136388;
        4.32365125 3.89789197 3.88115711 5.63571583;
        3.94472788 4.88262727 3.63577253 5.65281118;
        3.26072867 4.77512903 5.44675698 6.09747769;
        4.16785162 4.81875698 4.65264395 6.49367457;
        3.24619022 4.06319187 5.04340596 5.75752147;
        3.59965313 5.39776533 5.45110219 5.208514;
        5.43203275 4.29061174 5.39958196 5.73849998;
        3.70038453 4.66586233 6.02461469 6.3004077;
        3.40858202 4.458726 5.56716126 6.32984187;
        4.20099258 5.28531811 6.88574279 6.29394108;
        3.10811817 4.85733382 5.63517758 6.53130493;
        4.72466785 4.38431936 4.53772437 4.80958757;
        3.1875086 4.52682026 5.03443888 6.05104313;
        3.74158642 4.33706533 4.39595631 6.61965269;
        3.46807059 4.55672664 6.34798849 5.91268897;
        3.35190807 4.40935043 7.36124582 5.5542933;
        4.29597512 4.26631138 4.8250089 6.05054284;
        3.92951595 4.45447552 4.54464355 5.78050749;
        4.16201941 4.38639171 5.53768574 6.38031233;
        3.13879 4.94636411 6.2440209 5.91618578;
        4.36613881 4.64057068 4.18117645 5.08459227;
        5.52114072 3.52854444 5.03812714 5.18446459;
        3.70899553 3.84535009 4.45853005 4.72422882;
        4.29960636 4.65338565 5.64017321 5.74194892;
        4.93546638 5.50500635 4.07197196 5.84587997;
        4.56936274 4.7262177 6.04024822 5.83497436;
        3.37037796 4.1237718 5.06347923 6.47468659;
        3.05355992 4.81475693 4.09139126 5.44286523;
        4.01110414 4.79232864 5.39118408 5.13787651;
        3.60399797 4.89255762 5.47101553 5.36010064;
        4.35920841 4.65904171 5.48479738 5.43748824;
        5.1952056 4.95678835 6.17498759 5.17374149;
        4.42011677 4.34876956 5.42386891 5.4310062;
        3.57586227 4.44564623 4.77671518 5.58868426;
        3.21429254 4.83939842 5.1412064 6.11352051;
        4.01119834 4.57515523 6.22268664 6.20706428;
        3.79514063 4.02125114 4.5508311 5.50739769;
        3.820953 4.38391327 5.04236897 5.01469934;
        3.20574246 3.40362919 4.18495426 6.355098;
        3.25192555 4.2046884 4.37628487 5.54765614;
        3.0526631 4.1350081 4.9626316 5.82049921;
        5.72951434 4.82462068 4.29377032 5.26739244;
        4.21997798 4.48800248 4.37443098 5.07024142;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='fusion';
        D=[
        3.51263152 3.24196468 5.10285911 4.59489413;
        3.59285194 3.88486229 4.84666553 5.26574781;
        3.41011515 4.3778282 3.47991695 3.27702241;
        4.64354052 5.71725264 3.74994848 4.64064735;
        4.27254781 4.74106698 3.94323558 4.5191273;
        3.74353062 5.52350272 4.18884142 4.99112407;
        3.86651793 3.37919592 3.55764223 6.06488791;
        3.46366943 4.6900287 6.06952206 3.51469868;
        3.9661835 7.21170138 4.40015357 5.05056392;
        3.79505395 3.93485965 5.23190198 3.96608512;
        3.34481366 4.51195409 4.41573549 3.31507453;
        3.45742592 3.84985791 5.6125808 4.84558951;
        4.00947798 3.22420376 4.66172871 4.38205349;
        3.23476587 7.38779714 3.62905983 4.29245506;
        4.54231043 3.31989278 4.39463748 4.13439838;
        4.19503916 5.12972336 4.44585424 4.40280615;
        3.89069411 4.7511384 4.2957498 6.87076082;
        3.8330919 4.21530371 4.01988131 4.64770591;
        3.84840545 4.40699617 3.83990233 6.30854178;
        3.45186715 5.05932383 4.89389839 4.79177644;
        4.43621414 3.43084249 4.22302596 3.85912488;
        3.98752731 4.29411101 3.96990454 5.52377791;
        4.69759324 3.96209754 4.84467959 4.04934189;
        3.3364698 4.27101597 4.70979893 3.61928336;
        3.32659157 3.46420175 4.9667161 3.74634378;
        4.60555383 4.35366076 3.91393961 3.95359101;
        3.2874517 3.55788601 5.15514812 3.53431312;
        3.42350752 4.30374845 3.80825328 4.84210785;
        3.64542135 4.17189666 4.72331191 6.05482051;
        3.50349343 4.25782764 3.41593501 7.00717021;
        5.01596396 4.47949353 4.57263755 3.51718;
        3.90635493 2.8540063 4.03874813 4.03662159;
        4.03069244 4.06494935 4.46742397 4.18916441;
        4.80185048 5.98662133 4.13128236 4.31417177;
        3.31884359 3.27484612 4.37836302 5.08838442;
        3.64089591 2.9100284 3.90614231 4.92348358;
        3.48614761 4.22622712 3.7986177 3.87908765;
        4.44779557 3.4517171 4.32050656 3.54448765;
        3.6129885 4.17893566 4.9841877 4.53005986;
        3.36084513 3.38129141 4.52804998 3.9940392;
        5.18019292 3.05573218 4.13016734 7.15421755;
        3.76241922 3.02549539 5.82422988 3.74816786;
        5.30606677 3.59064231 4.5538049 4.11959887;
        3.22727616 4.85888545 5.38709876 3.30364526;
        3.35811151 3.94964545 4.15388803 3.28013518;
        4.29926368 3.1441367 4.11456586 4.27465299;
        3.59722646 4.0688054 4.39681065 4.96043272;
        4.26198238 3.34961056 3.98150737 4.94572348;
        3.07103589 4.31872699 3.58944457 4.63223605;
        3.3813617 4.5834583 5.18015081 5.63440975;
        4.39075307 4.04495632 4.98394907 4.02980082;
        3.5062196 4.98877521 3.99186773 6.56829935;
        4.14775582 4.16119772 5.55431901 6.62016426;
        3.64650994 3.05091525 4.49466754 4.12495435;
        3.60904513 6.01961878 3.99158126 4.9015542;
        3.6953781 6.75543673 3.68438272 5.60307361;
        3.51380857 4.68297031 4.3694876 4.04077039;
        3.46909232 3.79083463 5.33991024 4.98124594;
        4.63683406 3.91769251 4.93642288 6.64049067;
        4.45584647 4.05637341 5.43018165 3.822973;
        4.30184571 3.75227061 5.24581167 5.12191816;
        3.22031821 3.78017264 3.96206373 4.42367717;
        3.89946398 5.90571328 3.96661987 4.59252554;
        4.27515376 4.85488883 4.07613767 4.11386833;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='bloom';
        D=[
        4.34126956 4.35980128 6.13020683 5.28539008;
        4.36992497 4.80347923 6.35804663 6.36006918;
        6.3726434 5.7706844 4.31235891 6.13424633;
        4.25167404 5.7671743 5.24712418 5.51936805;
        4.27080997 5.79564937 6.17918724 4.90795345;
        5.72553755 4.10398723 4.53555708 6.53945568;
        4.45951398 5.05807906 4.56651711 5.26226384;
        4.15580732 4.23260689 5.69072104 6.17190311;
        4.25719406 4.24825353 5.71040531 6.84383832;
        4.38323095 6.24395055 4.81860823 4.69467387;
        4.1706646 5.38603814 3.98730716 6.85730794;
        5.92101085 5.17232737 4.9724753 6.55383364;
        4.55598579 4.38942179 4.0878654 6.36202458;
        4.10369317 4.90925157 5.99774851 6.58260134;
        4.06166289 5.08661683 6.19717214 5.41068351;
        6.2028419 6.65166556 5.49075061 6.74548389;
        4.4771147 5.12969278 6.03881921 5.17755636;
        5.75379589 4.73392002 5.55876309 6.74515186;
        5.40467494 6.02496047 5.88335646 5.04547817;
        4.21610199 5.7555015 5.00506396 5.26802338;
        5.56192373 5.33369897 4.01195565 4.87405975;
        4.01981405 4.68686808 6.62213311 6.60845961;
        4.25846805 6.69159723 4.13426351 4.75560286;
        4.4390545 4.71189867 4.56150317 4.93911809;
        5.65641525 4.39040156 4.29403475 6.22893799;
        5.61342766 6.38558871 5.71873753 4.85160254;
        4.02110466 4.73973573 5.24328752 4.99824065;
        3.74023787 5.63376665 4.91577295 5.1317307;
        3.80549354 6.20388099 4.97710145 5.01209177;
        6.06274398 5.69930305 5.78547569 6.57495146;
        4.61104453 5.21701661 3.87580594 6.38453418;
        3.99051627 5.23816726 5.80184429 6.21465227;
        5.74371597 4.25440796 5.36654859 5.20853629;
        3.6961035 4.08200423 4.04202278 6.51860853;
        4.30797912 5.04310904 6.22629496 6.36914654;
        4.48375669 6.05163779 5.07487712 6.44446018;
        4.17457208 6.28428292 4.32885467 6.76477601;
        5.77434478 5.88085525 4.71101556 6.60078956;
        6.02750728 6.02263789 5.24472442 6.03332649;
        4.22830792 5.28380396 4.87276844 6.79309356;
        4.48548809 4.91921633 4.57709624 7.05997907;
        5.63213033 4.71860968 4.50291696 6.33123513;
        5.93561542 6.13845961 5.73791885 4.75088641;
        4.7161285 6.30242417 5.06665684 6.18975648;
        5.83501611 6.49333965 5.21055828 6.60785404;
        3.96597514 4.67047482 4.81494469 6.64827778;
        4.20710799 4.65393281 5.11208535 5.06386926;
        4.21267744 6.26979071 4.69931341 6.30558754;
        4.27448778 6.25933133 4.85618104 4.86397286;
        4.73719564 6.92869792 4.83246633 5.52269465;
        6.01969005 5.16145213 3.88668216 4.90988732;
        6.01942707 5.90966743 5.49613255 6.15306568;
        4.35532404 6.35624082 6.76006218 6.91835467;
        5.92650581 4.30081623 4.18079986 6.68650571;
        4.22981273 5.9431366 5.77571791 6.27637831;
        4.30483182 3.82399221 6.66637111 6.76113774;
        4.28777099 6.0545027 4.0446386 5.03316007;
        4.72669088 6.00272526 6.69882815 6.13851277;
        4.50509419 4.26104839 4.56807176 6.66544755;
        4.03202031 4.63756122 4.95689717 4.89201743;
        4.2181161 4.4769507 4.90290898 5.31785542;
        5.55686151 4.80516278 6.50226412 6.79693419;
        4.31926009 4.82603509 4.91918342 6.51324088;
        4.40542648 4.44290768 5.1587711 6.19710522;
        4.08629627 4.42401784 4.49088149 5.15871626;
        4.51155087 4.77416577 5.22264365 6.56673929;
        3.85445393 6.38651478 6.45061439 6.21781572;
        4.9385586 4.57029789 4.58009021 5.90280089;
        4.52329194 6.43201426 4.2412239 6.0248568;
        3.90341314 4.4119162 6.43024162 6.9447259;
        5.72390263 5.9315531 5.78492317 5.2252884;
        4.31561309 3.8730946 6.36473817 4.97721716;
        4.16994324 3.78911983 4.95434003 6.48427548;
        4.31662615 4.41908273 4.32285064 5.00094374;
        5.80295934 4.63365302 4.61890646 6.46208751;
        4.18475509 4.62429493 4.46772742 4.97435017;
        4.53427673 4.56468077 3.89188295 4.92958455;
        4.44972003 6.18981748 6.92261401 6.26306242;
        6.15235263 4.86986628 5.35892098 6.53872876;
        5.99738258 7.33081377 5.58878985 4.96654726;
        ];
end
end
