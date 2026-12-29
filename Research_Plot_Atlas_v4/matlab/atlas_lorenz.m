function f = atlas_lorenz(scenario, palette, source, output, options)
% 洛伦兹曲线与均等差距  /  Lorenz and equality gaps    ·   lorenz
% 各组累计份额、基尼系数及与完全均等线的差距
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_lorenz(2,'balance',[],'myplot.pdf');
% 例  f = atlas_lorenz(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   mineral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
% 参考入口  https://github.com/thomasp85/patchwork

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
o.visible='on'; o.dpi=450; o.figsize=[926 470];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='lorenz'; s=scenario;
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
[n,m]=size(D);assert(min(D(:))>=0 && all(sum(D,1)>0),'Nonnegative observations required.');
a.Position=[.089 .161 .366 .664];b=axes('Parent',f,'Position',[.588 .161 .377 .664]);hold(b,'on');
t=linspace(0,1,n+1);plot(a,t,t,'--','Color',grey,'LineWidth',1);
handles=gobjects(1,m);names=cell(1,m);
for i=1:m
    v=D(:,i);share=[0;cumsum(sort(v))]'/sum(v);g=1-sum((share(2:end)+share(1:end-1))/n);
    drawLine(a,t,share,i,'',false);handles(i)=drawLine(b,t,t-share,i,'',true,'MarkerSize',4.7);
    names{i}=sprintf('%s   G = %.3f',h{i},g);
end
lg=doubleLegend(a,handles,names,m);lg.FontSize=9.4;lg.Units='normalized';q=lg.Position;lg.Position=[.527-q(3)/2 .877 q(3:4)];
for ax=[a b],xlim(ax,[-.018 1.018]);xlabel(ax,'Cumulative sample fraction','FontSize',10.1);set(ax,'YGrid','on','GridColor',[.84 .88 .92]);end
ylabel(a,'Cumulative value share','FontSize',10.1);ylabel(b,'Equality line minus observed share','FontSize',10.1);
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
function lg=doubleLegend(ax,handles,labels,k)
if nargin<4,k=3;end
p=ax.Position;lg=topLegend(ax,handles,labels,k);lg.ItemTokenSize=[18 12];lg.FontSize=9.7;
ax.Position=p;lg.Units='normalized';q=lg.Position;
lg.Position=[p(1)+(p(3)-q(3))/2 p(2)+p(4)+.011 q(3:4)];
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 近正态组
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='mineral';
        D=[
        4.01153617 5.10418034 4.74206782 6.63998171;
        4.87285948 4.63865272 4.92375512 5.9149533;
        4.54583538 3.7059435 4.90485117 5.09481581;
        3.84567649 4.61543602 5.18871647 4.5542026;
        4.84424155 4.58646965 5.34997111 6.01158215;
        3.98557713 4.2108787 6.19503033 5.77698309;
        3.79595231 4.92116967 4.89312591 5.96766271;
        2.91386106 5.11551044 6.5023864 5.64392446;
        4.11328069 3.25339141 4.30437748 5.47801611;
        3.32877323 4.57923965 4.49590846 6.68297638;
        4.80230542 4.70209712 5.54746978 5.49892846;
        4.59274553 3.8381009 5.7897323 6.05118261;
        3.71728906 4.64692835 5.23934979 6.41859273;
        3.68522377 4.6102756 5.03405035 4.95502629;
        4.02289821 4.44654447 4.23602495 5.8969993;
        4.26089854 4.39084894 4.16353333 6.13501698;
        4.3914569 4.34249904 4.84562696 5.65222406;
        4.77964894 4.70100129 5.92300376 4.99221449;
        3.80923638 4.2570951 4.83137361 4.58002556;
        4.56284422 2.98449954 4.94616558 6.09766399;
        4.30045594 5.30922208 3.58734154 5.84961667;
        4.72043196 5.31731808 5.00527805 5.51067319;
        3.66166972 4.52196342 5.44575028 5.35106151;
        3.78658294 4.0210746 4.61527801 5.43219636;
        4.5677483 4.00777972 5.04600856 4.92390991;
        4.32788308 4.41661119 4.77963167 5.24558681;
        4.3303318 4.70166713 4.6377883 5.20551015;
        3.76824932 5.35233696 4.5691545 6.02573602;
        4.65311528 3.51991052 5.38940654 5.6124623;
        4.14321384 4.93610834 5.17310203 4.64518497;
        4.3379554 5.01061301 3.90841046 5.81489797;
        3.31271246 4.85432289 5.34615569 5.27497816;
        3.78712389 4.53784946 5.06129824 5.78859265;
        3.95511681 5.00019813 5.18144897 6.14358383;
        3.70992635 4.15619871 6.03115988 5.70851859;
        3.73797556 4.7415049 5.52411474 5.58490627;
        4.21983227 4.3779116 5.42785031 6.36267485;
        4.84766692 4.3203281 6.0334199 6.15187522;
        3.75907541 4.59276504 5.30152178 5.25159189;
        2.97973587 4.14822959 5.15866872 4.75485819;
        3.8373353 3.78207643 5.86504549 4.48466363;
        3.941318 4.9685411 5.07547612 6.0321863;
        3.87990852 4.28417053 5.3230639 5.56040765;
        3.40944079 4.77194737 6.65709847 5.14816677;
        3.85379655 4.48391709 4.73604882 6.04792346;
        3.5206565 5.06433103 5.19525902 6.06474755;
        4.13258016 4.94466449 4.80655221 5.72922485;
        3.42402756 4.08671846 5.7493599 5.68509881;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='thermal';
        D=[
        3.95965965 2.91368625 4.17905017 5.52858405;
        3.84809734 4.30232889 4.83295927 5.22361905;
        3.29297725 2.65146325 4.70697837 3.47363773;
        3.84106829 3.52736904 4.51349707 4.77595249;
        3.52054902 3.54786386 4.4530587 4.15725803;
        3.95691179 3.99726089 4.768697 3.79238212;
        3.52464352 3.94635971 4.55992455 3.92720662;
        4.23913541 4.58428265 4.91236751 5.60398503;
        4.21943959 4.04204904 5.13072258 4.30490211;
        3.26315871 3.71185772 3.45062045 5.64439563;
        3.59946469 3.6957569 4.35881445 4.42514715;
        3.92039301 3.64685392 4.12641802 6.25009172;
        3.78494801 3.2349291 4.1693713 5.38543014;
        3.19708475 5.06319981 4.64325551 3.97137881;
        3.95207027 3.61391419 4.0406225 5.44473316;
        3.30706784 3.42528049 3.84717249 4.01574082;
        4.52261984 5.24372736 4.32262148 5.01932928;
        3.79614352 4.69733136 5.42376409 4.04135573;
        3.70800263 4.01804612 4.86268614 5.13841136;
        3.97740461 5.32284647 4.54267723 4.72718075;
        3.73228034 6.37103221 5.47391877 3.78998823;
        3.62686333 3.83304126 4.14481054 4.65700003;
        3.89610888 3.90806417 3.81497092 3.64468583;
        4.45233753 4.0998597 4.18711133 3.70856474;
        3.64567188 4.99157829 3.55036644 7.17779999;
        3.72006516 3.94187775 3.75569022 4.88523454;
        3.6519448 3.69140434 3.33072086 5.03255619;
        4.25181402 3.39462608 3.79165063 3.16975936;
        4.6743315 5.41767097 3.36509076 4.71416826;
        3.1976425 3.43630181 4.77652562 4.23418967;
        3.99072378 3.73310975 4.71526216 4.98865036;
        4.05456455 5.63808347 3.88818643 6.01344453;
        4.38714 5.56687895 3.49065931 5.06425736;
        3.72445784 3.66333763 3.45652456 4.41865697;
        4.77506163 3.33103276 4.18348141 4.09106008;
        3.78187449 3.5063315 4.84506685 3.83561271;
        3.45339668 4.46897613 5.43675505 3.26321651;
        3.45035854 5.38242193 4.79691932 3.67685312;
        3.70872115 3.38693646 3.86816875 4.33964574;
        3.79054858 5.15814166 3.44745006 5.3844567;
        3.58382481 8.59132489 4.28689168 5.15836438;
        3.20101862 3.36080279 4.22553648 3.57564712;
        4.97139316 5.61665886 3.65399665 4.90446903;
        3.80098278 3.85109005 4.54994336 5.07058886;
        3.97005887 3.7328669 4.26295345 3.00155135;
        4.47911884 4.02608474 4.42184836 4.32989604;
        3.92980617 5.39257054 4.60900307 4.41144274;
        3.32315528 3.58609497 4.12657195 3.87761182;
        3.3553081 4.6501053 3.90422717 6.88699193;
        3.61907246 4.15843327 5.38062963 4.25422573;
        3.86174204 3.57259883 5.49448589 4.83990317;
        3.50608463 7.31276781 4.59616443 4.60079568;
        3.54608703 4.76602395 3.97323339 4.23191685;
        3.73398913 4.11850218 4.78893642 4.21388383;
        3.3079472 4.10682567 3.97780114 2.94371784;
        3.19495735 2.73779383 4.41668554 4.39781365;
        3.57479074 5.12547217 4.77674593 5.9578533;
        4.29822597 4.77034329 4.06486835 4.21706592;
        3.35233838 3.55381207 3.6115396 5.43836757;
        3.50457774 4.60644408 4.62887252 7.39311631;
        3.60781391 4.05030806 4.80220575 4.2107908;
        4.66775966 3.34367456 3.86395166 4.19186609;
        3.93298427 4.049677 4.13552539 3.82650997;
        4.20131937 3.64833972 4.99973456 3.93664594;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='fusion';
        D=[
        4.84728416 4.45174578 3.95540218 5.32895273;
        4.3217108 4.58656378 7.37164943 4.68783689;
        4.109331 4.28150276 5.71899489 6.50134166;
        4.17451073 5.96420465 6.09800479 6.94099288;
        5.61335243 4.67623236 5.26528442 6.28225432;
        3.80674227 6.23201831 5.06112001 6.34453604;
        3.90820153 5.5301329 4.58215172 6.46257471;
        5.43624712 4.34611877 6.69990118 6.46302113;
        4.39231237 6.25468945 5.57040178 6.13902509;
        4.2795731 4.88546728 4.95622958 6.13807415;
        4.14700921 4.69661228 5.52293901 6.64624416;
        4.44108807 4.04067562 5.23180691 6.41367437;
        5.26207258 4.78685852 4.2022757 6.28687399;
        6.12028525 6.29486843 4.87506766 6.62494225;
        4.0200701 4.1534829 3.84374577 6.75042684;
        6.38171321 6.44555279 5.45859144 6.31602322;
        4.11007041 6.00902161 4.6691004 6.3320953;
        4.7209531 4.82540246 5.02830308 6.77646318;
        4.24919017 4.50337707 5.20901859 6.63919502;
        5.74720153 4.46992787 5.42006803 6.24257026;
        3.99984879 5.07543871 6.74151572 6.19501804;
        4.59994442 4.3966903 6.18991285 5.32319508;
        3.90010587 4.68354135 4.92431994 5.24217619;
        4.2919454 4.34046333 7.08896447 5.36139246;
        4.09719457 5.27273667 5.09907387 5.26522163;
        5.91564469 4.66554786 5.61495419 6.46082939;
        4.10910155 6.30454762 4.83943957 5.14333077;
        5.43859207 4.0870506 4.02561385 6.8582029;
        4.22970527 4.44107056 4.58606772 6.48092428;
        4.666153 6.19779228 4.16547329 6.63252759;
        4.21002178 5.82121447 5.62368103 6.20271888;
        3.74631523 6.41052586 3.9489882 6.63155708;
        4.09771925 4.6584757 4.78808058 6.43654379;
        6.33538291 4.05841569 6.70578226 6.5812269;
        3.87918488 6.30030468 7.06757343 6.84999238;
        4.2408979 6.87855477 4.03221346 6.3460252;
        4.18209242 5.82704433 6.23149414 6.50678757;
        5.8869237 5.49978391 4.95754322 4.63600751;
        4.12272667 4.89986084 5.96257162 4.81223461;
        5.77630618 4.12312379 4.41772217 6.35995437;
        4.12354192 6.24084429 4.65556615 7.06500706;
        4.04478802 5.77974067 6.32639422 5.14186336;
        4.54529397 6.25406515 5.38822409 5.07315753;
        4.1422088 4.97351009 4.45516145 6.8290027;
        3.96778156 5.02576729 6.40765894 4.85862746;
        4.33493638 3.82924578 6.07620184 6.45427062;
        4.79003175 4.15605454 6.25012237 7.14920724;
        3.66105018 6.47945764 6.00839389 6.29373883;
        3.94867704 6.51595418 5.88041546 6.31472486;
        5.97344508 5.0983624 4.29325787 4.75746551;
        4.42662069 6.51688668 6.07870819 6.12458922;
        5.57874085 5.91673868 3.90102822 4.89826226;
        4.36112254 5.37253647 4.80275321 4.82513415;
        3.79241196 4.01915479 6.25522683 4.82464642;
        3.80730809 5.87572712 5.86517864 4.57486752;
        5.7403157 3.90183403 5.51013525 5.19530625;
        4.31308801 4.69372648 6.46223688 6.66607248;
        4.68922828 4.61622797 4.55700306 4.55089753;
        4.44898909 4.4318071 5.8151336 5.13278416;
        4.28432362 6.62400069 5.30123554 4.97082889;
        4.96034947 6.046869 5.01616925 6.3471465;
        5.78393527 6.40946862 5.17000913 6.82225759;
        4.43114539 6.2412376 5.37932004 6.04103517;
        5.85596519 6.10980111 4.03675324 5.67380177;
        3.83637043 4.44821302 5.25568408 4.95858634;
        4.01011585 6.41408758 4.99447137 6.52493245;
        4.32816166 4.81711235 6.18739276 5.36194594;
        5.94514348 4.54194645 3.59665066 6.83361218;
        4.63515132 4.73758467 5.77604715 6.55501374;
        4.54545239 6.42509133 5.85950263 4.8131888;
        4.83440589 5.7693178 4.50638882 6.44292714;
        4.46285201 3.94789747 5.60029939 6.42103974;
        4.45070404 6.21584764 4.42659618 5.14621537;
        4.19314455 5.9835062 7.26498404 5.02987382;
        4.31083527 6.12234253 3.43485544 4.58116604;
        4.85568156 6.1298254 4.4707163 6.15443146;
        5.52088967 3.81904054 4.36824243 5.25025299;
        4.2551849 4.23753611 4.72532425 6.74471297;
        5.64471806 4.71627853 4.92030468 6.51171353;
        4.73404587 4.49875125 4.09561754 5.10356722;
        ];
end
end
