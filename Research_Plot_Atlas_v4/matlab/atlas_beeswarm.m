function f = atlas_beeswarm(scenario, palette, source, output, options)
% 蜂群点与中位分布  /  Beeswarm with marginal density    ·   beeswarm
% 各组观测点沿值轴排开，叠加中位数及四分位范围，配半密度轮廓
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_beeswarm(2,'balance',[],'myplot.pdf');
% 例  f = atlas_beeswarm(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   mineral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
% 参考入口  https://seaborn.pydata.org/generated/seaborn.swarmplot.html  ·  https://github.com/RainCloudPlots/RainCloudPlots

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
o.visible='on'; o.dpi=450; o.figsize=[837 470];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='beeswarm'; s=scenario;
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
[n,m]=size(D);bee=strcmp(key,'beeswarm');
assert(n>=2,'Use two or more independent observations per group.');
a.Position=[.09 .156 .515 .717];b=axes('Parent',f,'Position',[.645 .156 .32 .717]);hold(b,'on');xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},m);lim=spanPad(D,.073);xlim(a,lim);rowFrame(a,h,m,false);
for j=1:m
    v=sort(D(:,j));c=P(j,:);edge=tint(c,-.23);w=sampleQuant(v,[.25 .5 .75]);med=w(2);base=j+.16;
    if bee,base=j+.002;end
    if max(v)>min(v)
        q=linspace(min(v),max(v),185)';val=sampleKde(v,q);
        ht=.535;if bee,ht=.36;end
        zz=base-ht*val/max(val);
        patch(a,[q;flipud(q)],[zz;base*ones(size(zz))],tint(c,.66),'EdgeColor','none');
        plot(a,q,zz,'Color',edge,'LineWidth',1.23);
    end
    plot(a,[v(1) v(end)],[base base],'Color',tint(c,.18),'LineWidth',.72);
    plot(a,w([1 3]),[base base],'Color',edge,'LineWidth',3.05);
    plot(a,med,base,'d','MarkerFaceColor','w','MarkerEdgeColor',edge,'MarkerSize',5.1,'LineWidth',1.34);
    if bee
        ux=zeros(size(v));step=max((max(D(:))-min(D(:)))*.017,1e-10);
        for i=2:n
            prior=ux(1:i-1);clash=prior(v(1:i-1)>v(i)-step);
            slots=setdiff(0:numel(clash),clash);ux(i)=slots(1);
        end
        ux=ux*min(.087,.272/max(1,max(ux)));
        scatter(a,v,j+.123+ux,20,'MarkerFaceColor',tint(c,.2),'MarkerEdgeColor',edge,'LineWidth',.5);
    else
        plot(a,[v v]',repmat(base+[.075;.235],1,n),'Color',edge,'LineWidth',.87);
    end
    for k=1:3,centerLabel(b,.165+(k-1)*.335,j,sprintf('%.2f',w(k)),9.85,'center',k==2);end
end
xlabel(a,yl);
msg='Rug';if bee,msg='Beeswarm';end
panelName(a,sprintf('%s and density   /   n = %d per group',msg,n));
panelName(b,'Q1         Median         Q3');xlabel(b,'Middle 50% by group','FontSize',9.8);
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

function y=sampleKde(x,q)
x=x(:);width=max(std(x)*numel(x)^(-.2),1e-10);
y=mean(exp(-.5*((q(:)-x')/width).^2),2)/(sqrt(2*pi)*width);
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
        xl='Group'; yl='Latency (ms)'; pal='mineral';
        D=[
        4.11251189 4.23408866 5.84352012 4.75927733;
        5.06231233 4.5888793 4.91198424 5.84883904;
        3.55195456 4.3459213 6.36585174 6.54179309;
        3.95943712 4.63580146 4.46385899 4.85093222;
        3.99563811 3.85535997 4.65853398 6.18114957;
        3.60240999 5.26335107 5.33718529 5.63880321;
        4.15192102 5.0966356 4.4810375 6.06517184;
        3.64110133 4.75042198 4.26324056 6.1187856;
        3.8854349 3.69723043 5.20596224 5.63230807;
        4.93709408 4.2197075 4.11823293 6.03403789;
        3.56778637 5.06334551 6.50550154 5.76034686;
        4.05000046 3.46650748 5.86517412 5.98287975;
        4.45615956 5.45860915 4.65079843 5.84491627;
        4.06331435 4.19215948 4.56889872 5.17573223;
        5.34776469 3.83462392 4.97466899 4.95004664;
        4.42569496 4.00049163 5.56770567 5.37377366;
        3.66433613 4.38714431 5.30281877 5.85277627;
        3.61604261 4.8319199 3.99089149 5.72074215;
        4.13766354 4.64893698 3.23390926 4.87782479;
        4.330635 3.84081783 4.59991322 5.90420648;
        3.61523776 5.07064475 5.6617239 6.29018267;
        4.18499746 4.79448283 5.41978199 5.61941456;
        3.54748897 4.04234041 4.94723113 5.53676385;
        3.90813953 4.86492931 4.59717554 5.31729733;
        4.12980154 4.86767434 4.94812719 6.33208047;
        3.46010164 5.87365054 5.52710137 5.8850118;
        3.55528228 4.65409278 4.92249298 5.15264622;
        4.16018026 4.55753074 5.93987485 5.97453071;
        3.55729402 3.98254612 6.43999559 5.82620674;
        3.61029432 4.32887582 5.33594289 5.27071072;
        3.81510499 4.91262672 6.07552807 4.96736311;
        4.71720067 4.87193685 5.48881619 5.63807287;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='thermal';
        D=[
        3.97965218 3.5683727 3.16997667 4.96307397;
        5.30167312 3.32965215 4.84345079 5.65331331;
        4.1880423 3.93760502 3.93748765 4.33758243;
        3.59518931 4.34045539 3.89835812 3.90285421;
        4.24530757 5.26424481 4.7655425 4.880263;
        3.91776003 3.04128788 4.30743147 5.06040012;
        4.05491755 3.51106 4.67339538 3.60885338;
        3.39147997 5.05808798 4.8356434 6.71396613;
        3.8717408 3.91276959 3.92220862 4.13522744;
        3.43670714 4.79157139 4.59395076 4.764008;
        3.99399782 3.61639573 3.99073879 4.43958781;
        4.69021776 4.61104292 4.75261231 4.50159763;
        4.01895889 3.44662167 4.35564669 4.12040565;
        3.32084296 6.13662702 3.98635709 3.89451164;
        4.66077886 3.83376526 4.42099784 3.95086264;
        4.41273845 5.10145724 3.58074789 5.58983648;
        4.22054001 3.26005182 3.99684522 3.76046273;
        3.2597503 4.27435387 4.52273414 4.72119128;
        4.46548646 3.38112427 3.82341266 6.08972274;
        3.46974838 3.21490764 3.64467182 3.5412593;
        3.39926782 3.97437553 3.75989316 4.85217339;
        3.50760426 3.17884659 4.5040361 3.76717805;
        3.63843136 3.18184845 3.62951938 3.11602431;
        3.70174012 6.35211898 3.82855202 3.53640008;
        4.69320667 3.34604086 4.77863739 4.72999903;
        3.70634419 4.99175795 4.28179012 5.48303465;
        4.79821011 4.10811422 5.13962373 4.04274152;
        3.68604232 3.98856322 4.69011334 3.51177483;
        4.84569405 2.93909238 4.77329898 3.82258628;
        4.36890219 4.22600997 4.66119362 3.47799737;
        4.63225699 3.13147813 4.64775216 3.95195277;
        5.68815528 4.15550773 4.71311895 5.61028541;
        4.58842201 6.80825563 4.48325726 7.30463325;
        3.90354146 4.18384442 4.42356283 4.92045089;
        3.17516297 4.25753865 4.32547612 3.63270076;
        3.46253616 4.40879364 4.70456676 4.05423553;
        3.11942288 5.74714571 4.7542945 4.67851237;
        4.78101737 4.33924951 4.28160588 4.18512968;
        2.98331779 3.61529743 4.17624968 4.65553149;
        4.01064802 5.57442332 4.28507048 3.4653355;
        4.68208476 5.40435064 4.05740413 3.95227346;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='fusion';
        D=[
        4.3148097 5.47821304 6.48588786 4.84641777;
        4.74780519 4.20071344 4.43190957 6.6419815;
        4.31321749 5.09669833 4.27970152 4.99788816;
        6.52419812 6.08188876 4.69747556 4.75276757;
        5.80549013 6.34836744 4.06718076 4.90338893;
        4.67650621 6.3374705 7.90746523 6.19151412;
        4.44320078 5.16466016 4.6212477 5.29176541;
        5.98754331 6.49312514 3.69567138 6.72645549;
        5.55450322 3.9886664 4.1360184 5.63492148;
        3.9082562 4.16697769 5.66837166 6.88266932;
        5.54596298 6.43408391 5.34857804 5.17614825;
        4.31643304 4.47756204 3.58245842 6.39019441;
        4.31959246 4.92770476 5.39339578 6.32563247;
        4.22021323 6.04592135 6.51399436 6.33976467;
        4.04029683 5.21520771 4.43745762 4.50926839;
        4.76799808 5.7178002 6.34620009 4.94455925;
        4.49308751 6.26242083 6.73460827 6.45959828;
        4.01858316 4.19326689 4.8872414 5.20265881;
        4.35763264 4.49216034 3.97240648 6.49854702;
        4.1978352 4.09919109 4.29687929 5.07189119;
        4.79196035 6.29169024 4.21651923 6.89196867;
        4.36015346 4.8256997 4.53006311 6.28571813;
        4.18270088 4.74800359 4.31813742 4.35518207;
        5.99502021 4.66750634 4.51896883 4.6875833;
        4.15712788 6.28564494 4.3815531 5.19977444;
        4.58398405 5.98578139 6.27477248 6.49302626;
        4.48591745 4.74624949 5.72059692 6.14563412;
        5.93756026 4.5233352 5.97374795 7.18409146;
        5.61774767 6.17262068 4.52089743 6.38448269;
        4.58570937 5.56622858 4.67972597 6.69085457;
        3.8175159 3.56565903 5.92908637 4.89634453;
        4.18697669 6.53856973 4.75080382 5.44196234;
        4.16585189 4.15030549 5.49060429 6.63515117;
        4.00793346 4.18650117 4.92066074 4.44055246;
        4.53164431 6.00659851 5.44531567 6.75947556;
        4.23154726 5.81758214 4.24293714 5.45984874;
        3.81278289 5.65202702 5.0537967 7.09544244;
        4.69246888 3.85547489 5.42058194 5.05270725;
        4.5087718 4.6615211 6.5682187 4.85197503;
        3.85611474 4.68700217 6.24728637 6.34742596;
        5.54142454 3.86028826 4.76734718 5.16007043;
        5.99920946 5.75268149 4.92782322 6.38861825;
        6.07489934 5.17489304 5.625883 6.48528568;
        4.52210804 4.62344163 4.97827511 5.14016416;
        4.17227466 4.52011037 6.24215031 6.44186375;
        4.37909753 4.56091317 5.21629884 6.38825233;
        4.59124519 5.77358027 5.27769834 6.95921236;
        4.16424962 4.51452131 5.89729683 6.61017874;
        ];
end
end
