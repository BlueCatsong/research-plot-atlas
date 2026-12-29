function f = atlas_forest(scenario, palette, source, output, options)
% 独立组差异森林图  /  Welch forest and raw distributions    ·   forest
% 独立样本相对首组的均值差及 95% Welch 区间，配原始分布
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_forest(2,'balance',[],'myplot.pdf');
% 例  f = atlas_forest(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   spectrum   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   prism   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   ember   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
% 参考入口  https://github.com/LSYS/forestplot  ·  https://github.com/mjskay/ggdist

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
o.visible='on'; o.dpi=450; o.figsize=[945 401];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='forest'; s=scenario;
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
n=numel(h);a.Position=[.066 .196 .346 .655];b=axes('Parent',f,'Position',[.526 .196 .435 .655]);hold(b,'on');
xlim(a,spanPad(D));rowFrame(a,h,n);ee=zeros(n-1,2);labs=cell(1,n-1);
for i=1:n
    z=D(:,i);scatter(a,z,i+swarm(z,.25),13,'MarkerFaceColor',tint(P(i,:),.55),'MarkerEdgeColor',tint(P(i,:),-.09),'LineWidth',.49);
    plot(a,mean(z),i,'d','MarkerFaceColor','w','MarkerEdgeColor',[.074 .117 .17],'MarkerSize',6.9,'LineWidth',1.4);
    if i>1
        [ee(i-1,1),ee(i-1,2)]=welchCI(D(:,1),z);labs{i-1}=[h{i} ' vs ' h{1}];
    end
end
xlim(b,spanPad([0;ee(:,1)+ee(:,2);ee(:,1)-ee(:,2)],.091));rowFrame(b,labs,n-1);
plot(b,[0 0],[.5 n-.5],'--','LineWidth',1,'Color',[.33 .395 .455]);
for i=1:n-1
    d=ee(i,1);w=ee(i,2);
    horizontalCI(b,i-.112,d-w,d,d+w,P(i+1,:),'s',6.65);
    centerLabel(b,mean(xlim(b)),i+.216,sprintf('%+.2f    [%+.2f,  %+.2f]',d,d-w,d+w),9.25);
end
panelName(a,'Samples and group means');panelName(b,'Mean differences and 95% Welch CI');
xlabel(a,yl);xlabel(b,deltaUnit(yl));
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
function z=swarm(v,amp)
if nargin<2,amp=.18;end
[~,k]=sort(v);z=zeros(size(v));
z(k)=amp*(2*mod((0:numel(k)-1)*.61803398875+.5,1)-1);
end

function [d,half,p]=welchCI(z1,z2)
v1=var(z1)/numel(z1);v2=var(z2)/numel(z2);se=sqrt(v1+v2);
d=mean(z2)-mean(z1);df=(v1+v2)^2/(v1^2/(numel(z1)-1)+v2^2/(numel(z2)-1));
p=betainc(df/(df+(d/se)^2),df/2,.5);half=tcrit(df+1)*se;
end

function hp=horizontalCI(ax,y,lo,mid,hi,c,mark,ms)
if nargin<7,mark='o';end
if nargin<8,ms=6;end
plot(ax,[lo hi],[y y],'Color',c,'LineWidth',1.6);
plot(ax,[lo hi],[y y],'|','Color',c,'MarkerSize',7,'LineWidth',1.25);
hp=plot(ax,mid,y,mark,'Color',c,'MarkerSize',ms,'MarkerFaceColor',c);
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

function out=deltaUnit(yl)
if contains(yl,'%'),out='Difference (percentage points)';else,out=['Difference in ' yl];end
end

function q=tcrit(n)
assert(n>1,'Need at least two independent observations.');
v=n-1;u=betaincinv(.05,v/2,.5);q=sqrt(v*(1-u)/u);
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 近正态组
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='spectrum';
        D=[
        4.35157644 4.07121358 4.77637995 5.15382506;
        4.57238062 4.73914951 5.21738542 5.69511804;
        3.66733241 4.14450392 5.85058104 4.68673463;
        3.38505021 4.01523784 4.81643779 6.18411873;
        3.94296207 3.75945422 5.91604887 6.27051247;
        3.50754638 3.68856887 6.34900572 5.27395786;
        3.60547688 3.90641638 4.73083831 6.1030116;
        4.06699242 4.59328674 3.75330917 5.25344212;
        3.82766627 3.59729634 5.40248729 5.90948323;
        4.88753951 4.98357146 5.89053009 5.34904239;
        3.85652372 5.82032108 5.4889937 4.96487984;
        4.76102698 4.50456426 4.6568365 6.31450798;
        4.57893902 4.91657861 6.32109056 5.550923;
        4.72429656 4.17153462 5.35551507 5.72818411;
        3.51235638 4.18486506 5.17426831 5.90807622;
        4.04237145 3.8631186 5.83740941 5.37147878;
        4.33741037 4.79111133 4.03737698 5.94776717;
        4.04206661 4.36724419 5.57025611 5.79747671;
        4.22071525 4.05172475 5.4242764 4.75827443;
        4.53769015 4.60781518 6.13404656 6.00727365;
        3.19270483 5.06102674 4.48332725 5.75972202;
        3.70029998 5.18155332 3.93742007 4.09401073;
        4.2445924 4.9927892 5.39604223 6.65848715;
        4.20292301 4.02336145 5.29594399 5.7512056;
        4.110851 4.10440701 4.44183061 5.58987682;
        3.70589184 4.88981451 5.64377476 5.79032877;
        4.76724546 4.30898879 4.65273191 6.30329966;
        4.05640573 4.16592318 5.98947777 4.85151962;
        4.13898049 4.71141164 4.70498732 4.55424788;
        4.0128018 4.99133024 5.86996649 5.38623232;
        3.49930518 4.30961562 5.6629919 5.81134612;
        4.61045114 4.802088 2.66226478 5.38865437;
        3.98913456 4.27788241 5.90631681 5.87679763;
        4.43584623 4.69236965 4.70571581 5.89457153;
        4.18225257 3.4772907 5.85057002 5.84677962;
        4.55327781 4.48596644 4.90967209 6.83375653;
        2.19438877 4.90686754 5.07788599 4.9303381;
        3.61625032 4.32196863 6.11732014 5.88274322;
        5.08279793 4.89258339 3.84831131 4.26838965;
        4.73127297 4.35291933 4.61234444 5.18245123;
        3.99692252 4.13577259 4.69994987 5.78941618;
        3.8985732 4.04667163 6.45397739 6.08478241;
        4.86751078 4.81609085 5.95529585 5.71697045;
        3.03333502 4.02327099 4.80423419 5.25057815;
        4.36966611 4.73163021 5.10864405 6.4260041;
        3.5131762 4.32184907 5.97432573 5.35125105;
        3.70581511 4.7407749 3.8818652 6.44160844;
        3.76191653 4.69809456 4.18712742 6.44603533;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='prism';
        D=[
        4.14043697 3.54253195 4.15320219 3.65362814;
        3.25636189 4.03394744 4.85577267 4.91892948;
        3.4660929 3.8204611 3.76259701 4.57868553;
        3.42600412 4.17368718 3.92137632 5.26864172;
        3.54931572 4.4383524 4.46258419 4.42621157;
        3.73356079 3.7144111 4.70394749 3.81115562;
        4.30947015 5.12118239 4.17826143 5.60425741;
        4.14517388 4.94132938 5.09935803 7.39237008;
        3.47876495 4.47478902 4.58780332 3.93783874;
        3.86673796 3.13742487 3.91517151 4.66150222;
        4.06179206 4.63105375 3.4177221 4.69439504;
        3.56188531 4.60324229 5.59760775 6.7731451;
        4.0280264 5.56500301 4.31139506 3.42933759;
        4.29594115 3.1222571 4.19153884 6.05251296;
        4.26396665 3.49890365 3.44684236 6.26627186;
        4.80414269 3.7919709 4.7294748 3.59573697;
        3.85795674 4.00857381 3.89068084 7.57092034;
        3.17586577 4.01298606 4.81772735 3.97770903;
        4.30502517 3.46191081 5.12170286 4.43309866;
        3.59448376 4.41964565 4.81182192 5.82111649;
        3.92378503 3.57292094 4.780213 3.32834912;
        4.08596538 4.00755344 4.14158078 4.88772264;
        3.84577707 4.40670153 4.97380212 6.02153665;
        4.53089391 4.38181706 3.77937542 5.2019915;
        3.78920872 3.74420092 4.46247314 4.36222173;
        3.30597719 3.1473857 3.81154087 2.92853742;
        4.08690972 3.29950966 3.59744782 6.84471942;
        3.49652821 5.56413678 5.03640245 5.37354208;
        4.29373105 5.31728308 4.37016952 4.4622119;
        3.96925819 4.955481 4.32359239 4.33846966;
        3.52668603 4.4493851 4.61256887 4.80124627;
        4.30326898 5.04648671 3.87517484 3.87752115;
        3.9737437 4.64852957 4.8200876 4.4404446;
        4.086755 2.89368567 3.89128138 3.67664373;
        3.29828054 3.81943301 3.54508448 4.98987057;
        3.3065681 3.86697077 4.31854785 5.18530206;
        3.70416795 4.95145389 4.12218128 5.63504121;
        5.42044107 3.40724653 3.64069127 4.64752561;
        4.09072837 3.90500964 4.38304816 4.45124036;
        3.93648887 4.77255779 3.66024907 3.29609351;
        3.7457194 3.14272563 3.57399201 4.02786383;
        3.73722747 3.55793521 4.4416043 4.74123661;
        3.72227868 5.43139282 4.39254763 5.13940166;
        3.40340665 3.99332897 3.62782494 4.07509536;
        3.90809731 2.7979168 4.23543559 4.28936993;
        4.28481878 4.9537598 4.15443242 4.25214303;
        3.09852412 4.46225764 3.20993197 5.78806077;
        3.86124005 4.63774248 4.15453832 3.67758974;
        4.28372058 3.67510624 4.20263887 3.36283274;
        3.6614594 3.47459588 4.32961519 4.19278172;
        3.13268398 4.6243596 4.61239896 3.85056383;
        3.27629443 3.49422303 4.64356546 5.20079491;
        4.84315861 3.84334773 3.66879641 3.14643577;
        3.62698033 4.23820172 3.99519696 4.51740248;
        3.2912044 4.45391795 3.76059478 6.19410504;
        3.60138173 3.33304602 4.75705636 4.63015019;
        3.58416369 4.07433971 3.99961275 5.20781147;
        3.60592865 5.81764441 3.46325302 4.61823967;
        3.853355 4.5306725 3.5103525 4.55612152;
        3.50436245 4.55907726 4.1104688 4.36885744;
        3.87737207 2.77717694 5.17782128 3.98409786;
        2.90925699 4.10455225 4.61522264 4.88318912;
        4.20866914 3.37026198 3.55760117 5.67581202;
        4.13559627 7.89913784 3.63677644 4.58110337;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='ember';
        D=[
        3.94886696 6.27916888 5.0736295 5.08961024;
        3.83873424 6.06900931 4.52196583 6.73462071;
        3.76757845 6.13707344 7.118553 5.98395107;
        4.19709889 5.94410083 5.41564193 5.36438686;
        4.73374641 4.25610025 6.03759063 5.99807885;
        4.68709814 5.90993589 4.19472107 7.08611857;
        4.45744727 6.47394608 6.43025832 6.31148119;
        4.12774514 7.14743063 4.97585461 6.29072755;
        3.75522738 4.27235955 5.99348766 5.00173499;
        4.73531801 4.25164824 5.93656371 6.42088539;
        3.91122013 4.81846633 4.6455778 6.29695391;
        4.08290989 5.92587397 4.18585251 5.21170383;
        3.51561711 6.57628474 4.37206124 6.53548193;
        4.60143487 4.86351776 4.12840061 5.25122386;
        4.15962775 6.18595109 5.54259387 6.90695345;
        4.29130069 4.49646341 4.51283353 6.61498888;
        4.10927935 5.77280189 6.92272568 6.43140501;
        4.47888302 4.25733432 4.86218025 6.58460939;
        4.06553487 4.17099614 4.41911125 5.15691245;
        3.85963586 4.94200145 4.31887744 6.63457272;
        4.12267273 4.41122096 6.36810651 4.97313301;
        4.15621737 4.34383425 4.27364551 4.64019623;
        4.37118642 4.11319006 6.14401286 6.51980758;
        6.1283697 4.06680636 5.98042477 5.38243824;
        4.68086925 4.61138695 6.73197338 5.2919138;
        6.34480107 4.67028396 4.29944916 5.07678741;
        4.36363887 6.04793516 4.86221593 4.97344293;
        4.13262734 5.04814129 5.12215978 6.7670125;
        4.11173387 3.42802967 4.81819238 6.59874876;
        3.74432466 5.00566708 6.60353348 4.91142427;
        4.07465664 4.38708002 5.07329765 6.79510538;
        3.74037992 6.48437091 4.69433426 6.92892233;
        5.45857156 4.97903189 5.26934547 6.65766698;
        4.0345437 5.82437079 4.11700064 6.68198405;
        5.99925678 4.59151091 5.63272561 6.24139414;
        4.31152525 5.76110835 5.7294096 4.88390587;
        3.79226345 4.51164987 4.05466121 4.8827626;
        4.12318174 6.76194261 5.68645811 6.62884193;
        3.96336212 4.8646206 6.24031432 5.27606859;
        4.74338185 6.18887611 5.02632823 6.78035687;
        4.17904408 4.64264438 5.85778146 6.85665234;
        4.3680832 4.45356776 6.20108605 4.40196644;
        5.94504579 5.64403511 5.0870746 6.60049128;
        4.13483971 4.35430139 5.22145747 5.19774261;
        4.01954355 4.41501219 4.81267133 4.90887569;
        4.35070076 6.06385253 4.13825864 6.7585888;
        3.81204185 5.87638023 5.34796623 5.19830173;
        5.34778684 6.4126873 5.78601942 5.10896985;
        6.0268155 3.81296701 4.20092934 5.35978866;
        5.45818826 4.78539684 4.5550368 6.27743041;
        4.38072526 4.26810766 5.91037737 6.55613164;
        3.95369865 3.92935553 5.98453092 6.52313983;
        4.71930751 6.06731904 5.01122951 5.4082015;
        4.08664662 5.93982742 5.42129442 4.9573369;
        3.85199746 5.82345344 4.54870235 5.11229022;
        4.39591696 4.04248163 5.36733484 6.85239471;
        4.24336142 4.36967619 4.42355489 6.42548016;
        4.0483544 6.17561543 4.23918461 6.49465192;
        4.3624242 4.43248541 4.96545775 6.54853868;
        5.27086651 6.09229819 4.32050109 6.55051602;
        5.54068256 5.10914019 4.56730135 4.96600475;
        4.98646591 4.77342122 4.23513285 6.46110895;
        6.16978161 4.79102356 7.12345084 4.8056704;
        4.532597 6.57705198 4.14112626 6.48001085;
        4.47770191 4.36808286 5.29142613 6.30294389;
        5.91354355 5.43630987 6.89668554 6.11952444;
        4.41816798 4.70298179 5.98485789 5.86039844;
        4.62292903 3.90808049 6.1524891 6.44185664;
        4.69417869 5.99232978 4.38353454 4.92946066;
        4.39634382 5.30877622 4.76539853 4.51959644;
        4.1948067 5.82816606 5.21781931 5.09105397;
        4.49530064 4.2047944 4.59699966 5.80632004;
        4.35623992 4.62753363 3.87344817 5.0236704;
        4.08585168 4.40191649 4.96528083 6.91856053;
        5.82906239 5.10914641 6.46655799 6.0660397;
        4.27753177 6.37822964 6.76369202 4.90834825;
        4.01553043 6.44538767 6.04445364 6.47828988;
        4.29333184 5.33760479 6.46290702 5.24679275;
        4.8153156 6.15925374 5.04362823 6.59126487;
        4.19793386 6.05876266 5.03669371 7.01554618;
        ];
end
end
