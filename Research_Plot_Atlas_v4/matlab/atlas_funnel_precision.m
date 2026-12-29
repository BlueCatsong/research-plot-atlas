function f = atlas_funnel_precision(scenario, palette, source, output, options)
% 精度漏斗图  /  Funnel plot    ·   funnel_precision
% 展示估计与标准误，标出固定效应中心和近似界限
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_funnel_precision(2,'balance',[],'myplot.pdf');
% 例  f = atlas_funnel_precision(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  共同效应   /   tide   ·   各行是独立估计和正的标准误。逆方差合并以共同效应为前提，后两例用于辨别异质性。
%   02  轻微异质性   /   spectrum   ·   各行是独立估计和正的标准误。逆方差合并以共同效应为前提，后两例用于辨别异质性。
%   03  较大异质性   /   prism   ·   各行是独立估计和正的标准误。逆方差合并以共同效应为前提，后两例用于辨别异质性。
% 参考入口  https://docs.scipy.org/doc/scipy/reference/stats.html  ·  https://matplotlib.org/stable/gallery/statistics/index.html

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
key='funnel_precision'; s=scenario;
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
effect=D(:,1);se=D(:,2);assert(all(se>0),'SE must be positive');
w=1./se.^2;avg=sum(effect.*w)/sum(w);ci=1.96/sqrt(sum(w));
if strcmp(key,'meta_forest')
    for i=1:numel(effect)
        z=effect(i);horizontalCI(a,i,z-1.96*se(i),z,z+1.96*se(i),P(1,:),'s',sqrt(w(i)/max(w))*10+2.7);
    end
    k0=numel(effect)+1.4;
    patch(a,avg+[-ci 0 ci 0],k0+[0 -.39 0 .39],P(2,:),'EdgeColor',P(2,:));
    xline(a,0,':','Color',grey);xline(a,avg,'--','Color',P(2,:),'LineWidth',1);
    yticks(a,[1:numel(effect) k0]);yticklabels(a,[compose("S%02d",1:numel(effect)) "Pooled"]);
    ylim(a,[.3 k0+.7]);a.YDir='reverse';a.YGrid='off';
    labelAxes(a,'Effect estimate','',sprintf('Common effect   /   %.2f  [%.2f, %.2f]',avg,avg-ci,avg+ci));
else
    lim=max(se)*1.09;
    patch(a,avg+[0 -1.96*lim 1.96*lim],[0 lim lim],tint(P(1,:),.87),'EdgeColor',P(1,:),'LineStyle','--');
    xline(a,avg,'Color',P(2,:),'LineWidth',1.3);
    scatter(a,effect,se,33,P(1,:),'filled','MarkerEdgeColor','w','MarkerFaceAlpha',.83);
    ylim(a,[0 lim]);a.YDir='reverse';labelAxes(a,xl,yl,'Reference limits   /   pooled effect ± 1.96 SE');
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
function hp=horizontalCI(ax,y,lo,mid,hi,c,mark,ms)
if nargin<7,mark='o';end
if nargin<8,ms=6;end
plot(ax,[lo hi],[y y],'Color',c,'LineWidth',1.6);
plot(ax,[lo hi],[y y],'|','Color',c,'MarkerSize',7,'LineWidth',1.25);
hp=plot(ax,mid,y,mark,'Color',c,'MarkerSize',ms,'MarkerFaceColor',c);
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 共同效应
        h={'Effect','SE'};
        xl='Effect estimate'; yl='Standard error'; pal='tide';
        D=[
        0.402692284 0.307058037;
        0.0610987054 0.0601374582;
        0.244852809 0.159328361;
        0.0208531067 0.315184569;
        0.231316534 0.138058596;
        0.62879469 0.39198004;
        0.621278181 0.148278517;
        -0.0581549743 0.421248027;
        0.13609694 0.1730018;
        -0.0238119134 0.160896992;
        0.527679306 0.273028892;
        -0.0896751877 0.176371143;
        0.427696361 0.251198633;
        0.0875450671 0.0870898313;
        -0.22238162 0.244079486;
        0.440984429 0.427368857;
        0.123374084 0.220042388;
        0.123263825 0.0748462435;
        0.0368214418 0.423714472;
        0.0383874452 0.108127932;
        0.353595338 0.354812433;
        0.350033902 0.131689436;
        -0.120225283 0.410999939;
        0.0523379002 0.301269961;
        0.221874491 0.395224406;
        0.075184369 0.117770222;
        0.481428626 0.227324485;
        -0.237293853 0.233296703;
        -0.0943795053 0.343698531;
        0.317847722 0.369765593;
        0.220643801 0.339800568;
        0.161280359 0.0895330119;
        0.263838342 0.103289955;
        0.324482075 0.225777278;
        0.24234704 0.209495967;
        0.118402737 0.147908492;
        0.27398562 0.126401329;
        0.00777080472 0.414707905;
        0.0598285887 0.0789620985;
        0.00498639035 0.16865706;
        0.153337362 0.17168682;
        0.229406549 0.133852145;
        0.261876055 0.111344982;
        0.743101042 0.25842615;
        0.485424759 0.385247726;
        0.302650932 0.256025307;
        0.233063967 0.1312714;
        -0.12649523 0.368875578;
        0.186510464 0.0849713841;
        0.35926765 0.298429019;
        0.319048999 0.317326468;
        0.0322213988 0.270702359;
        -0.11433617 0.224980226;
        0.0332249017 0.162038189;
        0.300380044 0.266565693;
        0.632239759 0.328019416;
        0.498981747 0.248281413;
        -0.231626647 0.317953138;
        -0.324923447 0.400221355;
        0.581449903 0.427404983;
        ];
    case 2  % 轻微异质性
        h={'Effect','SE'};
        xl='Effect estimate'; yl='Standard error'; pal='spectrum';
        D=[
        0.148072667 0.0878724671;
        0.479117042 0.244403747;
        0.0728379498 0.262864073;
        0.0896425438 0.190749383;
        0.101225592 0.161204679;
        0.143737501 0.253331645;
        0.141854172 0.224222377;
        0.430230339 0.201457757;
        0.0426535075 0.157086298;
        -0.0672318092 0.178318577;
        0.202438388 0.139194788;
        -0.062619046 0.294674632;
        -0.211380969 0.40607341;
        0.381490619 0.368846343;
        0.130458306 0.326474112;
        0.44946006 0.182475816;
        -0.379465621 0.35655292;
        0.060128849 0.238381304;
        0.0357480822 0.307648288;
        0.0935399388 0.197529766;
        0.232349065 0.0852783766;
        -0.0999983847 0.138442004;
        0.112122745 0.306268215;
        -0.195602734 0.417065992;
        0.137558212 0.23693617;
        0.657585913 0.296952755;
        0.125333949 0.216209786;
        -0.0120629918 0.144153173;
        0.139273363 0.377815355;
        0.529199448 0.293954652;
        -0.33197424 0.184128753;
        0.287458381 0.100845735;
        -0.1313378 0.400078884;
        -0.0214349471 0.366289653;
        -0.0886753149 0.317699778;
        0.340290867 0.174003939;
        0.158710342 0.386917347;
        0.473321324 0.142635888;
        -0.127265203 0.395197275;
        0.478675273 0.162655588;
        0.341794 0.29658571;
        -0.176399675 0.322023399;
        0.08833229 0.0810353986;
        0.417558141 0.188939161;
        -0.125376807 0.0737417273;
        -0.0155082545 0.233794694;
        -0.0404683138 0.0634703555;
        0.292170374 0.15734492;
        0.620511434 0.399796803;
        -0.0800336249 0.231574188;
        0.0729216158 0.401586774;
        0.293850627 0.220594025;
        0.260741131 0.0856363694;
        0.276269673 0.248622881;
        0.202863403 0.202260505;
        0.506510283 0.203331616;
        0.147029888 0.174915152;
        -0.129616442 0.273216989;
        0.386484863 0.228778594;
        -0.0159266771 0.157750348;
        ];
    case 3  % 较大异质性
        h={'Effect','SE'};
        xl='Effect estimate'; yl='Standard error'; pal='prism';
        D=[
        0.236306833 0.157561246;
        0.038004059 0.414852087;
        0.458540653 0.202147268;
        0.556135751 0.243350569;
        -0.249640852 0.163385627;
        0.196117841 0.140404334;
        0.416826373 0.161736559;
        0.540724193 0.375194197;
        -0.254499662 0.258337095;
        0.752497314 0.419884071;
        -0.371016728 0.193750704;
        -0.0941585813 0.207155126;
        0.122414571 0.14480935;
        -0.285015358 0.120545908;
        -0.237494803 0.114769573;
        0.582564818 0.233371714;
        -0.40324442 0.311024075;
        0.247595786 0.127543302;
        0.44459269 0.398515179;
        -0.352513816 0.369921766;
        0.151085136 0.131102334;
        0.070973414 0.123222317;
        0.032457675 0.382417664;
        0.511102382 0.109886794;
        0.0231368561 0.212800577;
        -0.0509049082 0.0942434297;
        -0.00944565273 0.0948908005;
        -0.184289467 0.319453698;
        0.0584125334 0.192817166;
        -0.138776366 0.233635481;
        0.138098557 0.0602771966;
        -0.033272007 0.0601688598;
        0.285143321 0.147633118;
        0.290219253 0.166772913;
        0.091441176 0.304465389;
        0.234830134 0.11057715;
        0.155857068 0.356381562;
        -0.0991612541 0.326319437;
        0.365722 0.312180022;
        0.548673461 0.218778059;
        0.241675362 0.164889344;
        -0.173984189 0.160210349;
        0.120175776 0.128998758;
        -0.761329154 0.420374933;
        -0.282823037 0.360603943;
        -0.309035407 0.210412289;
        -0.405126129 0.421298255;
        -0.145100797 0.117237867;
        0.599995761 0.235724594;
        0.430024735 0.252110439;
        0.285010332 0.40253706;
        -0.0489773488 0.0953640544;
        0.0113488819 0.2226813;
        0.622515258 0.337348393;
        -0.0183226721 0.338793217;
        0.620128291 0.254070272;
        -0.0666721949 0.393680966;
        0.468913709 0.247845796;
        0.00903366931 0.147729691;
        0.134571026 0.106246848;
        ];
end
end
