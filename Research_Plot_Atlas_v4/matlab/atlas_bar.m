function f = atlas_bar(scenario, palette, source, output, options)
% 均值柱与试验点  /  Means and individual observations    ·   bar
% 零起点柱图与试验分布并排，保留均值与所有观测
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_bar(2,'balance',[],'myplot.pdf');
% 例  f = atlas_bar(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  准确率评测   /   fusion   ·   每列为一种方法，每行是一次独立试验。
%   02  工艺良品率   /   bloom   ·   每列为一种方法，每行是一次独立试验。
%   03  任务完成率   /   coral   ·   每列为一种方法，每行是一次独立试验。
%   04  多模型识别率   /   mineral   ·   每列为一种方法，每行为一次独立试验。
%   05  多站点检出率   /   spectrum   ·   每列为一种方法，每行为一次独立试验。
%   06  抗扰任务完成率   /   fusion   ·   每列为一种方法，每行为一次独立试验。
% 参考入口  https://matplotlib.org/stable/gallery/lines_bars_and_markers/bar_label_demo.html  ·  https://github.com/RainCloudPlots/RainCloudPlots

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
o.visible='on'; o.dpi=450; o.figsize=[832 465];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='bar'; s=scenario;
assert(isscalar(s) && s>=1 && s<=6 && fix(s)==s,'Unknown case.');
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
n=numel(h);mu=mean(D,1);ci=strcmp(key,'error_bar');err=zeros(1,n);
if ci,err=intervalWidth(D);end
lim=spanPad([D(:)' mu-err mu+err],.11);
a.Position=[.084 .171 .385 .689];b=axes('Parent',f,'Position',[.57 .171 .397 .689]);hold(b,'on');
bound=spanPad([mu-err mu+err 0],.137);
if min(mu-err)>=0,bound(1)=0;end
ylim(a,bound);ylim(b,lim);
for ax=[a b]
    set(ax,'XLim',[.45 n+.55],'XTick',1:n,'XTickLabel',h,'TickLabelInterpreter','none','YGrid','on','FontSize',9.25,'GridColor',[.82 .86 .91],'GridAlpha',.52);
    if n>5,xtickangle(ax,35);if isprop(ax.XAxis,'TickLabelGapOffset'),ax.XAxis.TickLabelGapOffset=4;end;else,xtickangle(ax,0);end
    ylabel(ax,yl,'FontSize',10);
end
plot(a,[.45 n+.55],[0 0],'k-','LineWidth',.8);ts=9.4;if n>5,ts=8.35;end
for j=1:n
    c=P(j,:);if ci,c=P(1,:);end
    edge=tint(c,-.25);v=mu(j);
    patch(a,j+[-1 1 1 -1]*.33,[0 0 v v],tint(c,.34),'EdgeColor',edge,'LineWidth',.9);
    if ci,errorbar(a,j,v,err(j),'CapSize',7.4,'LineWidth',1.3,'Color',edge,'LineStyle','none');end
    centerLabel(a,j,v+err(j)+.048*diff(bound),sprintf('%.1f',v),ts,'center',true);
    vals=D(:,j);
    scatter(b,j+swarm(vals,.234),vals,14,'MarkerFaceColor',tint(c,.72),'MarkerEdgeColor',tint(c,.065),'LineWidth',.65);
    if ci
        errorbar(b,j,v,err(j),'s','MarkerSize',5.4,'CapSize',8,'MarkerFaceColor',c,'MarkerEdgeColor',edge,'Color',edge,'LineWidth',1.7);
    else
        plot(b,[j-.32 j+.32],[v v],'-','Color',edge,'LineWidth',2.15);
    end
end
if ci,panelName(a,'Means and 95% CI');panelName(b,'Trials and 95% CI');
else,panelName(a,'Mean by method');panelName(b,'Trials and group means');end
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

function err=intervalWidth(D)
n=size(D,1);assert(n>=2,'At least two independent observations per group.');
err=tcrit(n)*std(D,0,1)/sqrt(n);
end

function q=tcrit(n)
assert(n>1,'Need at least two independent observations.');
v=n-1;u=betaincinv(.05,v/2,.5);q=sqrt(v*(1-u)/u);
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 准确率评测
        h={'CNN','SVM','LSTM','Fusion'};
        xl='Method'; yl='Accuracy (%)'; pal='fusion';
        D=[
        76.8668667 82.7129892 86.6762303 96.4279443;
        76.6545132 83.8376358 87.3377281 98.3828005;
        79.8388123 83.4558073 88.8507405 91.9979038;
        77.5109474 81.841761 88.752233 94.5172974;
        82.4362767 86.9742012 85.7110508 92.847939;
        77.5227236 83.8984329 87.855421 93.4479219;
        76.0133525 83.0234323 88.2093382 95.4405525;
        79.0492438 84.4785791 86.8114517 96.1356782;
        76.6216535 85.0589592 84.6622454 94.0518839;
        79.4886549 86.4175258 86.6691568 94.4632644;
        76.4558632 84.8792454 83.6313212 94.7949123;
        74.0151991 84.8860305 89.2301724 94.0855065;
        ];
    case 2  % 工艺良品率
        h={'Line1','Line2','Line3','Line4'};
        xl='Method'; yl='Yield (%)'; pal='bloom';
        D=[
        92.7120658 83.4776849 94.9905665 82.7110542;
        90.9007207 85.4997339 92.6882715 81.8517569;
        92.8506767 84.7693387 95.2372527 83.6968766;
        87.3570409 80.4407189 92.9136938 82.0374419;
        92.547487 87.4211495 94.6390715 85.8245644;
        94.8097269 85.4255219 93.6941254 82.0940261;
        92.9162277 83.5999504 93.9788225 83.4670012;
        90.0344404 88.2295171 92.4729405 85.350835;
        95.0105033 85.076868 92.5754026 81.6157906;
        93.4386699 86.3528254 92.815935 86.6055114;
        91.9442279 87.5974896 92.3543872 84.6330138;
        91.2741093 85.3866588 92.6334599 87.3975889;
        94.8055332 84.5000216 94.6916407 83.3891894;
        90.3602775 85.8503555 91.4844759 84.1755141;
        90.8265415 88.2218192 94.2640787 83.7723287;
        91.7154286 89.870099 94.2887128 87.5019701;
        87.0545233 87.0446202 91.6510803 80.426197;
        89.8027933 88.3776546 93.6996589 84.4056886;
        ];
    case 3  % 任务完成率
        h={'Arm1','Arm2','Arm3','Arm4'};
        xl='Method'; yl='Success rate (%)'; pal='coral';
        D=[
        72.3259223 83.058548 91.9902926 85.6020349;
        68.1222568 84.6805565 93.8831491 86.4886832;
        68.5538283 80.0679783 94.1916781 87.1208318;
        71.3930472 81.3334094 92.8943595 89.0835218;
        70.4059686 81.4733084 94.2636875 87.8494884;
        71.0794393 81.4096178 92.0918566 89.4418974;
        65.2543886 83.1179183 89.6465045 86.1113778;
        71.1218073 82.8401002 93.856071 86.8415901;
        68.9692989 83.1718663 92.0186353 88.542976;
        64.5623738 83.2151012 91.5928875 85.9979786;
        65.3712052 80.9435475 93.4211546 87.8226768;
        69.2362031 80.7358394 94.5046204 86.7184959;
        66.9051364 81.9999679 92.2969543 85.2528797;
        70.4033498 81.8435502 92.5533868 87.4089176;
        71.3337495 82.7136768 91.5543275 88.1571031;
        71.6017925 79.4737602 92.7127215 86.8673321;
        70.8192368 79.2043018 92.6155887 86.8858729;
        67.4643278 80.0055448 92.8966509 88.1845027;
        66.7682357 79.118512 95.2214849 87.4454382;
        69.9636073 79.4675083 94.0284031 93.7440616;
        68.1362134 81.8821017 94.0365793 88.9822061;
        66.0689222 83.864994 91.7479231 88.4089106;
        66.8543668 83.7962195 93.4711858 88.8477023;
        69.0883938 82.7758496 93.6985608 86.899562;
        ];
    case 4  % 多模型识别率
        h={'SVM','RF','KNN','LSTM','GRU','CNN','TCN','Fusion'};
        xl='Method'; yl='Accuracy (%)'; pal='mineral';
        D=[
        79.27012 85.3267497 71.3691792 82.3661408 88.2258828 81.895769 94.2193465 92.5258514;
        80.372338 90.0173246 74.1822287 81.4806292 85.8490617 78.960046 92.1078579 93.6460776;
        77.9904375 82.6608728 82.1496156 84.8998644 90.5423574 84.9162295 91.988902 92.145572;
        77.8114892 86.3331111 75.5456957 85.1265526 88.8279881 83.4438855 90.4590611 92.4570028;
        79.5997853 86.5666388 73.2217284 87.4827378 84.9686871 83.2769362 93.9771768 91.2855671;
        76.6619145 87.7653217 74.7003052 85.2414706 89.819288 81.8087714 91.5194486 95.6399447;
        73.0202728 87.2464578 71.457174 80.5854953 96.5575742 83.4088553 90.531113 90.8763913;
        84.9699494 89.3819171 73.4114036 85.8848926 87.4366013 80.0055734 90.757701 91.5691861;
        76.8142736 90.3104239 72.4716007 85.8097243 88.3269836 80.6768213 92.7015707 93.9647434;
        81.953518 87.035382 68.5939267 82.7515191 91.2546763 86.0379171 91.2235398 91.1190344;
        79.6692563 83.5653166 79.7156473 86.1437916 85.0037666 83.8348675 93.5225346 91.5033759;
        81.0849565 81.4260593 77.4157264 81.7081308 88.9222406 87.5301707 90.2788259 91.4018555;
        80.8984436 89.7563517 74.1296831 85.4431219 84.6467831 78.9183663 90.7262999 90.7907913;
        75.2222904 87.5069112 74.0441573 84.0445013 92.302215 82.8774155 88.775961 90.3380658;
        75.1901087 81.2716549 79.8636298 82.8805624 89.3495149 80.7507554 91.9588682 90.4438714;
        75.3489305 82.3701303 84.4953872 86.1669042 90.639034 82.7729226 88.4869553 91.5160475;
        79.6620672 89.2228884 74.9022807 88.654703 86.003502 76.4171501 91.3968031 94.1645434;
        74.7968568 82.520631 72.8434112 85.816573 89.7921599 83.28664 88.3083378 91.1635898;
        81.2042241 83.981447 69.8274813 86.6671357 88.2625279 83.9745793 93.2512584 92.4836673;
        81.5650563 85.9274179 78.7134662 82.2294247 85.5806782 84.3190729 91.4223843 92.5653297;
        74.7584241 86.8170869 75.7117271 82.4674904 85.215194 82.3388794 91.7032838 92.1178604;
        79.4594659 87.733494 75.5550949 84.6661896 84.654123 83.2056272 92.4893239 93.8378557;
        ];
    case 5  % 多站点检出率
        h={'North','West','South','East','Coast','Hills','Lake','City'};
        xl='Method'; yl='Recall (%)'; pal='spectrum';
        D=[
        77.5227726 85.2210884 63.1590282 84.6130583 88.4508757 80.8523306 88.4318136 91.2462463;
        73.9848805 80.912906 66.1533021 87.9996081 83.4034587 80.5502241 88.1052275 92.4867849;
        75.7309044 83.3520771 72.4925479 83.9238907 86.2844614 81.7287124 90.7636963 92.9241962;
        77.0797267 85.0094175 74.6400564 85.5067009 81.3021601 80.0287038 86.2355462 89.5901959;
        81.8457733 83.1148919 72.1870526 86.1670494 85.872395 79.9039589 88.1117736 92.3859467;
        75.7379721 84.4748634 70.0215259 83.6216265 88.069529 81.1382473 89.021766 91.7928532;
        70.1484523 79.6136951 73.856285 86.5698438 87.8044084 86.0419597 89.5047999 93.2737834;
        76.027739 83.100588 78.1049146 85.2642819 82.5365312 82.5436107 90.0302803 93.9720631;
        76.5641715 88.0280938 73.7365768 86.5405832 88.6752029 81.0504184 89.7456069 94.4124889;
        80.1129483 86.5770855 80.1425256 86.3335874 86.63276 83.7091709 87.0800113 93.5555287;
        81.8518576 90.092401 71.6598359 88.4792128 91.0377317 75.3388805 87.658441 93.029477;
        78.1906467 84.8818574 78.0790142 87.6421562 85.9362959 82.5966578 87.5743084 93.6418889;
        79.7365437 87.1724702 75.8233667 84.0858885 84.1884962 84.1967671 86.2645486 93.1880155;
        73.8673566 88.9626519 72.2623245 84.4789728 85.5594754 78.5269435 88.4764148 96.7371027;
        77.7577668 87.4665033 76.7578805 85.9764325 82.3819797 80.7173297 88.4417773 92.2602455;
        79.1259421 78.1922708 74.990797 83.3111371 82.7362845 84.3907831 89.042549 91.6140956;
        76.9061251 86.5997926 75.9444144 87.5839943 87.9605401 82.7641483 85.9835044 89.9440409;
        79.6320953 84.8180283 76.1411274 85.7795673 83.1863986 77.8403718 87.9996418 92.7682931;
        81.3585239 82.053674 73.2072766 83.7562705 87.1997623 85.7146185 89.2558907 93.5659514;
        77.1507674 87.1454262 67.1715036 86.6368149 79.685525 84.307508 89.4199826 92.5869919;
        78.6205051 86.0491356 75.0193947 87.1129368 84.9561163 83.001591 86.8759812 95.818971;
        83.222498 87.0029922 76.783292 85.0899112 90.9761267 83.9287569 90.2988308 92.5478077;
        77.5978494 84.2820112 72.7471848 84.563135 89.0951903 78.4019102 90.3954104 94.4535596;
        80.8849973 84.3158161 77.2984974 83.5170128 87.5316831 75.8657429 91.6758052 92.3267299;
        75.776985 84.1348675 70.9004209 85.0272868 85.1787311 83.1737252 88.0194136 91.5856846;
        78.3775175 84.2059053 76.6401194 87.5022034 85.030309 82.3582417 88.265279 94.2830343;
        ];
    case 6  % 抗扰任务完成率
        h={'PID','MPC','LQR','SMC','TD3','PPO','SAC','Hybrid'};
        xl='Method'; yl='Success rate (%)'; pal='fusion';
        D=[
        83.9464498 84.2052864 69.7168535 88.2756659 89.9677203 82.2316995 92.9050663 90.5312298;
        72.3068268 88.0467997 68.1797852 84.38143 89.9743696 82.8555023 86.4748313 94.3238091;
        77.0753915 85.3156769 78.1555567 85.5407767 90.5771158 80.3574319 93.0894274 91.5594264;
        76.8820325 80.1488198 76.7442716 88.4603615 93.2286046 86.7731467 90.5872132 90.8445685;
        78.8250973 85.7501594 62.3002867 84.5273782 83.9145764 79.344873 91.0238193 90.825339;
        70.3962093 87.4534682 78.7502292 87.4808655 85.6891243 78.976421 90.2541956 95.0121084;
        74.8689489 83.6893415 72.9072504 86.8336969 87.3780551 82.8713481 88.8906164 93.2891378;
        79.7164749 87.2756617 81.9342326 88.8067419 92.2492622 87.9208746 89.6527583 93.0952109;
        76.0534473 83.6844477 78.429957 87.0096419 91.8348189 77.9356975 89.4501563 93.6831083;
        76.2691272 84.6064277 71.9289293 89.1109906 87.1216672 84.5629388 90.8292091 91.8248589;
        74.3177497 89.918536 78.4146967 90.204689 92.0601635 85.9276052 88.8661793 93.5415535;
        76.5647242 86.2500598 66.5884927 86.2527102 90.6231728 82.9329108 90.2023139 88.375011;
        77.3101257 87.2630317 71.4722829 89.5438284 86.5561742 80.8501604 90.2789906 91.6802647;
        79.7736844 88.6933854 74.0521524 85.2239374 86.2360814 84.0450338 89.7326887 91.2162072;
        72.1369189 82.5192438 71.8794494 88.282648 91.2652853 79.1641967 88.9575368 94.0385826;
        72.494947 80.9899729 71.3050549 89.1761739 88.9698904 84.3930194 92.8019774 90.8032074;
        79.5247114 78.0592018 73.2051288 86.4871295 89.7803301 73.6257231 89.3828574 92.4307242;
        72.7264939 82.0698805 68.5316362 86.0395176 87.276599 79.9671449 89.9835371 93.4233718;
        77.6773796 84.936657 75.4436435 89.8145182 90.418891 79.5858289 91.8389903 91.515389;
        78.7305567 82.9821967 71.8035252 85.3077653 86.0841444 82.4621525 89.8258457 92.1176389;
        74.6626718 83.0234281 78.8067863 86.6207348 89.1686016 80.9255799 93.0392251 93.9223347;
        80.2272442 84.2252119 78.4066836 87.988099 92.3718529 83.2210552 90.9106959 91.5247384;
        83.4983883 85.9753981 68.6946777 84.4037554 88.1168004 84.2129218 88.7748632 89.3111747;
        78.3586476 81.9987053 76.0411792 85.1519022 88.5083954 77.8545137 90.487897 92.0478495;
        83.4130398 84.4366442 82.7365102 87.998504 91.3018023 81.4338488 91.7083772 90.9567413;
        75.9894026 84.5153295 72.2349805 83.3239862 88.9128835 78.4534179 92.1602453 92.4262414;
        76.7187189 85.1238883 72.8109712 87.1248712 87.5443959 82.7202429 89.6565889 91.7724807;
        81.5380885 82.6846822 69.1306168 86.2224761 91.3643241 83.1656818 90.0936737 90.1655432;
        79.4605321 84.9680489 72.7338368 84.2756391 89.5830142 80.2723421 89.8940179 88.2288758;
        76.4718481 88.082447 69.0916382 85.0839523 87.844379 77.2362861 89.1154155 90.8582015;
        ];
end
end
