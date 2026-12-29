function f = atlas_diverging_bar(scenario, palette, source, output, options)
% 基准偏差与达标比例  /  Diverging bars and target attainment    ·   diverging_bar
% 差值围绕指定阈值，附均值 95% t 区间和达标次数
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_diverging_bar(2,'balance',[],'myplot.pdf');
% 例  f = atlas_diverging_bar(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  准确率评测   /   balance   ·   每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。
%   02  工艺良品率   /   tide   ·   每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。
%   03  任务完成率   /   spectrum   ·   每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。
%   04  多模型识别率   /   fusion   ·   每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。
%   05  多站点检出率   /   ember   ·   每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。
%   06  抗扰任务完成率   /   bloom   ·   每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。
% 参考入口  https://github.com/mjskay/ggdist  ·  https://matplotlib.org/stable/gallery/lines_bars_and_markers/bar_label_demo.html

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
o.visible='on'; o.dpi=450; o.figsize=[886 460];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='diverging_bar'; s=scenario;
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
ref=o.reference;
if isempty(ref)
    assert(isempty(source),'Set reference to the target in your measurement units.');ref=85;
end
mu=mean(D,1);n=numel(h);delta=mu-ref;err=intervalWidth(D);[~,idx]=sort(delta,'descend');
b=rowPair(f,a,n,.108,.52,.047);lim=max(max(abs(delta)+err),1e-6);
xlim(a,[-lim lim]*1.29);rowFrame(a,h(idx),n);plot(a,[0 0],[.5 n+.5],'-','Color',[.15 .19 .25],'LineWidth',1.1);
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n);
for i=1:n
    j=idx(i);c=P(1+(delta(j)<0),:);v=delta(j);
    patch(a,[0 v v 0],i+[-1 -1 1 1]*.265,tint(c,.28),'EdgeColor',c,'LineWidth',.9);
    errorbar(a,v,i,err(j),'horizontal','o','Color',[.09 .14 .21],'MarkerFaceColor',[.09 .14 .21],'LineWidth',1.25,'CapSize',6,'MarkerSize',4.25);
    sg=1;ha='left';if v<0,sg=-1;ha='right';end
    centerLabel(a,v+sg*(err(j)+.055*lim),i,sprintf('%+.1f',v),9,ha,true);
    hit=sum(D(:,j)>=ref);prop=hit/size(D,1);yy=i+[-1 -1 1 1]*.2;
    patch(b,.045+[0 1 1 0]*.49,yy,[.875 .895 .915],'EdgeColor','none');
    patch(b,.045+[0 1 1 0]*.49*prop,yy,c,'EdgeColor','none');
    centerLabel(b,.678,i,sprintf('%d/%d',hit,size(D,1)),9);
    centerLabel(b,.895,i,sprintf('%.0f%%',100*prop),9.3,'center',true);
end
panelName(a,sprintf('Mean minus target %g   /   95%% CI',ref));panelName(b,'At or above target');
xlabel(a,deltaUnit(yl));xlabel(b,yl);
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

function err=intervalWidth(D)
n=size(D,1);assert(n>=2,'At least two independent observations per group.');
err=tcrit(n)*std(D,0,1)/sqrt(n);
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
    case 1  % 准确率评测
        h={'CNN','SVM','LSTM','Fusion'};
        xl='Method'; yl='Accuracy (%)'; pal='balance';
        D=[
        79.6675733 83.1903049 85.5012272 95.6671986;
        77.062834 84.967842 88.3214333 92.1473491;
        80.0937077 84.9501597 86.6465893 99.0728413;
        75.9674913 85.6048178 89.142584 91.946483;
        77.5746039 85.5018602 85.9664182 95.8944233;
        79.2181882 86.8663077 87.3956987 91.7158967;
        77.1990647 83.5075628 85.3196434 91.3691853;
        79.4229712 84.9511461 84.9178267 95.0511526;
        73.8407913 83.8191976 83.95863 91.657257;
        79.8557479 83.6502527 87.3002266 92.3647158;
        76.5607849 83.7476401 87.8880137 90.6059304;
        82.7737047 82.2314835 85.9917716 92.3193099;
        ];
    case 2  % 工艺良品率
        h={'Line1','Line2','Line3','Line4'};
        xl='Method'; yl='Yield (%)'; pal='tide';
        D=[
        88.3759049 83.8282233 93.8017101 84.001807;
        89.592287 84.4780342 90.9412751 85.73763;
        89.546163 84.7134741 93.4540798 86.2385941;
        89.3002053 85.9138236 91.0708273 82.0266448;
        93.826081 86.1625387 91.9833801 84.3931567;
        84.6847061 85.276384 93.4020856 85.0725821;
        91.8378859 85.1509462 92.1182897 82.5222305;
        92.0504471 88.1948502 92.8185378 84.8385721;
        90.1910565 86.4750536 93.9800143 84.189699;
        92.466336 83.3679818 91.0904784 81.3470521;
        91.963442 83.2911201 92.6224192 85.661126;
        90.2116626 85.1507866 90.4207669 84.3427396;
        90.011755 87.5445294 91.1897976 84.3460802;
        92.9395428 86.3491282 94.6055488 86.7330039;
        90.9549788 86.0711182 92.8313407 82.4243695;
        91.3846642 89.5055734 93.979828 86.3776336;
        90.8501638 85.2032409 94.1680332 85.3854133;
        92.2381256 82.6997511 91.0221392 84.8667124;
        ];
    case 3  % 任务完成率
        h={'Arm1','Arm2','Arm3','Arm4'};
        xl='Method'; yl='Success rate (%)'; pal='spectrum';
        D=[
        68.0236476 82.4451717 95.172073 85.4573685;
        68.6589953 82.4312315 92.4803976 91.3861595;
        70.4910261 80.8377458 93.5356048 86.5963734;
        70.3176501 82.8302142 91.4457776 88.7097406;
        69.4079027 84.4334982 92.1100689 85.4816216;
        66.2603492 81.8189406 92.2958821 89.0493615;
        71.5308169 85.107157 92.9340843 89.4664979;
        69.1859794 81.9806638 90.59021 86.8625088;
        69.8313974 81.88492 92.4869379 87.7153178;
        69.4963661 84.6868335 92.3261259 86.3485892;
        71.7018196 82.2421642 95.31474 85.407543;
        69.4270389 79.6854056 91.8920081 89.1058637;
        70.4314079 80.8851832 94.586752 88.9587801;
        69.4757398 82.6373045 94.7147911 85.6275305;
        70.5173019 79.1311536 95.0138628 90.6900167;
        70.2263412 82.5182501 93.7051127 89.4069126;
        71.5686403 79.7879274 90.7143887 89.3470044;
        72.6300977 81.6639528 94.4802509 86.5313348;
        71.7595643 82.8568643 92.8024299 87.5539595;
        68.9511049 82.4137699 93.0636349 87.6116991;
        66.1379628 81.0539054 94.2766935 85.3541007;
        70.4204433 81.7987924 92.8186728 88.077293;
        73.1820825 83.7556439 90.3212536 89.2756653;
        68.0576935 81.433034 94.4405031 89.5529227;
        ];
    case 4  % 多模型识别率
        h={'SVM','RF','KNN','LSTM','GRU','CNN','TCN','Fusion'};
        xl='Method'; yl='Accuracy (%)'; pal='fusion';
        D=[
        75.5988181 81.7455889 70.1952637 85.0843268 83.8525327 83.9556012 91.933351 94.5551748;
        76.2429919 81.472559 72.5690307 86.3495146 88.4740291 80.2589668 92.0285066 95.2760516;
        73.1772328 84.1908536 70.1403595 83.3409262 86.8960724 76.3980132 91.83769 93.9923145;
        76.2857457 86.8948098 76.3412935 83.0262757 89.6216042 81.2231965 89.2474248 92.0160387;
        70.1524944 84.7229716 73.2008549 81.5161947 94.897147 84.2372065 91.4031923 92.4849116;
        80.9093713 87.3440723 72.8286943 82.2721979 92.2963675 78.3244445 88.9910974 96.5326837;
        72.290804 79.3390575 72.9533405 84.8734487 86.8259213 81.7115886 92.2827664 92.2972546;
        76.3439723 81.9968348 83.3227997 84.2684243 88.7104156 76.8911042 91.2993604 96.0547321;
        82.6485377 82.2301654 71.763236 87.0405227 88.2801913 80.1445582 89.7117308 94.0963551;
        78.1898215 80.6623949 72.8134283 82.6505579 89.3449029 78.7703504 90.9344613 95.7109375;
        73.1516262 80.0331956 68.4829245 83.2777101 91.2130394 83.2139642 89.4473983 94.4892543;
        75.1252446 82.7575214 71.8360599 85.6674179 94.298346 82.2469521 87.0101305 95.8490306;
        78.3013552 81.1048373 72.6633364 84.1753679 84.318994 80.5053786 92.8329392 92.2733583;
        83.2812948 87.7216396 69.7286983 82.5308397 86.4689941 77.4043986 88.5801018 94.9919619;
        77.6755329 85.4505135 74.6168899 83.1822812 89.7271875 83.1770897 89.7590487 96.4850467;
        72.4017201 83.0830941 70.3643044 84.4973343 92.04774 78.2009974 92.6918833 90.3304493;
        74.2737593 80.7872815 72.8917495 84.9347414 90.1736501 79.2407569 88.8976774 92.8602952;
        76.1075702 83.3247813 74.7449466 82.5819391 85.9964233 75.0185587 92.5245004 94.1002109;
        76.7280443 80.6183032 69.5957888 82.2078369 89.5539814 77.3049298 89.3354781 94.2969133;
        78.088918 80.5428892 72.9814152 85.0787497 90.2672321 80.555934 88.355751 91.441725;
        75.5563692 88.0493688 69.2100663 84.2529254 90.4213458 80.4205815 89.4695782 90.9526498;
        72.3723625 82.5750735 71.4766447 83.8665312 89.182578 80.2125567 90.5344099 94.2191065;
        ];
    case 5  % 多站点检出率
        h={'North','West','South','East','Coast','Hills','Lake','City'};
        xl='Method'; yl='Recall (%)'; pal='ember';
        D=[
        77.3947182 81.59264 77.027376 85.2768146 86.6780905 77.9134406 90.5064051 92.3078436;
        80.8275628 84.8521055 66.7101683 86.8518404 83.5147349 74.1708983 90.930888 90.6977746;
        75.4592792 82.3758552 71.0561941 89.4626224 85.6775452 81.3883447 90.7913473 95.0585992;
        77.8071621 86.4780417 70.502143 86.1373848 85.6704956 84.9376518 93.4772611 91.0927398;
        75.8003117 82.2925037 67.3454688 86.6013401 83.1648055 83.0189055 92.7799399 94.5935045;
        74.543844 84.2626628 80.7540673 84.4449257 82.930162 82.6100513 90.6862525 92.6518418;
        80.7825463 81.9413338 77.8942211 84.9290258 84.2969232 81.0129071 92.795515 90.6349878;
        80.9381527 86.1614443 71.835039 84.8165659 89.2600478 82.2667614 92.2768419 92.9489227;
        74.9915568 83.9827534 69.8269471 85.4151788 92.1912758 81.2925467 91.3043738 93.9484386;
        81.7415924 86.1465245 70.8855144 87.2511615 88.9707847 84.6399703 90.9555104 97.1322737;
        76.8051548 83.8613493 74.6018813 84.9948694 85.0250776 81.7495375 91.9664582 90.6401994;
        75.4510009 80.4969909 73.4061699 85.5862552 87.7312944 85.746188 90.9464563 92.4861314;
        76.4553943 85.6876343 72.3575044 86.2769732 86.8460732 80.590461 90.349624 94.6515121;
        83.903206 85.5354154 75.6546268 84.5232208 87.7205078 82.6688839 90.3422681 97.3783169;
        82.827752 83.7177328 72.5307519 85.137665 80.3015403 80.0189652 92.458739 93.1036913;
        76.4268874 78.6085912 68.579743 85.2309078 85.5147922 86.2431685 93.8164045 92.3804525;
        75.5902286 87.353726 72.8993483 88.8536781 85.0595693 79.8511826 89.7864467 90.1162879;
        75.9235388 85.7079853 71.7493608 86.0586226 91.2526814 77.0929095 91.5662739 90.6555685;
        77.3670545 82.5955202 72.1867831 84.2875756 86.4499553 79.4960432 91.2460229 93.1708795;
        77.8216423 83.6494127 77.8569339 81.5540854 87.3421762 76.5835907 90.510382 95.9630244;
        76.0753489 83.2718914 72.4211558 85.3401274 86.9628244 83.0587209 93.4763509 94.9913373;
        78.2695059 87.4257861 76.4547238 86.5450198 90.4798511 84.4028343 90.6311152 92.3551998;
        78.2960953 88.2616372 77.387152 88.7611527 84.5465941 78.2433454 91.4378983 99.4516862;
        76.1810999 82.5057653 69.6946291 84.4078782 84.3851346 84.2464487 93.340125 94.9267417;
        78.6111134 80.7066992 75.0801999 88.6720423 85.919608 82.8601765 90.8074745 93.1438495;
        80.3261119 85.0642704 75.2425131 88.8349495 86.0036792 83.1060891 91.0166042 94.6025076;
        ];
    case 6  % 抗扰任务完成率
        h={'PID','MPC','LQR','SMC','TD3','PPO','SAC','Hybrid'};
        xl='Method'; yl='Success rate (%)'; pal='bloom';
        D=[
        72.817217 86.4750305 75.7001279 86.6083235 86.907406 83.5151978 91.9266008 93.4078009;
        88.8521465 81.9136276 73.1879392 85.1213363 91.4131532 81.2311696 90.3948664 90.1266727;
        85.9597262 87.3450969 76.6295786 80.3324008 89.0475558 80.9513497 91.0791685 94.6414329;
        80.4922903 85.6546214 70.2815347 80.5891836 88.1428492 82.166002 90.0714191 94.1364083;
        77.947477 81.8556617 75.3732615 84.1351312 92.9271904 78.2852152 91.5674504 93.012149;
        79.6799869 84.7223367 75.1193516 81.8681315 88.5354268 82.688218 89.8099761 92.0291918;
        82.4294346 80.7207008 67.9132112 84.1054691 91.8580804 77.7851851 90.9467658 90.6311556;
        82.0110934 79.3754253 76.2288433 81.3451403 88.4329908 76.2596284 89.9375332 89.8273765;
        79.5325716 85.9301015 67.555796 85.9422258 88.5944009 83.3290045 90.5995635 94.5875577;
        81.1864761 81.4597003 72.9502202 84.1052439 85.817124 80.2693527 87.7776508 94.5613499;
        85.075119 84.9866894 77.5388457 85.4257966 93.4974335 78.838058 89.0029812 92.3798576;
        82.0219731 86.6235137 70.8416094 83.4830534 91.6968821 84.5851512 92.1507411 91.8037414;
        73.7789057 82.320126 80.2895623 84.9505944 89.2834737 80.7296314 89.9555527 89.1069992;
        74.6287744 80.9407916 65.2828927 85.036387 92.2762569 84.0347312 90.6923907 88.3903009;
        76.5405454 86.3831669 67.7520479 85.8881006 94.656419 81.6865982 89.588298 89.4658163;
        79.436616 82.0273321 75.9861511 84.7437965 86.2049478 81.2193814 93.0389524 93.3976347;
        76.2343402 81.7747912 83.4229808 85.2535056 91.2749035 79.7426565 92.5603788 90.954654;
        74.8499525 85.7945505 70.7681716 83.0457669 90.5969912 81.9569259 90.3512176 93.1528364;
        81.3252929 84.9747538 80.3958434 84.5402606 84.6108831 81.1453221 90.6086692 95.4539323;
        76.9482301 86.1142904 72.1505055 86.1772057 87.7560213 81.8269333 90.2072699 91.058494;
        75.2754233 83.7006502 73.8854449 87.4880087 88.5778154 83.0062802 93.793195 91.4657468;
        71.6578249 79.2746072 73.9768826 84.3777413 89.3865001 83.4019924 94.1717446 91.2491353;
        75.0021074 85.6881459 72.1078088 85.4493881 87.6555133 76.9331328 92.9657746 91.3413365;
        84.959821 83.0017064 79.7761513 81.0068866 90.2546082 78.2439031 91.8829144 91.9138653;
        78.6362799 79.7564524 73.0308959 85.4698778 86.3286514 83.8039615 88.2483867 93.0947397;
        84.4239659 82.6838022 65.1985355 81.5199561 89.5055282 77.9354133 92.1930389 93.5726193;
        83.9822044 85.0296945 74.5314482 85.3905287 91.560639 85.2400126 93.2980988 93.8288536;
        78.223838 79.1286898 72.9078144 87.0289928 88.0112447 83.0298259 91.0345173 93.6628952;
        77.8611755 88.3810578 72.3305293 86.5964542 84.8540808 78.1048221 88.2686651 89.5959752;
        80.6275031 88.3463808 79.4412563 86.7393574 91.0872843 83.9689039 90.652524 92.9818387;
        ];
end
end
