function f = atlas_horizontal_bar(scenario, palette, source, output, options)
% 横向排名柱与波动  /  Ranked bars and dispersion    ·   horizontal_bar
% 零起点绝对量与标准差并列，区分均值和稳定性
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_horizontal_bar(2,'balance',[],'myplot.pdf');
% 例  f = atlas_horizontal_bar(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  准确率评测   /   prism   ·   每列为一种方法，每行是一次独立试验。
%   02  工艺良品率   /   ember   ·   每列为一种方法，每行是一次独立试验。
%   03  任务完成率   /   mineral   ·   每列为一种方法，每行是一次独立试验。
%   04  多模型识别率   /   ember   ·   每列为一种方法，每行为一次独立试验。
%   05  多站点检出率   /   bloom   ·   每列为一种方法，每行为一次独立试验。
%   06  抗扰任务完成率   /   fusion   ·   每列为一种方法，每行为一次独立试验。
% 参考入口  https://matplotlib.org/stable/gallery/lines_bars_and_markers/bar_label_demo.html  ·  https://www.data-to-viz.com/graph/lollipop.html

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
o.visible='on'; o.dpi=450; o.figsize=[861 446];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='horizontal_bar'; s=scenario;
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
mu=mean(D,1);sd=std(D,0,1);n=numel(h);[~,idx]=sort(mu,'descend');
b=rowPair(f,a,n,.11,.501,.048);
lim=spanPad([mu 0],.22);if min(mu)>=0,lim(1)=0;end
xlim(a,lim);rowFrame(a,h(idx),n,false);plot(a,[0 0],[.5 n+.5],'k-','LineWidth',.8);
xlim(b,[0 max(max(sd),1e-10)*1.31]);rowFrame(b,{},n,false);
for i=1:n
    j=idx(i);rgb=P(1,:);v=mu(j);
    patch(a,[0 v v 0],i+[-1 -1 1 1]*.3015,tint(rgb,.15+.43*(i-1)/n),'EdgeColor',tint(rgb,-.15),'LineWidth',.75);
    offset=.012*diff(lim);ha='left';if v<0,offset=-offset;ha='right';end
    centerLabel(a,v+offset,i,sprintf('%.2f',v),9.45,ha,true);
    plot(b,[0 sd(j)],[i i],'-','Color',tint(P(2,:),.42),'LineWidth',2.75);
    plot(b,sd(j),i,'d','MarkerSize',6.6,'MarkerFaceColor',P(2,:),'MarkerEdgeColor',tint(P(2,:),-.2));
    centerLabel(b,sd(j)+.066*max(sd),i,sprintf('%.2f',sd(j)),9.45,'left');
end
panelName(a,'Ordered means');panelName(b,'Standard deviation');
xlabel(a,yl);xlabel(b,sprintf('SD   /   n = %d',size(D,1)));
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
    case 1  % 准确率评测
        h={'CNN','SVM','LSTM','Fusion'};
        xl='Method'; yl='Accuracy (%)'; pal='prism';
        D=[
        73.2044843 84.6317809 84.9212645 95.2240105;
        80.1002471 85.0450493 86.2633085 92.8583055;
        72.3974506 83.3460456 88.3969922 95.2353945;
        81.6968889 84.8717868 85.966311 90.5318182;
        75.6235679 86.2600959 87.7329434 94.3704997;
        79.8164953 80.6381599 87.2379846 94.5312355;
        74.9472075 83.3304869 85.6446834 90.6028204;
        74.4919036 83.2718781 85.8836868 92.8571838;
        77.8604282 84.7936536 85.2078279 93.5728831;
        82.3072227 83.3244657 85.0676185 90.0299267;
        80.4103384 87.264761 85.7692127 92.6247416;
        80.126539 82.4500787 88.3171786 95.7048149;
        ];
    case 2  % 工艺良品率
        h={'Line1','Line2','Line3','Line4'};
        xl='Method'; yl='Yield (%)'; pal='ember';
        D=[
        91.5090375 82.2050606 92.0207432 83.1094034;
        89.0489494 85.8289766 94.2027621 80.8176275;
        89.7899348 87.3425934 90.9543113 83.9817392;
        87.4799028 85.8846807 95.2568564 83.7160023;
        88.9604354 86.1274889 94.5020073 84.1396159;
        90.4192698 80.4637039 93.7004951 82.7240425;
        93.5413891 83.4546221 91.5798883 84.7059944;
        89.6872096 87.1211622 91.4689831 87.811881;
        93.0376555 86.2344601 97.5877486 84.3229642;
        89.0104342 84.9704196 94.7812944 83.3826591;
        93.3297757 85.0736323 92.3025722 85.2710496;
        90.6051363 85.6821231 92.7154821 84.4473872;
        91.2990792 89.6543014 93.5206439 83.9278224;
        88.9144271 87.2340434 94.1879863 83.752735;
        88.0902044 85.0525392 92.7318145 85.2550709;
        86.8290699 82.1724756 91.5278206 85.3104744;
        95.7465227 82.1701145 92.5503384 85.1392542;
        91.967363 83.5754552 92.3728966 83.3629577;
        ];
    case 3  % 任务完成率
        h={'Arm1','Arm2','Arm3','Arm4'};
        xl='Method'; yl='Success rate (%)'; pal='mineral';
        D=[
        67.2012131 80.5180591 93.3090213 87.4782134;
        66.3853798 85.4386409 92.9527318 89.0203009;
        66.2930003 82.2516122 94.2443371 88.0308847;
        69.4265583 82.6979513 92.6717246 88.3129344;
        68.2068317 81.7097981 89.1007044 85.6163285;
        68.0934089 82.6043328 91.4601555 87.8915287;
        68.7470552 80.7836142 93.9490657 86.9767337;
        68.4764325 80.9029368 91.7977484 89.6016431;
        71.2837685 83.7576756 94.0978583 90.5208291;
        71.8678703 83.7676015 92.8819425 86.0449088;
        67.6643858 82.7136921 94.1513869 85.9303524;
        69.7053368 79.2132952 90.776303 86.0236152;
        70.0919359 86.6739055 91.7824571 85.5297268;
        69.8657093 84.2268937 93.6638024 89.527447;
        68.6896353 81.4977111 92.1158757 89.1625375;
        70.0802309 80.2557875 94.9212676 89.4841042;
        71.4833973 81.7833512 92.1946837 86.2935558;
        70.7484972 80.2318638 92.0410861 86.9994967;
        69.4834528 83.8974802 93.4711551 89.4068721;
        71.732716 81.9837215 92.9523668 87.6410072;
        70.9196782 76.4553051 90.3509536 86.1310866;
        74.3248116 85.6631652 93.1798381 91.0322339;
        69.7435121 79.8082413 92.0248648 88.1944801;
        67.3193094 81.5862693 91.0926801 87.6226889;
        ];
    case 4  % 多模型识别率
        h={'SVM','RF','KNN','LSTM','GRU','CNN','TCN','Fusion'};
        xl='Method'; yl='Accuracy (%)'; pal='ember';
        D=[
        79.3192402 85.8590716 69.194854 85.3843231 91.9805813 78.3004182 91.8721514 88.8596318;
        76.9622956 85.5698687 78.3808132 82.5900877 89.1148525 83.5919457 89.2925365 90.9891935;
        73.393205 87.8250522 65.5608529 85.5487835 90.0883919 85.9638808 90.0640388 90.0756264;
        83.3394893 81.2627282 70.0978042 83.1875876 94.0132119 78.549262 88.9671542 86.5328503;
        79.6224567 82.6222647 72.8922085 83.6739917 95.378362 76.0069311 90.4686931 91.1342114;
        78.0200977 86.0431967 71.5097055 80.6665752 90.7171193 83.7540386 91.0633722 89.6992193;
        75.2119611 86.7913912 75.4904101 80.7821439 90.3301159 84.2280215 90.6456536 87.892782;
        78.3187936 87.8563629 65.6088038 84.2143363 91.5187923 75.5831769 87.8893907 90.3742683;
        76.278426 79.7391102 67.810628 82.6619671 89.0694069 80.5064924 88.1610038 89.7684054;
        78.9821096 85.2064587 75.8867689 83.2300516 88.9372218 82.6445886 90.4361223 87.0053325;
        74.5910724 85.8701025 69.1200816 85.4205043 92.2481003 80.2976158 89.7768083 89.6143803;
        78.706408 85.4712194 67.5533224 84.8481112 92.9113287 89.2737995 88.8925296 91.772464;
        77.1283974 85.8418388 73.8626387 82.7839486 93.1704919 79.868029 90.218242 91.6516155;
        74.1460079 89.174103 73.3030999 83.3730328 92.0754197 83.3568022 90.8801892 88.8711151;
        76.5762596 83.9079837 67.5801411 84.9733968 91.437185 81.6570422 89.0204219 90.9422822;
        72.6157707 79.847528 71.782815 85.7804284 84.3468786 83.3832409 89.3942736 89.5824586;
        72.1290838 86.9155273 69.1845651 86.9683054 93.0217314 83.195761 87.8782135 91.167543;
        73.2610421 85.1783787 71.3600323 84.9622233 90.0292191 83.0567753 88.5107153 89.7569563;
        78.3288222 83.2245572 71.2769759 87.5084049 85.5385315 85.1329401 91.8821362 90.7231346;
        77.7894746 84.8077016 72.0865983 80.9552383 87.7228561 81.3552358 91.7677237 92.1722436;
        72.7571363 87.1008636 78.3449448 82.4305024 86.748019 83.1234695 90.7960422 89.3636994;
        80.3877997 83.6090102 75.1869609 80.0889597 87.8707258 80.8883733 88.6802971 89.4839481;
        ];
    case 5  % 多站点检出率
        h={'North','West','South','East','Coast','Hills','Lake','City'};
        xl='Method'; yl='Recall (%)'; pal='bloom';
        D=[
        77.6048463 87.7724994 72.761378 85.9205024 89.2836136 82.1476665 88.3750219 94.0628045;
        80.1458699 82.7815915 66.3216153 83.9753267 90.0693099 81.883957 88.2896754 94.1398183;
        84.002952 83.9854017 72.6291014 87.4926574 88.5135283 77.9187412 91.7724578 90.3202348;
        84.6684601 84.029226 72.4626926 83.6046691 89.1417273 86.1750693 86.2432615 92.78876;
        74.7156202 84.6768567 74.4484912 87.2240703 88.8169548 79.7993753 87.5472702 88.8688111;
        78.9787304 83.5530103 70.1753367 86.3576763 87.8116465 77.8661479 90.4286238 91.800531;
        81.5295022 85.0597119 66.7030693 87.8067133 90.8519693 82.2436054 90.6895234 91.8966702;
        81.5922339 77.6463451 74.0133762 87.309661 85.9342109 76.7452815 89.4061615 89.8888794;
        81.6711844 87.1878513 71.8287131 86.0051827 89.0666374 81.237518 86.3245982 93.3619997;
        82.6997619 83.4625886 75.0285877 85.3140613 88.3263185 81.8338949 83.9212001 92.1028279;
        81.7661332 85.1444018 80.3508899 84.2056515 90.7776788 81.8690956 86.2041443 91.0875662;
        77.0253475 83.1674123 72.4129804 87.2648547 88.3918034 79.5492971 88.7486829 89.7637278;
        81.3156348 87.1729229 75.7004088 85.891038 85.7239956 79.6837744 85.4322521 95.6578476;
        76.2215682 88.1712978 76.1753521 89.6318886 89.1980451 79.7226476 87.1757888 92.4374062;
        79.4915016 87.6573656 77.0520312 88.2979465 91.7306091 84.1825171 89.3643547 93.3275631;
        79.006915 82.0813173 67.855541 87.4688293 90.2365516 78.9468828 89.8111949 91.2119296;
        82.991742 83.0065493 70.5443937 84.0088102 85.6802923 77.9265566 88.820181 90.9332868;
        80.7020413 81.321107 66.0194063 82.4941417 86.3947807 78.6829428 86.2855863 90.7525282;
        82.1618538 89.508992 73.3331611 86.5274343 93.1721689 83.4302735 89.1675037 90.9125368;
        86.3004159 82.0500352 71.8365866 79.759322 91.8430423 78.6075002 87.0795921 92.0375554;
        82.9804108 83.0081627 72.9338735 83.5837873 87.6856319 79.3167133 86.4154712 92.9632524;
        77.9034897 84.0669081 76.0571268 84.1436336 89.8807164 83.6359812 85.9998262 90.8395707;
        79.9209763 83.7867431 83.3971876 84.2338379 91.3701577 81.4765538 88.3821709 93.2433983;
        81.4223547 88.171157 69.9591727 87.1747944 91.8341013 81.6899442 90.9216757 93.4935733;
        80.5610721 82.6538646 70.3381358 85.7296872 88.0036702 77.5331322 86.0177791 96.2507532;
        73.0377021 82.9431617 71.6067439 86.0679674 84.9408661 86.243281 87.6414959 94.0068666;
        ];
    case 6  % 抗扰任务完成率
        h={'PID','MPC','LQR','SMC','TD3','PPO','SAC','Hybrid'};
        xl='Method'; yl='Success rate (%)'; pal='fusion';
        D=[
        74.9514099 84.9277715 68.4322325 88.032585 84.325884 83.2536785 89.4170952 93.6472745;
        77.1558288 83.7322136 66.8290081 84.3141377 83.3351439 87.783024 90.7481713 88.021928;
        79.5899487 85.5765378 74.9359238 81.1090529 82.4550068 82.7101464 88.0815823 90.38034;
        79.056158 84.8920356 77.5461113 81.9040663 85.8248733 80.5849201 87.9574527 92.401204;
        83.2999671 84.8391697 73.6717933 82.2964505 85.9395455 79.5152018 90.6068297 91.579569;
        80.842286 82.1936108 76.1486261 83.2800823 90.9233916 79.8684803 90.4223737 90.1873743;
        75.9028881 83.9764438 75.1385771 82.9873089 86.1573597 83.3887015 90.959905 93.0858212;
        79.8645042 84.2791982 74.6908864 81.1282282 91.5435365 82.1541993 87.5291575 93.6735913;
        77.0492673 86.2877939 73.4627127 79.9705858 88.3918698 81.4672114 88.4843893 92.9734741;
        77.3885094 86.1553571 75.0494949 81.9590454 86.900063 78.9506403 89.4373912 94.05474;
        78.4273799 83.4992889 68.529752 81.5049665 88.3178637 80.8290976 89.5363536 91.3203464;
        76.4667017 84.2211186 76.2046127 83.8743791 85.1077863 81.6553984 92.0862211 93.5019977;
        79.5186639 85.1636594 72.1126007 83.5623774 87.0623143 81.5323281 90.0646353 91.5476314;
        79.6528889 80.2731151 77.358468 82.4049035 83.89644 88.4638005 89.9615607 94.2280648;
        82.987524 78.0519167 72.7455945 82.8675873 86.9964638 77.488799 90.1163071 94.5043074;
        78.7505505 82.0643957 76.7216832 81.9938739 85.1285576 80.5099006 88.4057182 92.8300898;
        82.0560034 81.4237294 74.0192053 82.8845085 87.4772288 83.5230679 89.4648733 91.0195053;
        74.768486 80.4952079 79.0158217 82.0455152 82.8336902 82.9990925 90.0137152 92.4824203;
        73.7051815 79.0847849 76.5840842 84.6314075 84.6775194 78.8872697 87.9058107 95.988354;
        76.0236093 78.6355002 75.6239922 83.9371847 86.1878845 83.1303035 91.0819799 91.8175795;
        77.0167717 82.0280022 78.3229927 84.604072 91.1866286 80.931423 88.9892473 94.1090016;
        81.6746033 82.9600234 70.3737235 83.0935586 85.5963455 80.9615924 91.4992998 88.8637674;
        76.4471561 81.6412985 66.4702011 78.3815941 87.7239614 86.6369914 87.9728113 92.8361959;
        72.6601824 82.8959008 70.2609552 81.3385606 89.380867 86.6020383 88.9354348 90.3943664;
        79.2042924 85.94454 76.6258405 81.8612519 86.9527797 80.769406 89.4075331 91.8990372;
        74.4947319 83.3282277 72.0922698 84.7454371 88.8608075 80.7383002 87.7541634 92.8823022;
        79.5361953 81.90417 70.788846 82.6502171 87.0719753 75.1986238 88.2028056 89.758268;
        77.7016042 85.9816572 71.700637 82.9827978 89.4476608 80.2172378 88.6637478 95.1053832;
        79.0547797 82.5276222 73.4460468 84.0066852 88.7096515 82.5036684 90.2311437 89.4973591;
        79.3490289 82.7678275 68.2564423 81.1550931 83.0011582 85.5703977 89.7894458 94.1544726;
        ];
end
end
