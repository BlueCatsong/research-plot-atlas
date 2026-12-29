function f = atlas_lollipop(scenario, palette, source, output, options)
% 排序棒棒糖与重复观测  /  Ranked lollipops with replicates    ·   lollipop
% 以全体均值为参照，对齐每组样本、均值和离散程度
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_lollipop(2,'balance',[],'myplot.pdf');
% 例  f = atlas_lollipop(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  准确率评测   /   ember   ·   每列为一种方法，每行是一次独立试验。
%   02  工艺良品率   /   mineral   ·   每列为一种方法，每行是一次独立试验。
%   03  任务完成率   /   thermal   ·   每列为一种方法，每行是一次独立试验。
%   04  多模型识别率   /   fusion   ·   每列为一种方法，每行为一次独立试验。
%   05  多站点检出率   /   mineral   ·   每列为一种方法，每行为一次独立试验。
%   06  抗扰任务完成率   /   spectrum   ·   每列为一种方法，每行为一次独立试验。
% 参考入口  https://www.data-to-viz.com/graph/lollipop.html  ·  https://github.com/mjskay/ggdist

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
o.visible='on'; o.dpi=450; o.figsize=[876 460];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='lollipop'; s=scenario;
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
mu=mean(D,1);sd=std(D,0,1);n=numel(mu);ref=mean(mu);
[~,idx]=sort(mu,'descend');
b=rowPair(f,a,n,.111,.543,.05);
xlim(a,spanPad(D,.125));rowFrame(a,h(idx),n);
plot(a,[ref ref],[.5 n+.5],'--','Color',[.26 .30 .34],'LineWidth',1.1);
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n);scale=max(.00001,max(sd));
for i=1:n
    j=idx(i);c=P(1+(mu(j)<ref),:);
    plot(a,[ref mu(j)],[i i]-.11,'-','Color',tint(c,.13),'LineWidth',2.8);
    plot(a,mu(j),i-.11,'o','MarkerSize',9,'MarkerFaceColor',c,'MarkerEdgeColor','w','LineWidth',.95);
    scatter(a,D(:,j),i+.19+swarm(D(:,j),.108),13,'MarkerFaceColor',tint(c,.57),'MarkerEdgeColor',tint(c,-.06),'LineWidth',.45);
    centerLabel(b,.155,i,sprintf('%.2f',mu(j)),9.7,'center',true);
    patch(b,.345+[0 1 1 0]*.38*sd(j)/scale,i+[-1 -1 1 1]*.175,tint(c,.52),'EdgeColor',tint(c,.13),'LineWidth',.75);
    centerLabel(b,.87,i,sprintf('%.2f',sd(j)),9.45);
end
plot(b,[.295 .295],[.5 n+.5],'-','LineWidth',.65,'Color',[.72 .77 .81]);
panelName(a,sprintf('Means and trials   /   overall mean %.2f',ref));panelName(b,'Mean                 SD');
xlabel(a,yl);xlabel(b,sprintf('%d trials per method',size(D,1)));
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
        xl='Method'; yl='Accuracy (%)'; pal='ember';
        D=[
        77.6516179 83.3125245 86.463411 93.7154349;
        78.8633515 85.9345077 87.0216954 92.9264547;
        80.1804003 86.4830417 85.1409208 92.392498;
        78.344553 84.6104586 86.3866642 92.3684874;
        79.7381861 80.225548 85.7194058 89.4005185;
        77.3485764 80.302045 88.1498522 95.2851964;
        80.0137388 84.0763972 86.7223702 91.3976698;
        75.0242475 86.170081 86.5103555 93.4028526;
        80.6209168 83.005233 87.3446175 92.5525768;
        81.7398103 86.4276072 88.6768409 91.2986431;
        76.0383766 83.8384895 88.2843866 93.7688837;
        80.6065577 82.0089321 89.3251871 92.2710982;
        ];
    case 2  % 工艺良品率
        h={'Line1','Line2','Line3','Line4'};
        xl='Method'; yl='Yield (%)'; pal='mineral';
        D=[
        85.6371442 85.3642016 93.7581551 84.6048505;
        90.5277027 82.7261384 94.1920221 84.8942476;
        90.1253058 81.8144423 94.833572 86.5417532;
        92.6750122 82.5027212 95.8318775 83.0337747;
        94.2557029 86.842831 93.7430106 84.0006743;
        93.2885972 85.6156465 94.8603787 84.1577601;
        89.883265 83.0068326 95.514076 84.7253153;
        89.477561 84.0768297 91.1403913 83.6927605;
        86.2825818 84.2988501 91.6246018 80.0445827;
        92.8176005 87.014764 91.5136277 84.6224714;
        93.2763851 82.5600785 93.5368513 86.7827953;
        91.2771267 87.1542398 92.4862074 81.361795;
        93.3458367 86.0370646 92.8896616 85.0216782;
        91.8304049 86.5678606 93.6527531 87.047272;
        93.5274764 90.0201042 92.0748303 83.4800971;
        91.3213036 85.9281436 92.1490308 83.7318812;
        89.4539046 84.6811679 93.9417041 83.3064921;
        88.2277344 82.4392088 93.0404575 84.1344167;
        ];
    case 3  % 任务完成率
        h={'Arm1','Arm2','Arm3','Arm4'};
        xl='Method'; yl='Success rate (%)'; pal='thermal';
        D=[
        70.1202685 82.3452928 93.5764893 85.5992844;
        69.193131 81.2904059 94.0063399 88.611771;
        71.3699395 84.1245775 93.4214497 87.3238994;
        69.6902245 83.077048 93.4849682 89.5765169;
        72.3645965 80.8914768 93.8719881 88.0631578;
        69.1021405 80.7315 93.6338869 83.4777584;
        68.4479738 81.1488739 93.5183991 90.43013;
        70.304653 81.8643501 92.7031248 86.896125;
        70.1904807 83.9019687 91.2713089 85.2260436;
        66.3108794 82.2937711 95.1145464 87.1226638;
        73.8855169 84.291168 93.020261 88.4512478;
        70.0179233 80.1730078 92.6876829 87.512086;
        70.6964801 82.2591786 93.4100922 87.0025703;
        73.2679717 83.3135194 94.5896879 88.7456504;
        74.3393137 80.3002008 93.1540164 89.5456297;
        71.0432041 82.3444567 90.1271915 86.3888419;
        67.7462365 82.0451764 93.8009748 87.4436374;
        70.6291728 81.0734163 91.1058286 84.4053423;
        72.8997176 78.3310791 94.9592423 86.8950195;
        73.4197395 82.5241047 92.9402501 85.9904074;
        73.411216 81.1754713 92.1402051 86.7599722;
        69.7711023 82.4559943 93.5276541 85.451851;
        70.730043 82.4919716 94.5345656 88.3305106;
        65.5934835 81.1528741 92.5730298 87.9206841;
        ];
    case 4  % 多模型识别率
        h={'SVM','RF','KNN','LSTM','GRU','CNN','TCN','Fusion'};
        xl='Method'; yl='Accuracy (%)'; pal='fusion';
        D=[
        74.3598462 82.4142337 72.0790243 83.5090241 87.3654735 80.3190779 92.751785 88.8295268;
        78.4000917 86.9910845 73.8145959 86.8452084 94.3639314 80.8511314 92.6712085 91.609469;
        81.059387 79.9767285 72.0148781 88.3836331 89.8049448 88.0226144 91.6889594 88.6012065;
        79.2946337 87.1590567 73.9709257 88.1813491 89.4901121 80.4275635 90.7587279 93.0535299;
        76.3365022 84.073115 76.9861905 88.4882983 89.0808236 81.0407126 90.914989 92.1418189;
        78.8341087 86.4560773 78.7922351 87.7364144 87.804811 85.8698916 91.8067843 92.4873283;
        76.5292078 84.7253868 67.6968724 85.5620276 93.9283772 81.3663198 87.8544476 94.6135198;
        77.2443427 81.1705437 72.0717081 85.7652952 90.9099766 80.4170907 91.0852282 92.2791586;
        82.9498379 86.0439894 69.7690374 88.1192119 91.5419002 82.1013349 91.0615784 93.6148022;
        82.0410875 84.2571392 73.1939326 84.4421813 86.1505602 85.1412739 89.3128826 94.8526581;
        80.1089825 85.8823077 78.5891412 87.2225603 91.1433478 82.8676714 90.4639387 90.4414845;
        81.4462585 84.912659 75.2979895 85.8822882 88.6480835 79.9632872 91.4064544 93.3327091;
        83.8218109 80.4723296 76.801054 87.7047404 91.4684493 79.4942345 90.2264831 90.9836104;
        83.6303713 88.2117119 79.1281238 85.0250183 88.2224683 86.9910625 89.7517068 90.9781229;
        84.550218 85.5571101 70.6681937 86.2848421 89.4760088 82.5090261 89.7838965 92.8188447;
        77.0114263 85.9210822 73.8942878 87.0839255 87.0386736 82.9884168 90.3011169 88.4970133;
        86.436665 86.25102 70.4601246 86.3088955 87.7722504 85.6675396 90.2406064 93.600858;
        79.4542306 79.5834129 76.4619936 86.4171131 89.0562965 82.4926379 91.6145658 91.0563908;
        73.9710282 81.2387005 69.8254995 86.6076606 87.1919477 84.0050988 90.7153675 90.822771;
        78.5304577 80.1774902 66.070409 89.1235845 94.3054534 78.8554825 89.3543468 90.0932705;
        78.7576322 84.2142446 71.6023193 87.7042741 92.7681397 80.0347271 92.1420461 94.483605;
        81.8171737 85.2072634 69.0600047 88.1103392 92.169051 83.2173224 92.5881946 89.8123305;
        ];
    case 5  % 多站点检出率
        h={'North','West','South','East','Coast','Hills','Lake','City'};
        xl='Method'; yl='Recall (%)'; pal='mineral';
        D=[
        84.0504012 84.1077988 73.6462866 88.3691267 88.5939019 77.3495424 89.8228084 89.8309834;
        78.6553917 84.3398405 70.44011 85.7859921 90.338143 82.3381013 90.5775754 91.9395811;
        80.4349156 76.9813544 65.4901066 87.0872784 86.4437331 86.0174722 88.0638472 96.3875052;
        74.2291714 91.5502469 70.4271107 86.3762465 94.5106477 82.7345588 90.2151531 93.9774869;
        80.4343644 84.6677006 72.2545605 88.323933 89.9122154 85.2365232 89.2066361 95.4125467;
        77.6100384 81.1122432 64.0556545 85.4918884 84.4051399 78.259479 88.8532786 93.4504806;
        77.3005322 83.6686915 69.4508301 88.17218 85.1381783 82.1715206 88.6241167 95.2563787;
        79.2099192 82.5751638 79.096565 84.6688097 94.0289192 73.5763012 88.2301774 95.7056004;
        78.5257886 78.5477659 72.2206413 84.7123291 81.9619525 79.0179735 89.2420221 95.9804244;
        87.3972248 88.8178498 70.6991974 88.565094 89.5449761 78.3572468 89.6643696 94.9480747;
        82.6773824 79.0098287 69.251932 87.1730225 90.951191 82.9642628 87.3958447 94.5221884;
        78.4767557 85.1662076 73.8352456 86.766669 88.1540943 81.1780526 91.0596691 94.6327352;
        78.8493699 87.9178016 69.2720618 84.8482908 93.0362638 83.3328159 88.4610237 95.6287479;
        76.2976055 84.8135175 76.4982785 85.735687 88.4018474 82.2748292 88.5825536 94.1076767;
        78.8399787 83.2332636 67.5720948 85.1626348 89.4236462 80.8644527 88.0575947 94.2180531;
        74.6434013 85.4493663 68.9294176 82.9338747 92.167627 85.2884302 89.9223723 94.419947;
        76.6566991 80.5578524 72.4599743 84.7384832 88.3046254 81.7467931 89.970781 92.2619409;
        80.3768032 83.3322931 64.3006436 85.6504957 80.6848703 81.7873269 88.4459474 94.2764321;
        84.7974559 88.2383158 62.2381312 87.2533228 90.5731053 85.052818 92.1545903 98.6773526;
        76.3878472 83.0545938 71.2350079 84.7116339 91.0460114 81.3169175 88.4771212 94.822427;
        78.9662814 84.3770984 72.2973442 87.0197724 89.9191155 80.5829513 90.141646 97.2777535;
        75.6469029 84.3819868 70.5007762 82.5104816 92.6808567 86.0906355 88.8791146 93.6365994;
        80.7491253 87.0592584 68.264617 86.665818 86.5932 79.9576023 88.4043297 95.8600944;
        76.1505708 85.2213322 68.4633077 86.0032436 89.1046912 79.6753151 91.0556558 89.5175436;
        77.8001712 89.3919843 69.631413 86.1956357 89.5833482 75.9595462 89.2733484 90.9074662;
        78.9289745 80.9813673 64.6212872 87.237171 85.9238709 77.0658329 88.0415504 95.6793863;
        ];
    case 6  % 抗扰任务完成率
        h={'PID','MPC','LQR','SMC','TD3','PPO','SAC','Hybrid'};
        xl='Method'; yl='Success rate (%)'; pal='spectrum';
        D=[
        71.812175 79.8484466 75.1978368 81.3755256 86.2134462 81.9415511 88.7288092 90.1946994;
        78.8308658 84.6449909 70.3474938 87.3054881 82.9609574 79.9120085 89.4308573 93.0205417;
        76.8465813 78.9810662 80.9902341 85.3480423 84.0809723 74.0118107 88.5691999 92.2753758;
        83.0526403 78.9524222 79.6651278 86.7597911 89.5011671 73.1202148 88.7679061 92.1049533;
        81.2107632 76.4582241 71.7016765 83.3748534 83.6577764 75.0622442 89.237195 94.3182536;
        75.0757486 81.6578189 76.5796069 89.013135 86.452686 79.2992015 86.812834 94.4506662;
        76.7774204 81.9562041 72.6546474 85.6513532 87.8675306 80.7235733 88.4711306 91.8303641;
        77.4464325 82.3825304 69.2561221 85.7838109 81.7278726 81.9370411 90.2532495 92.3400736;
        81.5748188 80.9931262 75.8758482 85.6072277 87.9890654 81.1745566 90.6293789 91.1821629;
        79.4879865 80.6533546 79.5881239 87.9459821 90.866115 78.410691 89.0633109 95.287614;
        78.9887563 82.8358976 71.9399025 84.6826482 87.939751 75.1985212 88.3076143 91.5999863;
        85.3289054 81.7922074 85.0368415 85.0821918 85.7258237 79.7480648 90.1527753 95.2383563;
        83.9239478 84.2976561 73.9850357 87.3245212 90.8631736 78.5047531 90.7457912 94.4857543;
        77.3158966 79.1247828 75.393412 85.386105 87.8035106 79.7474329 89.1236171 94.4466394;
        81.2274187 84.2705754 71.3647064 83.5898764 88.8591059 81.0940255 89.2446711 93.3879086;
        78.5678936 82.3082597 82.3840401 87.0714728 88.7573152 82.1793587 89.2563696 95.4849116;
        81.1938683 79.6369302 70.9438641 86.8130372 90.7502715 77.5420281 87.4181424 95.1415072;
        82.6857247 83.3141361 68.831343 84.4933664 92.7011422 77.7386839 90.3585186 93.3702524;
        77.7914637 82.845062 71.6845766 83.5477433 83.5136654 82.5532225 87.9614823 91.3101057;
        80.936628 80.9174924 71.9566102 84.8133556 91.5226142 79.4861137 88.6229446 91.8671636;
        72.5598398 79.1822414 74.8454579 84.6809054 85.5222572 73.3597991 90.2870247 94.6275493;
        79.4998413 83.4699783 79.9189795 82.4520732 82.1810284 74.9752191 89.7844008 92.2573567;
        80.0576656 86.590428 70.629135 86.9138608 89.7424292 80.439427 90.6139317 94.7833045;
        79.8059883 80.8139119 72.125435 88.0499757 91.6607087 83.1005 88.6109659 94.2506679;
        78.9205099 86.9979107 70.559708 84.6691976 87.0978528 77.2087929 91.0987099 91.689367;
        78.8124101 82.3784326 74.1118775 84.0125883 81.2058355 75.832022 91.0539112 96.2031851;
        79.0745943 86.8994502 71.1872841 86.4791823 83.3289767 83.4240242 91.7707372 94.4565866;
        74.8115526 77.0465501 68.5482347 89.1184057 85.994522 80.3438935 88.904494 95.3547621;
        71.7791952 83.7276234 72.2082057 86.6829255 88.2206116 78.5935475 88.2034835 92.5814727;
        74.7640881 85.8038855 69.8085918 86.6516474 85.946663 78.0848264 88.5973232 93.9389574;
        ];
end
end
