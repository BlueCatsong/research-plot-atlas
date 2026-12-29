function f = atlas_pareto_front(scenario, palette, source, output, options)
% 帕累托前沿与效率损失  /  Pareto frontier and shortfall    ·   pareto_front
% 以相同时延预算下的最佳准确率为参照，显示候选落差
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_pareto_front(2,'balance',[],'myplot.pdf');
% 例  f = atlas_pareto_front(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  时延与精度   /   wash   ·   每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。
%   02  高精度饱和区   /   balance   ·   每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。
%   03  资源受限方案   /   tide   ·   每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。
% 参考入口  https://github.com/plotly/plotly.py  ·  https://github.com/thomasp85/patchwork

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
o.visible='on'; o.dpi=450; o.figsize=[940 467];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='pareto_front'; s=scenario;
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
sel=frontIndex(D);x=D(:,1);y=D(:,2);gap=zeros(size(y));
for i=1:numel(x),gap(i)=max(y(x<=x(i)))-y(i);end
a.Position=[.089 .164 .393 .70];b=axes('Parent',f,'Position',[.606 .164 .357 .70]);hold(b,'on');
scatter(a,x,y,25,'MarkerFaceColor',tint(P(2,:),.42),'MarkerEdgeColor','w','LineWidth',.55);
[xx,yy]=stepCoords(x(sel),y(sel));plot(a,xx,yy,'-','Color',P(1,:),'LineWidth',1.6);
plot(a,x(sel),y(sel),'o','MarkerEdgeColor',P(1,:),'MarkerFaceColor','w','MarkerSize',5.5,'LineWidth',1.28);
for i=1:numel(y),plot(b,[x(i) x(i)],[0 gap(i)],'Color',tint(P(2,:),.4),'LineWidth',1.45);end
scatter(b,x,gap,25,P(1+(gap>0),:),'filled','MarkerEdgeColor','w','LineWidth',.54);
for ax=[a b],xlim(ax,spanPad(x,.06));xlabel(ax,xl);set(ax,'YGrid','on','GridColor',[.84 .88 .92]);end
ylabel(a,yl);ylabel(b,'Accuracy loss (percentage points)','FontSize',10.3);
panelName(a,sprintf('%d nondominated configurations',numel(sel)));panelName(b,'Gap to the best feasible accuracy');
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
function [xx,yy]=stepCoords(x,y)
xx=repelem(x(:),2);yy=repelem(y(:),2);xx=xx(2:end);yy=yy(1:end-1);
end

function selection=frontIndex(X)
[~,idx]=sortrows(X,[1 -2]);selection=[];best=-Inf;
for j=idx(:)'
    if X(j,2)>best
        selection(end+1)=j;best=X(j,2);
    end
end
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
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 时延与精度
        h={'Latency','Accuracy','Memory','Energy'};
        xl='Latency (ms)'; yl='Accuracy (%)'; pal='wash';
        D=[
        1.12727707 81.5992542 5.28489979 7.46603616;
        1.19472788 82.2021071 9.48551666 7.43106071;
        2.04072445 82.8018704 11.296018 6.66861919;
        2.1498592 84.3179604 7.11150041 6.68668228;
        2.1720191 84.2826291 5.9662587 5.93556505;
        2.64790442 84.1829936 6.54632703 5.53417053;
        3.16428713 83.8329734 8.81081973 8.22139402;
        3.45335676 84.3382311 7.76988055 6.68483043;
        3.68135436 86.9849815 10.7364175 8.70279866;
        3.96427269 85.5034651 12.1118501 5.54163108;
        4.31427585 86.3934271 9.99666623 9.40974913;
        4.57057629 87.4284441 13.4844179 8.39586949;
        4.73276161 87.3642626 13.6770138 5.80559742;
        4.89632687 86.7381588 10.4492238 8.076031;
        4.98770542 87.9959325 10.5917148 6.5079004;
        5.60361829 88.2017391 14.2423048 10.0645091;
        5.89763192 87.44473 11.8773822 7.5204263;
        6.02670021 87.5303441 11.3042507 10.1732198;
        6.24339472 88.3012806 14.698324 8.86233413;
        6.31552628 89.3949785 11.3356785 7.64443675;
        6.49096596 87.9999617 10.2121501 8.38357893;
        6.81626188 90.477812 14.8417987 9.01680267;
        6.87473264 88.9457771 11.3225912 8.01470596;
        7.14145834 89.6688152 13.4644302 10.2979904;
        7.54209145 89.6815998 14.4987245 8.92864285;
        7.62801735 88.9209843 12.2607554 8.41393031;
        8.28690922 91.0742202 11.333808 7.41766001;
        8.653882 90.3273045 13.5772837 9.5580686;
        9.03555669 92.2535603 15.3802582 8.08005608;
        9.72620586 90.6702828 13.2221975 9.00195765;
        10.0412305 91.8654903 14.7301698 12.8114277;
        10.163544 91.5886529 16.3343401 12.9115096;
        10.6322517 92.7361352 12.9328116 9.10010505;
        10.8485917 92.6522839 15.5742349 10.2781845;
        11.3681418 92.3804075 13.9690851 9.20287192;
        11.3879011 92.1100528 16.046608 11.2333331;
        11.4767928 92.7527868 17.8976399 9.19722856;
        11.681513 92.2694866 15.4330028 12.2245888;
        12.2327861 93.3740711 16.292308 9.30261314;
        12.5507669 94.1411933 14.516624 12.533372;
        12.895563 93.4541589 18.3071481 11.1423752;
        13.2946264 93.0150205 16.8585859 11.3989808;
        13.7006503 93.0234651 19.879559 10.3560363;
        14.0844212 94.7017095 17.8948098 13.0991182;
        14.6182811 94.2671435 16.7660898 13.6196545;
        15.5080586 95.0701337 17.8560112 14.7924803;
        15.7375707 93.28485 19.7700907 13.8474682;
        15.8521291 95.2460674 17.4067554 13.7659302;
        16.0718942 93.5317044 20.7099787 14.1345907;
        16.657261 95.1471701 17.5989192 14.0235599;
        16.9620393 93.7215361 19.2111177 11.9131556;
        17.4180808 94.9343565 19.3371194 14.5036083;
        17.7129091 95.1726093 19.140522 15.730885;
        18.113897 93.7987808 22.4065617 13.6787613;
        ];
    case 2  % 高精度饱和区
        h={'Latency','Accuracy','Memory','Energy'};
        xl='Latency (ms)'; yl='Accuracy (%)'; pal='balance';
        D=[
        1.17870255 83.8211613 10.615662 3.7829761;
        1.32016524 82.9270494 9.71506535 4.58994737;
        1.66495364 86.5011592 7.64685145 6.07028206;
        2.65201937 89.0549366 7.72235146 6.34467743;
        2.75257381 89.9138991 10.9511505 8.871761;
        2.96656976 88.3867564 6.97617759 7.47131792;
        3.00374148 87.4263843 10.7172936 4.55067859;
        3.04953979 87.5733449 6.93163176 5.11303074;
        3.16177221 88.1404353 11.5772546 7.86376601;
        3.60832568 90.4224218 9.08461497 8.03955187;
        4.02934933 90.9357885 8.61097873 8.14725989;
        4.51588741 91.2380617 9.66774173 5.94703341;
        4.80119266 92.2112228 13.1404064 6.19158019;
        4.9495259 92.5900963 9.37704952 6.89251933;
        5.26574996 93.3160309 8.55265104 10.2630724;
        5.93493821 94.4475543 12.21361 6.70022759;
        6.89742278 94.7619855 11.2921211 9.79296283;
        7.32184835 93.9610569 12.4895938 7.84202459;
        7.7787089 95.092142 12.7199207 7.50854212;
        8.19408919 93.9620722 14.2083637 10.9667665;
        8.23278928 94.9082346 11.0683112 10.2879779;
        8.6157882 95.0769152 13.393002 11.1598353;
        8.63777018 93.4368817 16.5724753 7.47288273;
        8.71449928 94.3011918 11.8684543 7.73313862;
        8.74476943 95.3106301 16.718591 8.57469495;
        9.78600411 96.2863281 12.3779149 8.09370874;
        9.95231879 95.7175475 15.159627 12.5764814;
        10.3296058 93.751011 16.8698679 9.64803326;
        10.3350283 96.0994861 16.1469314 12.2868606;
        10.4681891 93.2342194 17.9671645 8.9430279;
        11.8641992 94.7812812 17.2474736 10.7829432;
        11.9374571 93.7827299 16.9581675 9.97952395;
        11.9562229 96.1134087 16.7796888 9.09321232;
        12.0725679 93.7169586 18.7678722 13.3539141;
        12.4218262 95.105196 16.7207655 10.588805;
        13.2336348 94.354973 18.5378551 13.4993247;
        14.3182762 96.5812546 18.7450716 11.0232552;
        14.5193478 95.0154106 19.0147456 12.3680368;
        14.8575438 95.7535097 17.6730193 12.7038053;
        14.888969 94.5782496 19.3829933 13.4727758;
        15.0339373 96.528189 20.5761227 15.0387576;
        15.2143569 93.9994238 20.4048 14.9144673;
        15.2231512 96.2181409 17.7917009 13.6881263;
        15.4596567 95.7944927 18.563702 12.256076;
        15.503278 94.582049 18.771953 12.8359796;
        15.7723279 96.7491151 17.0539741 13.1694277;
        16.8902935 96.5662332 22.2537563 14.5029362;
        17.1990502 96.1650186 20.6698125 15.8351599;
        17.2836788 95.104676 21.8356579 14.2520177;
        17.2898867 95.5491105 21.4382594 13.5207681;
        18.147752 96.1269664 21.7228393 13.3515936;
        18.5163465 93.7566919 23.7393686 16.0548856;
        18.576245 96.5021833 23.8726313 13.226012;
        18.9735977 96.4718665 20.7769738 15.1710707;
        ];
    case 3  % 资源受限方案
        h={'Latency','Accuracy','Memory','Energy'};
        xl='Latency (ms)'; yl='Accuracy (%)'; pal='tide';
        D=[
        1.26757611 78.4060656 7.96478366 6.15742968;
        1.28105156 79.7629431 10.3586202 8.16057364;
        1.30806098 77.699589 7.63156857 8.20561674;
        1.50953652 82.0102488 8.75330482 6.0339482;
        1.52447302 78.0986079 9.26823022 7.75144387;
        1.62309655 78.6821578 6.33462741 6.60132972;
        1.68005012 80.2365012 5.68723692 6.36743509;
        1.92733967 81.5935755 10.9747389 7.61127087;
        2.17295899 78.910171 11.7315307 5.15333546;
        2.21938047 79.1216486 11.2958533 6.03201848;
        2.5509815 81.658454 11.7189563 6.50027631;
        2.68851639 80.8208936 10.085294 6.69131811;
        3.10620563 83.3646055 10.1601466 6.32735921;
        3.39333411 82.2028404 7.98015711 7.33339423;
        3.83681244 83.6344577 7.37605044 7.19253215;
        4.469466 81.709289 11.6952905 6.89800166;
        4.47890335 85.1238763 11.8101801 8.91722654;
        5.81672861 86.7114795 9.79941209 7.02737824;
        5.99620064 84.6853723 10.5649113 7.47757793;
        6.52624964 85.2540005 10.2102778 8.90866538;
        6.58949859 86.4561203 10.6155555 11.0315972;
        6.91813241 84.9315365 13.5900117 8.81847947;
        7.14749447 86.0256932 15.0970729 8.72043039;
        7.57768041 85.841481 11.1152972 9.2992749;
        8.01499864 85.6267137 13.697735 9.1357059;
        9.09399377 89.0562115 13.948299 8.00391512;
        9.10835834 89.4614038 11.8422728 8.64580488;
        9.28964335 86.1256602 12.3727196 12.2074352;
        9.34809468 86.2203503 16.9287817 7.99399327;
        9.43004735 90.475117 12.1266977 10.5139089;
        9.72019728 89.6669659 17.4394939 12.0447349;
        10.5003195 89.4128192 17.1910207 10.0841115;
        10.6093602 87.0358428 13.727663 10.0257413;
        10.8222604 88.9402454 15.4442291 10.3832105;
        10.9186474 91.13779 13.2627564 13.4079348;
        11.2324418 91.0525036 17.5078858 8.62913293;
        11.4736686 91.4240398 15.964754 10.4094726;
        11.4858477 87.3857575 18.6997501 11.2074338;
        11.6967794 91.5756985 18.641613 13.3207824;
        12.8450276 89.8977945 15.5516943 14.4028614;
        13.1029307 91.7892856 14.6147453 10.7340723;
        13.2006917 90.0317946 17.5768514 14.2312398;
        13.8490262 88.9156312 20.1268946 12.708685;
        14.2571298 91.4881939 19.7812798 14.7249749;
        14.330337 88.7574066 18.056368 13.4147588;
        14.4682874 90.4105937 18.7482291 10.7368587;
        14.9447642 89.7385042 16.5306945 15.0730547;
        16.6587265 92.0779477 19.5930554 12.7108611;
        17.0209648 92.5015736 21.4396785 14.9205559;
        17.8471485 90.9459064 20.5018245 15.3724372;
        18.323945 92.7598864 18.9594858 12.1959438;
        18.6577234 90.6566522 20.0012019 14.4857051;
        18.8682186 91.7300915 23.8174994 16.8386258;
        18.9268007 90.1519776 22.016461 17.454887;
        ];
end
end
