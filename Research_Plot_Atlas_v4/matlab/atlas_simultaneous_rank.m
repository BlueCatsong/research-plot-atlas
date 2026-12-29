function f = atlas_simultaneous_rank(scenario, palette, source, output, options)
% 自助法排名与均值分布  /  Bootstrap ranks and mean distributions    ·   simultaneous_rank
% 各组重抽样均值分布与名次频率联合查看
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_simultaneous_rank(2,'balance',[],'myplot.pdf');
% 例  f = atlas_simultaneous_rank(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   coral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
%   02  偏态长尾   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
%   03  双峰混合   /   mist   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。
% 参考入口  https://github.com/jokergoo/ComplexHeatmap  ·  https://github.com/mjskay/ggdist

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
o.visible='on'; o.dpi=450; o.figsize=[916 450];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='simultaneous_rank'; s=scenario;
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
[n,m]=size(D);B=3000;samples=zeros(B,m);
for i=1:m
    v=D(:,i);samples(:,i)=mean(v(randi(n,[B n])),2);
end
[~,idx]=sort(samples,2);[~,ranks]=sort(idx,2);M=zeros(m);
for j=1:m,M(:,j)=mean(ranks==j,1)';end
b=rowPair(f,a,m,.073,.465,.054);xlim(a,spanPad(samples,.05));rowFrame(a,h,m);
for i=1:m
    v=samples(:,i);[bins,edges]=histcounts(v,32);x=(edges(1:end-1)+edges(2:end))/2;
    patch(a,[x fliplr(x)],i+.31-[.665*bins/max(bins) zeros(1,numel(x))],tint(P(i,:),.47),'EdgeColor',P(i,:),'LineWidth',1);
    xv=mean(D(:,i));plot(a,[xv xv],i+[-.334 .31],'Color',tint(P(i,:),-.25),'LineWidth',1.7);
end
chipTable(b,M,repmat(P(1,:),m,1),repmat({''},1,m),cellstr(compose('%d',1:m)),'%.2f',false,true);
panelName(a,'Bootstrap means and observed means');panelName(b,'Rank frequencies');xlabel(a,yl);xlabel(b,'Rank   /   1 = lowest mean');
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

function chipTable(ax,V,colors,rows,cols,fmt,signed,leaders,fs)
if nargin<6,fmt='%.2f';end
if nargin<7,signed=false;end
if nargin<8,leaders=false;end
if nargin<9,fs=9.65;end
[nr,nc]=size(V);
set(ax,'XLim',[.5 nc+.5],'YLim',[.5 nr+.5],'YDir','reverse','YTick',1:nr,'YTickLabel',rows,'XTick',1:nc,'XTickLabel',cols,'TickLength',[0 0],'TickLabelInterpreter','none');grid(ax,'off');
for i=1:nr
    for j=1:nc
        v=V(i,j);bold=leaders && v==max(V(i,:));c=colors(j,:);
        if signed,c=colors(1+(v<0),:);end
        col=tint(c,.96-.54*min(1,abs(v)));
        rectangle(ax,'Position',[j-.485 i-.485 .97 .97],'FaceColor',col,'EdgeColor','w','LineWidth',.7);
        if bold,rectangle(ax,'Position',[j-.456 i-.456 .912 .912],'FaceColor','none','EdgeColor',tint(c,-.32),'LineWidth',1.25);end
        centerLabel(ax,j,i,sprintf(fmt,v),fs,'center',bold);
    end
end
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
        xl='Group'; yl='Latency (ms)'; pal='coral';
        D=[
        4.09989691 4.37229565 4.90812593 4.42210692;
        3.41226739 4.45916899 5.354469 5.30974621;
        4.53406957 4.74510277 4.32457721 4.54913357;
        3.26468614 4.00633538 4.94024725 6.05208124;
        3.96495354 4.61282232 5.8169051 6.25030608;
        4.26531557 4.20434561 6.56219206 5.94254083;
        3.77391686 4.45698022 5.41956958 5.02324998;
        3.89919329 4.3563118 4.8493711 6.15855635;
        4.73495837 4.219028 4.03290884 4.82892702;
        3.75587489 4.26606396 6.647259 5.30576084;
        3.89974004 4.54130654 5.53143901 4.92740023;
        3.51088064 4.4613431 6.15987844 5.8629565;
        3.45209074 4.07377261 5.09017224 5.36985686;
        4.39881072 4.13092367 5.30787852 5.05516146;
        3.63271177 4.70130995 5.65247517 5.05957216;
        3.36123519 4.1255379 4.80533878 5.51916926;
        4.63206869 4.71250346 4.50866068 5.72201414;
        3.91324894 4.46280946 5.55312276 5.40629981;
        3.14994458 5.58556183 4.87455518 4.86974909;
        3.51962707 4.49342941 6.51285784 5.11098812;
        3.41303887 4.25254015 5.09091225 5.63318654;
        3.89865882 4.19104305 5.78410621 6.03966617;
        4.7276424 5.27174453 4.48971794 5.28935388;
        3.78542288 4.75494676 4.35096475 5.33764267;
        4.55025395 4.70772838 5.37273357 5.8165174;
        4.62537061 4.28998871 3.47526548 5.99852387;
        4.16809098 4.17051306 4.11265391 5.89261516;
        4.94977312 4.33437152 5.14350515 6.02385684;
        3.94785959 4.67394567 4.9608786 5.33257933;
        3.96359877 4.83941904 5.53986433 6.55725905;
        4.4600412 5.20061101 4.48625919 6.05214464;
        3.6745272 4.63404973 4.77439095 5.73133379;
        2.89342825 5.30185825 5.52269506 6.2602698;
        4.02255101 3.98042304 4.25028585 5.77049243;
        3.78163865 4.70338249 4.88098751 5.83034671;
        4.59288066 4.12098179 4.41963883 5.56886942;
        4.48947169 4.37996069 6.25119037 6.68828361;
        3.9860648 3.96156123 5.53448005 5.02232316;
        4.22073817 5.11586959 4.76248426 6.30738555;
        2.75358798 3.99697467 5.13177522 5.87643625;
        3.53760571 4.49895122 4.65388895 6.06441266;
        3.42903578 4.79491062 6.04312104 5.80727477;
        3.66018478 4.14171032 4.03210066 6.21029845;
        3.27407634 4.42326258 4.90864344 4.78406944;
        3.5890767 4.04944341 4.14434894 5.71727216;
        3.70001177 4.81592483 5.32610715 5.98754929;
        4.95967389 4.92123489 4.17191489 6.05971213;
        4.20400719 5.59216907 3.9961826 6.12209204;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='thermal';
        D=[
        3.81630299 5.496663 4.44592921 4.16929666;
        3.78052281 4.93743858 3.94874304 3.53421757;
        4.08460617 3.84404222 4.41722474 4.49764938;
        4.69994479 4.36945189 4.18465259 4.96392179;
        4.05151101 3.81319532 3.49682076 3.81433304;
        3.86225239 3.57902222 4.78274972 5.15306578;
        4.19431066 3.23078843 3.71136643 3.66694405;
        3.61773025 5.52781488 4.82754616 4.34677857;
        3.92239224 4.02052349 4.22864125 4.38201632;
        4.56202455 2.90464046 3.6469072 4.59360021;
        3.82609312 4.24669697 3.83061733 4.06337544;
        4.41476835 5.10266676 4.63697055 4.50735531;
        3.66050182 3.97038779 5.05852893 4.22912621;
        3.53276564 4.20235364 4.87872693 4.10634049;
        3.50007499 3.43379423 4.14632621 6.34973729;
        3.80322507 3.89897096 4.24948413 4.17536246;
        3.55842018 4.90756526 4.85422872 3.8673335;
        3.65297177 2.97132727 4.12434696 3.32541839;
        4.66087802 4.62798776 4.16734408 4.15412771;
        3.0835484 3.57692253 5.20602456 4.44441594;
        4.2800586 3.06768062 4.3514152 4.55714808;
        3.93347824 4.64920093 4.90220122 4.09688565;
        3.84959086 4.46225977 3.81432772 4.42774445;
        3.79704253 3.30840503 4.41172489 5.16858634;
        4.09955807 3.78656461 4.46412506 4.31939874;
        3.44653199 4.05285179 4.63260141 5.65409337;
        3.31561809 4.27178627 4.62902567 5.77181387;
        3.75702677 4.22067396 4.86221512 6.01432287;
        4.47453416 4.20744534 4.54188057 3.18860386;
        4.02345659 3.42354897 4.67380521 7.1730228;
        3.58317386 3.59541864 4.57515 3.9917856;
        3.6266169 4.66302335 4.27202609 4.3279131;
        3.39745474 4.76269715 5.29592043 4.23381961;
        4.47260247 3.84177338 4.96884369 4.31970485;
        4.13643153 5.48650789 5.55861579 5.55993626;
        3.43350573 3.19144676 3.84974685 5.42592746;
        3.96923159 4.69327666 4.77218436 3.38238111;
        3.80070368 6.01717747 5.14853781 5.17452668;
        4.47918112 4.56768211 5.19444748 5.16829948;
        3.5216647 2.65969139 4.09600571 3.73150869;
        4.3856183 3.2961275 4.28963316 3.49508434;
        3.47211099 3.64895203 3.94108683 5.27133652;
        3.3218829 3.34208982 3.6554484 4.83782148;
        4.14856215 4.31240935 4.93809465 4.41765146;
        3.62986683 5.01033421 4.10584157 5.33296374;
        4.52333523 4.46041706 5.22731605 4.73995713;
        3.50789527 4.61385922 4.51233204 2.90119752;
        3.79777583 4.01325833 3.70176536 3.0120063;
        3.84026827 3.29818078 4.27105997 4.87598788;
        4.4340067 6.00502316 4.73535173 4.54292773;
        4.26412014 4.83967867 3.78390311 3.60704845;
        4.68364217 3.47833533 5.97751497 5.17885804;
        3.89760657 4.29646032 4.35050146 5.1073014;
        3.20155757 3.95366617 4.71933538 6.24354976;
        3.4756678 4.68472212 4.87229861 4.9284195;
        3.90516214 4.30960853 4.27461175 4.69672402;
        4.47000598 8.26162012 4.5428138 5.18959759;
        4.15802249 3.40697092 4.962814 2.94318936;
        4.45909918 4.30526612 4.44871627 4.06325351;
        4.11636923 5.063271 3.71871254 4.67583407;
        3.70952068 4.49526501 3.95071612 3.91104567;
        3.91428964 3.86918563 4.13125267 5.2225334;
        3.5109078 3.14733009 3.76952516 3.387125;
        3.86189375 4.82241679 3.90801711 4.83793743;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='mist';
        D=[
        3.96474452 5.43994079 4.15121832 6.35911283;
        4.34900722 5.33777089 4.92807298 6.61236416;
        4.61839384 4.17342526 4.29487871 5.27720513;
        5.81856793 6.64288834 4.56899605 4.70220673;
        5.86849041 4.37986575 5.23350676 5.24807665;
        5.67445364 6.19585022 4.24469116 6.47240199;
        4.00522025 4.84153769 3.86352325 5.0764167;
        4.17537824 6.69698937 4.24815927 5.37976001;
        6.08098888 4.99926923 4.93342006 5.01878311;
        4.15436426 4.16209804 3.76362023 5.91424833;
        4.49970843 4.55600804 5.10487593 6.44486568;
        3.79777773 4.6649489 4.84978819 6.53319603;
        6.0477738 4.65950689 5.97334487 5.01697685;
        3.79487054 5.78004134 5.49239344 4.80565463;
        6.03639803 4.74202047 4.75783931 5.95807599;
        4.38471605 5.90341931 5.20190401 5.21078626;
        5.82448806 4.91032256 4.93044312 6.58561289;
        5.67995503 4.85821444 3.73727361 5.09501418;
        4.63134903 4.71750869 5.57916186 6.60943323;
        3.76919459 4.47115127 4.70285677 5.14898548;
        5.54026482 3.83750557 6.17473507 6.36472491;
        4.10215316 4.67042423 4.14851282 6.64166642;
        3.88876658 4.61070092 5.17882436 6.45531634;
        4.35136006 6.51050161 4.1955914 5.26098995;
        4.53551646 4.70068044 6.4871651 6.56091062;
        4.85209237 5.77682692 4.69000158 5.50770413;
        4.22625936 5.19444145 5.9530947 6.63193783;
        4.23099668 4.81480197 4.71213145 6.38320601;
        4.51063347 6.48557191 4.68736754 5.04818775;
        4.29754178 4.62397959 5.46409807 5.25488622;
        6.07721052 4.47824588 4.44262495 4.65688489;
        6.10304889 4.54962244 4.12105344 6.36492499;
        4.73289678 4.205252 3.53853 6.45282887;
        6.37414754 4.80859414 3.99639429 6.49539756;
        6.07154303 4.92840802 4.21253483 5.15693782;
        4.12336734 6.18497609 6.02441227 6.25097555;
        4.1722847 3.7117581 4.80032052 6.65765155;
        4.09594853 5.13148211 5.39415855 6.88436588;
        4.28479547 4.5611021 4.82431112 4.81136042;
        4.20065811 4.43948889 6.26954907 5.15351386;
        4.70921391 4.04532508 4.99611703 5.09849344;
        4.67050073 6.46683618 3.88874091 5.00185347;
        4.16130617 4.48561194 4.77469375 6.28419387;
        6.01529178 4.85257783 4.01722891 6.15206874;
        4.49861622 6.5665838 5.82650931 6.21376268;
        4.54570276 5.22798813 4.38406736 6.67345432;
        4.05117933 5.9795522 4.25633761 6.84269139;
        4.53016323 5.88877229 5.29596445 6.53312603;
        4.44039372 4.98283827 3.93492728 6.16504332;
        4.32496003 4.63118912 6.50273037 6.43115212;
        5.79405813 5.98630098 4.93272644 6.91632369;
        5.71496021 3.89578641 5.07347827 7.27549613;
        4.572334 4.41259889 5.49596695 4.62736059;
        4.16005827 4.31428594 6.3059007 6.46273784;
        4.93549327 6.51605535 4.16619625 6.62815939;
        4.24547256 6.17425883 4.14956753 6.41125884;
        5.50038107 4.08979257 4.76212673 6.42817883;
        4.5256063 4.46227857 5.79471236 6.17617845;
        4.37332444 4.28783815 4.12935739 4.73090292;
        3.76631354 5.75825101 4.38468727 6.10348862;
        4.06749725 4.4472892 5.95395892 6.51103983;
        5.90846177 3.60977622 5.90492422 6.80549534;
        5.99375811 6.20910108 4.91180089 6.37438734;
        4.6517066 5.919246 4.6057234 6.80817077;
        3.79160247 4.77826655 5.55635095 6.39792606;
        4.2805892 5.65848563 5.46325737 5.17136153;
        3.70074793 4.79152259 4.44648357 5.2537604;
        4.84675808 4.62705878 6.4310756 4.79126808;
        4.22300449 5.24648811 6.22665374 7.19451583;
        4.07686121 6.26021219 4.11964907 5.11275772;
        3.83678877 4.54148612 5.81264092 5.56021107;
        4.01441355 3.94283294 6.94555143 6.84887144;
        4.34056592 4.02168264 5.43177597 5.42892135;
        4.06230633 5.03090193 5.93852142 6.03500672;
        4.44592311 5.90317163 4.59490752 6.26661023;
        4.3986736 5.80518266 4.5037876 4.91373589;
        4.0344775 6.18601397 6.02798408 5.13122016;
        5.74590713 4.90209449 4.13264693 6.81063009;
        4.51597919 6.01943225 5.14345408 6.53863074;
        4.4364571 5.93257821 6.62964417 6.49670388;
        ];
end
end
