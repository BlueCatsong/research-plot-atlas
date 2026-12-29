function f = atlas_rug(scenario, palette, source, output, options)
% 地毯图与分组密度  /  Rug plots by group    ·   rug
% 对齐各组原始测量刻线和核密度轮廓，直接读出中位数位置
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_rug(2,'balance',[],'myplot.pdf');
% 例  f = atlas_rug(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   ember   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   mineral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
% 参考入口  https://seaborn.pydata.org/generated/seaborn.rugplot.html  ·  https://github.com/mjskay/ggdist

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
o.visible='on'; o.dpi=450; o.figsize=[851 470];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='rug'; s=scenario;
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
        xl='Group'; yl='Latency (ms)'; pal='ember';
        D=[
        3.88073308 5.38470056 5.66562193 6.28982697;
        4.05349255 4.25785048 4.73599165 4.7315523;
        3.75220018 4.46986293 5.49548665 5.70594549;
        3.73452614 4.47241759 4.88341746 5.95705438;
        4.43013093 4.01184336 5.96570629 4.88555587;
        2.63560919 4.37239771 5.51374559 5.06776669;
        4.16446163 4.93324755 4.94221266 5.68781621;
        4.3553591 4.44240745 4.86436407 6.30904302;
        5.00447298 4.32227137 5.1365514 5.90931723;
        3.22212747 4.30778842 4.99670772 5.37681664;
        4.96640341 4.14011388 5.53164705 6.13215112;
        3.85612281 4.80877947 4.96629742 6.31783658;
        4.30774834 5.05127442 5.63649515 5.30025503;
        3.58486849 4.12436591 4.20770935 6.37926348;
        3.52338113 4.74548672 4.14523374 4.78425784;
        3.88841345 4.4441991 4.54500898 5.07849994;
        4.02853428 4.68491458 5.17187059 5.54564126;
        4.40573479 4.81238 5.26770432 4.83759082;
        3.76891797 5.2269524 5.99092673 5.1793064;
        3.87766205 4.82423825 5.20580132 4.98304077;
        4.17207265 4.4382869 4.17363073 5.72159612;
        3.86928581 5.38718839 3.58418769 6.39187858;
        4.64014176 4.17312308 4.5214059 5.33157624;
        3.98737445 4.20341927 5.06091065 6.0177932;
        4.49081768 4.38892854 4.60375978 5.60543436;
        4.00669502 3.19414068 5.85085809 5.09209925;
        2.8922451 4.85680564 6.25599395 4.86404157;
        4.41734257 4.53978091 4.78375731 5.60038974;
        3.94982289 5.2951834 5.70125628 5.53938605;
        3.74281857 4.58084849 5.61812345 6.28294862;
        3.74587286 4.77299123 6.40005712 5.18673071;
        3.89835599 4.39146324 6.44434125 5.33813489;
        4.24760898 4.55390207 5.87419077 5.52176599;
        2.81803576 4.57847813 4.98508 5.93087648;
        3.95350958 4.45303386 5.15796265 5.7218905;
        3.82294415 4.40385367 4.80301214 6.30448339;
        4.84986414 4.13621353 6.08655063 6.55534271;
        3.97946306 4.6577259 4.28703523 5.9711029;
        4.596844 4.55572972 3.66095419 5.17135371;
        4.23587521 4.95797075 4.89479705 5.20311216;
        3.62244163 4.57004824 5.83381868 5.35998338;
        4.59158159 4.7024904 6.17052058 5.58989126;
        5.77196782 4.90608004 5.71074282 4.98746231;
        4.32681227 5.41309069 5.75123767 5.47495632;
        4.31822474 3.71682673 4.54956808 6.27535857;
        3.80106992 3.81142436 5.79838848 6.0498712;
        5.05273421 4.53753582 4.52701405 5.49382752;
        3.4269797 4.48622471 5.86614752 4.81246567;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='mineral';
        D=[
        3.69756886 4.19420448 4.69771128 6.01898995;
        3.76474101 4.88145604 3.79628621 5.03719861;
        4.39424759 4.49257428 3.7149544 4.21609123;
        3.64914514 5.10307517 4.47352459 5.83166301;
        3.84168297 4.4332556 4.72975406 4.43101202;
        3.69803559 3.38135248 3.62173082 4.81206991;
        3.65875457 4.22838144 3.36107662 4.4233682;
        4.39049619 4.08479851 3.48548874 7.42461128;
        4.39084846 4.14260777 4.95567097 4.84168191;
        2.95360909 3.54408466 3.96566937 4.05781332;
        3.4695057 4.26530822 3.56410399 8.92536597;
        4.17976096 3.83793024 4.6568025 3.59698307;
        4.39521171 6.11195107 5.11761303 5.60389387;
        4.22333589 4.52592111 5.52240301 4.70345598;
        4.39331068 3.63860079 3.5295968 5.5316531;
        3.56870678 3.49232455 3.65106471 4.61345218;
        4.39102892 3.00409702 3.86490601 3.05000437;
        4.23590651 4.30494924 5.60124301 3.35870601;
        4.0260246 4.36457014 3.23865004 4.40834136;
        4.02318494 5.74294197 3.86659121 3.87522583;
        3.7157332 4.80895093 4.52237274 4.05717591;
        4.08128494 4.85062822 4.12858137 3.52280127;
        3.55619358 3.16799517 4.50817349 6.04956757;
        3.92175698 4.78717463 5.67447364 3.86963673;
        3.18324243 5.92469192 3.53401511 3.43195575;
        5.09368036 4.72600639 3.5555851 4.4366263;
        3.42885283 4.88997429 5.14267904 5.9275653;
        3.65619196 2.90415848 3.82840994 3.83147881;
        3.5376964 4.6244921 3.9767315 4.36354583;
        3.62743895 4.08491874 3.53374995 4.19217173;
        3.71777595 4.8345486 4.77153351 4.20736981;
        4.19663609 3.35934211 4.61694602 6.4916975;
        4.4030103 3.60137597 4.41162388 4.7455116;
        3.77613849 3.95785086 4.35699971 4.02752022;
        3.96838994 4.5002899 5.33172862 4.00960377;
        3.40922428 3.45175138 4.64794009 3.1736787;
        4.42285001 3.94540537 4.32592499 3.40320594;
        3.06411616 3.94825974 4.40499648 4.62325231;
        3.16989918 5.48587318 4.72164763 3.67517835;
        3.55436376 3.19520376 3.63411672 3.85643611;
        3.61628013 3.12205031 3.57747641 4.36999686;
        3.38794831 3.64793946 5.43461065 5.11999091;
        3.87654849 4.21517911 4.55600979 5.46952421;
        3.72577103 4.89987112 4.33660003 4.00208692;
        4.02322414 5.22037646 4.14965325 4.64614554;
        3.21002698 5.42574879 5.22726397 4.38893279;
        4.64823397 3.96921403 4.12188607 4.88189955;
        4.15692963 4.68627992 4.06207217 4.80949322;
        3.52717911 3.52484407 5.10167656 5.63386671;
        3.97443625 3.81721956 4.3862061 3.54781504;
        3.46546463 5.07329872 4.68797396 5.06159604;
        3.49702573 3.63520179 4.10350732 5.22408161;
        5.32486496 5.17091477 3.83445526 4.89651901;
        4.22056297 4.11185892 4.60627939 4.69545371;
        4.18546626 2.93945096 4.27464894 4.49901148;
        3.58459503 3.91310688 3.49606997 4.63758475;
        3.56967773 5.0083043 4.23961193 5.18957819;
        4.29075596 4.10661689 4.18320751 4.01327938;
        3.97779591 3.53992523 4.68099392 3.50801086;
        3.32635764 4.78216855 4.03031263 4.76281971;
        3.04214447 3.5570227 4.30455708 3.28931413;
        3.11089748 3.55071388 4.0350088 3.9627634;
        3.88827582 3.35897658 4.58377981 3.29737203;
        4.12125565 3.29499347 4.43532759 4.70063471;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='thermal';
        D=[
        5.57802761 6.31703182 4.77459186 4.73869631;
        5.81314813 6.15505849 5.20974842 6.52221912;
        4.93009925 6.13374146 6.40370527 4.89298457;
        5.622571 4.83759975 5.08242737 6.27397662;
        4.40146197 6.45753926 4.07511271 4.81922331;
        5.54398205 5.96406198 6.6801449 4.78638241;
        4.46053221 5.43297902 4.14091108 6.60263482;
        5.88657582 6.4856999 4.47391579 6.42258535;
        4.45173786 5.3271914 5.69919765 5.50261075;
        5.0505364 6.34334097 6.69584184 6.44934086;
        4.53693479 6.10548424 6.60176488 6.41996679;
        4.08293156 5.45877576 4.78800643 5.03681936;
        4.62242816 5.34300221 4.60463834 4.90869097;
        4.42089151 4.8217354 4.88526869 6.51843525;
        4.9561588 4.8292856 5.61499742 6.74493311;
        4.43431116 4.51052505 5.1217237 6.49165419;
        3.70979347 4.93163246 6.21222354 6.28308026;
        4.05790669 4.67101326 3.85394753 6.1601316;
        3.99725764 6.42876991 5.84862716 6.72678165;
        3.98685293 6.10498302 4.60849738 6.70909136;
        4.60884324 4.90464026 6.09428937 6.31977243;
        4.57898903 6.28875636 4.70662093 6.53896954;
        4.08278989 4.75590122 5.15797619 6.45139213;
        4.35566839 6.28383048 6.38482178 5.34455317;
        6.08019925 4.47757005 5.84927797 5.26100826;
        5.57679809 6.36910207 6.50741669 4.99215434;
        4.15396382 5.61132103 3.90208694 6.56724873;
        4.57359697 4.93221344 4.91748039 5.27018567;
        4.2865955 4.10577564 5.5140711 4.7389069;
        5.73987259 4.32273495 4.20316224 6.91095562;
        3.9619798 4.65034194 4.44530779 6.57317777;
        3.70334744 4.77561023 5.68033702 4.5980995;
        4.01384012 4.91508138 5.65198293 6.59175684;
        4.10902907 4.25354152 3.66457952 5.07309139;
        4.73018038 5.91453815 5.76127801 5.66498707;
        4.50043388 4.09563594 6.69794111 6.42992303;
        6.64227557 4.35962903 5.50741833 6.43737389;
        6.28381147 4.26211382 6.08396638 5.00811613;
        4.0964743 4.59340485 4.9184928 6.17336065;
        5.96658224 4.70105406 4.52930096 5.23285621;
        3.9885715 5.77937876 5.00275487 4.92595309;
        4.5198068 4.3656243 5.06162537 5.02214943;
        6.14321165 6.05653902 6.59312147 6.40515472;
        6.00680353 5.67117885 5.45068228 6.58758036;
        4.08230057 4.52398117 4.5809257 7.05106328;
        3.98932941 4.26270992 5.07727653 6.79353312;
        5.82969506 3.64596576 4.88271574 5.98367281;
        3.69037684 6.51543213 6.31978242 6.39525986;
        5.92270293 4.39503947 4.61126711 5.21009564;
        3.91599593 6.09642826 4.46033716 6.43709828;
        4.50145501 5.65361428 5.78751155 6.39705843;
        4.27401213 6.48837752 4.75466553 6.26821842;
        5.77960756 4.9441301 4.42812542 6.53534522;
        4.64015846 4.43450699 4.64318294 6.37851534;
        5.54446833 5.30223336 6.62666409 5.12278519;
        3.78220344 5.06404121 4.10067541 6.54675683;
        4.03999488 4.78520133 4.25917615 6.51893626;
        4.16170726 6.29580291 3.946965 6.74597968;
        4.11172348 4.17517861 4.74731156 5.1049126;
        4.54580503 4.43399602 4.71001147 6.52464217;
        4.1680159 4.94705115 6.68549512 6.36777098;
        5.89866754 3.98914115 5.12051272 4.97955756;
        4.22299109 4.36604761 5.97653399 6.83607474;
        5.4616037 6.06424898 4.24144002 5.12007958;
        4.14644901 4.75959218 4.08553407 5.084205;
        4.25464871 6.93130465 4.16464529 5.11178157;
        3.67252643 6.14971957 6.12381664 5.91037021;
        4.14507046 6.09713551 6.58309852 6.26410993;
        4.415283 5.68260871 5.33908817 5.04966677;
        5.58323741 6.47724607 5.11239754 6.132259;
        4.01749305 5.97152327 5.2573738 6.78124958;
        4.58563495 5.5744735 5.5777435 5.30724435;
        5.70950262 6.10489871 3.62701792 6.09296304;
        4.1669643 5.37981136 5.30188831 6.61551138;
        4.2251041 6.5791193 4.69788001 6.92612781;
        6.38459813 3.88821119 5.37299154 4.84498441;
        3.91645585 4.82142789 6.02474156 4.74900847;
        5.86857053 4.69642844 6.38617464 4.93498385;
        4.33748874 5.17128411 5.2933552 6.88369927;
        6.30607846 6.08280515 4.14688682 5.3743939;
        ];
end
end
