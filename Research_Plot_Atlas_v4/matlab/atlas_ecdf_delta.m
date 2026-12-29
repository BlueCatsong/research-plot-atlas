function f = atlas_ecdf_delta(scenario, palette, source, output, options)
% 双样本分布差异图  /  ECDF differences    ·   ecdf_delta
% 标明两条经验分布函数的最大绝对距离
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_ecdf_delta(2,'balance',[],'myplot.pdf');
% 例  f = atlas_ecdf_delta(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   ember   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   mineral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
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
key='ecdf_delta'; s=scenario;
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
if strcmp(key,'ecdf_delta')
    gridx=unique(D(:));cdf0=zeros(numel(gridx),2);
    for i=1:2,cdf0(:,i)=mean(D(:,i)'<=gridx,2);end
    delta=cdf0(:,1)-cdf0(:,2);[val,id]=max(abs(delta));
    [xx,yy]=stepCoords(gridx,delta);band(a,xx,zeros(size(yy)),yy,P(1,:),.13);
    plot(a,xx,yy,'Color',P(1,:),'LineWidth',1.7);yline(a,0,'Color',grey);
    scatter(a,gridx(id),delta(id),60,P(2,:),'filled');
    labelAxes(a,yl,'F(A) - F(B)',sprintf('Maximum absolute gap   /   D = %.3f',val));
else
    L=gobjects(1,size(D,2));lab='Cumulative probability';
    for i=1:size(D,2)
        [xx,yy]=ecdfPoints(D(:,i));
        if strcmp(key,'survival'),yy=1-yy;lab='Exceedance probability';end
        if strcmp(key,'ecdf_band')
            hw=sqrt(log(2/.05)/(2*numel(D(:,i))));
            band(a,xx,max(0,yy-hw),min(1,yy+hw),P(i,:),.17);
            lab='ECDF with 95% DKW band';
        end
        L(i)=drawLine(a,xx,yy,i,h{i},false);
    end
    topLegend(a,L,h);labelAxes(a,yl,lab);ylim(a,[-.03 1.03]);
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
function [xx,yy]=stepCoords(x,y)
xx=repelem(x(:),2);yy=repelem(y(:),2);xx=xx(2:end);yy=yy(1:end-1);
end

function hp=band(ax,x,lo,hi,c,alpha)
if nargin<6, alpha=.2; end
x=x(:);lo=lo(:);hi=hi(:);keep=isfinite(x+lo+hi);
x=x(keep);lo=lo(keep);hi=hi(keep);
hp=patch(ax,[x;flipud(x)],[lo;flipud(hi)],c,'FaceAlpha',alpha,'EdgeColor','none','HandleVisibility','off');
end

function [xx,yy]=ecdfPoints(y)
[val,~,ids]=unique(y(:));counts=accumarray(ids,1);
p=[0;cumsum(counts)/numel(y)];xx=repelem(val,2);pp=repelem(p,2);yy=pp(2:end-1);
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 近正态组
        h={'A','B'};
        xl='Group'; yl='Latency (ms)'; pal='ember';
        D=[
        4.57373267 3.63968566;
        3.70580533 4.05988743;
        4.09649987 4.19908902;
        4.14582284 3.87597705;
        4.21651005 3.69276191;
        4.47858317 4.75943349;
        4.80128179 4.47093535;
        4.17783689 3.86159235;
        3.37021021 4.71039488;
        3.8532922 4.66096304;
        4.29068659 4.65711222;
        3.2300116 4.44431515;
        4.81490072 4.49551437;
        3.22088039 4.85221465;
        3.29870497 4.54288366;
        4.60025036 4.06237503;
        3.81872699 4.5392618;
        3.10643029 4.15007269;
        3.64700749 4.36424052;
        4.19236321 4.89124929;
        4.31553167 4.65128775;
        3.13528361 4.52376139;
        3.12118573 4.14677317;
        5.55318394 4.58864611;
        4.55682983 4.84548143;
        3.13832227 4.44641265;
        3.90292716 4.81493496;
        4.58506002 4.01142546;
        3.72366495 4.5093342;
        3.54300373 3.93969153;
        3.69655596 4.65909851;
        4.22728229 4.23699844;
        4.65275287 4.66900423;
        4.39442075 4.6211888;
        4.58282576 4.24711553;
        3.75265182 4.42845774;
        4.9707742 4.25511389;
        3.70408419 4.97176437;
        4.49842372 4.41391806;
        4.25356983 4.86924708;
        3.21748863 4.43282556;
        3.61123127 4.52728665;
        3.70737364 4.05018326;
        4.13231898 4.5008697;
        3.92574352 5.80467696;
        4.3936212 4.29172231;
        3.43248438 4.1822739;
        5.38978286 4.87495379;
        ];
    case 2  % 偏态长尾
        h={'A','B'};
        xl='Group'; yl='Latency (ms)'; pal='mineral';
        D=[
        4.60786039 4.63753435;
        4.12142234 5.01637217;
        4.46524616 4.08568024;
        4.52144481 5.07610113;
        3.33963173 3.8144011;
        3.44162763 3.5551416;
        3.89699353 5.39758942;
        4.05147942 3.43486734;
        3.75813509 3.82076198;
        3.56009521 5.53751472;
        4.95442953 3.38055854;
        4.44483282 4.03869795;
        3.07474528 6.5281173;
        3.26585714 4.5769733;
        4.19168765 3.26477496;
        3.8910523 5.68833876;
        4.19411493 6.68168306;
        3.74238788 3.4776024;
        3.78911574 5.02625144;
        3.83102768 4.10671774;
        4.01347881 3.39991033;
        3.54668683 5.85000916;
        3.90014005 5.62444219;
        3.50797029 7.38772005;
        3.76117665 3.54947731;
        3.44052578 4.62662837;
        4.76827236 3.35988866;
        3.86115866 5.31429237;
        3.06779479 3.37672408;
        3.22269188 3.84169864;
        3.30064209 4.32325398;
        4.22297773 5.42279297;
        5.12010426 3.69961669;
        3.46745081 3.59500858;
        4.60685382 4.10872205;
        5.57646308 3.56599696;
        3.87744763 5.20213247;
        3.51058426 5.22569647;
        3.86454945 4.6945116;
        4.00845821 2.8514478;
        4.4244764 3.56792074;
        3.32980326 3.34048299;
        3.68602213 4.68816742;
        5.20638587 3.7883384;
        3.79098521 3.23728478;
        4.11385236 4.76111091;
        4.4742965 4.98252619;
        3.9230683 3.37465057;
        3.5238239 5.83220222;
        3.7995346 5.96941937;
        4.75342856 4.65104929;
        4.23765031 4.14899046;
        5.60279228 5.69151317;
        3.61279112 3.79704972;
        3.51322311 2.90671875;
        3.61915514 4.165444;
        3.7902623 4.4788175;
        3.3913231 3.83973684;
        4.38582816 4.60523155;
        3.59745018 4.45879076;
        4.12526673 5.85069408;
        4.74333742 4.67449879;
        3.6051643 3.10314651;
        3.41672934 4.70846235;
        ];
    case 3  % 双峰混合
        h={'A','B'};
        xl='Group'; yl='Latency (ms)'; pal='thermal';
        D=[
        5.81100796 4.53119736;
        4.3914264 5.32387835;
        4.31462854 5.61889602;
        5.84811865 5.85354797;
        4.18045682 4.87677128;
        4.43538738 5.14607156;
        4.03678499 4.29830063;
        4.00231068 4.69156137;
        3.55882887 5.66148815;
        5.60234482 4.72951586;
        5.65193771 5.09191265;
        4.04616235 5.24879717;
        3.64325921 5.92427222;
        4.13245811 5.40369698;
        3.81967213 4.88735887;
        5.52929953 4.56401864;
        4.0863871 4.68457957;
        5.57854902 4.89559995;
        4.35598748 4.57104576;
        4.15256501 6.45671169;
        4.52221536 5.37337829;
        4.42992072 6.45758336;
        4.29191543 6.34343211;
        5.01860038 4.14642903;
        3.71948689 5.89734757;
        4.30843439 4.11508115;
        4.19408288 4.51966097;
        4.0195453 4.70414486;
        4.36790353 5.23737631;
        4.61675774 4.66176702;
        4.89934885 5.8804335;
        4.29549767 5.89176691;
        5.88673193 6.52934795;
        3.97686433 4.4536559;
        4.72932786 6.03883693;
        4.92986197 6.56813669;
        4.22350496 4.89468275;
        4.34780811 4.74167681;
        4.51434927 6.72495976;
        3.88586924 4.68270527;
        3.89612361 6.46428092;
        6.29891599 5.74087958;
        4.0123881 5.84438932;
        4.76556585 4.61062015;
        3.95512692 4.11286357;
        5.79731037 5.12969587;
        4.05103165 4.35014802;
        4.3020265 4.53183932;
        4.301666 3.9675592;
        6.04222432 6.49022009;
        5.48702466 5.99072806;
        4.42959485 6.84776687;
        4.00074093 6.08121955;
        4.23836185 5.58528386;
        3.99495153 4.57956679;
        4.55554981 4.09578587;
        4.42731386 6.38386536;
        4.53122519 4.09553267;
        4.35699454 6.07073834;
        6.15142725 5.89088116;
        5.81277667 6.49267741;
        4.46992952 4.93325411;
        4.46818394 4.25597403;
        3.9821141 5.99524025;
        4.08885636 5.10473768;
        3.32696655 6.24841407;
        3.83139531 6.11757309;
        3.80781163 4.82786454;
        4.54909298 4.76113322;
        5.71271397 4.49850684;
        4.15618088 3.89813472;
        4.0935555 4.32214785;
        4.33984834 5.6968925;
        4.18957137 4.74607942;
        4.72948385 5.35682267;
        4.3199027 5.30485294;
        4.40562748 4.77064317;
        4.12284831 4.01960457;
        5.77909184 6.19502943;
        4.00945409 6.11592562;
        ];
end
end
