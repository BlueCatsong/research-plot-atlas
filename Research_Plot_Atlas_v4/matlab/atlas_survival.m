function f = atlas_survival(scenario, palette, source, output, options)
% 经验生存曲线  /  Empirical survival    ·   survival
% 无删失寿命/超过阈值概率
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_survival(2,'balance',[],'myplot.pdf');
% 例  f = atlas_survival(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   wash   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   tide   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
% 参考入口  https://matplotlib.org/stable/gallery/  ·  https://seaborn.pydata.org/examples/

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
key='survival'; s=scenario;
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
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='wash';
        D=[
        4.28873156 4.34307977 4.44494051 6.21516892;
        3.97495557 4.3541271 5.965946 5.22573241;
        4.45284467 3.86302069 4.88169438 5.6734288;
        3.61139519 4.38977855 4.72184031 5.43091457;
        3.67283726 4.30113633 4.61538149 5.97077302;
        3.81907711 4.51021744 5.45931218 5.96648364;
        3.48507208 3.97583482 5.36055727 5.56230192;
        4.03945858 4.52557305 6.26677553 4.24429386;
        4.35495114 3.91109478 5.40420349 5.03769449;
        3.71022815 4.56434342 5.31767635 5.04493461;
        4.4884726 4.19690605 4.22217825 5.70286514;
        5.25364626 4.01674645 5.19913256 5.23980943;
        3.03538864 4.94254555 5.69615077 4.77920727;
        4.04485737 4.53553145 4.80513706 5.58290125;
        4.69439747 4.77574379 4.936426 6.72775148;
        3.51253062 4.90118247 3.35182124 6.12096724;
        4.53124276 4.78747736 4.13763663 6.4934373;
        4.88052915 5.08999931 4.25989665 5.76111431;
        4.70133388 4.72907731 4.98702085 5.24246075;
        3.89278149 4.30398255 4.31674374 5.21913176;
        3.42923751 4.3013777 4.86230037 5.33333925;
        4.0325619 4.50014513 5.59976054 5.52428077;
        4.16447924 4.85567345 5.71909488 5.88129961;
        3.50960618 4.97616001 5.65550962 6.4696189;
        3.814267 4.94727329 5.73841592 5.29124866;
        3.9052444 4.70391253 4.59097565 5.33529541;
        3.61307104 4.76115928 6.18039367 5.01362305;
        2.65240189 4.76816848 5.72028809 5.6738273;
        3.49240942 4.20402052 3.90150998 4.28206916;
        3.95887949 4.15358917 4.31791021 6.124622;
        4.3246516 4.80663579 5.4215553 6.12382257;
        4.22412092 4.36592129 5.09400442 6.02210663;
        4.32570478 4.73821357 4.7961605 5.84320359;
        4.5614321 3.67082245 5.40259414 6.09518135;
        3.74185133 3.79063051 5.2541962 6.12034058;
        4.10867386 4.61436595 5.6511008 5.90900585;
        3.25522958 4.3812441 4.95835023 5.24258746;
        4.12925693 4.33658657 4.81848475 6.32125306;
        3.29645245 5.48291256 5.19607828 4.90099476;
        4.89277656 4.33735887 4.6242394 5.35684913;
        4.33572139 4.67349172 4.06542016 5.96913428;
        4.3999328 4.50410481 6.08156238 5.98661096;
        4.67169065 4.30759784 4.88614509 5.88102302;
        5.6568246 4.7543132 6.38145772 5.21064555;
        3.80027823 3.32708408 5.35365319 5.86190927;
        4.1780939 4.17848106 5.01566073 5.63109878;
        4.74244139 5.10809014 5.30729584 5.81438256;
        4.4298357 4.87515088 6.08296524 5.78620888;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='balance';
        D=[
        4.24325565 5.56298115 5.83673354 3.88024825;
        3.49336132 3.8084432 4.14358285 4.48671371;
        4.53679915 4.48690186 5.6301586 4.34614807;
        3.72474161 3.83323234 4.36807833 5.79820496;
        3.78357522 3.69156512 5.62386321 6.2052019;
        4.22644916 4.06762984 4.87114002 3.7364738;
        3.57598926 3.73364995 4.66453186 4.47094402;
        4.03742321 5.79694704 3.69444068 6.24979721;
        3.71055934 4.2109339 4.10173486 3.48478854;
        4.24775 3.65161351 4.16501587 4.46445272;
        3.43864784 3.26099651 4.89397647 3.85034925;
        3.34929932 5.34245449 4.10934314 5.01041999;
        3.57472881 4.27449327 3.75829927 3.6322474;
        4.45931113 4.91592226 5.1922656 3.70901622;
        4.7846062 2.95899258 3.81542919 5.90722063;
        4.07560371 4.32736817 5.01417035 3.96777777;
        3.25335917 3.92518916 4.4218502 4.16949039;
        3.61388104 4.23641841 3.98453752 4.64819194;
        3.54698072 4.64850659 4.21190291 6.33799611;
        4.32785203 4.91800089 4.67973391 3.42180964;
        4.11743541 4.071158 4.60479216 5.5370762;
        3.92229218 4.26996516 5.0930299 5.51748524;
        4.27391731 4.76008119 4.68851106 6.27833692;
        3.74946349 4.10127261 3.51633562 4.33694472;
        3.6399466 4.59735741 4.19556757 5.51790291;
        3.84579641 6.15626935 4.19600754 3.94520121;
        3.16587551 3.43202553 3.71243046 3.93184865;
        4.16447279 3.54764612 5.39844386 4.14406033;
        3.40708286 3.67872086 4.37596576 3.8852369;
        4.76696903 3.33814353 3.87205515 3.84412899;
        3.64487985 3.18692668 5.30944043 5.51479202;
        3.6178133 4.32277855 4.19195434 4.1898095;
        4.28438606 5.11355293 5.16309055 4.83542653;
        3.82164872 7.1166133 4.38837037 4.11589058;
        4.37097794 3.55700848 4.04418291 3.50062329;
        3.82010648 3.94624176 4.6513225 4.74988298;
        4.4939977 3.86074833 4.51819904 5.84138191;
        3.43153832 4.04958773 3.4023738 3.52366484;
        3.73772938 3.52064632 3.68056114 4.46381151;
        3.15488628 4.40670134 4.99099529 3.53732149;
        2.98510347 3.96783256 5.22017178 5.97814049;
        3.91536644 6.38283756 3.65665166 5.16350824;
        3.31064174 5.66138585 4.51228701 6.80035559;
        3.44007798 3.50118139 4.35792744 4.90792826;
        4.45094027 3.35265284 5.35841282 5.8064826;
        3.85807125 5.06393132 4.08061335 3.874013;
        3.21166684 5.48836503 4.59279328 4.54194658;
        5.1954357 4.76617361 5.64329946 4.14610915;
        3.60913198 3.77286583 4.12569709 4.54616497;
        3.85729643 4.90091711 3.94000323 4.6326127;
        3.80774994 3.54540842 4.12539815 3.51807117;
        4.29447209 7.32474847 5.37527326 5.30315398;
        4.24469877 3.94857526 3.9158115 4.88544941;
        3.95574567 5.01946118 4.05117059 4.5985795;
        3.66020466 3.98080575 4.70554024 4.01483782;
        4.0441068 4.17213576 3.79826274 4.46390138;
        3.74334402 5.37241573 3.42357185 4.76638165;
        4.08925516 5.50213675 5.19095813 4.10703729;
        3.8236206 4.34490702 3.90265517 4.4441152;
        4.09399643 3.57974146 4.68589113 3.38681677;
        3.81697037 2.57721824 3.70553131 4.44862254;
        3.54214519 4.13186667 4.47540331 3.6093127;
        3.43497724 6.86944906 4.12604186 4.51343979;
        3.40863474 4.41589541 4.24463655 5.08423908;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='tide';
        D=[
        4.15391647 5.84527816 6.38530806 6.47339165;
        4.55096759 5.73641467 4.98295536 5.05565126;
        6.20719124 4.00994146 7.70695052 4.68904878;
        4.4968247 5.58367073 6.36425976 4.97338955;
        3.88107337 5.90064908 4.99985462 6.1261446;
        4.54350646 4.66782783 5.28570075 6.02578266;
        4.4427456 5.48620812 3.5256049 4.80472206;
        4.15515117 5.79479251 4.76806073 6.88456185;
        4.02074119 5.6567078 4.77085982 6.89728965;
        4.28856485 6.39087927 5.04977913 5.33935212;
        4.50183465 4.78869258 4.76035192 4.76272606;
        4.23047067 5.68671896 4.27509737 6.4088215;
        6.37687611 4.87162883 6.44146235 6.09226065;
        3.9971965 6.01730003 6.22229345 7.12470237;
        4.23585757 4.44706656 5.66947597 4.90425812;
        4.30982165 5.65711051 5.06431705 6.38279878;
        5.60081346 4.61653754 5.80183931 6.2262442;
        4.31547146 5.97296976 4.04124016 6.57782055;
        6.03107303 6.08035645 4.3881719 6.42140032;
        4.45741969 6.21955992 4.67294226 6.56533534;
        4.6138111 4.32288035 4.4842367 6.25677725;
        4.04446976 4.73923078 4.64757883 6.3486593;
        4.75856663 5.8220311 4.25472447 6.71169882;
        3.98504281 4.45144704 4.78682688 6.35174846;
        4.07643721 5.83734343 6.53244263 5.65797375;
        6.0339973 6.70831133 4.72130562 6.44678486;
        4.74688827 5.9545072 6.14938233 5.11253386;
        4.30603025 5.67386809 5.17150691 6.44344321;
        5.9762855 5.31952996 5.88469361 5.18102296;
        4.11969478 5.6660664 5.94071801 5.73886306;
        4.14552827 5.22793992 4.62077319 6.38004875;
        4.53766817 6.05322962 5.51793197 6.39705165;
        5.95396066 4.18802304 5.51865543 6.44365305;
        5.80906711 5.56663299 6.23253703 5.23610808;
        4.01007358 4.9287986 3.90733861 5.09070836;
        4.1004132 4.93455225 6.44334689 6.46513779;
        4.47245821 6.13914273 4.09928568 5.13150839;
        4.43118355 5.56140914 4.92140355 6.93674275;
        4.00818944 4.46423485 6.67605071 6.50038366;
        4.41567334 5.96776261 4.83366847 6.46457115;
        4.42240324 6.04225392 4.71728799 6.96855869;
        3.97888971 5.25175786 6.79525327 6.91399754;
        4.72934658 4.94389119 5.96090312 6.94826311;
        4.49181752 4.76900363 5.63291313 5.63794213;
        5.48212258 4.11212008 4.10575067 6.52752799;
        5.7820008 4.89349466 6.09520919 6.37452212;
        5.40627955 5.7110231 5.31802788 6.61984774;
        4.09033494 4.86607958 6.37443093 5.128571;
        4.54048122 4.42136662 4.42553398 6.30590974;
        4.42663501 4.86042465 5.35624248 6.66155669;
        5.70555517 4.62826511 4.1337832 6.34123936;
        4.53947899 5.7837904 6.89713443 5.07644579;
        4.52080541 6.76941399 5.99707448 6.51048584;
        4.1831918 5.86358038 5.74179236 6.44938904;
        4.48059195 6.54058175 4.707688 5.18126417;
        5.3851459 4.96481896 6.81104643 6.38543661;
        4.5207435 6.24347571 4.77511726 6.68831016;
        4.86625449 6.21755378 4.89253197 6.68466138;
        4.40949348 6.58885103 4.4296771 5.13188023;
        3.93735449 6.50733727 5.49779584 4.67921544;
        3.61418274 6.4794918 4.43577523 6.761738;
        4.0784041 5.71980874 6.07549934 6.2214802;
        4.4649274 4.51299951 4.79482888 5.12480521;
        4.42334813 5.58498286 6.66568417 6.22524769;
        3.94926322 6.5714154 5.30468803 6.5330418;
        4.34921241 6.46193039 4.95552476 4.83218362;
        4.43489405 4.56162729 5.44195174 4.87583016;
        4.02084004 4.75891797 5.24820812 5.27629965;
        4.4504136 6.35919448 5.16838148 6.78780297;
        4.5232739 4.50767422 4.32463183 5.16660931;
        5.90074252 5.92273606 4.58621863 4.94783506;
        5.83906099 4.51408972 6.05010651 6.32039013;
        3.99662656 6.3012059 4.9325417 6.49672203;
        4.44693565 4.78467086 4.2879093 5.03499921;
        4.27656182 6.13598896 3.98641146 4.9153505;
        4.73428719 4.09205414 5.20522419 6.80498686;
        4.61647336 6.23630002 4.52209976 5.04809379;
        4.97551537 3.8933443 5.19866805 4.98196409;
        4.16467973 4.79368918 6.47199263 4.95866432;
        5.90293482 6.0653819 5.32533834 6.62741728;
        ];
end
end
