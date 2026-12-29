function f = atlas_quantile_dots(scenario, palette, source, output, options)
% 分位点堆积图  /  Quantile dot plot    ·   quantile_dots
% 每个点代表相同概率质量，比较分布宽度和尾部
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_quantile_dots(2,'balance',[],'myplot.pdf');
% 例  f = atlas_quantile_dots(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   bloom   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   coral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   wash   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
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
key='quantile_dots'; s=scenario;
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
[n,m]=size(D);q=((1:60)-.5)/60;
cuts=linspace(min(D,[],'all')-.02,max(D,[],'all')+.02,32);centers=(cuts(1:end-1)+cuts(2:end))/2;
counts=zeros(m,numel(centers));
for i=1:m,counts(i,:)=histcounts(sampleQuant(D(:,i),q),cuts);end
d=.77/max(counts,[],'all');
for i=1:m
    for j=find(counts(i,:)>0)
        c=counts(i,j);scatter(a,centers(j)*ones(c,1),i+(0:c-1)*d,19,P(i,:),'filled','MarkerEdgeColor','w','LineWidth',.45);
    end
end
tickText(a,h,true);a.XGrid='off';ylim(a,[.77 m+1]);
labelAxes(a,yl,xl,'Equal-mass dots   /   1 point = 1/60 of a group');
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

function tickText(ax,lab,onY)
if nargin<3,onY=false;end
if onY,yticks(ax,1:numel(lab));yticklabels(ax,lab);
else,xticks(ax,1:numel(lab));xticklabels(ax,lab);end
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 近正态组
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='bloom';
        D=[
        4.41826116 5.09835847 5.02833971 5.38155564;
        4.83643888 4.06455411 4.79522791 5.61854353;
        3.65226964 4.3473685 6.35644225 4.65818696;
        3.76931688 4.7150304 4.414672 5.73182907;
        4.39274019 4.76815159 5.5432894 6.17897709;
        3.5782192 4.45541004 4.9776697 5.70276396;
        3.95490233 4.98114908 5.03719562 5.13042314;
        4.25975995 4.32233903 6.28692412 5.40564196;
        4.32249109 4.9814134 5.52013353 6.26317393;
        3.93163577 4.19337638 6.3078886 5.19174341;
        3.60670125 4.13109318 5.53053945 6.04888635;
        3.97516716 4.78836989 6.1380476 6.41981823;
        4.10943203 4.55831835 4.13122741 5.61798319;
        4.08726032 4.44014454 4.64216946 5.18193791;
        4.16913925 4.50735625 4.74352072 4.83418523;
        3.8619857 4.55811735 5.6606643 5.88812626;
        4.13453557 4.61139167 6.0816639 4.94266384;
        4.00441702 5.12755796 4.87885882 6.03668527;
        4.17711535 4.69753349 4.68600731 6.57220666;
        3.95331277 4.79744229 4.33780315 6.4558825;
        4.11474904 4.0501305 5.29971617 5.8960393;
        4.34616089 4.92737103 4.06664241 6.05151039;
        3.9806916 4.23891685 4.7618886 6.22555303;
        3.7978392 4.74026936 4.73073839 4.80801705;
        3.60119134 4.68268164 4.1306064 5.47867287;
        3.82608675 4.31690135 5.24268504 5.13764584;
        4.52145072 4.3699303 5.49063943 5.84714324;
        4.51214027 4.33676592 4.88753674 4.74814478;
        3.9935198 4.1209732 4.49723725 5.33738262;
        4.08518177 4.51950659 5.23883426 5.92732456;
        3.93362335 5.06489318 4.71902587 5.58796565;
        3.60004717 4.74706669 4.74396176 4.94757481;
        4.08698693 4.53369808 5.95125738 4.92811456;
        3.46822205 3.99703916 5.5766337 6.4761585;
        2.93801727 4.12061079 6.7614312 5.20029564;
        3.92697035 4.46472483 5.71875469 5.37003656;
        3.40178587 4.68486912 5.05761065 5.13477999;
        4.15043567 4.91055607 6.89443334 5.23458161;
        4.36068806 4.93708302 4.90787106 5.76962385;
        3.91354299 4.90434702 5.25180893 5.66311036;
        4.64524847 4.18801351 4.19525682 5.82469569;
        3.88297439 4.30541271 5.13518319 5.61917916;
        4.82235534 4.69793623 5.87959759 4.97556;
        4.42666128 3.60691951 4.93097694 5.44608317;
        4.35200804 3.75099945 4.77444691 5.16422595;
        3.81319125 5.19535058 4.83445692 6.19195469;
        4.07082512 4.92486889 5.14672903 5.39865678;
        3.50248889 4.34061173 4.72783931 5.57615039;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='coral';
        D=[
        4.18703988 4.70316579 5.62299992 2.92589718;
        4.18877004 4.5376154 3.97497887 4.34895863;
        4.5253037 4.54297883 4.17995426 3.90119022;
        3.58414813 5.01792245 3.84936405 5.68943864;
        4.03087561 4.20937287 4.85327093 4.48507278;
        5.15485073 3.78135373 5.41416852 4.79540306;
        4.65084193 3.76297044 3.76470574 3.8814385;
        4.25854263 4.95881734 4.83983764 5.37318666;
        4.09972812 3.28694244 5.05145838 5.82531558;
        3.8982428 4.98016478 3.58039375 5.0530845;
        4.63551009 5.36466367 3.45123477 5.15249066;
        4.02207224 3.95264859 5.73424543 4.50290567;
        3.60849998 3.84787682 4.76707032 7.31523019;
        4.03400144 3.8893559 4.77125152 4.62180665;
        3.96759665 5.30836543 3.67958457 3.66329907;
        3.86887291 4.16784945 4.49151029 3.44538592;
        3.50156528 2.73820725 3.34816044 4.07199612;
        4.84476441 4.46990364 3.86089328 4.44069423;
        3.85089665 5.292164 3.88518086 3.5143942;
        3.28077669 4.9783578 3.81184779 4.11308742;
        3.67722604 4.10416596 4.28861735 4.45019243;
        4.46838616 5.05805413 4.30843915 4.87289511;
        4.13349382 4.45197755 4.61438642 3.32865759;
        3.87110296 4.0011358 3.96200292 4.34212996;
        3.17894376 3.35919702 3.36084407 4.49907531;
        4.17715266 4.59651398 3.85026011 4.34093304;
        3.23793246 4.09661453 3.41620755 7.04263609;
        4.73628783 4.35366206 4.3883515 5.675951;
        4.12567828 4.24428549 4.71098063 4.2816685;
        3.68908468 4.65663861 5.07131459 5.40049339;
        3.65036399 3.64548953 4.20918859 4.65529501;
        3.66731475 4.92062121 3.85832077 3.96298468;
        3.23262631 4.72212702 5.25094194 3.34735818;
        3.8299431 6.06531164 4.47205722 5.98197066;
        3.2533977 3.51896008 3.70006896 4.23360812;
        4.37041055 4.67716541 3.71298337 4.83043799;
        4.85773718 4.01014625 5.1033059 4.37833321;
        3.64643824 2.76345584 4.15119511 4.39258379;
        3.80646828 3.50350223 5.27567328 3.37806823;
        4.20915712 4.21018219 4.3240946 4.3198571;
        3.32715904 6.12879846 4.31888007 4.23673486;
        4.0386396 4.6168851 5.06554208 4.21556708;
        4.84252758 5.15169333 3.68472336 4.12576012;
        3.70953083 4.09945212 4.05031592 4.56802524;
        3.68244313 3.17674077 4.63680181 6.20030164;
        3.21239585 5.98098435 4.49848554 5.22760124;
        3.53873881 5.63799539 5.63579879 4.48060093;
        3.60778475 4.68549736 5.55585139 4.66697023;
        4.13672481 3.82893519 3.52507288 4.37376182;
        3.61187159 3.22337861 3.86796828 5.78587549;
        3.93622701 4.45208202 4.39621677 4.22122237;
        3.69704533 4.28012631 4.43962537 4.22291817;
        3.92234425 4.37488998 3.99877703 3.60167523;
        4.55241075 3.86993048 4.03321396 4.53437203;
        4.61244358 4.1432598 5.52463656 4.30712522;
        3.60361435 3.88922356 3.94519244 3.27494557;
        4.83550194 4.80474111 3.24746191 6.52637688;
        3.7503776 7.48879425 4.30499387 4.01732438;
        3.84573096 4.22498818 3.63051013 4.79564745;
        3.14030308 5.06333707 4.92871171 4.08636055;
        3.30825772 3.75800136 4.34370975 4.01092907;
        3.66113826 4.33579035 3.88990144 4.83937804;
        4.20613722 4.15887685 4.77859044 5.1955928;
        4.2206025 3.18160764 3.76384375 3.26119162;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='wash';
        D=[
        4.57821722 4.91555864 5.54012977 4.73997851;
        5.8773872 6.112527 4.20407847 4.90388713;
        3.55237946 6.18858982 4.70185829 6.48984129;
        4.16325039 6.25940767 6.82489983 5.27819615;
        3.84762569 3.95313828 4.32006214 6.50761483;
        4.39402357 4.59287783 6.39232591 6.60998649;
        6.02252654 5.99790023 5.11916916 6.44815002;
        4.53192404 4.11054113 3.66775069 6.9572852;
        4.1035334 6.05627122 6.10836846 4.63695328;
        5.65583846 4.68080554 4.71651425 6.27374123;
        4.22946534 4.01813577 5.54145018 4.64617179;
        4.05122637 5.72535364 6.25758073 6.72223736;
        4.65986948 6.1705502 5.10714172 6.38506407;
        5.323229 4.0195989 4.05069849 6.46685559;
        5.59684618 5.52491274 5.00747517 6.93203302;
        5.63158632 4.41596659 6.82164876 6.51328285;
        5.46745095 6.44346669 6.58749497 5.25463675;
        5.65793849 6.46407506 6.65841716 6.79665221;
        4.34997968 5.9041829 3.926706 6.67549423;
        4.90836988 6.05227224 4.63573715 6.03229452;
        4.24973894 5.35328003 4.32653788 6.31284788;
        4.56339375 5.60008623 6.13874713 6.24090328;
        4.32132626 4.72865658 6.7453326 6.61872036;
        6.11575777 4.80459021 5.9626905 6.22044671;
        3.45861797 5.77429143 3.54912622 6.61218434;
        4.30288813 6.3657052 4.89766886 6.82181227;
        4.00836428 4.78242106 3.54205021 6.75524421;
        4.6939253 5.98635185 6.71652716 6.50810016;
        4.1478407 3.87465395 4.1671162 5.12514718;
        5.90967399 4.51538255 6.45983021 6.89117126;
        4.46793808 4.41182495 4.77957701 6.54450765;
        3.92142752 4.60370498 4.89184494 5.40496045;
        3.9110866 4.28839888 7.05577598 4.8169895;
        4.49679663 4.84213561 4.40182231 7.12167085;
        4.21428361 4.61168323 6.78056698 6.4355085;
        4.42192741 4.86018553 7.01068875 6.78947011;
        4.2992348 4.27462644 4.2197996 6.04921736;
        4.45855411 4.93425732 4.73473697 5.19307019;
        4.33514379 4.28766563 4.84789743 6.68650534;
        6.00786393 4.5448717 5.01631139 4.87944297;
        3.99196845 5.22753837 4.50406022 6.53424396;
        4.28038098 5.62606592 4.39564807 4.98152479;
        3.84796243 6.03306247 4.64106197 4.91470935;
        4.3515716 6.45746484 5.78258639 6.18915611;
        4.41631783 4.56911404 4.41248858 6.39921478;
        4.07801573 4.98244773 4.32858376 6.22160547;
        6.37984482 5.77373878 4.50347471 6.34003263;
        4.21224838 6.87214052 3.54887308 6.64149245;
        4.08952981 6.32746984 4.73477138 6.97739864;
        5.83563515 6.33587341 6.09980375 5.02499596;
        4.16138359 4.74802478 4.17028657 5.12210219;
        4.32458793 4.05823957 4.24255768 4.64823725;
        5.83487582 4.42432787 4.28686447 6.40348207;
        4.6470132 5.72857691 4.70516475 6.57278968;
        3.96480849 5.15205239 4.49301277 6.62294536;
        4.51499697 4.4377145 4.32608849 5.4360508;
        4.5048816 4.1361225 4.87065208 4.77632569;
        5.28052114 6.13766568 4.130899 6.40772375;
        4.28954986 4.47989552 4.72064939 6.65160099;
        5.87694596 4.16702427 6.07494424 5.48465159;
        4.44955789 4.90295264 5.44700758 6.61089235;
        4.16113416 6.46166731 4.38505807 6.602887;
        6.03570736 4.98052833 7.15470975 6.4451557;
        4.24377278 5.34220861 4.23057153 4.89699447;
        4.89415941 5.99767425 6.2637839 6.70410377;
        4.19083227 5.90633127 5.89393059 6.80956387;
        4.7011808 4.74961279 4.86599463 4.96750366;
        4.4639592 6.15624009 4.37224125 6.2737215;
        4.10942081 6.00452801 4.36515382 6.83781464;
        4.62584077 4.11997341 4.8116866 5.21088536;
        4.29270068 3.90025372 6.66188022 6.07836167;
        4.06791271 5.92032356 4.87569588 6.17938962;
        4.34391513 5.05148488 6.23087152 6.6962571;
        4.47387431 6.07444631 5.53354583 6.80386005;
        4.24873974 3.963959 4.84171212 6.87219266;
        4.41802407 5.01861742 4.78907314 6.27240746;
        4.45753315 4.52725419 6.46175321 6.59781342;
        4.16718151 4.98404518 6.14213323 6.83143968;
        4.24513272 5.69613958 6.35483254 5.11318578;
        4.54187754 5.44620521 6.51929639 6.77757143;
        ];
end
end
