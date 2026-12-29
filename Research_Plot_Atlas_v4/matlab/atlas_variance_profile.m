function f = atlas_variance_profile(scenario, palette, source, output, options)
% 位置与离散度联图  /  Location and dispersion    ·   variance_profile
% 对比组均值、标准差及中位绝对偏差
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_variance_profile(2,'balance',[],'myplot.pdf');
% 例  f = atlas_variance_profile(1,'auto','my.csv','',struct('width',2.1));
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
key='variance_profile'; s=scenario;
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
[n,m]=size(D);
if strcmp(key,'lorenz')
    assert(all(D>=0,'all') && all(sum(D,1)>0),'Nonnegative observations required.');
    t=linspace(0,1,n+1)';plot(a,t,t,'--','Color',grey,'LineWidth',1);
    L=gobjects(1,m);labs=cell(1,m);
    for i=1:m
        z=D(:,i);w=[0;cumsum(sort(z))]/sum(z);g=1-2*trapz(t,w);
        labs{i}=sprintf('%s  /  G = %.3f',h{i},g);L(i)=drawLine(a,t,w,i,labs{i},false);
    end
    topLegend(a,L,labs,2);labelAxes(a,'Cumulative sample fraction','Cumulative value share');
elseif strcmp(key,'prob_superiority')
    M=zeros(m);
    for i=1:m
        for j=1:m
            e=D(:,i)-D(:,j)';M(i,j)=mean(e>0,'all')+.5*mean(e==0,'all');
        end
    end
    displayHeat(a,M,div,'P(row > column) + 0.5 P(tie)',[0 1],'%.2f');
    tickText(a,h);tickText(a,h,true);labelAxes(a,'Comparison group','Focal group');
else
    aa=panels(f,1,2);a=aa(1);b=aa(2);ix=1:m;
    errorbar(a,ix,mean(D,1),std(D,0,1),'o','Color',P(1,:),'MarkerFaceColor',P(1,:),'CapSize',10);
    L(1)=bar(b,ix-.155,std(D,0,1),.3,'FaceColor',P(1,:),'EdgeColor','none');
    L(2)=bar(b,ix+.155,median(abs(D-median(D,1)),1),.3,'FaceColor',P(2,:),'EdgeColor','none');
    for ax=[a b],tickText(ax,h);xlim(ax,[.5 m+.5]);end
    labelAxes(a,xl,yl,'a)  Mean ± SD');labelAxes(b,xl,yl);topLegend(b,L,{'SD','MAD'});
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
function im=displayHeat(a,M,cmap,label,lim,fmt,barFlag,reverse)
if nargin<5 || isempty(lim),lim=[min(M,[],'all','omitnan') max(M,[],'all','omitnan')];end
if nargin<6,fmt='';end
if nargin<7,barFlag=true;end
if nargin<8,reverse=true;end
if diff(lim)<=0,lim(2)=lim(1)+1;end
im=imagesc(a,M,lim);im.AlphaData=isfinite(M);colormap(a,cmap);clim(a,lim);
xlim(a,[.5 size(M,2)+.5]);ylim(a,[.5 size(M,1)+.5]);
if reverse,a.YDir='reverse';else,a.YDir='normal';end
grid(a,'off');a.TickLength=[0 0];
if barFlag,cb=colorbar(a);cb.Label.String=label;end
if ~isempty(fmt)
    for ii=1:size(M,1)
        for jj=1:size(M,2)
            v=M(ii,jj);if ~isfinite(v),continue;end
            idx=max(1,min(size(cmap,1),1+floor((v-lim(1))/diff(lim)*size(cmap,1))));
            color=[1 1 1];if cmap(idx,:)*[.299;.587;.114]>.56,color=[.08 .15 .22];end
            text(a,jj,ii,sprintf(fmt,v),'Color',color,'HorizontalAlignment','center','FontSize',10);
        end
    end
end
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
        xl='Group'; yl='Latency (ms)'; pal='ember';
        D=[
        2.94610366 4.29655677 5.3707404 4.73138677;
        4.08978744 5.27913201 5.76248785 5.07169544;
        3.20100173 3.75197296 4.44459907 4.74787131;
        4.06539154 5.03780905 6.20027691 5.95567072;
        4.53333192 4.49168247 5.70729037 5.82704179;
        4.00868878 3.91177774 7.07087267 6.39585337;
        3.52508557 4.28325395 5.55754538 6.09148725;
        4.44724943 4.56758369 4.59810781 5.55735624;
        4.34195572 4.7614211 5.55146663 4.50770445;
        3.14906381 4.21016323 5.64866514 5.20556227;
        3.88390418 5.49042249 3.75035976 5.12061404;
        4.25241078 4.96460101 3.18030464 5.63721918;
        3.3002747 4.36104091 4.26509569 6.22849102;
        3.53384632 4.4807651 5.98556331 5.70366052;
        3.32587632 4.35770919 6.37799226 5.36757655;
        3.87479508 3.84547238 5.09435587 6.19525037;
        3.63447242 3.80346194 5.68331172 5.46903579;
        4.3193748 4.70867499 4.95493457 5.19218704;
        4.08194135 4.26151399 4.76773569 4.80555502;
        4.2623308 4.43759526 5.20494477 6.20139933;
        3.18419938 4.4173799 4.50446234 5.79594923;
        3.84299528 4.07256739 5.55736619 5.84473516;
        4.54067455 4.78072855 5.32522427 5.22673034;
        3.57404379 4.17414095 3.25390572 5.69651324;
        3.95830187 5.34023704 4.32250125 4.68890351;
        3.88706461 5.34489773 6.0485429 5.77045285;
        3.84591602 4.01018682 4.62607724 5.28656949;
        3.74310842 5.04907309 4.01913099 5.30391599;
        3.20526578 4.3029396 4.43932694 6.32132474;
        3.81718876 4.98045003 5.27772777 5.67564892;
        4.03781348 4.53857036 4.56767989 5.67855169;
        3.2476702 4.71074579 4.54624992 6.16687654;
        3.9184352 4.99033277 5.26108307 4.97857599;
        2.93421068 4.52827114 5.45287284 6.3562053;
        4.00707862 4.67528995 4.750155 6.10449385;
        4.17898314 4.34230894 6.13873322 5.86055006;
        4.29437942 4.49164638 5.6695598 6.04725928;
        3.39467909 4.9352604 5.10866272 5.40825711;
        4.47183623 4.22309134 5.87222208 5.04033472;
        3.68043678 4.19120272 4.8421535 5.09986235;
        4.070102 4.05996346 6.0652829 5.35653218;
        4.7233542 5.02122528 5.04704469 5.9532487;
        4.35846179 4.63244932 4.42584975 5.43549934;
        3.5770068 4.29084635 5.91687483 5.52557374;
        3.41503884 4.77433469 4.71548343 5.3243088;
        2.96941333 4.72335059 5.8648024 4.27707251;
        4.85030335 3.97103884 5.23982809 5.9633406;
        3.79014537 4.25892799 3.91405019 5.97142337;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='mineral';
        D=[
        3.25890392 3.4575624 5.99665671 5.18931822;
        3.50390349 5.76396277 3.97512378 4.85132447;
        3.81155115 3.92137992 4.61624405 4.54476321;
        3.579766 4.90979742 4.64672039 4.4707114;
        4.84564069 3.52751376 6.4754976 4.74887349;
        3.53309252 3.97468886 5.29185511 5.8160498;
        4.82130443 3.71861719 4.74637178 4.30957147;
        4.22179073 3.46645474 4.2003445 6.47414712;
        3.8131026 5.89793561 5.1434268 3.4148014;
        3.67532277 6.05465796 3.55962382 3.6966366;
        3.66994505 3.39254313 4.05690858 4.74897814;
        3.53783088 5.1263989 4.92117265 4.06783288;
        4.10869577 4.41629666 3.6123431 4.4684073;
        3.83465128 5.16106158 4.30493266 3.80048212;
        3.90318156 5.30112086 4.31853414 4.67920803;
        4.59271662 5.48650526 4.75149229 5.74886682;
        3.62208561 4.65814757 4.4555946 4.4510391;
        4.22833186 6.16543772 5.07544862 3.08772887;
        4.28102468 4.61136233 3.82328847 3.80072381;
        3.28181762 4.7544011 4.54751011 4.8956656;
        4.21971141 3.30823196 4.72931541 5.20538524;
        4.28114563 3.74017802 5.11251462 3.95746516;
        4.14631143 5.50113565 3.9253652 5.1565011;
        3.91291044 4.5438462 4.85858077 5.12794045;
        3.81127747 3.78504041 4.27528203 4.85601982;
        4.22609762 4.61940928 3.99457439 4.86516019;
        4.32485051 4.48327937 4.92540012 5.48431333;
        4.60336032 3.81645386 4.39164082 3.99493121;
        3.21545848 3.97619033 4.64360162 4.5249738;
        4.25258102 5.46192483 3.98866731 3.49320788;
        4.05437092 5.84294871 3.30406731 4.13787676;
        5.31159875 3.87206937 4.4120358 5.80772545;
        4.58873642 4.64040372 4.31384272 4.66390141;
        3.64940677 4.74356673 4.81268281 6.21501568;
        3.40286157 3.65159377 4.19710395 3.92431931;
        4.82898739 3.32168959 3.83524197 4.7826127;
        3.46872078 4.61774581 4.51694102 5.8291756;
        4.28156875 4.8288813 3.76747356 4.75972932;
        3.45530332 3.39230951 5.44124866 4.44382145;
        4.11172822 4.61795038 4.41335673 4.05455378;
        3.91842353 3.83243558 3.65815067 5.14185122;
        4.01493845 3.39277702 5.17613614 6.98218174;
        4.3548437 3.29142671 4.37032759 4.25962451;
        3.47179417 4.62752244 5.17820353 5.0759789;
        4.0720109 3.81389076 4.13261835 5.35338976;
        4.16423223 4.27698078 3.95748089 3.39496445;
        3.59620985 4.98973612 4.00106553 5.00510259;
        4.21803856 6.7019416 4.2025265 6.26734338;
        3.79862579 3.72461669 4.30631074 4.08335618;
        4.18874491 3.4627257 3.50950394 3.79216004;
        3.44317099 3.95084748 4.2553401 5.21468158;
        3.21410656 6.83257999 3.59950742 4.09925798;
        4.1083608 5.39486213 4.92071438 3.14261243;
        4.16265839 5.31091072 5.0850867 4.01681638;
        3.74624977 3.33246672 4.17964629 4.47471997;
        3.55274768 6.70047733 4.34951442 4.6096563;
        3.70680968 4.40533699 4.17980557 5.26022791;
        3.95126849 4.54080717 3.87548526 4.39431265;
        3.93471822 3.82250085 3.46808601 4.36958709;
        4.54146145 3.2628309 3.33051302 5.0046963;
        3.21605968 3.38600922 4.07363015 5.03955746;
        4.25172889 3.66448608 4.38902076 7.28687873;
        3.88222871 5.80703144 4.13338401 4.32657163;
        4.26645956 5.41327411 4.8524189 3.9791381;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='thermal';
        D=[
        5.73848774 6.32840864 6.55261864 5.01655521;
        4.86630361 4.38250069 4.21690049 6.25122146;
        6.02341454 6.13480915 4.86781223 5.18524387;
        3.85635085 4.32938505 4.68559933 5.04975756;
        5.95137304 6.4411542 4.47090055 6.21158279;
        5.65319567 4.94983426 3.99287654 4.78173246;
        4.38298147 5.81950103 6.59806199 5.06958965;
        4.57178834 5.40948025 4.95171513 6.42357104;
        4.06935295 5.30281078 6.46738276 6.85135879;
        4.22532366 4.51295187 4.713176 6.97430389;
        5.83906996 4.20361698 4.39893883 6.66273403;
        4.18521549 4.68033524 5.209662 6.37509046;
        5.74279566 5.2475152 4.08895349 4.8286189;
        4.33964758 4.51795333 3.86662425 4.42166365;
        4.14863763 4.9644144 5.6508201 6.49367643;
        4.02066432 4.49016075 4.45004363 4.66214859;
        4.62273263 5.80459508 4.67296409 6.45995905;
        4.25415093 5.10773581 4.21368174 5.24105699;
        3.9664347 4.30579674 5.9429646 6.69369483;
        4.60589685 5.45609081 4.06080183 5.2558244;
        3.89298165 6.29392831 5.9446581 7.50257869;
        4.11534028 6.50723599 5.71089011 4.81011708;
        4.43832995 6.8650487 6.39849995 4.88847758;
        4.39538807 5.52657345 5.09860953 6.70936205;
        4.6947001 4.13386453 6.4651472 6.24596998;
        4.17589521 6.10474389 5.87238921 6.90971702;
        4.03699119 5.8658889 5.76114346 6.37557059;
        4.12504049 6.43281855 6.02892952 5.05312125;
        6.35058678 6.59303927 6.39458397 6.6690119;
        3.83487134 4.81731112 4.3720046 6.52629954;
        5.63725349 3.95755769 4.92553714 6.64963374;
        5.73008733 5.74747382 6.61192333 6.48198235;
        4.59399003 4.14087202 5.78277131 4.90444492;
        4.40993867 3.86148849 4.54017604 6.18353566;
        3.78533641 6.19755086 4.63156817 5.21571395;
        5.71974802 4.49462354 6.55364892 5.24380562;
        3.99425951 5.62862999 6.5058122 6.31908815;
        4.09563258 4.82190173 4.9900294 6.55252987;
        3.75055732 4.57359913 4.87223469 6.30247458;
        5.38411003 3.75961529 5.57421664 5.06473087;
        6.010466 4.36819115 4.93253367 6.46594519;
        4.37689541 6.1176091 7.03524037 6.79392977;
        4.39591701 6.05377746 4.91706524 4.94986939;
        4.35225368 4.90665602 5.16777335 4.95724332;
        3.89630358 6.81051409 5.36075546 6.53848436;
        3.9034044 6.39784277 3.84981573 6.62709759;
        3.91406691 6.29424022 4.37943081 4.7037556;
        3.93452399 6.21368711 4.95149967 4.80881222;
        4.58183018 5.53852385 4.72775641 5.02232053;
        4.5782805 4.13493956 6.32311166 6.87875646;
        5.93688231 6.71493333 5.15105648 5.03941857;
        3.86659903 4.65810998 5.26051984 4.48384373;
        5.65925693 5.41840244 4.69585362 5.24724063;
        4.13695704 6.10530761 6.29818589 5.2232829;
        4.42661601 5.85259211 4.4109866 7.32341506;
        4.62737766 5.11970275 5.67431574 6.65323458;
        5.53789341 4.69119942 4.91650207 6.62591739;
        5.53700173 5.9718799 4.60192696 6.49805741;
        4.35321674 4.98381467 5.6163985 6.50613309;
        4.23876478 4.64049584 3.62555422 6.90045649;
        4.73728123 4.00291581 4.41907691 6.46156376;
        4.3962836 5.36481956 3.99001737 6.33250831;
        4.41549152 4.34177802 5.12974187 6.6535625;
        4.199354 5.63427275 4.86724835 6.23691988;
        4.35788515 6.3093075 7.22888139 6.52894114;
        5.84238418 5.72815384 5.56934855 6.47771897;
        3.95715423 5.74549158 4.35181738 6.42138387;
        4.3520374 4.42556305 5.58791809 4.84572428;
        4.35163666 5.92013001 3.93205918 6.53703551;
        4.23416082 4.97003138 4.66933908 5.21167067;
        5.76408196 4.1060565 5.53942537 6.5017893;
        5.29281231 5.2042119 6.03583049 6.34990209;
        5.9142783 6.28739406 4.6902411 4.91572255;
        4.09564006 5.71072729 4.16205408 4.56691205;
        4.15310994 6.36539474 4.39668405 4.64821695;
        5.5774549 6.20488604 5.40217974 5.27055469;
        3.90016133 5.71047522 6.35656757 6.38647639;
        4.18238565 4.12496218 6.26270104 4.81629531;
        4.2941124 4.62181525 3.98626044 6.61740484;
        4.48147003 6.12695974 5.44474233 6.62402309;
        ];
end
end
