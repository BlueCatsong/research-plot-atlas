function f = atlas_prob_superiority(scenario, palette, source, output, options)
% 优势概率矩阵  /  Probability of superiority    ·   prob_superiority
% 计算各组随机观测胜过另一组的比例，平局各计一半
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_prob_superiority(2,'balance',[],'myplot.pdf');
% 例  f = atlas_prob_superiority(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   thermal   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   mist   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   tide   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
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
key='prob_superiority'; s=scenario;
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
        xl='Group'; yl='Latency (ms)'; pal='thermal';
        D=[
        3.48501011 3.92336007 4.64952645 5.64798246;
        4.66223447 4.01899986 4.20817256 6.11231099;
        3.52304073 5.22609109 5.06050933 4.88819555;
        4.15453598 5.17268904 5.35974934 5.69679;
        3.59903646 4.29928136 4.92349862 5.7745667;
        3.76126746 4.39619261 4.95845546 4.60808141;
        4.13005528 4.27209336 4.12871447 5.31925749;
        4.78515957 4.11202296 5.53733111 5.1289488;
        3.4243416 4.39773198 5.20853209 5.27941728;
        3.94108218 4.91262038 5.45912887 5.53535583;
        3.69798117 4.67303947 5.68107398 5.50058835;
        3.78640556 4.17373093 4.96769811 5.78795401;
        3.18308624 4.05869278 4.67390929 4.85599812;
        3.55585702 4.37748069 4.04683792 6.37379299;
        3.93888492 4.97774695 5.25612149 5.47520093;
        3.81258186 4.2278382 5.15159804 6.07586192;
        3.28430713 4.42793021 5.58331209 5.04916466;
        4.24674681 5.29633379 6.15145903 4.2054063;
        3.86036961 4.94269785 5.26814075 6.56295904;
        3.34649795 3.62415487 5.79908326 5.98381995;
        2.85403563 4.09129522 4.03819246 5.53335201;
        4.21775488 4.13443983 7.55184087 6.34875471;
        4.82929711 4.40122508 5.10083334 5.28414408;
        4.11358388 5.00569196 4.15814697 5.44560404;
        3.68764488 4.60296587 3.9968195 6.17406423;
        4.53015563 4.27900743 6.0262772 6.49008676;
        3.45362322 4.71941645 5.75529312 5.2523597;
        3.78017928 5.29108272 4.3084084 4.74410708;
        4.40712 4.07699104 4.96290789 5.85630043;
        4.72343821 3.94461906 4.83146647 5.84596627;
        2.8043794 3.77112455 5.26507266 5.37215157;
        4.53389882 4.07586078 4.21185738 5.86364805;
        4.26893312 4.63648292 5.92493913 6.04349545;
        3.82786277 4.64234231 4.99285164 5.71563046;
        3.53439722 4.28971905 6.09888138 6.17137243;
        3.90432959 4.5430604 5.09979566 6.26881002;
        4.33132769 5.36108529 5.63737727 5.42676888;
        4.16009754 4.36605818 5.09956007 5.47808627;
        3.94631907 4.13325517 5.42701704 5.416888;
        3.90045935 4.20707091 5.77433444 5.30134986;
        4.39482698 4.18503646 5.09822878 6.62345534;
        3.50145111 4.20270511 4.63251502 5.2525956;
        4.78585862 4.62552862 5.56886551 5.93185979;
        4.32548916 4.70104495 5.48039637 4.87063115;
        3.92321744 4.72956693 5.78448723 6.00110123;
        3.02520155 4.34068139 5.67551144 4.41010072;
        4.6516932 4.38749534 4.77074627 4.97026179;
        5.38301664 4.48947612 4.57273376 6.06384375;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='mist';
        D=[
        3.40710519 5.78719532 4.64041513 4.14569049;
        3.59371114 2.86032786 5.17141865 2.79872994;
        3.83651297 4.64458925 3.99056435 4.40395167;
        3.58426332 4.51523914 4.56564136 5.43100181;
        4.41493451 3.92312798 5.15422334 3.78574424;
        3.52682285 3.84641127 3.77006329 3.2358521;
        3.72179031 4.11836786 5.41733937 4.73203857;
        3.31285229 5.85818554 4.52333578 7.0083923;
        3.77223463 4.30742562 4.83162948 4.39693245;
        4.52848175 5.1427854 3.90260656 4.45656221;
        3.3849865 4.55641825 4.1446126 4.27879587;
        3.67488377 3.99775783 3.92037198 4.00879464;
        4.0059157 3.7747962 4.93425259 5.02507935;
        4.14121902 4.7457656 4.38961814 4.66684782;
        4.05544844 3.41252346 4.66026899 3.55861869;
        4.26911648 4.70088529 4.63280583 4.55440678;
        3.35621329 3.99562678 5.83444353 5.30005652;
        3.59986128 3.53893672 4.24858776 4.71784887;
        4.46927587 4.00986082 3.59963508 4.14588766;
        4.18486661 5.25849496 4.68758451 3.27234198;
        3.27299408 3.39079231 4.02853641 4.81329795;
        3.46351248 3.89692213 4.88836827 3.93547914;
        4.53664582 3.92496628 4.71420478 3.6196868;
        4.856179 4.62336782 4.89141174 5.65279331;
        3.87754734 5.48005661 4.15626529 4.23564975;
        4.07859964 3.80515117 6.5733805 5.35862133;
        4.09512127 4.10916114 4.50783943 4.47536702;
        3.40812965 4.42008961 4.42119765 4.48208842;
        3.68997159 4.26752354 4.55363372 3.88361852;
        4.41605208 3.56126465 4.28968733 3.66473701;
        4.06099128 4.01962077 4.12762501 3.47523864;
        4.42141746 4.16654584 4.64271132 4.8910828;
        3.66255586 4.13817665 4.33223476 4.34526909;
        4.46837333 3.4806862 4.13608851 5.61093555;
        4.41490911 3.4896336 4.80689954 3.63748785;
        4.03005166 4.66050964 5.32830803 4.2674911;
        4.36656661 3.54488492 3.90215259 4.53669811;
        3.74079059 3.02389926 3.55791639 4.3098083;
        4.08340455 3.34416418 4.15672495 3.5790108;
        5.09594554 3.61792962 3.98702048 3.39561123;
        4.12948509 3.64239859 6.36628416 3.06397016;
        3.70709881 3.82682737 2.86352613 4.66050724;
        4.26272311 3.91227554 3.69020444 3.89588095;
        3.57435833 3.67355402 5.35847247 3.94815749;
        4.22121226 5.38729618 5.60885875 5.58359688;
        3.51484495 4.20170491 3.78781407 3.32312506;
        3.05467302 3.76506208 4.1436136 3.46671685;
        4.23412994 6.8373007 4.73634584 3.96466714;
        4.5685886 3.30424839 4.52357795 3.59149229;
        3.41796074 3.20794781 3.93708601 4.77151172;
        3.3373736 3.21506314 4.36028863 4.75651875;
        4.02891475 3.23299935 4.56227679 4.18150303;
        4.31716335 5.50076891 4.03328276 3.80419544;
        3.02140714 3.73046932 4.10346805 3.67747393;
        3.0873944 4.38014096 4.02839937 6.76222954;
        3.74590175 3.69085889 4.57970866 5.93275558;
        3.92048704 6.10351452 3.86334286 4.78178734;
        3.73980228 4.33777011 3.88210095 3.69725048;
        3.7620243 4.00285475 5.75839984 4.69470859;
        3.59503352 4.46132982 4.40238545 4.74913843;
        3.46263907 3.86623917 4.52742784 5.0174432;
        3.11130567 3.63346824 4.46301302 4.98740917;
        3.61168805 4.61840754 4.88775262 3.41451557;
        3.73424863 3.85079332 4.29240402 4.96941246;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='tide';
        D=[
        4.22614846 5.28619798 5.74472225 6.83387741;
        4.49830474 4.92656781 6.20999503 6.30070587;
        4.15695055 4.24745698 4.65068421 5.12740389;
        4.2424469 5.63291343 6.47121811 4.70122161;
        4.17871137 7.08623474 4.29107956 6.29139557;
        5.87115482 6.04250609 5.89041824 4.18758755;
        6.01359175 5.39588229 5.08626624 6.47553018;
        4.62236863 4.03426209 4.55397212 4.63802025;
        4.43407371 4.67341919 4.95656833 4.72921093;
        4.16120634 4.37681224 6.64680557 6.26707617;
        4.14644596 4.53389968 3.943503 5.19815806;
        3.95356274 6.05700018 5.74353465 5.48360711;
        4.69629662 4.79830924 5.49457956 5.09046543;
        5.57026285 6.51412649 4.58514624 6.52462953;
        4.07007651 6.5358258 5.19250956 5.35341997;
        4.06346591 5.15851437 7.15138849 6.52370285;
        4.67675855 6.70098996 4.54871972 5.01905645;
        4.02150022 4.46355929 4.42915238 4.92449288;
        5.78928836 6.17843176 4.45706543 4.97568478;
        5.76128913 4.14230315 4.95137757 5.19745293;
        4.2530774 6.01457563 6.17607221 5.57520394;
        5.85423512 6.09759423 6.00265459 4.9162485;
        4.41882199 4.75873985 4.40691559 4.93242796;
        4.3694615 4.51478138 4.49630502 5.05974546;
        4.22511705 5.16653739 5.30335606 4.81291979;
        4.34697292 4.56048283 4.46645186 4.8794518;
        5.72033197 4.88443566 5.84604225 5.22612076;
        4.15585088 6.3937304 4.84062173 6.62491583;
        5.69086761 5.0803185 4.40763766 6.55521384;
        4.43441656 4.82069395 4.9093078 6.51139309;
        4.3545708 4.1677783 6.54440462 6.76025415;
        4.33368148 4.49081378 4.69963227 6.52728685;
        3.94625381 4.49247156 7.47378936 6.45442625;
        4.32803319 5.96328309 5.94646222 6.41370833;
        3.86441359 4.26905093 4.88952951 6.88001168;
        4.5251517 6.62500116 4.70817267 4.94392827;
        4.4325513 5.96376666 6.48293392 4.99722555;
        4.81493429 5.88888668 4.32267274 5.11475206;
        4.06826671 4.79121196 4.66550816 5.25280039;
        4.4432522 4.80405328 6.94293239 6.68714585;
        4.35596161 4.84666704 6.77945422 6.34380693;
        5.82595937 6.27194639 4.2266537 4.94720791;
        3.87977015 6.18352028 5.51754769 6.36971554;
        4.79510951 6.18675878 3.59905781 6.44973686;
        4.53856922 4.69066771 4.57214727 6.5351543;
        5.68912468 5.58309182 4.73252867 5.17164185;
        4.63095522 5.9072344 6.01351538 6.72073492;
        4.50936873 4.14223454 5.7134688 6.23807277;
        4.70775453 6.09075915 5.85464658 6.47262589;
        4.41500656 4.47515728 4.60000533 4.72613529;
        3.65194768 4.51582012 6.61983161 5.34039144;
        5.82069863 5.90627478 6.89266664 4.93939844;
        4.42486597 3.9231675 6.26382208 6.27462492;
        3.89853756 3.88241554 5.94951253 6.36507035;
        5.84521425 4.89084929 5.17873323 6.63257882;
        5.52629849 7.18354313 6.66537297 6.80200721;
        4.39959889 6.48145171 4.99181264 6.98733152;
        4.17734033 4.57139505 5.41535388 6.61119366;
        4.34438869 3.70123307 5.23898562 4.63892168;
        4.12188337 5.27944664 6.48208697 6.641287;
        4.35962237 5.94101122 6.14721809 4.90529947;
        3.84214841 4.39229551 5.4633644 4.66011196;
        6.37629048 4.67494015 4.84417744 6.32669365;
        5.74220733 5.16433689 6.77543742 4.95539793;
        5.63551408 6.19679172 4.62136087 5.1755624;
        4.73665451 4.65705138 6.72897222 6.54998301;
        4.30667561 6.4866354 4.13166116 6.60580928;
        3.613 6.97258293 7.39734226 6.5751203;
        4.52647782 4.41544178 4.45791703 6.27293518;
        4.67363058 4.61009644 5.90155962 5.06843935;
        4.45403227 6.34268345 6.06787888 7.08267889;
        3.80037549 5.10265437 4.17674566 4.95256042;
        4.46904464 5.97938311 5.61003623 6.60741516;
        4.35583259 4.77291465 6.17198432 6.63229053;
        4.12706787 4.76185797 5.08493901 6.21428751;
        4.79444604 6.20639936 6.96991217 5.05879485;
        4.11184747 4.16036726 6.1901373 5.16665849;
        5.46142052 4.23312633 6.32055032 6.20851612;
        3.9334355 6.17970626 4.18092987 6.58814609;
        4.40124206 3.99746138 6.49119219 6.35942167;
        ];
end
end
