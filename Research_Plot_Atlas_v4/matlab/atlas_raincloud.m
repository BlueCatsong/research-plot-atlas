function f = atlas_raincloud(scenario, palette, source, output, options)
% 雨云图  /  Raincloud plot    ·   raincloud
% 密度、分位数和原始点
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_raincloud(2,'balance',[],'myplot.pdf');
% 例  f = atlas_raincloud(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   bloom   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
% 参考入口  https://github.com/RainCloudPlots/RainCloudPlots  ·  https://python-graph-gallery.com/all-charts/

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
o.visible='on'; o.dpi=450; o.figsize=[837 579];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='raincloud'; s=scenario;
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
horizontal=strcmp(key,'violin_horizontal');split0=strcmp(key,'split_cloud');m=size(D,2)/(1+split0);
L=gobjects(1,2);
for i=1:size(D,2)
    z=D(:,i);pos=ceil(i/(1+split0));
    if split0
        j=1+mod(i-1,2);side=2*j-3;c=P(j,:);
        L(j)=kdeShape(a,pos,z,c,side,.33);
        scatter(a,pos+side*(.08+.195*rand(size(z))),z,14,c,'filled','MarkerEdgeColor','w','MarkerFaceAlpha',.75);
        plot(a,[pos pos+side*.19],median(z)*[1 1],'Color',ink,'LineWidth',1.9);
    elseif strcmp(key,'raincloud')
        kdeShape(a,pos+.055,z,P(i,:),1,.315);
        boxGlyph(a,pos-.04,z,P(i,:),.112,false,false);
        scatter(a,pos-.345+.2*rand(size(z)),z,20,P(i,:),'filled','MarkerEdgeColor','w','MarkerFaceAlpha',.8);
    else
        side=strcmp(key,'half_violin');
        kdeShape(a,pos,z,P(i,:),side,.35,horizontal);
        q=sampleQuant(z,[.25 .50 .75]);loc=pos+.042*side;
        u=loc*ones(3,1);v=q;if horizontal,u=q;v=loc*ones(3,1);end
        plot(a,u,v,'Color',tint(P(i,:),-.37),'LineWidth',3.4);
        scatter(a,u(2),v(2),32,'w','filled','MarkerEdgeColor',ink,'LineWidth',.85);
    end
end
labs=h;
if split0
    labs=regexprep(h(1:2:end),'_1$','');topLegend(a,L,{'Condition 1','Condition 2'},2);
end
tickText(a,labs,horizontal);
pad=.19*std(D,0,1);
limits=withPadding([min(D,[],1)-pad max(D,[],1)+pad],.052,.052);
if horizontal
    xlim(a,limits);
    ylim(a,[.45 m+.55]);a.YDir='reverse';labelAxes(a,yl,xl);a.YGrid='off';
else
    xlim(a,[.45 m+.55]);ylim(a,limits);labelAxes(a,xl,yl);a.XGrid='off';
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
function z=sampleQuant(data,p)
% 采用与 NumPy 默认一致的线性插值顺序统计量，观测按行排列。
if isvector(data),data=data(:);end
X=sort(data,1);idx=1+(size(X,1)-1)*p(:);
a=floor(idx);b=ceil(idx);w=idx-a;
z=(1-w).*X(a,:)+w.*X(b,:);
end

function lim=withPadding(arr,lo,hi)
if nargin<2,lo=.06;end
if nargin<3,hi=.12;end
mn=min(arr,[],'all','omitnan');mx=max(arr,[],'all','omitnan');
sp=max(mx-mn,1e-8);lim=[mn-lo*sp mx+hi*sp];
end

function tickText(ax,lab,onY)
if nargin<3,onY=false;end
if onY,yticks(ax,1:numel(lab));yticklabels(ax,lab);
else,xticks(ax,1:numel(lab));xticklabels(ax,lab);end
end

function hg=boxGlyph(ax,x,y,c,w,horizontal,outliers)
if nargin<5,w=.48;end
if nargin<6,horizontal=false;end
if nargin<7,outliers=true;end
v=y(:);q=sampleQuant(v,[.25 .50 .75]);gap=1.5*(q(3)-q(1));
lo=min(v(v>=q(1)-gap));hi=max(v(v<=q(3)+gap));
u=[x x NaN x-w*.22 x+w*.22 NaN x-w*.22 x+w*.22];
z=[lo hi NaN lo lo NaN hi hi];
b=x+[-1 1 1 -1]*w/2;d=q([1 1 3 3]);out=v(v<lo | v>hi);
if horizontal
    plot(ax,z,u,'Color',c,'LineWidth',1.15);
    hg=patch(ax,d,b,tint(c,.69),'EdgeColor',c,'LineWidth',1.35);
    plot(ax,q([2 2]),b(1:2),'Color',tint(c,-.4),'LineWidth',1.95);
    if outliers,plot(ax,out,repmat(x,size(out)),'o','Color',c,'MarkerSize',4,'LineWidth',1);end
else
    plot(ax,u,z,'Color',c,'LineWidth',1.15);
    hg=patch(ax,b,d,tint(c,.69),'EdgeColor',c,'LineWidth',1.35);
    plot(ax,b(1:2),q([2 2]),'Color',tint(c,-.4),'LineWidth',1.95);
    if outliers,plot(ax,repmat(x,size(out)),out,'o','Color',c,'MarkerSize',4,'LineWidth',1);end
end
end

function hh=kdeShape(ax,i,z,c,side,w,horiz)
if nargin<5,side=0;end
if nargin<6,w=.38;end
if nargin<7,horiz=false;end
q=linspace(min(z)-.19*std(z),max(z)+.19*std(z),160)';
d=sampleKde(z,q);offset=w*d/max(eps,max(d));
u=i-offset*(side<=0);v=i+offset*(side>=0);
p=[u;flipud(v)];t=[q;flipud(q)];
if horiz,hh=patch(ax,t,p,tint(c,.52),'EdgeColor',c,'LineWidth',1.15);
else,hh=patch(ax,p,t,tint(c,.52),'EdgeColor',c,'LineWidth',1.15);end
end

function y=sampleKde(x,q)
x=x(:);width=max(std(x)*numel(x)^(-.2),1e-10);
y=mean(exp(-.5*((q(:)-x')/width).^2),2)/(sqrt(2*pi)*width);
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 近正态组
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='bloom';
        D=[
        4.00504568 4.85479208 6.39138507 5.54278145;
        4.16858014 4.16528278 4.40545163 5.69073572;
        5.19468195 4.39570389 5.56423755 5.04839571;
        4.55671408 4.45871118 4.6114118 6.35491955;
        3.55945356 5.19059219 5.59822699 6.26866628;
        3.64676675 3.6078372 5.18098299 6.84399289;
        4.08488158 4.0916934 4.66381202 6.0950336;
        3.69610634 4.25222507 5.17656082 5.40188084;
        3.72489321 3.95979442 4.2245769 6.29973511;
        4.6353609 3.91261994 5.43692717 6.63354658;
        4.57142338 5.23406556 6.01861753 5.04365861;
        5.0664327 4.09342114 4.43840882 5.77951708;
        3.04588815 4.09936307 4.3949495 5.82033615;
        4.76480495 5.43415525 6.49584609 6.85812256;
        2.89075093 4.44483559 4.30367952 5.13882999;
        4.22669495 3.47972835 4.74813537 5.20277586;
        4.45881258 3.85665933 5.30634039 5.45744976;
        4.1411255 4.45867513 5.13828167 5.70635216;
        4.05912788 3.73991183 4.34226273 5.77752521;
        3.76668197 4.83002935 5.61424089 6.72502125;
        3.34208918 5.11284243 5.28733933 5.72508939;
        3.6179972 4.29905692 6.14291833 5.22577055;
        4.64860574 4.5206646 6.87144572 5.52858263;
        4.09100844 3.99368135 5.93666389 5.94890699;
        3.13868605 4.16288252 4.42490022 5.49675426;
        3.83506914 4.40066113 5.72231475 5.72253007;
        3.1198087 4.72599817 5.05674904 5.35604894;
        4.17530923 4.91578702 5.37780146 5.49868726;
        3.95891626 4.19949061 5.00169375 6.50029039;
        4.03450705 4.7965699 5.77943064 6.31355246;
        3.87958384 4.21134643 4.14091745 5.97934038;
        3.58885942 3.63577399 5.87804363 5.41134957;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='fusion';
        D=[
        3.30472357 4.44317754 4.18702138 3.27663599;
        3.61839415 5.66989608 4.61629882 4.88471401;
        3.82445801 3.42687913 3.46041651 3.98367139;
        2.96530289 3.92034294 4.9621015 6.2296244;
        4.65325448 3.30102025 4.62904156 5.04248631;
        3.04002139 3.56786823 4.13992272 4.29576026;
        4.0559498 4.73130253 3.83279114 4.69176091;
        3.53906738 5.02126736 4.48859578 3.82170231;
        3.3408514 4.41973702 5.01516352 4.08670218;
        3.95050735 4.37014224 3.92549872 4.53204383;
        3.4136505 2.77867602 5.8642447 4.47664801;
        4.12063322 4.58009685 4.63895376 4.65681133;
        4.29856544 3.62927121 4.48377112 6.33629449;
        3.9257101 6.42405843 4.66818047 4.26813575;
        3.87123164 5.34979895 3.70129181 5.47654084;
        4.23035164 4.47229999 3.15190349 3.3027087;
        3.89159045 5.7503528 4.83597954 3.37100875;
        4.59361225 4.20382533 3.79006441 4.74636509;
        3.7009137 5.84560488 4.03940412 4.07730176;
        3.69642167 4.18372649 4.80813918 5.33154391;
        3.00947481 4.24309636 4.01835607 4.11255394;
        3.25437339 4.01154791 4.73484497 5.38000336;
        4.45703726 6.72920111 4.3082247 4.3908046;
        4.04273547 2.6818778 3.78712042 6.4968319;
        3.31370858 4.32426444 4.71118894 5.7502308;
        3.89437429 4.02755687 4.09626325 3.52488059;
        3.36416317 4.34841369 5.04684296 3.69231543;
        4.416675 4.35659991 3.67884205 6.62371937;
        4.72627687 5.17974887 6.51389851 4.13005495;
        2.9960539 4.05952038 5.86087079 2.97560657;
        3.62464192 3.90030729 4.41192987 5.1554511;
        3.5315497 4.46110822 4.1821338 3.89490647;
        4.57589277 5.33289167 4.18440458 4.11872241;
        3.92236543 4.63513901 4.59167631 4.71324127;
        4.2218654 4.82047224 5.17640617 5.57169321;
        3.94860664 7.9081146 3.50713159 4.76979644;
        3.40763294 4.66268947 4.57111518 4.22176749;
        3.18777341 3.51867213 3.76883054 3.98648906;
        4.8354226 4.50599053 3.64301809 3.45499908;
        3.35770156 5.44862052 4.27827885 3.75011238;
        4.04638036 3.9813829 5.45884812 4.09824412;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='balance';
        D=[
        3.85021916 4.53099148 4.35834893 6.25614109;
        4.16777725 6.08611183 5.06067875 5.3337671;
        4.57808188 6.22260556 5.85276499 6.60614321;
        4.21324591 5.42913348 4.87537309 6.17836485;
        4.13799553 4.38583952 6.69162108 6.26032609;
        4.00868037 5.15656188 5.17515991 6.6259177;
        4.3570751 4.30453618 5.05002251 4.97053901;
        4.39064066 4.98931752 4.81656869 5.31713771;
        4.4154811 5.47259986 4.14781426 6.80949153;
        4.50828996 4.52301323 6.56999835 4.88993607;
        4.63527559 3.8886963 4.91738798 6.28557664;
        4.29921748 6.49393117 4.6598006 5.38944288;
        4.07660839 6.50397299 6.09570293 6.61482972;
        4.20570742 4.27368506 4.38425966 7.06300432;
        4.09694058 4.93359779 5.35623052 6.34134138;
        4.03391269 6.41659873 5.5054417 6.2379691;
        4.55254741 4.34646822 4.99559019 6.44045206;
        4.35132112 5.02722852 4.98057912 6.36760753;
        4.09582644 5.33860988 4.7059602 6.08691111;
        5.68718457 4.64340016 6.14239465 5.97277912;
        4.24541782 5.57269407 5.25490445 5.05257579;
        4.24378643 4.76701833 4.06989572 6.06078002;
        5.37962409 5.74864285 4.76003953 6.81797492;
        3.66002346 4.72940642 5.68250057 6.75403642;
        4.73596263 4.18884067 4.1030782 6.85075184;
        4.59221418 4.8002306 4.49321411 5.75941635;
        4.04645554 5.08294971 6.13499291 6.56440532;
        4.24488393 5.49807469 4.58755106 4.98864755;
        5.83201246 6.16502445 4.69780907 6.73680384;
        4.68192828 3.89213164 5.57177921 4.5024398;
        4.29339565 4.18841055 3.96240009 6.54241229;
        4.27458757 4.80854862 4.62965907 6.74191327;
        4.61020471 4.1178987 3.96522008 6.32059099;
        5.8780905 6.32848385 4.07812221 6.39666083;
        4.49444638 4.45742499 6.26455954 6.69277676;
        5.85928762 4.5684403 4.57334648 6.74452512;
        4.31396521 5.80815015 4.56057464 5.45405376;
        4.73960298 4.48472814 4.92493616 6.77439584;
        4.40285158 5.99551292 3.84860796 6.8434443;
        4.03500064 4.66549268 4.5748333 6.42737722;
        4.27843789 4.09544884 5.73163971 5.13773749;
        5.53355007 4.31191379 6.19113356 6.65144362;
        6.29073745 6.03787324 5.66560807 6.32837462;
        3.94522156 6.3702776 4.44387765 6.40759786;
        4.33573123 3.95863672 6.2377112 6.11023131;
        3.70100699 3.94271979 4.22721473 5.50328576;
        4.10168922 5.26701566 6.51779646 4.94988987;
        3.99233037 6.76983428 6.77899938 6.40366445;
        ];
end
end
