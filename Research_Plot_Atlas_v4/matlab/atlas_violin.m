function f = atlas_violin(scenario, palette, source, output, options)
% 小提琴图  /  Violin plot    ·   violin
% 展示概率密度
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_violin(2,'balance',[],'myplot.pdf');
% 例  f = atlas_violin(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   pastel   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   bloom   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   fusion   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
% 参考入口  https://github.com/bastibe/Violinplot-Matlab  ·  https://seaborn.pydata.org/examples/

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
key='violin'; s=scenario;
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
        xl='Group'; yl='Latency (ms)'; pal='pastel';
        D=[
        3.29432728 4.62981026 5.53208325 6.10530125;
        4.16028769 3.96199321 5.92235234 5.39880891;
        3.67673661 4.33152195 5.14841945 6.00698572;
        3.66647932 4.65694222 5.36542793 6.03461936;
        4.60508896 4.00777457 6.75115571 5.46988802;
        4.33214127 5.07933541 5.04900584 4.81048072;
        4.09686992 4.60287846 6.18329615 5.11966286;
        3.57778037 4.44348163 5.46824344 5.40665786;
        4.7296158 4.32491156 5.58688318 5.73516256;
        3.62905984 4.47057599 4.07363523 5.69165037;
        3.8323144 4.70736775 4.8873012 5.12041365;
        3.92939096 5.20215652 6.00718273 6.34430562;
        5.35230651 3.93579473 4.75193863 5.67177525;
        3.62387599 3.93479263 5.67748423 5.82164116;
        3.56431045 4.33252689 5.15968556 5.84409861;
        3.94635561 5.42208731 6.43096143 5.36312595;
        3.9828532 4.23691099 4.91630216 5.80169869;
        3.04115007 4.83043455 5.05368469 6.07703826;
        3.33867088 5.1876927 6.31131288 5.22008115;
        3.78278893 5.05755858 4.08838666 5.02810065;
        4.60177991 4.87308434 5.82863701 4.89364578;
        5.2925104 5.00558345 6.01204155 5.19526351;
        3.4881046 4.05387052 4.51919471 4.95558296;
        3.28379324 3.9235769 5.34093686 5.53139432;
        3.85587678 4.96923229 5.76075584 5.21554304;
        4.88894094 4.58718788 4.00915496 5.69297142;
        3.41930578 4.49380605 5.9086053 7.17399306;
        3.84644565 4.36637671 6.779778 4.51337124;
        4.28342216 5.20035683 4.88370294 5.75325094;
        3.38756546 4.46658398 4.35141251 5.85970384;
        3.79705938 4.3220709 4.64729089 6.02175594;
        4.87070384 4.1657999 4.33493092 6.1875516;
        3.69225273 4.65663608 4.8445054 6.00339546;
        3.66175796 4.27404283 5.64868772 5.86485894;
        3.39032523 5.15492207 4.11531936 5.80121335;
        4.25774126 4.52369726 3.74130266 5.79647704;
        5.08583241 4.61823136 5.02820848 5.43276179;
        4.80662183 4.35566859 5.86745922 5.97603732;
        3.9518282 4.08149103 5.71996799 5.03328213;
        4.0822571 4.90584101 4.73830555 6.01761223;
        3.52261791 4.67160633 6.27691534 5.26943973;
        4.34503481 3.63360355 5.78799832 5.25141616;
        4.60884214 5.46050312 5.21419183 5.55997562;
        4.28109863 3.67558071 6.83132304 6.33219105;
        3.79863067 4.65692822 4.2703783 6.07051547;
        3.5536818 3.85093456 5.04545539 5.48817856;
        4.2058728 5.55923286 5.52318284 5.06513398;
        3.35810259 4.65351296 4.93215772 5.69507125;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='bloom';
        D=[
        3.99552795 5.0437889 3.91256676 4.24298563;
        4.04102829 3.89681019 4.19897297 4.16243788;
        3.49699921 3.30286623 3.81514422 4.34457485;
        3.62237273 3.71825797 4.76929557 4.60945662;
        3.41880741 6.2525872 5.03959584 5.57521625;
        3.76663758 5.20288248 4.4759238 3.24275459;
        3.59498845 3.89938349 4.47096551 4.09464696;
        4.60246004 6.65168722 4.28948385 4.09065546;
        4.25217115 3.87893404 3.56146605 3.71713657;
        4.01436057 6.18041872 3.83614203 3.94546868;
        3.48770734 3.56434316 4.17512612 3.4640284;
        3.46200966 4.400133 4.26634937 4.21591732;
        3.79346054 4.01384228 4.17364952 3.98046567;
        3.66105589 3.22348691 3.84963271 5.81390618;
        3.79674013 3.51787256 5.14738219 4.26852808;
        3.44201696 4.16737289 3.76294251 4.01646544;
        3.64192619 4.49287311 4.77794338 5.5259211;
        3.71336601 3.83738652 5.47861969 3.91108694;
        2.90101468 3.45962305 4.72182072 3.37415754;
        3.60714823 6.17787063 4.55190559 4.93786156;
        3.83163356 4.02306262 3.95979536 3.40651735;
        3.74680375 4.25420706 5.14005464 5.20310027;
        4.80521982 5.84615555 4.3661583 3.75577985;
        3.25295584 3.74542671 3.42007945 4.3542408;
        3.48008342 5.01264458 4.05296384 5.65376423;
        4.80824902 5.85954492 4.51054407 4.66069881;
        3.92188373 4.23840593 4.14023824 4.8400263;
        3.20146445 4.90673303 5.11809126 4.07011834;
        4.37680945 5.92203895 3.86193366 4.17643787;
        3.40463158 5.43600006 4.50971319 4.08824691;
        3.72396622 2.66718599 4.66754609 4.55071627;
        3.50598911 3.74400651 5.54253177 4.55075136;
        3.72823096 5.81757838 4.77951241 3.59226381;
        3.90414191 7.06359106 3.81003812 4.74109004;
        3.89235516 4.70804764 3.68287532 3.91630027;
        3.68254439 3.09278883 3.72796804 4.59939132;
        3.12240913 5.24358829 4.30624237 4.66514647;
        3.92313099 5.31802013 4.46353011 4.31941006;
        3.48558193 4.93260398 4.80032176 3.88988477;
        3.25362419 4.98979007 4.58402827 3.85104633;
        3.95939554 3.50443136 3.78153393 4.20118329;
        3.96332126 4.82277484 4.82860389 3.49252388;
        3.83946071 4.30842989 3.55671749 3.80436902;
        3.10239496 4.1553446 4.54408908 4.72485726;
        3.85525341 3.5388489 3.79185744 4.65750162;
        3.6056309 3.21580841 5.63881007 4.05664217;
        3.7346276 7.06252688 4.82545 4.12115616;
        4.10454821 3.70087232 4.40462955 3.92108656;
        3.93669171 3.70580369 4.05335695 5.56962171;
        3.99225609 4.19427303 5.91629609 4.50123761;
        4.54968502 4.72693519 4.45698474 4.13384735;
        3.56521951 4.35788817 3.75653611 3.27462411;
        4.82066667 3.65835043 4.53954277 4.40849684;
        3.33670103 3.95551263 4.73660686 4.44233752;
        4.11185255 4.19141278 4.63694138 3.81647436;
        4.22344283 6.54864494 3.33437729 5.70240845;
        4.39698866 3.69946602 4.47951182 4.18703828;
        3.78794633 4.31041119 4.15838292 3.67923982;
        4.83514057 3.87026022 5.80477276 3.58638314;
        5.33346223 4.23589272 4.92204322 4.87035911;
        3.8190464 4.02125317 3.98334609 5.56442811;
        3.82563891 3.86051471 5.44140344 3.29834375;
        3.67088479 3.1850874 4.37582926 4.59711613;
        4.06313944 4.61874223 4.0698253 6.1277413;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='fusion';
        D=[
        4.17676549 4.20438694 5.37930023 5.28065345;
        4.56487432 4.20352153 4.65947823 4.91702913;
        4.23195872 5.60480126 4.81917366 5.20263501;
        4.32911533 6.72854092 4.61673002 6.44584371;
        4.19408588 7.0514548 4.43857534 6.96614957;
        4.1812163 4.52004751 3.97978833 6.43779651;
        5.7473293 4.64043614 4.9059971 6.80759121;
        4.5374241 6.46324003 5.33227377 6.46701534;
        4.21536511 4.4552815 5.75777009 4.86391543;
        4.48101084 5.78950329 4.57085814 5.17923759;
        6.04681045 4.79758309 4.1952865 6.1728758;
        5.46552063 4.63449107 4.28353869 4.87026621;
        4.48629618 6.51827178 4.203819 4.89412447;
        4.43984297 6.11282125 6.894502 6.84715701;
        4.14397094 4.83055306 5.9985111 4.78837835;
        4.28927648 3.75321647 6.36424271 5.97105614;
        4.32719873 4.98804139 4.84294617 5.15041362;
        3.74291021 5.03485126 4.39981325 5.0737551;
        4.37083974 6.40967779 6.29945651 6.26179765;
        4.01660751 4.81775756 4.97654587 4.81177678;
        4.31031181 4.30797102 4.1688979 6.40004383;
        4.04409639 5.52803479 6.48734674 6.01562123;
        4.54031617 6.14930386 6.49520216 6.59798448;
        4.18641837 4.39410085 3.92827868 5.03286983;
        5.97803149 5.99778364 3.687006 6.31879877;
        4.42781186 5.31853002 4.70187524 6.07479141;
        4.27689955 4.69421629 6.17176387 4.7287173;
        4.1051306 6.68309982 6.74282397 5.24480651;
        4.50068635 4.91790833 7.03860572 4.45611463;
        5.71175825 4.72518743 4.92552852 4.67658088;
        4.29926166 5.2799194 5.40104918 6.62274024;
        4.43058582 4.68180979 5.15660098 6.91486456;
        4.04697865 4.9412163 6.38226888 6.72733948;
        5.94982331 4.23416904 4.50780983 6.52171139;
        4.2589223 5.8799721 6.09626983 5.02828138;
        6.32438475 5.29562864 5.12749337 5.07732001;
        5.7772582 4.24277742 4.60552674 4.77632117;
        5.84618109 6.21070613 6.09915865 4.70193057;
        4.33363395 5.54211933 4.37678785 4.54972485;
        4.59531247 5.63590944 5.12265693 6.24753656;
        4.74126995 4.55990503 3.57677405 4.5825446;
        4.42109593 4.35174995 5.00524442 5.0721804;
        4.39766967 4.56591439 5.8746496 6.46184066;
        3.80449684 6.68137182 5.13692711 4.89478092;
        4.48568273 4.42972182 4.16220909 6.52830949;
        4.64668819 6.03012551 6.80019951 6.04284241;
        4.42417789 4.89054176 6.87234418 6.53616063;
        4.0106585 6.84232257 4.52678908 6.37804262;
        5.63824262 4.86098104 4.5628251 5.14590474;
        3.99138217 6.66952513 4.92578495 6.63491053;
        4.94090106 6.61863628 4.95154329 6.39524084;
        4.24307051 4.46219731 4.40088063 6.25667725;
        4.22895925 4.29641496 7.74814241 4.9580312;
        4.54062203 6.27628422 5.88584438 5.36057807;
        5.26072963 6.10075009 4.68645097 4.95882706;
        4.08688779 5.88427504 4.38624607 5.28480035;
        4.57722594 5.21705198 4.73693952 6.50063937;
        4.3223833 5.78265967 5.27263665 6.16063087;
        3.96266048 5.52845569 5.30552888 4.79097705;
        4.66542574 5.46662384 5.19530636 6.96348159;
        5.864178 6.14854801 3.86796328 5.12756097;
        3.87872428 5.88461758 4.93677577 6.00303687;
        5.71057241 4.49502934 4.91653692 6.87333797;
        4.39528909 6.47049968 5.20077582 6.75527111;
        4.40114783 4.9357883 6.42402792 6.93326447;
        4.17118645 4.11006735 3.7532309 6.28657577;
        4.89869746 4.16829198 4.59297133 6.27821284;
        4.20844138 5.93862344 6.95750464 5.15559919;
        4.66715631 4.47152537 4.84167368 6.61131151;
        6.26008361 5.84812159 4.35074381 7.10621779;
        4.04486592 5.09279548 4.82608258 6.31751065;
        4.62640554 5.26272877 5.13209318 5.22874396;
        3.74067987 5.30803737 4.12402184 5.16802541;
        5.71708382 6.14103145 5.71645599 4.761465;
        4.22645824 4.87875743 5.93629182 5.24087772;
        4.57839881 6.15401515 4.74222113 6.52218579;
        4.00244195 6.1380328 4.23538084 7.10852785;
        4.11298693 3.80661514 4.5709852 4.99526858;
        4.43995156 4.36524956 4.055192 6.65628953;
        4.51626103 6.06029203 4.53644321 6.6550295;
        ];
end
end
