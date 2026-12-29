function f = atlas_half_violin(scenario, palette, source, output, options)
% 半小提琴图  /  Half violin plot    ·   half_violin
% 紧凑分布比较
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_half_violin(2,'balance',[],'myplot.pdf');
% 例  f = atlas_half_violin(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   coral   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   02  偏态长尾   /   wash   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
%   03  双峰混合   /   balance   ·   每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。
% 参考入口  https://github.com/RainCloudPlots/RainCloudPlots  ·  https://seaborn.pydata.org/examples/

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
key='half_violin'; s=scenario;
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
        xl='Group'; yl='Latency (ms)'; pal='coral';
        D=[
        4.27672763 3.95201524 5.90703023 5.13797466;
        3.87301007 3.48366712 5.22655838 5.42116038;
        4.70329187 4.77520165 5.32281028 5.29285712;
        3.80987101 4.40909426 5.36211069 4.88789254;
        5.04446646 4.10704774 6.25470989 5.34913697;
        3.49683267 5.31582406 5.1721276 5.78600624;
        3.63523875 4.9364561 5.66875443 6.67869893;
        3.97458055 4.58326802 5.32572997 5.45696471;
        4.54764234 4.30785439 4.99320463 6.05578472;
        4.22476947 4.41010627 5.71183404 5.54448664;
        4.64208499 4.46902296 4.8106471 5.5223986;
        4.86840084 4.07005486 4.86339923 5.93795187;
        3.83268955 4.2200904 5.67953505 5.66198397;
        3.83897266 4.56387567 6.7923514 6.18251591;
        3.88288643 3.55863934 4.89030699 5.59923504;
        4.43599716 3.92680917 4.80055017 5.73050048;
        4.72784519 3.97087525 4.11444719 4.25416893;
        4.10274992 3.71073159 6.13822148 5.51372475;
        3.0465805 4.15712176 5.78642599 5.86016263;
        4.15561005 5.20454633 5.4359865 5.06470097;
        4.72590496 4.34656123 6.37064477 6.13226966;
        3.5431424 4.18717318 4.33627917 5.45207024;
        3.20799409 4.92737056 7.05008861 5.65807597;
        2.85456729 4.50217616 5.66396962 5.8952154;
        3.47665869 4.68448769 4.64219733 5.87043903;
        3.72480024 5.1021839 6.09378715 5.03626805;
        4.54193592 4.73059359 6.75262719 5.03742703;
        5.17652236 3.61636568 4.04733643 6.36258785;
        3.80034668 3.8328518 4.33923956 5.66879151;
        4.56410997 4.88430299 4.11699598 6.76800629;
        4.36603382 4.74434484 4.57151438 6.15354579;
        3.42208437 5.00426216 4.88527949 5.2313169;
        4.26099962 3.43919676 6.39009039 5.685184;
        3.90919622 4.26809859 6.12848239 4.93188505;
        4.21689691 4.71354496 5.37798652 5.56851545;
        3.21756282 4.47170572 5.71384854 5.34673013;
        3.16394108 4.29756958 4.82078293 5.99160407;
        4.79530703 3.95306795 6.01766107 5.59122683;
        3.1851561 4.60819192 4.27095074 5.95195172;
        3.48170419 5.33713433 4.34995399 5.73743472;
        3.9389643 4.39801531 5.22219818 6.18787377;
        4.1623862 4.64614924 4.43262893 7.19914757;
        3.72926001 4.77446946 5.51843408 5.76998959;
        3.98533368 4.84333541 6.2633938 6.51337503;
        4.51620672 4.52884768 4.79411828 5.54147009;
        3.78904175 4.8836196 5.42476574 5.47976047;
        4.38369374 4.49899796 4.55739042 4.96617455;
        3.67153583 5.11484986 5.82057526 5.90719095;
        ];
    case 2  % 偏态长尾
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='wash';
        D=[
        3.04519543 3.74265052 4.80654861 4.96571282;
        3.07867495 5.38124723 4.68693409 3.2927649;
        3.5686046 3.98423079 5.02015464 3.90554435;
        3.38532931 4.16237741 4.22733178 4.46655739;
        3.49773842 3.75197876 4.00668909 4.34908513;
        4.7454614 3.11848154 3.91176371 5.64098548;
        3.71490706 4.84131549 4.63719329 3.71168111;
        4.48758447 3.7741036 4.8068684 3.59840571;
        3.38644785 3.64871292 4.19919436 4.61636743;
        3.03309037 5.17136243 3.58588961 3.58938976;
        4.52923116 5.01354827 4.20932517 6.11093077;
        3.99105492 3.73028094 4.77698366 3.74019613;
        3.26166435 4.1088201 6.33697752 3.81816883;
        3.43801921 4.9778677 5.7093101 2.9290216;
        3.56323381 6.01394566 4.53632886 3.22676414;
        4.26411837 4.10804408 4.20176247 4.48972221;
        4.15436835 3.59763089 4.52214821 4.0855352;
        3.88315809 3.24393701 4.546192 4.69204546;
        4.97382573 3.53898874 3.87973185 3.62725604;
        3.51650835 5.34757141 6.32640758 4.23480506;
        5.03607924 5.54794137 3.51559197 4.19886325;
        4.4607015 4.55338072 6.31464935 5.20421099;
        3.89998164 3.42962409 4.90851527 3.94143187;
        3.62968856 4.05407374 4.37310529 5.40535055;
        3.32518865 3.70873971 4.76925865 5.85894179;
        4.03715414 6.48711561 4.70741389 5.40921776;
        3.16511236 3.99061281 3.98084032 4.4989284;
        3.95950402 3.2659224 3.68154815 4.73182443;
        5.34516917 5.45007316 4.6485627 4.14040526;
        4.18319131 4.65901223 4.14333006 4.79782952;
        3.49093667 4.9693838 5.4074446 6.43705978;
        4.36780757 3.77149784 6.08073755 4.84623555;
        4.04326036 4.8678085 4.50938532 5.22000053;
        3.6499443 5.79596309 4.16015168 4.4066976;
        3.57809066 4.13044927 4.54410392 3.62468858;
        4.44595368 4.73737214 3.64254607 6.33372246;
        4.74094167 4.45124554 4.47617431 4.6564857;
        3.48741426 4.32210822 4.24337171 5.60709904;
        3.67884205 2.60535264 4.41190463 4.11472903;
        4.3260546 4.13478392 5.10389888 5.34705028;
        4.55836442 3.93461805 4.19317375 4.43589772;
        3.30504353 3.91413425 3.90099764 5.67820237;
        3.4943824 3.83456958 5.07767989 4.39034906;
        3.01647925 3.50426451 4.12058989 4.38206885;
        3.27645788 4.73866889 4.70878026 5.58732876;
        3.18628144 4.24071523 4.61634436 5.38714991;
        3.96891397 5.21063815 4.7987278 3.52310524;
        3.51650553 3.88305021 4.60203276 5.08648074;
        4.00251967 3.83670964 4.72909117 7.06784416;
        4.31292374 3.87877746 5.71720669 3.18252164;
        3.28762288 5.84546536 4.61354423 5.74646187;
        3.77370028 3.49338888 4.37725186 4.57457204;
        3.54149709 5.67436249 4.46614102 6.62637579;
        3.85134109 2.85097761 4.706255 3.92760154;
        4.35587389 4.65785601 3.71768958 4.13688628;
        3.5794472 3.98860741 4.55159242 6.16941816;
        4.11240304 4.29711096 4.5419615 4.76615948;
        4.27610608 5.88730238 4.40397502 5.3712265;
        3.98540443 5.83233782 4.4037537 4.025437;
        3.79732692 4.02667822 4.36618922 3.9824243;
        3.41783108 5.45768752 6.02605631 4.33602311;
        3.54370034 3.33382388 5.28616951 3.14018529;
        3.92885532 4.91762314 3.49728271 7.7891552;
        3.36419854 3.69254481 4.42945913 6.57016395;
        ];
    case 3  % 双峰混合
        h={'A','B','C','D'};
        xl='Group'; yl='Latency (ms)'; pal='balance';
        D=[
        4.0243883 5.54129454 4.5427917 6.85841099;
        3.93494915 4.70931194 3.86386375 6.61647163;
        4.22467527 5.75898738 4.16341026 6.38030826;
        4.73263518 6.4962963 4.33262762 5.19382009;
        4.08816404 3.89132693 4.76652734 6.27301017;
        3.82947901 4.24248854 5.3657744 5.23562633;
        4.34472104 6.38640121 5.55002398 6.03834134;
        4.23787366 4.84663529 5.53889447 5.13872697;
        5.62268778 5.94948809 4.46168881 4.84703384;
        4.71703723 6.33061336 4.13740277 6.63734364;
        4.28208576 6.16557515 5.12149014 6.56240372;
        4.26261936 5.99787926 5.07746839 6.416121;
        4.46219738 4.22053586 5.21624846 4.99369249;
        4.40582116 4.52735307 5.00463654 5.39701625;
        5.63666759 4.60778072 4.55805711 4.8516725;
        4.54770781 4.35385403 4.92864198 6.518816;
        4.09908085 4.74108917 4.08256309 6.81541623;
        4.14028878 4.52698491 4.9018918 7.1137215;
        4.37401027 6.35025536 5.94797712 6.64956084;
        4.27408612 5.98143097 4.5770627 6.31741765;
        4.26376434 5.43567089 4.70421762 6.60265729;
        4.19845206 6.20869147 4.54509616 6.51879044;
        4.5567028 6.40898449 5.20224552 6.79900261;
        4.46036861 4.78005991 4.44897889 6.63035526;
        4.26433994 5.74525949 3.69853142 6.31864036;
        3.96228101 4.66048716 6.74842717 6.30679574;
        4.13157022 5.97930314 7.23850958 6.26223761;
        4.51083241 6.21657477 5.30330675 4.90862448;
        6.0807381 4.68356921 5.19951372 6.55593656;
        3.98084135 4.82890861 5.06859053 4.90449445;
        4.16546971 4.22041929 4.56409719 4.70046424;
        4.48063592 3.30583307 4.18325464 5.06940537;
        4.5131357 5.06249037 4.16876104 5.07255325;
        4.38354619 4.93462351 4.38790247 6.73018945;
        6.17484697 5.47919662 5.3123491 4.67462008;
        4.24709319 4.89558053 4.68565785 6.4597695;
        4.33504881 4.85620033 5.02341626 6.11981179;
        4.51022966 6.12782201 4.68450546 7.00319891;
        5.65734188 5.06371614 3.99689644 6.56086902;
        4.2500706 6.27862487 5.05854977 4.76848826;
        4.07328522 4.2820987 5.5419507 6.33909104;
        4.66566737 5.71267876 4.2284886 6.91259722;
        4.23108102 6.06455147 5.21785169 6.56136511;
        4.6835505 6.43888184 5.02645931 5.11510238;
        4.27137998 4.34362579 6.23747002 6.50885523;
        5.65814429 5.72355711 4.94099354 6.27011193;
        4.50891431 6.51238726 5.14524845 5.30337732;
        3.9483418 4.85129492 5.69425976 7.11220101;
        4.6606561 6.44069845 5.3964136 6.91093773;
        4.44277392 4.12110632 5.18837006 5.38603988;
        4.13017172 5.26945381 4.7605173 7.0844449;
        4.14571626 5.02734566 4.82301198 6.33588162;
        5.74144974 4.78084399 5.89796488 6.52056788;
        4.5445317 4.55135485 4.62182193 6.438867;
        4.73755489 6.03626473 5.10448188 6.73253507;
        4.41461702 4.8241568 4.64462758 5.00353383;
        4.29026087 6.77822986 5.04820686 6.29911818;
        4.33371999 4.98073452 5.13699046 6.34509617;
        4.58154304 5.09346021 6.37083077 6.12102686;
        4.30970202 4.0768873 7.30851894 6.21075416;
        4.43850101 6.27449291 4.66413692 4.99900766;
        5.93222935 4.81563224 3.82982282 5.13716622;
        3.78556564 4.54940298 4.81789362 4.78035139;
        4.41045175 4.62367606 5.64605673 5.00941253;
        4.39115149 6.61352178 6.71339775 6.63915767;
        6.09747086 6.3364088 6.3128733 5.99341221;
        4.16601167 4.31941748 4.89616168 7.12189668;
        4.47378816 6.0969942 6.21699048 4.34544854;
        4.46289436 4.68801456 4.29890459 5.27620558;
        4.15981074 5.78909542 6.72148409 4.89462679;
        4.12288028 5.17166126 7.00743491 6.36728643;
        4.04823962 6.48357983 4.41915204 6.24846651;
        5.79112274 6.21703121 5.39126588 4.41986616;
        4.23474676 6.32681275 6.18163915 6.31586755;
        4.37102347 4.81894405 5.39481065 5.22184478;
        4.72792589 5.97773791 5.97732973 6.78816094;
        4.40473622 5.7332798 6.36847552 6.20792518;
        3.8555366 6.49198557 6.39466565 5.21021518;
        4.61243117 4.35265225 4.62465016 6.52211843;
        4.14350315 5.92035692 4.93164764 4.91828978;
        ];
end
end
