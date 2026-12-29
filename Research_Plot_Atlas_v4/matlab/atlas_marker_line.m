function f = atlas_marker_line(scenario, palette, source, output, options)
% 带标记折线图  /  Line with markers    ·   marker_line
% 离散试验点趋势
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_marker_line(2,'balance',[],'myplot.pdf');
% 例  f = atlas_marker_line(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  冲击与回稳   /   wash   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
%   02  双峰载荷   /   balance   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
%   03  缓变温升   /   tide   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
% 参考入口  https://github.com/garrettj403/SciencePlots/wiki/Gallery  ·  https://matplotlib.org/stable/gallery/

% -------- 可修改的默认值 --------
if nargin<1 || isempty(scenario), scenario=1; end
if nargin<2 || isempty(palette), palette='auto'; end
if nargin<3, source=[]; end
if nargin<4, output=''; end
if nargin<5, options=struct(); end
o.width=1.65; o.size=6.3; o.marks=10;
o.markers={'o','s','^','d','v','<','>','p','h','x','*','+'};
o.styles={'-','--','-.',':','-','--',':','-.','-','--','-.',':'};
o.fill=false; o.font='Times New Roman'; o.fontsize=11; o.grid=false; o.ordered=false;
o.zoom=[]; o.zoom2=[]; o.focus=1; o.threshold=[];
o.visible='on'; o.dpi=450; o.figsize=[728 459];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='marker_line'; s=scenario;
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
x=D(:,1);Y=D(:,2:end);
if strcmp(key,'end_label')
    z=avoidOverlap(Y(end,:),.064*max(max(Y,[],'all')-min(Y,[],'all'),1e-9));span=x(end)-x(1);
    for i=1:size(Y,2)
        drawLine(a,x,Y(:,i),i,h{i+1},true);
        plot(a,[x(end) x(end)+.046*span],[Y(end,i) z(i)],'LineWidth',.9,'Color',P(i,:));
        text(a,x(end)+.057*span,z(i),h{i+1},'Color',P(i,:),'FontWeight','bold','FontSize',10);
    end
    xlim(a,[x(1) x(end)+.14*span]);ylim(a,withPadding([Y(:);z(:)]));
else
    if strcmp(key,'marker_line'),o.marks=numel(x);end
    lineSet(a,x,Y,h,true,true);
    ylim(a,withPadding(Y,.08,.09));
end
labelAxes(a,xl,yl);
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
    function handles0=lineSet(ax0,x0,Y0,h0,marks0,show0)
        if nargin<5,marks0=true;end
        if nargin<6,show0=true;end
        n0=size(Y0,2); handles0=gobjects(n0,1);
        for jj0=1:n0
            handles0(jj0)=drawLine(ax0,x0,Y0(:,jj0),jj0,h0{jj0+1},marks0);
        end
        xlim(ax0,[x0(1) x0(end)]);
        if show0
            nc0=6;if n0>=7,nc0=4;end
            topLegend(ax0,handles0,h0(2:end),nc0);
        end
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
function lim=withPadding(arr,lo,hi)
if nargin<2,lo=.06;end
if nargin<3,hi=.12;end
mn=min(arr,[],'all','omitnan');mx=max(arr,[],'all','omitnan');
sp=max(mx-mn,1e-8);lim=[mn-lo*sp mx+hi*sp];
end

function out=avoidOverlap(y,gap)
[z,order]=sort(y);
for i=2:numel(z),z(i)=max(z(i),z(i-1)+gap);end
z=z-mean(z-y(order));out=y;out(order)=z;
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 冲击与回稳
        h={'Time','S01','S02','S03','S04','S05'};
        xl='Time (s)'; yl='Force (N)'; pal='wash';
        D=[
        0 11.6050533 16.1793701 9.43118946 9.36136883 17.9803767;
        1.11111111 13.2026927 7.80418825 1.1272615 9.56853084 17.2093263;
        2.22222222 9.74280762 2.48376784 4.68550822 16.767975 19.3911581;
        3.33333333 25.2063211 21.6831254 34.9188225 47.4162129 48.5771994;
        4.44444444 17.5708097 23.8439113 38.8986851 40.5450568 34.032166;
        5.55555556 14.7608081 26.1708373 35.4372932 28.9402599 26.8320212;
        6.66666667 19.691145 33.761198 32.7236181 24.5979241 28.9570281;
        7.77777778 29.3307035 37.6817348 30.3929519 30.3514163 42.9011704;
        8.88888889 30.6963532 30.2420393 22.3083169 29.3738948 39.0519459;
        10 31.5201139 20.8379402 18.9340208 31.8005625 36.2881926;
        ];
    case 2  % 双峰载荷
        h={'Time','S01','S02','S03','S04','S05','S06'};
        xl='Time (s)'; yl='Load (N)'; pal='balance';
        D=[
        0 34.0853356 42.5979829 33.8388355 25.54576 31.7836784 44.2897956;
        0.833333333 37.1933103 35.8292329 22.3549156 20.4077804 34.834744 46.2194553;
        1.66666667 30.0420189 20.5555403 9.95259053 19.6874035 36.4143686 43.8830588;
        2.5 45.7841018 33.740237 32.3490509 48.3341338 62.0265494 62.0756529;
        3.33333333 51.1162041 43.9160601 55.8633547 79.1676388 89.470468 88.8617708;
        4.16666667 19.5830657 22.4262256 45.5077804 63.9676782 63.9984669 57.4188829;
        5 8.61884837 20.5684165 41.9018836 47.9085962 38.0797565 32.2329011;
        5.83333333 8.32207218 26.2326477 42.7060994 37.7742387 27.0167515 28.3367144;
        6.66666667 25.4439037 47.6095659 54.5358185 42.7351473 34.329096 42.3812507;
        7.5 41.3374721 59.4773408 56.3612314 43.8099978 49.061141 66.3769262;
        8.33333333 35.234496 45.2650214 34.2585028 27.9861693 40.7166991 58.3829491;
        9.16666667 37.5777775 34.0356247 18.9747941 19.7974105 37.7386839 47.9613112;
        10 40.4283118 24.2261336 12.7655613 24.8387119 44.0950359 47.8246102;
        ];
    case 3  % 缓变温升
        h={'Time','S01','S02','S03','S04'};
        xl='Time (s)'; yl='Temperature (C)'; pal='tide';
        D=[
        0 24.5402516 26.2213024 22.0136744 27.8285401;
        0.714285714 28.9555307 25.6353483 24.0300159 30.9278823;
        1.42857143 30.8583572 25.427433 28.026258 34.2088169;
        2.14285714 31.8370817 26.5250806 33.1838766 37.5187024;
        2.85714286 33.1781288 29.3159836 38.8847007 41.3085229;
        3.57142857 31.6491252 32.6076362 43.9527205 44.2560597;
        4.28571429 30.529719 36.4070169 45.2438906 41.7417805;
        5 31.225987 39.6099548 43.1012436 38.8555807;
        5.71428571 31.7499906 41.7674789 40.8240657 38.6472056;
        6.42857143 33.8258838 44.1926337 39.7856165 40.1791899;
        7.14285714 34.1323115 41.7738217 35.7265264 40.9437308;
        7.85714286 38.9479412 42.62829 37.2387317 45.93536;
        8.57142857 42.4131316 42.192069 40.2217295 48.7549779;
        9.28571429 44.5642235 39.5732884 40.4398191 47.5168134;
        10 44.3340223 36.3035671 41.9632946 47.2156533;
        ];
end
end
