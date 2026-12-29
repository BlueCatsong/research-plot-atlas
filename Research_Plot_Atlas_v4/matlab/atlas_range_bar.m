function f = atlas_range_bar(scenario, palette, source, output, options)
% 极差柱与分布区间  /  Range and interquartile bars    ·   range_bar
% 原始点、极差、四分位距、中位数和均值分层显示
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_range_bar(2,'balance',[],'myplot.pdf');
% 例  f = atlas_range_bar(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  准确率评测   /   spectrum   ·   每列为一种方法，每行是一次独立试验。
%   02  工艺良品率   /   prism   ·   每列为一种方法，每行是一次独立试验。
%   03  任务完成率   /   ember   ·   每列为一种方法，每行是一次独立试验。
%   04  多模型识别率   /   fusion   ·   每列为一种方法，每行为一次独立试验。
%   05  多站点检出率   /   mineral   ·   每列为一种方法，每行为一次独立试验。
%   06  抗扰任务完成率   /   spectrum   ·   每列为一种方法，每行为一次独立试验。
% 参考入口  https://github.com/mjskay/ggdist  ·  https://github.com/RainCloudPlots/RainCloudPlots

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
o.visible='on'; o.dpi=450; o.figsize=[856 475];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='range_bar'; s=scenario;
assert(isscalar(s) && s>=1 && s<=6 && fix(s)==s,'Unknown case.');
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
n=numel(h);[~,idx]=sort(median(D,1),'descend');
b=rowPair(f,a,n,.11,.527,.045);xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n);xlim(a,spanPad(D,.065));rowFrame(a,h(idx),n,false);
for x0=[.304 .693],plot(b,[x0 x0],[.5 n+.5],'-','Color',[201 209 220]/255,'LineWidth',.65);end
for j=1:n
    k=idx(j);c=P(k,:);v=D(:,k);
    q=sampleQuant(v,[0 .25 .5 .75 1]);
    centerLabel(b,.15,j,sprintf('%.2f',q(2)),9.45);
    centerLabel(b,.50,j,sprintf('%.2f',q(3)),9.75,'center',true);
    centerLabel(b,.845,j,sprintf('%.2f',q(4)),9.45);
    plot(a,q([1 5]),[j j],'Color',tint(c,-.21),'LineWidth',1.45);
    for r0=[1 5],plot(a,[q(r0) q(r0)],j+[-.092 .092],'Color',tint(c,-.18),'LineWidth',1.25);end
    patch(a,q([2 4 4 2]),j+[-1 -1 1 1]*.165,tint(c,.43),'EdgeColor',tint(c,-.15),'LineWidth',.95);
    plot(a,[q(3) q(3)],j+[-.165 .165],'LineWidth',1.8,'Color',[.08 .15 .21]);
    scatter(a,v,j+.275+swarm(v,.095),17,'MarkerFaceColor',tint(c,.52),'MarkerEdgeColor',tint(c,-.2),'LineWidth',.6);
    plot(a,mean(v),j,'d','MarkerFaceColor','w','MarkerSize',6.25,'MarkerEdgeColor',[.1 .16 .22],'LineWidth',1.08);
end
xlabel(a,yl);panelName(a,'Range, middle 50% and raw trials');panelName(b,'Q1        Median         Q3');xlabel(b,'Diamond = mean','FontSize',10);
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

function z=swarm(v,amp)
if nargin<2,amp=.18;end
[~,k]=sort(v);z=zeros(size(v));
z(k)=amp*(2*mod((0:numel(k)-1)*.61803398875+.5,1)-1);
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

function b=rowPair(f,a,n,left,width,space)
if nargin<4,left=.115;end
if nargin<5,width=.535;end
if nargin<6,space=.043;end
base=.148;tp=.885;
if n<=5
    base=.189;tp=.85;
    ff=.78;if n<4,ff=.69;end
    f.Position(4)=round(f.Position(4)*ff);
end
a.Position=[left base width tp-base];cut=left+width+space;
b=axes('Parent',f,'Position',[cut base .968-cut tp-base]);hold(b,'on');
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
    case 1  % 准确率评测
        h={'CNN','SVM','LSTM','Fusion'};
        xl='Method'; yl='Accuracy (%)'; pal='spectrum';
        D=[
        76.4688192 84.6178794 87.3032123 92.4360626;
        75.2441309 81.5785341 85.6510247 92.9230573;
        75.192322 82.6280241 85.9215665 92.7954583;
        75.4357905 85.5161997 85.7070825 91.4024202;
        78.3875898 81.8304991 88.3821534 90.0949537;
        77.6252703 84.6725669 86.8988389 89.7423016;
        79.4228019 85.2592912 89.0589373 91.6686454;
        79.5136036 80.958207 86.62932 94.2855631;
        76.0938009 82.4679231 88.0132937 93.029692;
        76.444528 80.4847521 88.5503543 92.7195029;
        76.1155222 86.3615897 88.424632 95.4257153;
        75.8130405 86.6077388 86.3608145 91.2589458;
        ];
    case 2  % 工艺良品率
        h={'Line1','Line2','Line3','Line4'};
        xl='Method'; yl='Yield (%)'; pal='prism';
        D=[
        86.4203039 86.304771 93.4701445 88.1627616;
        93.5131402 84.6651776 89.4995036 84.5236307;
        90.7972206 82.5046243 93.9363923 83.180154;
        88.96253 84.9634418 92.6934959 83.8876507;
        91.7564663 84.7377598 94.3486258 83.6637047;
        93.8651738 84.6345637 94.3257947 85.4586394;
        93.4620676 84.8620542 93.0279682 84.2413996;
        88.3154959 86.6522843 92.957789 84.1238404;
        90.5159897 87.876676 92.2678827 87.3734403;
        90.0777437 85.1730212 93.8433894 85.8696822;
        86.2413175 82.1392445 94.0516493 84.7950322;
        93.2748868 83.2752208 90.5035093 82.2744659;
        89.5150703 86.2243588 92.9989411 83.0357138;
        90.2463132 82.7145103 93.4062195 83.3298485;
        92.7022227 85.6453303 94.4077307 84.1052539;
        88.8779918 84.6237587 91.9197651 84.0859233;
        94.1294014 85.2178936 94.720636 84.9509707;
        89.9941293 85.1005786 93.5983975 85.8593662;
        ];
    case 3  % 任务完成率
        h={'Arm1','Arm2','Arm3','Arm4'};
        xl='Method'; yl='Success rate (%)'; pal='ember';
        D=[
        72.0778186 82.1802407 94.5106577 86.2258275;
        73.874451 83.3382469 92.7988018 89.7481021;
        71.0913567 86.6009785 94.126995 86.4230561;
        67.8125782 85.6354577 91.4680553 89.462822;
        68.3136301 83.1137985 92.4030036 88.0069389;
        69.859945 80.0576035 91.9629125 88.7591923;
        73.3394885 82.4384077 94.2674936 88.9817832;
        67.7297556 86.6736565 92.1991539 87.4253452;
        68.1403596 81.5090239 92.8599537 90.3310695;
        72.1229899 82.2382727 93.2075364 86.0654889;
        71.7240274 82.1297804 93.705026 89.1495381;
        68.6242548 85.0876546 93.6759552 89.3325186;
        70.890339 82.3107269 96.0689422 87.1748082;
        69.0754804 81.1027552 94.5548684 88.9709298;
        70.6893125 79.8329005 91.4666118 88.0360585;
        68.8019288 80.8069339 92.3326869 89.0068583;
        70.769119 78.7982282 91.2692401 87.4045331;
        71.9447456 81.8611162 93.5624824 87.3461884;
        70.9559466 82.4523954 94.4756565 87.7171216;
        72.1487662 80.5285504 93.1555339 88.8018307;
        70.526319 83.4661918 93.8595652 90.1576041;
        70.3784166 81.3915278 92.0549204 91.9879767;
        71.3179188 83.0598532 97.3052019 88.7205832;
        70.3334135 81.1755082 92.96153 85.9506838;
        ];
    case 4  % 多模型识别率
        h={'SVM','RF','KNN','LSTM','GRU','CNN','TCN','Fusion'};
        xl='Method'; yl='Accuracy (%)'; pal='fusion';
        D=[
        78.908073 90.3897736 72.7550897 85.6142902 86.2955338 79.2330791 89.3428826 93.4977397;
        77.9589417 85.5910359 78.8603875 86.2687869 87.2344062 83.4077752 87.0345563 91.187258;
        75.2245283 85.1547102 69.3766114 85.8950194 87.4271552 83.9529982 88.6171071 93.5583322;
        84.6183767 84.4639191 70.7467962 84.7945645 89.4788221 80.8957977 90.2012229 92.9742086;
        78.8005514 83.0278633 73.7007524 88.6155872 93.8329012 84.8866813 89.0688902 96.1115558;
        75.5835477 83.5348395 72.0021898 88.2977759 91.9015597 85.5133553 91.4046129 95.4589969;
        77.2410198 83.8420169 67.2932096 85.2235057 84.7100868 83.1775914 90.5599728 93.9977148;
        76.2969139 86.7352666 77.4107812 88.1770796 91.6367015 83.2863269 93.1545319 92.8672899;
        76.6479147 81.5883972 73.8073915 88.2131868 92.221572 81.0497039 86.6164191 94.2081764;
        72.6839548 91.8166406 74.7038486 86.0008846 85.5259661 80.9539922 91.4575634 95.9540226;
        78.9358063 85.9576803 77.4629717 85.957995 90.8491263 83.047985 89.9766865 95.4386494;
        82.8170444 82.5556523 77.4232553 85.5878013 91.0743509 79.303721 89.5066158 95.5909219;
        74.950957 84.5009267 73.8205711 87.973478 88.7487569 83.7210979 88.8035662 95.9669579;
        79.6851451 84.1442378 66.6547746 87.5262595 82.4948854 83.8415491 90.9638603 97.2311713;
        74.6576126 85.1142455 76.4400057 86.2130226 87.6611499 83.7156188 89.5012645 93.003073;
        75.5992067 87.1938958 72.324143 85.00012 88.8971421 84.1958147 89.7762623 95.4705409;
        78.3723885 85.3039809 77.8550826 86.0559312 90.2850136 81.0115356 87.4951782 91.7086396;
        75.1216845 88.4906907 72.8639667 89.8578901 88.1007405 84.300273 90.4782552 96.5338247;
        74.2251258 85.0511599 77.4826623 87.0174855 92.3503853 84.5281958 90.4560971 95.8711949;
        76.5389962 88.4949378 67.2293736 86.7008567 89.3550906 76.6257401 91.4117094 94.0377818;
        78.6399253 84.4963525 70.3151537 86.1808204 90.4685671 85.2799431 91.0113358 94.7504358;
        81.3810695 85.9725042 74.8316048 86.5523922 92.0761788 85.4568555 90.8810039 96.2945456;
        ];
    case 5  % 多站点检出率
        h={'North','West','South','East','Coast','Hills','Lake','City'};
        xl='Method'; yl='Recall (%)'; pal='mineral';
        D=[
        84.2123968 84.7214198 67.7318983 84.8264684 85.3115206 87.3125297 88.2283358 91.0953224;
        75.764595 83.2215959 73.8062975 83.29838 87.7502157 77.3623825 87.8690548 90.9916818;
        79.9432971 84.2849426 77.1550491 87.635564 90.7684162 78.2424361 91.4900118 92.6596078;
        79.4849229 83.134429 70.7982904 79.7320323 84.5552475 82.7794296 89.0739907 89.2953658;
        80.759718 82.155686 69.07862 83.5140166 84.1079819 81.4898651 89.9978328 91.7643787;
        76.2746876 81.578977 69.5574647 86.0025605 89.3883102 87.2514924 88.2600128 90.2684731;
        81.8231324 83.5144126 69.8123397 83.6994318 91.5224319 82.0041204 86.8070894 90.8927797;
        76.8554785 82.1435845 76.7793556 82.3713058 88.7332096 74.015953 88.9723927 92.6515359;
        82.577579 84.5462045 66.1499385 85.0405065 84.3953408 85.365354 87.9625156 96.2869721;
        82.1890413 86.3386576 68.6153884 84.2326326 86.7459383 84.033983 88.8454202 89.2411803;
        83.2711419 80.7730439 71.342885 83.1762302 83.521416 71.7131989 89.0553672 90.3671659;
        83.9647087 83.9559933 68.6822057 85.1126634 90.8784178 80.3083317 88.2048953 94.1761875;
        78.4555789 84.3762335 72.2696988 84.7433187 89.0402618 76.901423 89.979707 92.6555728;
        80.7806305 84.1537715 70.0497508 85.8600688 87.5170612 84.3915239 87.4639385 89.5626966;
        79.5141657 82.5114967 69.5662765 89.794946 88.0257011 78.8558002 89.02894 91.598563;
        83.0161373 87.8746273 72.7917041 84.7496074 96.4304886 77.7647257 87.1886156 93.9574304;
        79.5897066 85.3192365 77.45405 83.1202567 86.5654074 75.3529443 88.9451307 91.0904309;
        82.3828658 83.3045832 70.7927636 83.9589162 88.1634724 79.9273281 87.8701664 91.6066433;
        79.0984807 83.1674495 66.1839222 82.1914213 86.7004574 78.3537109 89.4154781 90.8552312;
        81.4124303 82.495117 69.4098715 86.1703982 89.9920488 80.6288808 89.9931207 92.7815305;
        86.7303377 83.9026236 71.0907874 85.7131849 88.9022543 78.2459473 86.6939713 95.7043882;
        80.6700957 79.8844285 78.8013362 87.4449988 86.7237509 82.7415152 90.1680931 92.1445715;
        79.6880739 82.2032233 67.9104232 81.4900883 90.4034456 76.8411575 88.6822422 92.3283148;
        76.7418737 85.965341 72.4781883 88.2279663 88.2221033 82.3334998 90.994369 97.3404592;
        79.9823337 86.8377796 71.2983562 83.3247646 81.5577071 80.1912852 89.1683242 90.2825787;
        80.7103227 82.0661716 73.3447484 84.7348827 89.8180366 79.3457883 87.984301 90.219745;
        ];
    case 6  % 抗扰任务完成率
        h={'PID','MPC','LQR','SMC','TD3','PPO','SAC','Hybrid'};
        xl='Method'; yl='Success rate (%)'; pal='spectrum';
        D=[
        82.8641249 89.2672346 74.4699076 84.0614464 90.2550778 83.0744428 89.177875 93.2408199;
        77.497413 83.8213786 77.9163834 84.7601217 92.0380477 79.9797227 88.5486658 95.9448722;
        80.6182479 80.8675462 82.6312633 86.6783129 87.7918608 83.2933544 90.6536822 93.1198299;
        76.3195561 84.657431 71.5161824 85.835383 84.8761133 79.6903483 91.6256937 93.9083078;
        80.3839088 83.1794333 74.3087757 82.9532876 86.9483464 86.7218991 91.4712948 96.5174638;
        79.0076534 85.399037 66.2858386 83.3437003 84.618354 81.4482496 91.3150733 91.6511685;
        80.2388723 84.3442107 79.9503187 86.6524543 91.1184506 82.7113821 92.2779508 96.1106726;
        76.7564821 84.3013662 70.1069414 83.8937574 88.2581803 83.099042 91.7282532 93.5992411;
        79.0971244 81.3529096 73.6195204 84.4874649 90.5747829 85.9489087 89.2850682 94.898179;
        76.8717252 86.5162845 78.8622618 85.8410064 84.6618625 76.3443916 90.2024604 94.6688968;
        85.2669976 83.1725882 68.769511 88.1566406 89.9775617 85.8977877 90.6686749 95.1995113;
        76.4634402 82.2785533 76.6845014 87.9750392 89.5420879 82.5981979 89.8390568 93.672229;
        80.7369649 82.5611766 77.4983999 86.4941798 88.945403 81.4505205 90.213096 91.7534003;
        75.6828582 88.9616229 75.7750953 87.0714564 86.9015889 86.2349317 90.4415066 93.5542758;
        81.043484 83.3780964 68.5344527 90.5491027 88.0381831 82.4607618 92.6163333 92.766362;
        78.7028683 84.372845 71.4704026 88.604435 85.0795669 80.1962565 91.0852565 96.6393195;
        79.1479658 84.9589743 79.1244864 85.7073694 79.9001935 81.0340884 90.5849328 92.1760747;
        80.5098909 80.7718336 66.207506 89.3032665 86.2146904 79.8146653 91.3584236 91.5858733;
        85.1134935 80.9318066 70.4073518 83.9733779 84.5098215 78.5276695 89.2699339 98.6652407;
        79.4106458 85.009456 76.8043015 85.1053284 86.2768159 83.9050886 89.5374341 92.6926018;
        80.6414172 83.8962549 69.4478087 84.3439379 84.0622294 82.8278456 90.9746267 92.2146353;
        75.7112259 80.3999968 77.9236504 86.6749051 85.8431993 88.1170025 87.7436772 92.7349299;
        77.6913717 81.4586382 80.2355927 85.8929176 94.0801231 77.5706653 92.1094634 97.8900741;
        80.2335309 84.407351 75.0248971 83.6988158 86.3499919 84.4199356 90.0114309 89.543369;
        78.0021246 80.7037882 77.3360867 88.6501215 83.7741302 79.4058485 87.2527633 91.2252341;
        76.9000006 83.0812926 84.585231 85.0313405 91.7351296 78.5167681 90.1235406 91.1039189;
        75.96716 79.9706569 77.6878575 88.2457064 85.6441534 85.5246884 89.2786248 95.1934912;
        78.2385494 80.4942748 75.7414492 86.1063105 87.4421113 75.7051181 88.6520829 93.7518502;
        80.6410614 87.6341076 72.5474441 86.4245389 85.3435033 81.0795619 90.2649355 92.6434293;
        77.2666095 88.0962824 68.2756041 83.1279854 86.9002862 81.3025626 91.3017446 94.4105338;
        ];
end
end
