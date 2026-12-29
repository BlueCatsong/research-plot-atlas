function f = atlas_win_matrix(scenario, palette, source, output, options)
% 两两胜率与平均胜率  /  Pairwise win fractions    ·   win_matrix
% 同任务逐对比较，平局计半，主对角线留空
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_win_matrix(2,'balance',[],'myplot.pdf');
% 例  f = atlas_win_matrix(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  跨域识别   /   fusion   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。
%   02  多工况合格率   /   ember   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。
%   03  导航任务成功率   /   bloom   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。
%   04  多模型识别率   /   fusion   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。
%   05  多站点检出率   /   mineral   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。
%   06  抗扰任务完成率   /   spectrum   ·   每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。
% 参考入口  https://github.com/jokergoo/ComplexHeatmap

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
o.visible='on'; o.dpi=450; o.figsize=[861 525];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='win_matrix'; s=scenario;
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
n=numel(h);nt=size(D,1);assert(n>=2,'At least two methods required.');
W=zeros(n);
for i=1:n,W(i,:)=mean((D(:,i)>D)+.5*(D(:,i)==D),1);end
rates=(sum(W,2)-.5)/(n-1);[~,idx]=sort(rates,'descend');
b=rowPair(f,a,n,.101,.567,.052);labs=h(idx);
set(a,'XLim',[.5 n+.5],'YLim',[.5 n+.5],'YDir','reverse','XTick',1:n,'XTickLabel',labs,'YTick',1:n,'YTickLabel',labs,'FontSize',9.45,'TickLabelInterpreter','none','TickLength',[0 0]);grid(a,'off');
xlim(b,[0 1.35]);xticks(b,[0 .5 1]);rowFrame(b,{},n,false);plot(b,[.5 .5],[.5 n+.5],'--','Color',[76 89 102]/255,'LineWidth',.95);
for i=1:n
    j=idx(i);
    for k=1:n
        l=idx(k);if j==l,continue;end
        v=W(j,l);col=tint(P(1+(v<.5),:),.96-1.17*abs(v-.5));
        rectangle(a,'Position',[k-.49 i-.49 .98 .98],'EdgeColor','w','FaceColor',col,'LineWidth',.9);
        centerLabel(a,k,i,sprintf('%.0f',v*100),9.6);
    end
    c=P(1+(rates(j)<.5),:);
    patch(b,[0 1 1 0]*rates(j),i+[-1 -1 1 1]*.285,tint(c,.23),'EdgeColor',c,'LineWidth',.8);
    centerLabel(b,1.17,i,sprintf('%.1f%%',rates(j)*100),9.15,'center',true);
end
panelName(a,'Row wins against column (%)');panelName(b,'Mean win rate');
xlabel(a,sprintf('%d tasks   /   each tie counts as half a win',nt),'FontSize',10);xlabel(b,'Win fraction','FontSize',10);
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
function [fpr,tpr,prec,auc,ap]=rates(y,score)
[sorted,ix]=sort(score,'descend');npos=sum(y);nneg=numel(y)-npos;
assert(npos>0 && nneg>0,'Both classes required.');
stop=[find(diff(sorted)~=0);numel(ix)];
tp=cumsum(y(ix));tp=tp(stop);fp=stop-tp;
fpr=[0;fp/nneg];tpr=[0;tp/npos];prec=[1;tp./(tp+fp)];
auc=trapz(fpr,tpr);ap=sum(diff(tpr).*prec(2:end));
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
    case 1  % 跨域识别
        h={'SVM','RF','KNN','LSTM','GRU','CNN','TCN','Fusion'};
        xl='Task'; yl='Accuracy (%)'; pal='fusion';
        D=[
        79.1 81 74 86.9 81.6 70.9 86.6 87.5;
        81.9 79.2 87.9 88.6 87.5 85 80.5 86.9;
        80.4 78 74.6 92.2 78.9 79.3 79.8 80.6;
        86.9 88.8 80.3 90.1 88.1 76.6 80.9 97;
        87.4 85 79.2 94.6 93.5 79.6 83.9 91.6;
        76.2 84.2 78.8 81 91.7 83 84.2 78.4;
        79.3 84.6 83.5 83.4 88.1 74.1 83.4 89.6;
        78.5 81.1 72.6 97 87.1 78.7 86.1 93.6;
        74.3 82.3 75.8 87 86.5 86.9 90 91;
        86.7 79.1 79.7 87.7 84.7 80 83.9 98.8;
        82.6 78.6 83.4 79.5 87.7 75.5 81.6 83.8;
        85.7 86.8 87.5 93.7 84 81.2 79.5 79.2;
        81.7 75.2 82.1 83 86.9 82.8 75.9 91.8;
        74.1 82 79.8 87 84.1 88.4 83.5 98;
        78.3 84.3 73.9 90.2 80.6 81.1 83.3 93.9;
        79.3 79.7 81.4 95.7 80 74 89.6 88.9;
        76.8 86.5 83.2 84.6 89.4 74.4 82 82.1;
        90.3 84.4 72.8 81 79.3 87.1 81 93.4;
        87 80.6 78 79.8 89.8 85 81.3 93.9;
        80.7 92.5 80.3 82.2 76.3 84.9 76.8 86.5;
        82.8 82.9 81.1 87.2 90.4 79.4 87.8 89.4;
        70.4 85.5 77.4 94.2 91 84.3 75.5 88.1;
        85.5 81 75.2 80.4 84.5 74.8 88 91.8;
        79 80.9 75.3 91.9 85.3 74.7 84.9 89.4;
        85.2 88.1 81.7 85.1 81.9 74.3 88.4 81.4;
        91.1 86.1 74.4 86.7 85.1 75.8 84.6 86;
        91.4 72.9 82 85.9 82.1 84.2 75 83.7;
        78.3 76.3 79.5 84 91.2 80.2 83.6 77.9;
        79.4 84.7 75.5 85.5 93.2 80.6 76.6 84.7;
        78.9 87.2 79.7 82.1 81.7 76.9 82.1 87.8;
        87.7 76.6 77.2 89.6 81.6 75.3 81.1 90.7;
        71.4 86.8 76 93.6 77.2 71.9 84.2 82.2;
        ];
    case 2  % 多工况合格率
        h={'North','West','South','East','Coast','Hills','Lake','City'};
        xl='Task'; yl='Yield (%)'; pal='ember';
        D=[
        70 80 76 83.1 78.8 90 78.1 91.1;
        75.7 73.1 88 83.4 95.2 86.3 86.5 98.9;
        88.5 78.1 84.7 84.6 85.1 85.1 85.1 83.3;
        82.2 83.8 81.2 86.9 84.1 79.2 83.1 85.7;
        80.2 82.2 82.2 87.1 90.9 73.3 83.2 87.8;
        78.2 80 78.4 81.7 83.4 84.9 81.7 97.7;
        87 82.3 80 83.8 84.9 79.1 86.4 81.9;
        88.9 80.2 82.3 78.1 94.9 83.1 84.4 90.9;
        76.9 74.5 77.2 91.6 86.9 93.4 73.6 79.1;
        83.8 84.4 78.9 78.7 78 74.2 76.8 88.9;
        79.4 71.5 83.6 85.9 86.9 80.5 84 84.8;
        81.6 80 86.9 88.4 84.4 69.2 72.1 82;
        77.7 77.5 78.2 89 82.9 76.4 72.1 92.7;
        82.2 77.2 77 88.5 93.2 69.1 88.6 86.5;
        79.5 81.9 78.6 85.5 83.4 75.7 75.3 84.8;
        77.7 78.7 78.3 82.4 80 81 80.3 99;
        82.5 81 81.6 90.2 87.3 81.1 86.4 83.5;
        80.6 81.8 82.2 83.8 84.1 79.2 80.2 88.2;
        81.6 77.4 77.9 80 82.6 80.9 85.8 95.7;
        79.5 76.9 83.6 85.6 88.5 77 82.2 86.5;
        93.4 84.3 86.6 91.5 83 83.7 89.5 92.4;
        76.1 73.9 78.7 84 85.5 75 89.4 84.7;
        82.3 71.3 73.8 72.4 85.7 79.5 85.2 81.5;
        83.3 87.2 76.6 83 92.9 78.5 85.8 75.1;
        87.2 85.8 67.9 82 92 87.3 77.3 81.4;
        76.3 76.4 79.5 80.7 81.8 77.8 72.2 91.5;
        85.2 85.9 75.5 82.9 80.3 74.7 75.9 96.3;
        79.7 87.3 80.6 83.9 81.6 76.1 78 87.4;
        85.3 86.5 75.1 82.8 76.2 85.5 85.8 93.1;
        84.1 97 75.6 89.1 75.3 92.3 83.2 86;
        90.2 79.9 82.6 89.6 91.6 75.7 79.8 88.6;
        74.4 87.1 82.4 90.4 89.6 75.6 73.1 84.1;
        ];
    case 3  % 导航任务成功率
        h={'PID','MPC','LQR','SMC','TD3','PPO','SAC','Hybrid'};
        xl='Task'; yl='Success rate (%)'; pal='bloom';
        D=[
        89.4 78.6 80.3 92.4 75.5 89.8 83.6 86.6;
        79.4 82.4 78.6 86.2 99 79.6 86.8 87.2;
        83.5 86 69.9 84.1 92.8 75.7 85.3 83.7;
        75.9 90.2 79.9 82 83.5 80.7 83.5 92.7;
        82 73.1 78.5 86.9 85.2 71.3 75.9 98.5;
        76.2 81.2 84.3 88.2 87.3 76.8 72.4 83;
        96.7 81.2 76.9 86.4 88.7 75.5 84.5 93.9;
        72.7 86.9 95.1 75.9 90.6 75.2 76 91.6;
        88.3 84.4 86.3 81 82.9 82.1 87.2 92.3;
        87.4 85.6 82.3 89.2 82.6 88.3 82.4 80.8;
        85.1 91.9 79 80.1 78.8 80 82.8 86.5;
        79.7 91 84.2 87.5 92.1 85.1 80.7 89;
        82.3 81 83 91.6 82.2 68.2 82.8 87.5;
        79.5 83.2 77.4 86.1 82.1 76.5 85.4 90.5;
        83.2 78.8 83.9 83.2 81 85.3 83.8 87;
        85.8 88.5 82.2 84.7 86.5 87.1 75.9 87.8;
        80.6 81.6 85 85.7 87.9 77.6 87.7 86.1;
        82.4 71.7 71.3 82.6 93.1 80.3 78.9 85.6;
        85.6 85.4 76 79.7 80 87.6 89 96.1;
        75.6 82.1 84.6 84.8 83.1 80.1 88.3 87.7;
        82.1 86 66.3 83.1 82.8 75.2 87 84.8;
        83.7 87.3 78 87.1 87 78.7 77.3 79;
        77.5 88.6 83.5 80.8 85.5 80.4 86 89.9;
        84.4 75.6 65.3 79.3 81 77.3 79.4 90.8;
        84 82 73.3 87.9 82 90.3 82.6 92.5;
        75.7 84.8 74.5 80.5 86.2 88.4 79.1 88.3;
        79.5 87.7 81.5 91.6 79.5 81.5 84.7 94.6;
        81.5 88.1 74.7 83.8 75.4 80.3 88.5 91.2;
        76.5 90.9 81.4 88.3 93.9 75.8 92.7 89.3;
        74.5 77.4 84.2 88.6 79.1 89 89.2 92.9;
        77.7 76.4 75.3 90.4 89.6 80.3 90.9 94.9;
        79.2 84.5 78.5 81.1 80.3 83.3 83.2 99;
        ];
    case 4  % 多模型识别率
        h={'SVM','RF','KNN','LSTM','GRU','CNN','TCN','Fusion'};
        xl='Task'; yl='Accuracy (%)'; pal='fusion';
        D=[
        78.7 78.2 83.6 89 88.2 79.8 82.4 88.9;
        79.9 77 81.7 84.2 87.5 77.4 78.8 80.1;
        79.6 86 84.1 81.1 78.2 74.5 77.5 81;
        75.6 80.9 78.8 89.8 76.2 82.9 84.7 98.2;
        74.5 90.3 83.1 89.4 78.9 82.6 75.2 92.8;
        86.5 76 85.6 83.6 76 77.8 84.1 88.3;
        75.9 85.9 80.6 87 88.9 91.3 91.8 79.8;
        75.4 85.1 66.2 85.7 72.6 80.4 87.1 86.4;
        78.2 84.5 74.7 90.1 85.3 75.8 78.9 87.3;
        78.2 80.3 78 92 79.4 81.9 73.8 99;
        88.3 83.6 77.3 99 80.3 86.6 71.9 91.4;
        76.6 81.4 68.4 78.9 80.1 79.4 82.4 96.2;
        82 76.1 84.1 84 80.2 73.4 92.8 93.6;
        77.2 82.2 83.3 87.1 92.9 83.1 81.9 84.2;
        87.7 88.9 78.8 82.6 92 74.8 81.1 89.5;
        75.6 79 79.9 92.3 85.8 86.4 92.9 83.9;
        81.5 82.6 80.3 90.4 77.8 72.6 79.8 87.2;
        79.2 84.2 81.5 91.5 82.7 77 69.9 85.3;
        80.7 82.8 82.2 85.8 92.3 82.8 79.7 89.4;
        93.6 82.8 82.5 90.8 88.8 78.7 84.1 85.7;
        76.1 81.8 75.2 87.9 81.3 83.8 77.6 86.6;
        81.8 80 80.8 91.1 79.8 82.6 80.4 85.5;
        81.5 79.6 83.4 83.9 81.3 80.5 75.6 93.8;
        88.8 89.7 83.7 83.4 83.5 79.7 87.7 82.3;
        90 84.2 76.1 88.3 86.7 71.9 84.6 79.2;
        84.2 88.9 78.1 85.6 82.8 78.1 81.2 83.9;
        79.1 86.9 73.9 77.8 86.6 81.5 86.2 96.2;
        80.1 68.1 74.9 85.6 86.7 78.4 76.6 91.4;
        81.8 81.6 87.4 80.6 83.3 79.5 79.6 86.3;
        82 79.9 79.7 87.4 92.8 77.6 80.1 86.4;
        78.1 77.5 88.6 76 86.7 86.8 77.5 93.6;
        79.6 79.8 82.7 77.7 85 87 80.9 90.2;
        ];
    case 5  % 多站点检出率
        h={'North','West','South','East','Coast','Hills','Lake','City'};
        xl='Task'; yl='Recall (%)'; pal='mineral';
        D=[
        82.8 82.4 79.8 85.6 86.7 86 94.3 88.3;
        81.7 81.7 83.7 83 84 73.9 80.1 95.6;
        78.6 83.7 80.3 89.9 89.6 79.6 81 91.7;
        78.4 74.2 79.7 97 85.8 80.9 88.8 89.9;
        82.8 78.6 75.4 93.5 79.1 86 82.3 86.5;
        79.9 93 71.4 88.9 87.3 77.1 74.9 89.3;
        81.3 92.1 74.9 85.1 83.9 82.9 90.1 87.6;
        79.5 79.3 76.9 81.7 85 84.1 86.8 75.8;
        87 81.5 72.7 85.2 83 78.2 73.7 89.4;
        87.3 92.2 75.8 87.2 78.7 81 83.3 94.6;
        79.3 76.7 82.2 90.8 82.4 81.3 88.2 88;
        79 84 72.4 84.3 85.2 78.8 91.5 87.9;
        77.7 80.7 72.8 84 86.3 80.9 84.9 84.7;
        82.7 78.7 82.2 90.6 80.4 69.1 85.8 83.1;
        77.6 73.4 80.4 86.9 81.2 86.4 84.4 91.9;
        90.1 82.9 78.8 82.5 86.4 84.4 84.5 91;
        75.8 86.9 73 89.3 80.5 75.9 78.7 86.8;
        76.3 82.4 82 86.2 79.5 79.3 88.3 84.6;
        88.2 94 83.6 84.8 80.8 85.8 83 83.3;
        77 80.8 83 90.2 88.1 87 84.9 81.4;
        83 87.1 79.3 81.8 83.7 73.1 75.1 82.9;
        75.7 80.2 86.6 95.8 91.6 83 79.4 83.2;
        69.3 83.1 73.7 91.5 83.5 75.6 82.4 85.9;
        82.3 81.9 73.8 85.4 91.1 85.1 80.7 80.4;
        80.1 91.9 83.5 88.9 88 77.6 76.7 85.5;
        88 74.1 74.1 84.7 83.6 82.8 86.1 92.3;
        81.5 98 76.7 81.1 87.8 83.3 84.6 83;
        74.4 81.5 80.1 87.5 86.2 80.3 91.2 89.3;
        85.6 80.9 82.5 85.2 79.3 83 78.6 88.4;
        82.6 87.2 80.2 76.3 91.4 78.6 86 95.7;
        92.9 82.4 76.3 80.7 78.6 78 84.1 87.7;
        81.3 77.8 80.6 91.8 98.3 83.4 71.9 74.4;
        ];
    case 6  % 抗扰任务完成率
        h={'PID','MPC','LQR','SMC','TD3','PPO','SAC','Hybrid'};
        xl='Task'; yl='Success rate (%)'; pal='spectrum';
        D=[
        75.3 76.7 81.8 85.4 94.2 88.6 88.8 95.4;
        85.9 91.5 91.7 83.8 81.4 76.3 70.1 81;
        80 81 78.8 90.7 85.5 86 90.9 86.8;
        77.6 86.3 79 80.6 89 69.8 85.2 93.1;
        80.1 79.4 79.1 99 91.2 94.1 84.6 85.8;
        76.9 84.8 85.8 86.9 80.5 79.1 87.1 87.7;
        87.3 81.7 77 97.2 85.9 77.8 84 83.7;
        74.7 78 74 83.4 83.1 72.8 86.4 79.6;
        80.6 85.6 69.8 85.9 86.4 72.4 85.4 84.5;
        90.9 80.9 87.2 90.4 87.3 82.6 90.2 93.8;
        76.6 79.3 85.9 84.7 79.4 82.9 83.3 76.2;
        85.9 77.8 81.1 83.8 83.5 79.7 82.8 82.5;
        74.6 81.3 77.5 82.4 94.1 85.3 82 90.2;
        90.8 89.5 81.9 93.1 81.2 79.4 81.6 81.4;
        74.5 82.6 84.3 88.5 86.3 77.7 79 91.9;
        91.4 87.8 72.6 87.9 90 77.9 83.5 82.8;
        73.2 88 74.1 86.3 75 88.3 79.7 85.8;
        83.2 87 76.7 79.2 87.8 74.9 78.3 87.5;
        76.2 73.8 75.9 85.1 88.8 82.4 83.7 93.7;
        83.3 84.7 83.7 85.7 81.1 75.4 76.8 83.3;
        86.7 88.8 75.7 85.1 81.8 85.7 88.2 85.5;
        84.7 80 79.6 79.8 73.4 81.3 79.6 84.7;
        83.2 73.5 75.2 87.9 85.4 83.6 84 88;
        79.5 81.4 80.1 82.9 79 77 85.7 78.4;
        85 80.4 86.2 84.9 86 72.8 76.9 83.6;
        74.6 79.8 80.8 88.9 77.4 90.1 79.1 88.6;
        83.7 83 78.9 85.6 82.6 70.3 81.4 81.3;
        88.7 82.6 88.1 85.1 80.9 77.5 74.6 89.9;
        79.2 90.3 86.1 90.2 85.6 80.3 79.4 95.5;
        85.6 81.5 77.5 88.5 78.4 67.8 76.6 93.5;
        88.6 85.7 76.2 84.8 80 71.1 73.6 87.2;
        81 89.2 84.7 83.5 88.6 78 81.8 86.9;
        ];
end
end
