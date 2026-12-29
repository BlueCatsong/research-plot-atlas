function f = atlas_bullet(scenario, palette, source, output, options)
% 目标子弹图与分位带  /  Bullet plot and quantiles    ·   bullet
% 以观测范围、四分位距和均值核对目标值
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_bullet(2,'balance',[],'myplot.pdf');
% 例  f = atlas_bullet(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  准确率评测   /   tide   ·   每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。
%   02  工艺良品率   /   spectrum   ·   每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。
%   03  任务完成率   /   prism   ·   每列为一种方法，每行是一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。
%   04  多模型识别率   /   bloom   ·   每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。
%   05  多站点检出率   /   fusion   ·   每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。
%   06  抗扰任务完成率   /   mineral   ·   每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。
% 参考入口  https://github.com/mjskay/ggdist  ·  https://www.data-to-viz.com/graph/lollipop.html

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
o.visible='on'; o.dpi=450; o.figsize=[842 460];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='bullet'; s=scenario;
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
ref=o.reference;
if isempty(ref),assert(isempty(source),'Set reference in the same units as the measurements.');ref=85;end
mu=mean(D,1);n=numel(h);[~,idx]=sort(mu,'descend');b=rowPair(f,a,n,.112,.531,.043);
xlim(a,spanPad([D(:);ref],.074));rowFrame(a,h(idx),n,false);
for j=1:n
    k=idx(j);q=sampleQuant(D(:,k),[0 .25 .75 1]);c=P(1,:);
    patch(a,q([1 4 4 1]),j+[-1 -1 1 1]*.28,tint(c,.85),'EdgeColor','none');
    patch(a,q([2 3 3 2]),j+[-1 -1 1 1]*.28,tint(c,.49),'EdgeColor','none');
    patch(a,[ref mu(k) mu(k) ref],j+[-1 -1 1 1]*.08,tint(c,-.18),'EdgeColor','none');
    plot(a,mu(k),j,'o','MarkerSize',5.35,'MarkerFaceColor',tint(c,-.18),'MarkerEdgeColor','w','LineWidth',.85);
    plot(a,[ref ref],j+[-.342 .342],'Color',P(2,:),'LineWidth',2.45);
end
signedBars(b,mu(idx)-ref,P);
panelName(a,'Range, middle 50% and mean');panelName(b,sprintf('Mean minus target %g',ref));
xlabel(a,yl);xlabel(b,deltaUnit(yl),'FontSize',10);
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

function signedBars(ax,d,P,fmt)
if nargin<4,fmt='%+.1f';end
lim=max(max(abs(d)),1e-9);
xlim(ax,1.59*[-lim lim]);xticks(ax,[-lim 0 lim]);xticklabels(ax,compose('%.3g',[-lim 0 lim]));
rowFrame(ax,{},numel(d));plot(ax,[0 0],[.5 numel(d)+.5],'-','Color',[.21 .25 .29],'LineWidth',.85);
for j=1:numel(d)
    v=d(j);rgb=P(1+(v<0),:);sg=1;ha='left';
    if v<0,sg=-1;ha='right';end
    patch(ax,[0 v v 0],j+[-1 -1 1 1]*.245,tint(rgb,.15),'EdgeColor',tint(rgb,-.15),'LineWidth',.75);
    centerLabel(ax,v+sg*.075*lim,j,sprintf(fmt,v),9,ha,true);
end
end

function out=deltaUnit(yl)
if contains(yl,'%'),out='Difference (percentage points)';else,out=['Difference in ' yl];end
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
        xl='Method'; yl='Accuracy (%)'; pal='tide';
        D=[
        81.3316642 86.2392639 86.632316 94.2676196;
        76.8950353 81.9098967 86.9571614 95.1991346;
        75.755127 82.8177894 86.4212371 92.7267505;
        77.9746199 85.2246207 87.338866 89.9906311;
        79.9831162 84.6786353 86.7458981 94.87853;
        75.7875469 80.567768 87.3681497 94.65777;
        77.8297914 85.3819763 87.5796444 92.8765722;
        76.7998343 84.0624449 87.0899637 96.1557071;
        79.1951046 85.2674326 86.8137255 93.0023993;
        68.9823283 82.9306257 86.4800726 93.5925135;
        76.5763282 85.8820212 87.1864291 94.2939095;
        76.8435737 83.1508522 85.1218016 93.2615297;
        ];
    case 2  % 工艺良品率
        h={'Line1','Line2','Line3','Line4'};
        xl='Method'; yl='Yield (%)'; pal='spectrum';
        D=[
        93.3517421 82.9861248 93.8036037 81.029112;
        87.137075 83.7613293 93.0877145 85.478799;
        89.3286772 87.7865728 94.5107682 85.9294621;
        92.2745528 81.5668385 92.965261 84.1320909;
        88.0166292 83.1021277 91.7753323 84.6449362;
        91.3452295 84.4389095 91.6918898 83.722871;
        92.1229807 84.8487727 91.8710345 84.3832069;
        94.0186673 84.3223641 91.6684567 84.1630824;
        87.6966983 85.8506214 95.1505397 84.0860182;
        91.9349257 87.4271315 95.398802 83.9414248;
        87.972953 83.1984212 96.5012049 81.2600157;
        88.9038534 85.2682194 92.8137715 83.6815632;
        89.923708 84.6505487 91.4284768 82.9608148;
        92.6697467 84.6992595 93.6506494 83.9568002;
        89.7312866 84.0975741 93.3371629 83.9822914;
        93.3744377 86.4645142 91.5232002 84.7419164;
        90.3680695 83.7298356 94.3112385 81.9254608;
        89.9622952 85.3077452 94.2908316 85.0855211;
        ];
    case 3  % 任务完成率
        h={'Arm1','Arm2','Arm3','Arm4'};
        xl='Method'; yl='Success rate (%)'; pal='prism';
        D=[
        69.2227743 83.4353573 92.989244 89.0108413;
        71.1765152 83.3970167 94.214322 89.1316421;
        70.8517988 81.9049995 90.4933169 89.411223;
        70.3498318 82.072814 93.3726416 88.5231032;
        75.0561163 82.4454809 93.692448 85.1628809;
        68.4968417 82.3938531 91.8830412 89.0967097;
        68.8623624 81.1235547 92.9164497 86.3059408;
        73.0373318 80.045938 94.9400552 88.3891306;
        69.635039 83.5794381 93.6137612 87.0810748;
        67.1337067 77.1744798 93.7100309 91.5294693;
        70.9874664 82.3301035 92.2272346 88.8809741;
        67.1692181 83.3712728 91.4792291 88.9159145;
        69.1711938 82.9759667 94.4855254 87.831623;
        71.5656274 83.1083037 94.7212323 87.4424283;
        72.3871062 82.5521118 92.4759376 87.8060045;
        71.7505119 84.2202123 93.3839918 88.2068967;
        72.1047931 79.4621413 93.4364517 84.8423764;
        71.9320439 81.4644929 92.2607818 88.6748272;
        68.691157 78.8952902 94.3173256 87.9857448;
        75.5606513 80.0649947 91.2759285 86.776224;
        65.6463215 83.0547214 91.5230278 90.420013;
        72.2059164 76.4822985 92.0001318 87.6413281;
        67.1661489 83.0931346 94.1608187 90.6197066;
        71.85035 81.3032921 95.0725002 88.5888473;
        ];
    case 4  % 多模型识别率
        h={'SVM','RF','KNN','LSTM','GRU','CNN','TCN','Fusion'};
        xl='Method'; yl='Accuracy (%)'; pal='bloom';
        D=[
        73.6562195 85.4163612 73.193799 83.3308735 87.9171789 84.6646555 89.132046 92.8234362;
        76.926529 87.6035466 73.0855637 90.1498468 85.9943998 79.8314788 88.5906197 92.3940936;
        77.6688602 87.2029258 75.2418846 86.5062147 88.4505908 85.9756547 88.5856846 89.2655192;
        80.864362 81.8329051 74.4629915 85.2252933 87.9374041 85.0818746 90.6948179 90.3957259;
        77.7143852 81.2506024 68.555499 85.7220516 88.9926032 77.7262182 88.6514284 92.9657902;
        75.5207827 82.6515509 73.1454191 85.1129782 89.8048296 84.6774354 89.1871584 91.703557;
        82.0946448 85.8426514 72.7494897 83.6742677 90.6671874 82.4169541 89.9292851 94.5355122;
        82.391366 82.4859772 75.7351401 86.2374714 88.7744404 86.0434674 88.3964747 90.8250844;
        81.3502546 87.5849179 72.6059911 88.135356 85.1539485 84.9020335 88.6994149 94.7119493;
        81.8103737 83.2304915 73.902001 82.5453776 83.3785816 77.9073552 89.7948828 89.4835334;
        84.8155534 83.5525119 67.6749104 83.9016118 85.8212079 84.0831902 88.7074897 91.1809992;
        83.9608825 87.3903996 79.7801024 85.6741139 83.9475507 78.6270728 85.6394487 93.7148145;
        75.8042978 87.8799415 69.9381587 84.5656764 87.7662292 88.0307762 88.6051817 94.5062303;
        76.1744429 89.7155685 67.5668128 85.0566848 91.61991 71.5324235 89.1906736 90.0500939;
        78.3101499 86.2605281 75.6592677 86.0520686 89.8075903 82.5182108 87.3968552 93.902833;
        76.1517688 83.8960129 63.2563093 88.6235869 87.5825262 84.3002272 88.8246651 94.8071499;
        83.5457162 83.1280016 71.4236371 88.0917529 94.6220529 84.9564099 91.0159884 89.7610815;
        80.3206148 83.2417752 76.7399459 83.7918482 86.8915901 82.0660506 88.1375275 92.1190284;
        77.842214 88.3498607 65.6650312 81.9125647 87.3048587 83.2569358 86.2764617 93.8250078;
        79.6494346 80.5502431 70.0596618 84.8408132 89.429851 82.6807957 89.9363946 90.8601544;
        87.553826 84.2819217 71.5776851 83.6232491 89.3577478 76.9053551 90.2821487 92.7896781;
        84.3362586 82.0949551 75.5829797 85.9857555 85.217273 77.7976172 89.8363097 94.2789694;
        ];
    case 5  % 多站点检出率
        h={'North','West','South','East','Coast','Hills','Lake','City'};
        xl='Method'; yl='Recall (%)'; pal='fusion';
        D=[
        83.8122142 79.9916922 71.6315372 78.7743651 88.5052094 83.9463492 88.9920289 88.3806259;
        74.1896656 84.8463373 72.4737861 83.4296689 84.8617396 77.3606605 87.9367093 94.3024132;
        76.1544689 86.1544613 75.6580864 81.7005004 93.5750907 85.2098592 89.6711009 89.5173058;
        75.0459664 83.365605 68.5693075 80.6436135 88.6145757 80.3418613 88.8344584 93.5992906;
        83.9818239 85.2612958 72.8781856 87.2674715 83.402605 84.7139718 88.5724346 92.4272026;
        79.171558 84.763969 76.8892471 81.1243593 89.196403 79.76126 90.3171882 93.7425838;
        77.3649354 88.9899711 75.1464699 82.4232847 86.3864127 82.6435449 88.659781 93.2454932;
        83.5331264 81.1865816 74.6816253 83.3259244 87.7177772 79.5316101 90.0797079 92.7937411;
        84.0513776 82.608073 70.6956874 84.090421 87.8784223 83.3268961 89.1157716 92.0016319;
        79.4828929 85.0021726 71.5482708 80.6504053 88.6262385 81.7396903 88.6518438 91.9852206;
        82.891622 84.4082674 75.2072398 82.1834526 91.4801044 81.5064857 88.4037851 92.9881157;
        75.8348768 82.3721094 69.7172866 80.9557921 89.8602657 80.42994 88.6349791 92.7185188;
        79.4646188 82.1848967 67.3314658 87.4076033 87.6200052 84.7660757 89.1363052 93.3457893;
        76.7768455 84.1547949 68.1154348 83.4943615 87.7045418 82.447232 87.0893924 95.5406674;
        81.2136665 83.3131521 73.9480041 86.3115868 90.484876 79.9979125 87.1504431 89.9077215;
        78.7991138 84.3913583 68.302865 82.8004029 88.1461882 84.0093558 90.4483862 95.1425135;
        81.9606468 85.3851241 84.7098042 80.5585624 87.1620937 76.6350967 90.4539542 88.847237;
        75.8300777 87.4544827 67.5090104 80.5363947 84.2943212 78.7609527 86.5540466 94.0376737;
        74.5184707 88.8390986 67.0512525 85.6779604 87.5473213 83.025686 87.3367262 90.9553349;
        77.6989297 84.5977298 74.212098 82.1637387 87.6782535 79.3699922 87.3878132 90.3131676;
        79.6179746 79.5467813 75.0903167 80.5717237 92.0851507 84.2746095 87.9784463 88.8108738;
        81.5069772 85.7879501 71.754651 83.7108233 88.3037815 79.3908864 87.7106022 91.3932917;
        74.9161206 84.6536439 75.7150166 85.2150807 92.9544342 79.9395702 89.2981793 89.7862536;
        77.7555463 82.0022176 66.0312255 83.9335148 90.6718051 81.7575568 88.2896675 91.7043741;
        79.7329683 83.356729 73.9019239 86.2430474 90.3444847 79.5672774 91.2324728 91.1172854;
        82.0464342 85.9673814 70.9356689 85.7703769 83.9631118 75.5242515 90.9657655 94.2618006;
        ];
    case 6  % 抗扰任务完成率
        h={'PID','MPC','LQR','SMC','TD3','PPO','SAC','Hybrid'};
        xl='Method'; yl='Success rate (%)'; pal='mineral';
        D=[
        78.2521178 78.942562 70.2063643 86.3742901 89.3254662 80.5789307 88.6753068 89.4826496;
        74.8563854 83.9906672 68.0015799 84.6931092 88.8833557 83.2138211 89.3390291 93.76833;
        76.8722169 87.3675903 64.4228258 85.1020778 89.733413 82.7523248 89.5944707 94.5051278;
        77.7787081 86.7056051 67.1405351 82.9174226 85.1082421 77.7189357 91.6289115 92.6908988;
        75.4782282 83.5432899 71.1360653 84.514014 90.6910017 79.7984059 89.8160102 96.3444115;
        74.1632903 85.858793 75.1363917 83.9272331 88.3332018 77.4634 89.2458762 90.9885983;
        76.5425703 82.8350122 79.7272728 82.4552291 90.4639771 78.7864398 91.3894894 92.0119003;
        75.9704728 87.5826289 78.2433201 84.6361086 85.8749189 79.1238223 89.5996059 93.2157567;
        76.1373316 78.7922452 75.3403087 85.398457 92.9988203 76.6082523 89.2639829 93.4208214;
        77.6879335 82.7568083 65.0923819 85.4496277 90.8098363 83.0531345 93.0479334 93.0063044;
        79.3573225 85.174883 74.9433421 82.7510481 88.8025453 77.6208771 93.7044964 92.5173148;
        76.4988821 84.2731945 77.2120261 86.3880499 88.3047073 78.2653295 91.1621187 92.4889184;
        81.2142196 82.8219321 70.0592276 85.8444636 93.7771032 78.1612607 91.6203885 94.1631449;
        76.5660551 82.799378 78.311131 87.0777176 94.1080145 81.8840416 92.3704834 90.9395901;
        77.4460478 81.5568814 66.6617209 83.6240315 92.2058689 82.4657009 91.5390751 96.3909162;
        77.3635019 84.2968137 77.9396054 85.813019 90.4381145 78.796509 90.619756 91.5328589;
        80.1920735 80.1372319 70.6508366 86.3986411 90.8683683 77.041938 90.1114449 93.8503846;
        80.5491703 83.8315346 72.5742175 86.6845482 91.6172327 83.8722483 91.5446244 93.7026739;
        82.9775866 85.6776483 74.0832883 88.7668092 89.3206905 78.5897915 89.9975455 92.7391367;
        78.6025342 83.7935742 78.3895076 85.4371928 95.7538232 73.9042054 90.1460156 89.4493092;
        74.0086566 81.6307253 75.5631653 86.796702 90.0628869 87.0069827 93.5743663 91.1084533;
        76.2811493 81.6381489 74.9323615 86.247423 88.9867481 75.9957296 92.0516105 91.6488968;
        74.8345594 78.4881962 74.7992821 87.0050206 88.5354714 76.6822367 92.298909 92.536977;
        78.7218864 87.7680367 77.2296524 82.2529353 89.9428052 79.3412362 92.0981038 92.807778;
        81.0767805 80.8068859 70.891727 83.8423446 88.8426829 79.9719174 91.568944 93.2486088;
        70.3586582 85.2353489 74.965761 86.5345528 90.1563353 80.3140841 89.9706305 92.9309763;
        78.4013411 79.3741114 73.852961 84.6807352 84.0147298 76.517668 91.2688298 94.1045059;
        72.7467541 85.9812131 69.85921 84.0917552 89.083322 79.0657742 90.1559962 93.005029;
        76.4758954 89.2522736 63.4475946 83.6975543 86.4108838 77.9238881 91.2303461 92.5156449;
        76.3299877 81.7423283 69.6689085 85.8192869 91.637411 80.7962928 91.474341 93.5214247;
        ];
end
end
