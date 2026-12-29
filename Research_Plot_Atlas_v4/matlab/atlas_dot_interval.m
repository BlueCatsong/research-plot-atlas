function f = atlas_dot_interval(scenario, palette, source, output, options)
% 点区间与森林读数表  /  Dot intervals with estimates    ·   dot_interval
% 独立重复观测、均值和 95% t 区间，逐行对齐读数
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_dot_interval(2,'balance',[],'myplot.pdf');
% 例  f = atlas_dot_interval(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  准确率评测   /   thermal   ·   每列为一种方法，每行是一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
%   02  工艺良品率   /   fusion   ·   每列为一种方法，每行是一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
%   03  任务完成率   /   bloom   ·   每列为一种方法，每行是一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
%   04  多模型识别率   /   ember   ·   每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
%   05  多站点检出率   /   bloom   ·   每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
%   06  抗扰任务完成率   /   fusion   ·   每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。
% 参考入口  https://github.com/LSYS/forestplot  ·  https://github.com/mjskay/ggdist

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
o.visible='on'; o.dpi=450; o.figsize=[886 460];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='dot_interval'; s=scenario;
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
mu=mean(D,1);n=numel(h);err=intervalWidth(D);[~,idx]=sort(mu,'descend');
b=rowPair(f,a,n,.109,.504,.042);
xlim(a,spanPad([D(:)' mu-err mu+err],.084));rowFrame(a,h(idx),n);
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n);
for i=1:n
    j=idx(i);c=P(1,:);v=mu(j);
    scatter(a,D(:,j),i+swarm(D(:,j),.255),15,'MarkerFaceColor',tint(c,.77),'MarkerEdgeColor',tint(c,.31),'LineWidth',.6);
    errorbar(a,v,i,err(j),'horizontal','s','Color',tint(c,-.21),'MarkerSize',6.2,'MarkerFaceColor',c,'CapSize',8,'LineWidth',1.7);
    centerLabel(b,.155,i,sprintf('%.2f',v),10,'center',true);
    centerLabel(b,.595,i,sprintf('[%.2f,  %.2f]',v-err(j),v+err(j)),9.65);
    centerLabel(b,.922,i,sprintf('%d',size(D,1)),9.65);
end
for xt=[.305 .847],plot(b,[xt xt],[.5 n+.5],'-','LineWidth',.65,'Color',[.72 .77 .81]);end
panelName(a,'Individual trials and mean estimates');panelName(b,'Mean            95% CI             n');
xlabel(a,yl);xlabel(b,'Two-sided t intervals','FontSize',10);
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

function err=intervalWidth(D)
n=size(D,1);assert(n>=2,'At least two independent observations per group.');
err=tcrit(n)*std(D,0,1)/sqrt(n);
end

function q=tcrit(n)
assert(n>1,'Need at least two independent observations.');
v=n-1;u=betaincinv(.05,v/2,.5);q=sqrt(v*(1-u)/u);
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 准确率评测
        h={'CNN','SVM','LSTM','Fusion'};
        xl='Method'; yl='Accuracy (%)'; pal='thermal';
        D=[
        73.5955919 83.6557603 88.8715579 93.9738958;
        81.9146169 86.0492491 86.743759 92.2078199;
        79.2460232 87.3941539 83.58224 89.5227232;
        79.7697585 83.0184508 87.2961509 96.5674972;
        76.2291501 82.5990224 87.6928516 92.6467437;
        77.8618221 83.7292011 86.5967297 90.8876822;
        80.4105274 85.6023421 86.8779833 91.474217;
        79.4186207 83.5020748 87.1713615 92.3502624;
        79.8331177 81.6114058 89.8844041 95.1945508;
        77.6811524 84.8662524 86.4991693 94.2732109;
        79.5525225 84.6251278 88.2650607 94.2016523;
        78.5286726 86.8399999 87.6028294 92.2969093;
        ];
    case 2  % 工艺良品率
        h={'Line1','Line2','Line3','Line4'};
        xl='Method'; yl='Yield (%)'; pal='fusion';
        D=[
        90.0456634 84.9197892 93.3775819 83.0998732;
        90.2488961 87.4663057 92.9658377 85.0583772;
        86.491601 86.4813708 91.4494735 83.9720624;
        90.4668922 86.439836 91.7507102 81.503561;
        90.3954637 89.6519921 94.1297829 82.0423786;
        93.1086429 86.8199254 93.1808086 81.6335484;
        90.6507801 82.1761111 92.8782831 86.0957568;
        94.3348706 85.9242948 93.5904826 83.397291;
        93.7043865 83.2739468 94.3945657 83.7796411;
        89.5139289 85.4161321 91.8828611 85.484906;
        89.9694393 82.7652057 92.096491 81.4976992;
        92.4117943 84.4810265 91.1444911 84.2053911;
        88.3346653 84.4208034 91.2648243 86.0133635;
        94.2421177 84.3271649 93.6934596 82.879916;
        90.620856 86.0018996 93.2457572 85.65927;
        90.3329106 85.3992599 93.4327949 83.4871679;
        90.971592 83.8476882 92.9847171 80.738477;
        92.4061279 84.7296852 94.1664175 85.8023579;
        ];
    case 3  % 任务完成率
        h={'Arm1','Arm2','Arm3','Arm4'};
        xl='Method'; yl='Success rate (%)'; pal='bloom';
        D=[
        71.4471216 80.0234999 92.6926258 89.7678375;
        70.5062815 78.7886822 94.7824335 84.9113096;
        67.1615196 81.7920452 90.5364823 84.0592129;
        68.8859375 83.1918264 90.6223407 87.4943419;
        70.5040049 81.8325352 94.1034913 90.5280049;
        70.3682474 80.4019936 92.5040547 87.7597093;
        75.1804618 82.1725819 92.6380863 89.7012437;
        68.2852246 80.6265313 94.002518 87.0385254;
        67.7334895 81.0516932 92.7046961 87.1562363;
        70.9335898 81.7409702 91.3634858 93.8117418;
        69.9336977 82.0842711 91.3150432 89.1313005;
        73.9176166 79.0586845 92.9542971 86.053297;
        70.0622331 79.7421777 94.5016596 88.1419517;
        66.5228269 84.0709701 94.1897934 88.5122169;
        71.1816784 78.4125974 92.4359055 89.7792406;
        72.3078182 80.0821227 90.7151945 89.2864508;
        70.0946888 81.7067347 92.6859024 86.8545462;
        68.9758583 81.1661711 92.4007635 88.7027162;
        70.7375946 81.587106 93.6293501 84.8197323;
        70.774712 81.0887496 91.4298371 90.3752397;
        67.9133346 82.8496042 94.5981142 85.6015738;
        71.0586481 82.3460926 90.9477794 91.7926244;
        70.8150379 86.8712949 93.4157221 88.862084;
        71.3248726 80.9546439 93.2070959 84.5120553;
        ];
    case 4  % 多模型识别率
        h={'SVM','RF','KNN','LSTM','GRU','CNN','TCN','Fusion'};
        xl='Method'; yl='Accuracy (%)'; pal='ember';
        D=[
        76.5463218 81.9039856 78.4882001 84.3620525 88.1619061 76.5341124 91.0813498 90.9619212;
        77.5982695 84.6213439 69.5640166 86.0280922 91.7708517 84.9610563 90.4572281 90.4531721;
        78.5519188 85.0963988 67.2416693 84.4058291 86.8100342 81.1239918 89.6355447 90.4728273;
        76.9189475 86.1728049 76.3348233 84.6511307 92.4106593 82.5408796 87.1514324 94.6444304;
        81.266265 80.4956307 71.1427949 83.7146392 86.8094944 77.9478546 90.5131702 90.463601;
        77.8926002 81.284558 74.2350995 83.8989407 92.669481 79.9017915 88.8310464 93.6108609;
        74.9326758 81.2874685 75.2602861 86.1159043 89.1324137 89.6901681 89.9235743 91.5270784;
        79.8653121 83.4314787 72.3459478 90.5724922 92.7066087 86.2110079 89.4290167 90.4522656;
        77.8320721 83.6286604 71.0403794 82.9741813 87.4719424 78.8242827 87.2610125 94.018309;
        81.5841131 87.5547199 72.5750656 86.7719276 88.7942662 82.0502135 88.5757937 92.8705333;
        77.2080486 84.79193 69.0416287 85.368483 87.18919 81.1055421 92.4806347 90.5038915;
        79.4685413 80.0029151 66.1503556 86.5964281 88.331004 83.2232068 90.323047 91.6453422;
        81.6687063 86.2169257 78.1169535 85.9784776 95.387639 82.7044554 88.7133394 92.8075434;
        80.0058042 82.5764197 76.7269935 86.058402 89.0550277 81.6910198 90.9536158 92.6465847;
        72.3791753 81.7965347 68.7106758 82.8081516 97.5310287 84.646435 90.9157209 94.359987;
        80.8809434 84.4428785 74.2170374 88.7430142 86.9109538 87.6180184 88.4483941 94.0818665;
        77.4356857 81.3920674 72.7145402 85.1514288 88.1174936 84.099049 89.444933 96.3369357;
        76.6915116 83.6642461 74.2061771 87.6526643 87.8715348 76.8859592 87.9116257 91.5489275;
        77.9380345 85.1147999 69.5816667 86.3187489 88.7544907 80.3913808 88.9432109 93.3678763;
        77.1561322 84.0680179 71.9085245 83.9613729 86.4881474 81.9660112 89.8138553 92.6278868;
        79.9230319 88.3824375 73.7410576 85.9672755 84.9440015 87.6861495 92.1575016 91.7452524;
        80.5340063 82.6036388 73.6312661 83.5489233 89.4013238 86.9502145 92.4173547 92.0076924;
        ];
    case 5  % 多站点检出率
        h={'North','West','South','East','Coast','Hills','Lake','City'};
        xl='Method'; yl='Recall (%)'; pal='bloom';
        D=[
        72.2386966 84.2989128 72.1428597 82.2329779 90.1852609 80.9808157 88.8140555 92.2290434;
        80.107529 87.5328713 74.5681218 86.5356947 87.5252398 82.025811 90.5510433 91.2415745;
        77.4717749 80.5380391 80.0643945 85.355021 86.4886368 79.979729 92.7684619 94.0024649;
        73.6812892 83.3653338 76.9626882 86.0478764 88.2022818 83.2908651 92.2180316 90.8164902;
        74.1673197 83.5345465 78.0624853 87.5372149 88.4798526 85.2182376 87.7247667 93.4346516;
        78.66123 83.3536706 72.6469631 85.4571084 87.1093302 84.0638626 92.9145211 94.2397277;
        79.9056296 82.0742239 68.0723587 87.01882 84.2976096 79.5181438 89.510643 90.5218197;
        78.9065055 80.7698147 68.5483582 83.528001 91.7476869 83.3337426 90.024019 91.502349;
        78.0157918 85.6994444 76.0987442 83.6348924 88.9704989 85.7238414 90.8784602 93.3538384;
        76.9213258 82.2706741 77.3911476 83.4319644 86.0006136 87.3937425 92.5495528 91.0720986;
        77.3926101 84.6061568 69.9299464 83.8069051 88.3161789 84.0620935 91.8822515 90.4487344;
        78.7184865 81.899547 78.8084538 82.8890048 87.7543204 83.8543899 88.6101107 93.7185761;
        77.7670477 80.6947509 73.4188856 83.7188045 87.0274192 83.697048 88.6642228 90.6455266;
        74.499834 83.3472204 74.7796915 86.035321 85.8460831 91.7217883 90.8469224 92.9905744;
        80.258597 90.8040883 77.4999464 84.1971577 86.6483091 83.7635729 90.9844204 91.9245252;
        83.5429941 82.841186 76.5331888 83.9526823 89.7388708 82.9871343 90.6929577 93.6523948;
        76.9464037 86.6008833 81.8025643 86.615122 87.5956854 77.4907842 89.5833226 86.6207545;
        76.18623 83.254641 82.650817 81.6907784 87.1899979 84.8147493 91.0101589 91.5970361;
        78.4292345 89.181074 71.4708377 86.2397903 87.5057775 79.8049394 91.2961004 90.7805952;
        69.6730931 88.4612574 75.0274504 88.2912986 90.3956401 81.8611678 88.0144208 91.8218401;
        74.9899212 85.0330959 71.1500082 85.7161628 86.7434872 85.6796454 92.8599755 93.1467383;
        79.309507 77.6329983 64.6295432 83.1858398 86.1998388 85.6466467 90.5570738 93.8540321;
        81.473871 88.6420653 70.7138119 85.4697369 90.0750789 81.4033324 91.0237912 93.1335241;
        67.5546609 80.1072459 77.8888127 84.8302909 89.97813 80.5251677 90.8937005 94.585528;
        83.0512772 77.5478313 71.0705142 88.3856031 83.6558233 77.6289444 88.569544 91.2946011;
        74.7205708 82.8062617 77.4463855 84.9072979 89.7417557 81.9432458 90.7331153 91.764981;
        ];
    case 6  % 抗扰任务完成率
        h={'PID','MPC','LQR','SMC','TD3','PPO','SAC','Hybrid'};
        xl='Method'; yl='Success rate (%)'; pal='fusion';
        D=[
        75.6903669 84.8830873 72.5134901 84.9192031 83.9023504 79.7508941 90.3402949 91.0351696;
        76.7341028 84.3454047 77.8667278 85.8250956 83.5417906 78.6702086 93.275905 92.8781974;
        75.4453002 85.640258 73.72315 86.8338786 82.206763 84.9706476 86.6610863 93.5146279;
        67.9454074 85.698488 70.7295958 81.5149107 84.3031793 83.4155963 89.9766932 94.8845101;
        76.7341861 83.944337 74.7641601 84.523761 86.2148578 84.8810765 89.8158655 92.2651849;
        80.0517894 83.6279521 82.455705 85.5967759 89.7272603 75.9928638 87.9009851 92.3464977;
        79.4479574 85.0178276 81.8348126 88.2137379 89.2518803 79.4991038 91.4050427 93.0697099;
        77.2922865 83.4032185 72.8088732 88.4486767 86.7908748 83.7376704 91.868933 93.0702543;
        77.963943 88.7082945 72.1933799 84.6649143 87.0331854 77.2571342 90.6141306 94.6522196;
        75.8464563 82.2040584 73.763181 83.8161192 90.3502732 83.9817762 90.623808 97.0446365;
        68.9975007 81.9599766 71.5490628 85.7440963 81.8648552 85.6063655 90.2746558 92.6637221;
        74.7627373 84.1863852 73.7562705 83.4271992 83.834998 86.8596875 91.6847105 94.9656756;
        73.5522688 84.1066933 75.5801964 81.5358922 92.4033862 82.5985061 88.4021326 94.2934059;
        74.2019146 80.1583327 78.6476664 88.0777315 90.1360591 80.4104185 88.3282263 93.8401282;
        80.5797338 81.092264 79.4775671 86.6862054 90.1125209 78.8080729 89.5988669 93.5063471;
        77.2556215 83.3476014 78.1877207 84.189803 85.9714829 81.6364714 91.9625759 89.8940919;
        71.1516487 84.4754848 77.5871867 83.4969639 90.8630853 76.0824951 89.343045 94.6864132;
        75.2307317 84.7028558 70.9611603 82.7255344 89.901983 79.7809555 90.0164566 89.3773874;
        69.825468 87.9233264 81.9015333 86.9799096 92.303791 82.7141901 89.1485857 89.60001;
        81.0241963 87.8911934 76.0091203 85.7592631 90.9147455 82.5546352 88.1493248 93.4452188;
        78.7187674 82.3040978 68.3667025 85.7389756 86.8463871 82.9092229 90.3520564 95.1851541;
        80.1092885 88.7278901 74.0325762 84.8703533 82.0337582 73.352964 90.9769366 93.0457847;
        78.1785094 84.4367765 69.4987328 88.8691833 88.9046755 80.1666475 90.5294389 90.8806232;
        70.5866843 87.8674989 82.9195562 83.964877 88.0073462 80.1967416 88.060626 92.6660837;
        78.8753661 85.5106967 75.1415089 85.4620132 83.4349786 87.9370223 89.4197186 92.7799701;
        74.8750156 81.9900344 76.9298675 83.9401504 85.9570023 82.3509538 89.7601259 94.5487264;
        75.3775086 81.0373769 70.9724116 84.7331419 90.9326151 76.2192256 89.8893811 94.1654425;
        70.8186908 83.1711235 70.0692835 82.9216183 86.3518073 81.2907718 89.9217915 92.8711802;
        75.7784691 81.9716622 67.8111783 85.038728 85.975523 79.5753013 89.3218028 95.3699117;
        80.4234708 81.1685156 73.6436336 85.2434305 94.7954471 79.4422394 89.820064 93.5738456;
        ];
end
end
