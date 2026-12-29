function f = atlas_qq_residual(scenario, palette, source, output, options)
% 回归诊断多面板  /  Regression diagnostics    ·   qq_residual
% 残差、Q-Q、预测一致性
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_qq_residual(2,'balance',[],'myplot.pdf');
% 例  f = atlas_qq_residual(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  同方差噪声   /   spectrum   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
%   02  随输入增加的噪声   /   prism   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
%   03  少量异常值   /   ember   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
% 参考入口  https://seaborn.pydata.org/examples/  ·  https://scikit-learn.org/stable/auto_examples/index.html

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
key='qq_residual'; s=scenario;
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
x=D(:,1);y=D(:,2);
[fit,e,lev,sd,q,mu,se]=regressFit(x,y);
if ismember(key,{'regression','pi_ci'})
    t=tcrit(numel(x)-1);
    scatter(a,x,y,22,P(1,:),'filled','MarkerFaceAlpha',.48,'MarkerEdgeColor','w');
    L=gobjects(1,0);labs={};
    if strcmp(key,'pi_ci')
        delta=t*sd*sqrt(1+se.^2);
        L(end+1)=band(a,q,mu-delta,mu+delta,P(1,:),.115);L(end).HandleVisibility='on';labs{end+1}='95% prediction';
    end
    delta=t*sd*se;
    L(end+1)=band(a,q,mu-delta,mu+delta,P(2,:),.30);L(end).HandleVisibility='on';labs{end+1}='95% mean CI';
    L(end+1)=plot(a,q,mu,'Color',P(2,:),'LineWidth',2);labs{end+1}='OLS fit';
    topLegend(a,L,labs,3);labelAxes(a,xl,yl);
elseif strcmp(key,'parity')
    pred=y;
    scatter(a,x,pred,24,P(1,:),'filled','MarkerFaceAlpha',.66,'MarkerEdgeColor','w');
    lim=withPadding([x;pred],.03,.03);plot(a,lim,lim,'--','Color',P(2,:),'LineWidth',1.5);
    axis(a,'square');xlim(a,lim);ylim(a,lim);labelAxes(a,'Measured','Predicted');
elseif strcmp(key,'residual_model')
    scatter(a,fit,e,26,P(1,:),'filled','MarkerFaceAlpha',.73,'MarkerEdgeColor','w');
    yline(a,0,'--','Color',P(2,:),'LineWidth',1.2);labelAxes(a,'Fitted response','Observed - fitted');
else
    aa=panels(f,2,2);a=aa(1);b=aa(2);c=aa(3);d=aa(4);
    scatter(a,x,y,18,P(1,:),'filled','MarkerFaceAlpha',.65);plot(a,q,mu,'Color',P(2,:),'LineWidth',1.65);
    labelAxes(a,xl,yl,'a)  Linear fit');
    scatter(b,fit,e,18,P(1,:),'filled','MarkerFaceAlpha',.67);yline(b,0,'Color',P(2,:),'LineWidth',1);
    labelAxes(b,'Fitted value','Residual','b)  Residuals');
    if strcmp(key,'residual_board')
        rs=e./(sd*sqrt(1-lev));cook=rs.^2.*lev./(2*(1-lev));[~,j]=max(cook);
        scatter(c,lev,rs,18,P(1,:),'filled','MarkerFaceAlpha',.59);
        scatter(c,lev(j),rs(j),54,'MarkerEdgeColor',P(2,:),'LineWidth',1.45);
        yline(c,0,'Color',grey);labelAxes(c,'Leverage','Std. residual','c)  Influence');
        stem(d,1:numel(e),cook,'Color',P(1,:),'Marker','none','LineWidth',1.05);scatter(d,j,cook(j),35,P(2,:),'filled');
        yline(d,4/numel(e),'--','Color',P(2,:));labelAxes(d,'Observation','Cook distance',sprintf('d)  Maximum at #%d',j));
    else
        v=sort(e);z=sqrt(2)*erfinv(2*((1:numel(e))'-.5)/numel(e)-1);
        scatter(c,z,v,15,P(1,:),'filled');plot(c,z,polyval(polyfit(z,v,1),z),'Color',P(2,:),'LineWidth',1.25);
        labelAxes(c,'Normal quantile','Residual','c)  Q-Q plot');histSeries(d,e,15,P(3,:));labelAxes(d,'Residual','Count','d)  Residual distribution');
    end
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
function hp=band(ax,x,lo,hi,c,alpha)
if nargin<6, alpha=.2; end
x=x(:);lo=lo(:);hi=hi(:);keep=isfinite(x+lo+hi);
x=x(keep);lo=lo(keep);hi=hi(keep);
hp=patch(ax,[x;flipud(x)],[lo;flipud(hi)],c,'FaceAlpha',alpha,'EdgeColor','none','HandleVisibility','off');
end

function q=tcrit(n)
assert(n>1,'Need at least two independent observations.');
v=n-1;u=betaincinv(.05,v/2,.5);q=sqrt(v*(1-u)/u);
end

function lim=withPadding(arr,lo,hi)
if nargin<2,lo=.06;end
if nargin<3,hi=.12;end
mn=min(arr,[],'all','omitnan');mx=max(arr,[],'all','omitnan');
sp=max(mx-mn,1e-8);lim=[mn-lo*sp mx+hi*sp];
end

function [fit,e,lev,sigma,q,pred,se]=regressFit(x,y)
n=numel(x);v=x-mean(x);S=v'*v;
b=(v'*(y-mean(y)))/S;intercept=mean(y)-b*mean(x);
fit=intercept+b*x;e=y-fit;sigma=sqrt((e'*e)/(n-2));lev=1/n+v.^2/S;
q=linspace(min(x),max(x),181)';pred=intercept+b*q;se=sqrt(1/n+(q-mean(x)).^2/S);
end

function b=histSeries(ax,y,bins,c,density,opacity,horizontal)
if nargin<5,density=false;end
if nargin<6,opacity=.78;end
if nargin<7,horizontal=false;end
if isscalar(bins),bins=linspace(min(y),max(y)+eps(max(y)),bins+1);end
counts=histcounts(y,bins);q=(bins(1:end-1)+bins(2:end))/2;
if density,counts=counts./(sum(counts)*diff(bins));end
if horizontal,b=barh(ax,q,counts,1);else,b=bar(ax,q,counts,1);end
set(b,'FaceColor',c,'FaceAlpha',opacity,'EdgeColor','w','LineWidth',.65);
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 同方差噪声
        h={'Input','Response'};
        xl='Input'; yl='Response'; pal='spectrum';
        D=[
        5.07791942 7.5260064;
        6.59962625 8.40276268;
        2.3630134 3.01815303;
        2.41336149 3.10320203;
        9.78360033 11.1754977;
        3.86895219 6.02942485;
        4.52192576 6.30660753;
        7.92102721 10.6499087;
        2.18022164 3.76688195;
        4.68628764 6.46623101;
        2.00556458 3.24952012;
        8.54797477 11.7898904;
        9.06288166 11.2564664;
        6.27011687 6.52957711;
        9.86306792 12.3072238;
        0.864086591 2.64055505;
        2.78459706 4.05270425;
        8.91288389 9.93020887;
        9.77305963 11.8765618;
        4.5447466 6.11965164;
        1.10573914 2.94282967;
        3.1551807 4.24492617;
        7.55807819 9.5764368;
        4.74544324 4.50192052;
        0.636093276 1.82331547;
        1.9653593 2.47291305;
        8.22687426 10.25442;
        3.44778523 4.26075256;
        4.87528658 5.60146289;
        5.60101077 7.10411715;
        5.91584975 6.67575136;
        4.40551379 6.35569905;
        5.04664291 7.24697797;
        0.852312371 2.28625255;
        5.79511182 8.39352438;
        8.14367897 9.47958172;
        7.09776387 9.99874357;
        6.13354127 7.24596821;
        3.94856516 5.02389093;
        0.698654276 1.77774507;
        0.551422174 2.1254435;
        6.09351564 7.22318336;
        3.70829901 5.44094313;
        1.57474599 2.62573585;
        3.3330824 4.15951332;
        3.72387709 5.05959801;
        3.38149098 4.56258613;
        1.86573354 2.2758709;
        3.17025497 4.68574324;
        8.6380583 10.2935786;
        4.36465677 5.47886029;
        1.70883478 2.72543494;
        2.62306918 3.03237019;
        4.75715216 6.54625793;
        8.75997861 10.5261857;
        8.31167869 10.0946901;
        7.88310751 9.33765952;
        6.23415535 8.30963821;
        9.83092809 12.5262584;
        6.18299739 7.14062946;
        2.58832657 3.40633449;
        8.74364161 11.3612881;
        7.44409403 9.5485496;
        1.77779361 2.74407263;
        3.57049371 4.82844776;
        4.17366646 5.6177913;
        5.77633104 7.49000116;
        0.822011159 2.05842621;
        7.84821248 9.65356891;
        6.88650351 9.76997463;
        2.27905259 3.55903516;
        8.56466047 10.16631;
        0.0239036705 0.561515311;
        0.209131031 0.468474786;
        3.51306175 4.79757013;
        2.05204559 3.22646719;
        4.78424726 6.09260904;
        4.56681387 5.23273727;
        4.64608953 6.2709429;
        9.08418334 12.2661912;
        7.50872408 10.0749374;
        5.07062395 6.78334265;
        8.23740112 10.7266523;
        4.98611459 7.29592002;
        7.37230221 9.84329374;
        4.52208981 5.05749333;
        2.87105452 3.17211909;
        9.87398958 12.4396229;
        2.36240812 4.23815035;
        6.18066339 8.44668841;
        9.02424947 10.3428348;
        2.56044757 2.79211426;
        2.36532351 3.76571223;
        2.33175011 3.30447016;
        0.770287776 1.92964223;
        2.26214952 3.30844822;
        5.08480878 6.28445227;
        9.14600799 10.9954783;
        4.01418653 5.5030965;
        3.70615304 5.29831542;
        1.95906968 2.73846259;
        3.89776124 6.49730397;
        4.92729746 5.77713797;
        1.02053798 2.17784397;
        7.99053693 10.1582211;
        2.39299817 2.63245442;
        9.41163114 11.4966876;
        8.45150911 10.2580698;
        2.10915582 3.2046352;
        4.52313484 5.33505134;
        4.28143199 4.34522411;
        5.22262756 8.03201732;
        4.45334276 6.95707648;
        5.7919331 8.29686277;
        1.26979582 2.21625747;
        2.34997079 2.46247847;
        3.57803497 5.57725302;
        2.32242686 4.61917408;
        7.97691284 9.77725815;
        1.7465577 2.82128885;
        8.03517754 10.2772647;
        6.07623859 8.16914987;
        3.75014189 4.76424814;
        9.74631084 10.8547459;
        6.02481124 7.77189933;
        ];
    case 2  % 随输入增加的噪声
        h={'Input','Response'};
        xl='Input'; yl='Response'; pal='prism';
        D=[
        4.48485921 5.89793573;
        7.08591649 8.88371979;
        5.02483936 5.72440358;
        5.68400721 5.69771263;
        9.80349901 12.848664;
        4.18996154 6.04514611;
        8.40658921 10.6719348;
        2.47322497 2.23650029;
        2.78071562 4.09656302;
        9.5594501 13.1490815;
        1.86338921 2.27834207;
        9.76687076 11.7016428;
        1.74590742 2.20364028;
        4.64466742 7.33476599;
        2.80655194 4.57551918;
        0.986025668 2.37338187;
        7.01120093 9.14945245;
        0.837965014 1.74591824;
        6.47001959 9.63519967;
        7.8823414 9.08973146;
        4.23062433 5.44499677;
        3.39344832 5.50087363;
        3.99511421 6.5669975;
        0.293725731 1.12144461;
        4.5624924 5.88161696;
        9.29859762 12.189388;
        0.23886887 0.960481114;
        5.09435901 6.36777833;
        9.59008714 12.7896893;
        8.51690484 10.9162598;
        2.22495375 3.21361217;
        0.345130269 1.15896974;
        9.75146412 12.3926724;
        1.61605305 2.60813971;
        7.5239023 9.1918159;
        2.97008177 3.43928497;
        0.454702191 1.6160577;
        0.3859877 0.78882614;
        8.55771489 8.91904031;
        4.07353028 5.3549034;
        6.58925533 7.27930748;
        2.04904414 3.0135856;
        1.58828902 2.42815412;
        3.90507062 5.52259159;
        6.87804084 8.23098832;
        0.247162476 1.05047901;
        6.73694373 7.13524632;
        0.354131712 1.03235949;
        6.89559152 8.10259324;
        3.4004985 4.42018709;
        1.42712776 2.60749178;
        7.38817097 9.11835865;
        4.05786768 6.88954472;
        3.51716328 5.27708158;
        1.73470091 3.19548264;
        4.15723238 6.0824768;
        4.17126589 5.74774651;
        8.05172254 9.79406554;
        2.049147 3.08047165;
        6.72553169 8.16544488;
        3.32686154 4.60056151;
        6.59440278 8.46880809;
        9.99009473 13.8140363;
        9.68181094 11.0503519;
        6.18375966 8.6364004;
        8.78050068 9.98862297;
        0.846431511 1.58867797;
        1.51930134 2.37471249;
        2.34148128 3.10936917;
        6.19859393 9.96224505;
        6.39732637 7.04059219;
        2.94133567 3.40774952;
        4.76899453 4.33524507;
        3.36158751 4.7801486;
        3.33550664 4.07939768;
        5.37212264 6.18775745;
        6.5521141 5.88258624;
        8.00674982 9.30761507;
        8.62517791 10.6240672;
        4.94425493 6.28912068;
        1.47392742 2.81623907;
        1.41784361 2.21235548;
        8.04593997 8.96634577;
        5.68743785 6.0990712;
        1.7543049 2.92116633;
        6.88890806 8.7166426;
        5.69143335 6.91936301;
        2.03449658 3.2819216;
        1.75760577 2.59780817;
        2.37061843 3.15695807;
        3.23361163 4.94574207;
        8.12391335 11.2226968;
        0.780148252 1.46101729;
        5.13590925 5.49500663;
        7.73411069 7.52072729;
        3.51651171 4.52962107;
        2.17879323 3.16930231;
        8.02119145 7.99896737;
        0.927413925 1.99918423;
        6.0991122 8.27029006;
        7.90136701 10.8408048;
        3.66802864 5.71177537;
        6.45989851 9.27223769;
        0.778221187 1.53005479;
        5.23261542 7.35369469;
        9.74647951 11.6471886;
        3.37564414 5.74169891;
        4.98991897 7.47444772;
        1.09357426 2.31277554;
        6.34687292 8.48001294;
        5.41700644 6.60906648;
        2.27896672 2.95654023;
        0.569782922 1.78509502;
        4.9189418 6.33511421;
        7.33900666 8.67713994;
        6.02025861 9.11605562;
        7.19201465 9.71732561;
        9.96852898 13.0164251;
        4.46670256 6.57981173;
        0.369283768 1.00360734;
        2.54817144 4.08949005;
        8.64552974 9.58716327;
        6.82155344 9.12158175;
        5.23466274 7.02904473;
        1.68461891 2.54641472;
        6.52593396 8.34968284;
        7.94729522 9.39688252;
        3.1460924 4.04269561;
        0.594211093 1.22184434;
        5.45407174 4.68694236;
        6.80129557 9.23256311;
        6.22774417 8.80479608;
        8.11377147 11.1145398;
        4.51142653 6.88129399;
        2.5235672 3.33866652;
        2.77545755 3.14653648;
        7.41362923 10.8217362;
        5.61070109 8.43700292;
        3.78613041 4.83332207;
        2.88533172 3.93380259;
        7.60294404 6.8119389;
        5.54404672 5.72714098;
        7.28397741 11.3867419;
        3.82701612 5.56699084;
        7.57364962 9.49817041;
        7.101217 6.87823508;
        0.175775012 0.984181258;
        7.79165015 11.4351996;
        6.54992949 6.82587812;
        5.57269708 6.39596043;
        6.71239246 8.68166667;
        7.09045257 8.57880729;
        0.838499733 1.63945868;
        4.77610912 6.55944762;
        8.89173292 11.9525932;
        9.69587199 14.6894115;
        3.77177421 4.86509581;
        9.29272232 8.24045847;
        8.80282066 13.3592679;
        1.46052692 2.70856142;
        5.76681201 6.74699459;
        5.74062055 8.52231133;
        9.20708557 11.8472665;
        9.23633746 10.5879452;
        5.19496507 6.72421825;
        5.71557744 6.65863613;
        3.91095093 4.58155435;
        8.72640357 10.7522932;
        1.01974098 1.79008839;
        8.69505392 10.5543811;
        8.84086224 11.7823503;
        8.41810537 10.106333;
        3.57569417 3.95243833;
        5.77498422 8.59216852;
        1.50469519 1.55748618;
        1.73430327 2.61968236;
        6.68950954 8.29282214;
        1.5394489 2.71286088;
        7.02711716 8.20002849;
        3.20619333 3.45827392;
        ];
    case 3  % 少量异常值
        h={'Input','Response'};
        xl='Input'; yl='Response'; pal='ember';
        D=[
        9.72476122 11.2350934;
        8.67062648 12.638318;
        1.25807647 2.08180422;
        1.38979453 0.777587097;
        4.37837395 9.37545626;
        9.91379606 11.2540491;
        3.4868897 5.8085262;
        1.6287098 2.34121169;
        7.05496313 4.28003783;
        2.86777885 5.01200425;
        6.88550749 8.32641174;
        1.10146319 2.80571895;
        3.94377186 5.65729104;
        1.17442286 2.4295661;
        3.04956214 4.27474842;
        5.14123752 5.281679;
        8.18406027 11.1450816;
        2.94780079 4.01882144;
        5.41587463 10.7771977;
        6.96182455 8.28934345;
        8.9823312 10.6489868;
        3.49399689 5.12975643;
        7.23398686 9.75739721;
        6.11463596 8.19408766;
        7.2174322 9.15670632;
        4.27926308 6.56889054;
        4.82286405 5.64321904;
        5.02851685 6.17130198;
        3.54920089 5.04457512;
        5.38377411 7.5043441;
        5.44547707 8.32447091;
        5.15579524 6.69563041;
        5.21647376 7.60356191;
        8.62510513 10.9561318;
        5.6129126 6.37774152;
        0.190760873 0.873130269;
        5.1595691 6.3713482;
        3.89157284 5.69961646;
        9.28295621 11.6028803;
        8.24361074 10.8150927;
        9.3486154 10.8782238;
        9.50718257 11.2598656;
        1.08887423 2.50672312;
        3.70551121 5.4869965;
        7.64894236 8.52815276;
        1.91588583 2.84351923;
        2.69016999 3.67229174;
        6.09859438 7.56127247;
        1.6491021 2.48557793;
        9.11488201 10.1035699;
        6.05833918 7.38499409;
        2.37828992 2.18799882;
        4.11574207 5.343106;
        7.92447876 10.2859101;
        5.20636036 6.98066097;
        2.72582572 3.11924014;
        7.02220302 8.71028184;
        3.7200752 5.77860947;
        3.5696022 4.84712742;
        1.61810769 2.40257956;
        5.37125834 7.8261304;
        7.75267882 9.66990661;
        4.82302846 5.4988158;
        0.583939615 0.777469806;
        2.9836787 3.65853306;
        5.07433141 6.34139893;
        8.27569264 8.97735153;
        1.92208449 2.49885203;
        2.56521715 3.25177161;
        5.15487573 6.04022874;
        0.401856378 1.7492822;
        4.19022081 5.31104181;
        3.03644832 4.16231541;
        9.93332057 12.2460335;
        3.19300788 5.36859314;
        0.745289043 0.948460483;
        0.727760933 1.72415567;
        4.69364368 6.36624553;
        2.43978107 2.89269329;
        2.16493157 3.33092664;
        4.66499324 6.00504825;
        6.47746116 8.25199403;
        1.8591755 1.43449764;
        3.78925682 4.32606196;
        8.60893391 11.2726921;
        4.26897267 5.8312425;
        9.36633364 11.0053544;
        7.27431256 9.26225173;
        0.376087991 1.14633989;
        3.13691725 3.17391233;
        3.10754339 5.31632463;
        0.815365861 1.38730073;
        2.8576916 3.78696489;
        7.40806029 9.28352016;
        8.5106677 11.5531428;
        9.7289209 11.6681044;
        0.636286669 1.48192187;
        2.64917928 2.44463894;
        0.361833289 1.0428869;
        6.96409458 8.88184065;
        8.23791168 10.8670368;
        5.40789868 7.62920599;
        2.92443853 5.49491634;
        4.18946909 5.93339434;
        0.833606207 0.405946917;
        3.45624303 5.01821255;
        3.29054973 4.25828672;
        9.10811647 11.4213086;
        5.25523688 7.25334796;
        1.29742855 0.534311844;
        4.49388893 6.77083242;
        8.26573268 11.2175527;
        7.435227 9.32371313;
        5.4764313 7.97422113;
        6.42438143 8.02126646;
        4.42202955 6.34869091;
        7.23900591 8.46327206;
        1.68566128 1.52050644;
        2.2402415 2.68652403;
        7.85689396 9.28738564;
        2.78610777 5.23834661;
        0.193639017 1.02479087;
        2.04802261 3.09966471;
        0.882554733 1.06944367;
        2.10511441 2.38490358;
        8.42186931 11.1785922;
        4.57901912 7.15631294;
        8.84018096 11.3776945;
        5.02384077 7.87888295;
        9.99355977 13.3970727;
        9.39857786 11.6196369;
        6.08757461 7.14840837;
        5.8217102 7.73025235;
        0.9594129 1.70766115;
        0.650343994 1.3728287;
        0.1798707 1.99166155;
        3.48416295 4.7380064;
        6.31191796 7.7981077;
        0.667499777 1.48228009;
        8.38355431 9.88762594;
        6.67628848 8.80805675;
        5.47443714 5.92148437;
        1.62143881 1.53143679;
        5.86682473 8.07594573;
        7.16125382 7.9579091;
        6.61141512 7.99852218;
        5.65656536 7.1456372;
        6.08570742 8.23765531;
        1.32976233 2.88038337;
        6.75732547 8.80948884;
        ];
end
end
