function f = atlas_residual_board(scenario, palette, source, output, options)
% 回归影响诊断四联图  /  Influence diagnostics    ·   residual_board
% 核对残差、杠杆值和 Cook 距离，定位高影响点
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_residual_board(2,'balance',[],'myplot.pdf');
% 例  f = atlas_residual_board(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  同方差噪声   /   ember   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
%   02  随输入增加的噪声   /   mineral   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
%   03  少量异常值   /   thermal   ·   每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。
% 参考入口  https://www.mathworks.com/help/matlab/ref/tiledlayout.html  ·  https://matplotlib.org/stable/gallery/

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
o.visible='on'; o.dpi=450; o.figsize=[896 624];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='residual_board'; s=scenario;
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
        xl='Input'; yl='Response'; pal='ember';
        D=[
        3.65469809 4.46380223;
        4.8676926 6.61255059;
        2.26000151 4.08003652;
        2.1707603 3.50045562;
        9.15188917 11.6009964;
        7.07864564 8.70693061;
        2.35215741 3.73145688;
        2.76378531 3.44339905;
        8.330594 11.3312742;
        6.45289222 7.52399105;
        8.59079328 10.6809031;
        8.75624609 11.2366174;
        5.1698937 6.96832073;
        6.45945392 7.6620058;
        6.134891 7.70386898;
        6.08758697 7.64651826;
        8.93893388 11.4925683;
        6.320642 8.47439288;
        9.9951292 13.0529341;
        9.51691673 11.69365;
        8.05111046 9.98434293;
        2.96002711 3.41163667;
        1.38516502 2.4763496;
        8.49625994 10.582944;
        2.47415132 3.78019568;
        6.80006214 8.50190387;
        6.99454659 9.67430123;
        0.990275553 2.25600217;
        8.81363568 11.2657455;
        1.64295509 2.39657461;
        0.938820363 1.18763009;
        6.3901858 8.48551746;
        5.76468197 6.0036142;
        3.67209839 4.76216992;
        0.236070954 1.45055252;
        3.11924352 5.31808591;
        9.3881046 10.7130931;
        8.45199126 9.56653423;
        9.3386447 12.3711434;
        7.66582953 9.49579821;
        6.19791433 6.72090559;
        7.10425432 8.84051714;
        5.05737846 6.45538666;
        7.82166828 8.34583341;
        3.54382233 3.61245462;
        6.87171616 7.43876147;
        5.18601924 7.45121096;
        1.50810324 2.6572702;
        8.03169537 8.88336407;
        1.7996451 2.05132664;
        2.93472855 4.72582515;
        9.0374952 10.8477672;
        5.67411725 6.82116887;
        3.51180967 4.27956621;
        7.74754748 8.97828203;
        7.55199945 10.6402864;
        5.01612831 5.87846453;
        6.74756023 8.85933262;
        3.77773859 4.87304708;
        8.27955721 10.0448195;
        4.64311061 6.26304493;
        8.78301063 10.3761406;
        4.06344915 5.93166881;
        0.737198907 1.38046488;
        1.43094238 2.65145786;
        6.33981988 8.78637499;
        5.15615925 7.12454336;
        3.27458245 4.70449116;
        8.53309936 8.37814599;
        5.1031595 6.5107302;
        5.90564138 8.38626206;
        6.72234516 8.87842949;
        8.7226935 11.3570392;
        1.6975169 3.05037566;
        9.53219885 13.1176185;
        7.16018404 9.34594973;
        4.02443151 5.41256514;
        9.05082543 10.618845;
        8.26838261 10.6860999;
        2.18478281 2.21617713;
        6.84212795 8.85006123;
        7.12297476 8.64523164;
        3.26225743 5.29614514;
        3.07429559 3.72775062;
        9.01054299 11.0746428;
        7.1150136 10.0415533;
        7.50935706 9.52851819;
        9.18474817 11.2690338;
        3.8091453 6.0620162;
        4.51094361 6.64052895;
        4.26292959 6.71892154;
        2.03810187 3.0589391;
        8.57715451 10.9161825;
        1.29953965 3.03320388;
        1.8536555 3.83535526;
        2.33150695 3.44034282;
        8.78644515 10.7903421;
        6.9935011 8.82853586;
        5.80815864 7.64230832;
        6.95040175 8.98304033;
        9.91920757 11.6615007;
        0.30309282 0.64960157;
        9.14472697 11.5691979;
        5.31672536 6.0297432;
        5.67159805 6.88648888;
        9.48990844 10.7590857;
        7.39528654 10.0290016;
        0.700875558 2.49386664;
        6.78480561 8.64855962;
        0.333014311 0.972662096;
        6.00394652 8.45334829;
        1.18295045 1.05920516;
        3.5988617 5.28072524;
        5.43497868 6.66686621;
        2.18214141 2.23752134;
        7.17595906 9.33769494;
        7.14539856 10.0568559;
        5.25605324 6.07093425;
        3.1549273 6.03791813;
        3.28282136 4.70331904;
        5.08860031 5.94918086;
        0.615759357 2.55894055;
        3.60055706 4.0098501;
        9.94494191 12.4468496;
        3.55178373 5.50466669;
        ];
    case 2  % 随输入增加的噪声
        h={'Input','Response'};
        xl='Input'; yl='Response'; pal='mineral';
        D=[
        0.753252627 2.12946354;
        8.28764009 10.452014;
        3.67790837 4.37222088;
        9.05934501 13.0090711;
        7.54518562 7.96733353;
        8.77319424 10.6633708;
        4.92903811 6.15251379;
        1.56023045 3.12724537;
        2.03405567 3.0834097;
        0.360033149 1.40854868;
        4.707494 8.603848;
        8.50036802 8.64622774;
        3.53377426 4.36191736;
        3.2407967 5.45544486;
        2.35347757 3.71729516;
        9.98898603 10.8564583;
        7.09036594 6.37430406;
        3.24773066 4.7752483;
        5.6121676 6.78131781;
        6.14713262 7.04970122;
        3.29662548 3.16078209;
        6.26361229 8.22366872;
        2.62598436 3.41052696;
        6.91246512 8.44523698;
        3.63123291 5.07071144;
        2.32414388 2.96654322;
        1.19241249 2.49705384;
        4.90409401 6.86746317;
        0.446403186 0.746257622;
        3.57613689 4.14716129;
        6.19901709 8.40075542;
        0.360873827 1.24187885;
        1.97299666 3.04443176;
        5.1355689 4.91773954;
        1.53466638 2.0930798;
        1.34105067 2.49787829;
        3.8882332 5.53065284;
        5.69883651 7.59079943;
        8.69395549 10.8366158;
        6.11403783 8.09503048;
        5.39839437 8.55933909;
        6.78374095 8.6921376;
        5.33968963 6.75583946;
        8.9118802 12.1188615;
        9.20695133 12.7690271;
        5.9479913 6.39002221;
        0.255859306 0.765908171;
        3.53785068 5.75104452;
        2.71892405 3.86363282;
        7.79260801 8.08700585;
        8.55021582 9.08352387;
        9.24472698 11.6763076;
        9.91664257 10.2088543;
        6.72570549 7.24884028;
        3.12609443 4.70043956;
        5.14138228 6.57521645;
        5.25600715 5.90252584;
        7.74916626 8.6248843;
        2.69707938 4.09324629;
        1.68815973 2.71244924;
        1.98377921 2.28538331;
        1.97617539 2.61321289;
        2.8650658 5.05766829;
        7.12454367 7.62423916;
        2.22171374 3.58610007;
        6.45527454 7.97770884;
        4.30003069 6.46140034;
        4.88913691 5.71579377;
        1.80664862 3.54940013;
        6.44412381 8.25743783;
        8.79431715 9.29723308;
        2.4398506 3.98911277;
        7.15326381 9.72178643;
        0.101087286 0.677107316;
        8.39355064 11.2282731;
        1.63011298 3.22026244;
        8.1250598 10.1691046;
        8.00545675 8.88494116;
        2.59439177 3.81161626;
        1.35975533 2.87421829;
        8.9323725 9.85411133;
        5.44723949 7.63436294;
        8.81951769 8.23475442;
        7.06745603 8.46171924;
        6.01081086 7.18315947;
        3.39673437 4.63977813;
        9.12722077 13.150886;
        8.55441086 9.60982217;
        2.71716108 4.71210156;
        1.56173241 2.79787883;
        5.73513926 5.44866459;
        0.794349794 1.73999678;
        2.31669572 4.09075656;
        9.04751678 11.4490983;
        5.67188869 6.29149047;
        5.78208714 7.2447721;
        3.51997686 5.01393059;
        6.21544239 5.7438473;
        7.36273482 9.90604924;
        0.457938191 1.37117482;
        3.25762742 4.79895698;
        2.15802051 2.99558807;
        7.58184969 8.48041803;
        3.72594865 3.67536163;
        7.17608518 8.69984472;
        6.81303825 8.67259214;
        6.79060087 6.96336564;
        8.40847687 12.1182273;
        9.32826292 12.6455206;
        6.51032249 9.31016295;
        8.10482721 9.44379029;
        8.4673494 12.3153038;
        1.0945752 1.79261385;
        4.21397515 5.53077779;
        2.21554117 2.82773794;
        9.66999782 12.845721;
        4.54714301 5.67697125;
        1.67053821 2.70344933;
        1.810468 2.74832097;
        5.19599656 6.12505045;
        6.64530154 6.57415666;
        5.14210841 7.31974458;
        2.53395315 3.99278461;
        4.5681334 5.24719164;
        3.11235161 3.94514042;
        8.71612977 9.03421258;
        4.43083018 6.57124617;
        5.17334287 5.67852404;
        9.0624215 10.8935305;
        1.55074128 2.75708666;
        3.62551088 4.73555712;
        0.632653445 1.40114652;
        9.74084711 10.4839278;
        6.46067252 9.50256777;
        8.35427078 10.5604054;
        9.33974163 10.0180224;
        3.81719434 6.98172191;
        0.204366125 0.86315906;
        0.886818641 1.51630306;
        8.36121507 10.2445655;
        8.85035555 9.89633313;
        7.86339998 10.8016769;
        4.33558395 5.90298231;
        6.24660949 6.63031673;
        5.00415277 7.03964071;
        2.2508797 3.75073563;
        0.905288166 1.61965697;
        2.50309964 3.38669506;
        9.82631995 13.3489123;
        0.146411209 1.07514138;
        0.995706347 2.06210789;
        3.07052907 4.51745771;
        1.63602114 2.55559228;
        7.37044697 8.14504254;
        4.97962732 5.89731132;
        1.62340996 2.80751225;
        1.50035857 2.30347234;
        2.38418986 3.14409698;
        4.64517968 6.01256221;
        4.73306252 5.87151914;
        9.92443787 8.28973616;
        6.59665609 8.56053267;
        5.36360255 5.08837034;
        5.60840795 7.62669133;
        9.45574242 13.4483727;
        9.38373805 11.1179646;
        2.85786687 3.97907263;
        9.139663 11.924365;
        5.43838059 7.75452293;
        1.24885034 2.28014511;
        7.80895265 10.6904377;
        0.411210099 0.880005121;
        4.66524092 6.05448322;
        6.51620143 7.57578095;
        9.30008129 11.6463387;
        0.777093386 1.26745488;
        5.34794354 6.83844507;
        2.58719542 3.51868175;
        6.1045988 6.96696125;
        3.42673315 4.66404185;
        ];
    case 3  % 少量异常值
        h={'Input','Response'};
        xl='Input'; yl='Response'; pal='thermal';
        D=[
        1.2873204 2.68130073;
        2.12473845 2.31311461;
        5.5067107 8.50454054;
        7.72815734 8.06539556;
        7.57616091 13.0241718;
        7.11282551 10.1841529;
        2.01779346 3.16383803;
        9.92966302 12.7334568;
        7.78799847 6.38540628;
        7.34034425 7.81959796;
        3.90418621 5.28666331;
        8.5690961 10.1932226;
        6.6036944 8.26981597;
        4.72685496 7.01114103;
        0.751660211 1.68060617;
        8.87598423 11.1163436;
        8.90898199 10.8399167;
        1.6344774 2.4002337;
        2.39818512 6.48336474;
        4.50057913 5.69673175;
        2.49871781 5.07548818;
        1.00212309 1.4927466;
        7.86278671 10.3362573;
        8.87790937 10.9790013;
        7.87303278 8.85430051;
        0.208988582 1.41361476;
        1.81315672 3.3372443;
        5.92643533 6.68557208;
        1.84565955 2.71938604;
        4.31331285 5.42169585;
        3.83107037 5.38859567;
        3.74057791 5.37722538;
        8.73866364 10.3372809;
        9.86895422 12.2620489;
        6.80732629 8.94634694;
        6.0445917 7.90196067;
        4.71699787 6.54092558;
        3.24611489 4.51930584;
        4.69831935 5.90691592;
        2.5887197 3.94080645;
        4.69973185 7.0647813;
        8.95640314 9.40765475;
        2.7281223 4.37583832;
        8.32805424 10.703078;
        5.25590536 6.42337901;
        4.93126068 6.70576338;
        5.95178929 7.39289728;
        9.77059916 11.5535903;
        0.115751596 -0.0951146393;
        5.77800245 6.60692335;
        4.23890432 6.14650872;
        7.88408298 9.96556485;
        5.1962728 6.3774517;
        4.97045895 5.71807994;
        9.68628275 12.000397;
        3.751411 3.73654008;
        6.4040432 7.54603436;
        8.10920451 11.0152867;
        4.62356256 6.00887072;
        9.98400683 12.7317139;
        1.19308165 3.27889238;
        0.398517253 1.34114718;
        4.16752976 5.04218213;
        9.85982806 11.9666372;
        3.24651719 4.5626875;
        7.06426131 8.08323381;
        4.47783876 6.1417659;
        3.63354349 4.84903807;
        6.45607862 6.31131342;
        0.526314247 2.65430547;
        9.13135017 11.4051824;
        8.00034244 10.0870029;
        3.53336684 4.38371091;
        4.81186978 6.09799714;
        4.90575593 6.34810668;
        1.33623774 2.89373419;
        6.39203536 8.30009903;
        4.80040794 6.43589961;
        4.78438782 7.5295969;
        1.2616143 2.19753234;
        8.00266137 10.1959221;
        6.01998235 6.72404438;
        9.0658292 11.7416711;
        0.243311957 1.74600774;
        1.2069124 2.48694838;
        4.28936609 4.59662135;
        2.97470938 4.27856592;
        6.45383654 8.65853702;
        6.7430551 7.3552172;
        7.56936255 8.0476627;
        0.996381676 2.55760821;
        3.47833877 4.74852205;
        2.70824655 3.6145228;
        4.0273789 6.5416543;
        9.88016193 11.9783664;
        2.49044132 4.71113256;
        2.27109338 3.38608815;
        9.46645969 10.9784834;
        9.91654978 12.060234;
        4.91403258 5.82982849;
        5.4466059 7.16383657;
        4.61510673 6.08063811;
        0.264165456 0.856188432;
        7.63936211 9.12808073;
        9.65669818 10.8825911;
        9.81680017 11.756902;
        1.87797263 2.62981675;
        2.02863032 2.81427557;
        0.892706815 1.83080602;
        9.93831868 12.214353;
        3.41764799 5.04733621;
        4.33176978 7.31507352;
        3.78891462 5.03055927;
        5.818252 7.57833794;
        7.77012796 9.45363369;
        1.28020867 1.65060591;
        0.234207123 1.41392564;
        8.76872335 10.1257138;
        6.66876417 7.85315208;
        9.3332988 11.8030968;
        6.06332668 6.75396619;
        2.09399325 3.18146334;
        0.418433692 2.18708315;
        8.43217481 10.705188;
        0.745353184 0.909817198;
        5.98299596 7.08365467;
        9.74707785 11.3382951;
        2.59042994 3.40612745;
        9.93771665 11.3517399;
        8.50702599 11.4529949;
        2.36637667 3.36616901;
        1.59898501 2.3577816;
        2.8744748 3.84471204;
        7.57803543 8.98581239;
        6.95805066 10.0559695;
        6.39284973 8.7511769;
        2.83761898 3.41125573;
        9.87277406 12.8187759;
        0.337773121 0.642770748;
        0.486431282 0.569746007;
        9.06221955 11.1890761;
        7.71733836 8.81593728;
        9.00761015 11.509151;
        5.58968562 5.84890633;
        4.12643067 6.15871453;
        7.48663019 9.26381378;
        3.08914715 3.87929827;
        5.88363462 7.18453227;
        5.51223943 7.57335588;
        6.99440133 9.08084343;
        ];
end
end
