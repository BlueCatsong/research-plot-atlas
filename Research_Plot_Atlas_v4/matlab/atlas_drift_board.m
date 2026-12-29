function f = atlas_drift_board(scenario, palette, source, output, options)
% 漂移与滑窗诊断  /  Drift monitoring    ·   drift_board
% 对照原始数据、滑动中心和离散度随时间变化
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_drift_board(2,'balance',[],'myplot.pdf');
% 例  f = atlas_drift_board(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  冲击与回稳   /   ember   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
%   02  双峰载荷   /   mineral   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
%   03  缓变温升   /   thermal   ·   首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。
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
o.visible='on'; o.dpi=450; o.figsize=[837 579];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='drift_board'; s=scenario;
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
if strcmp(key,'event_board')
    a.Position=[.12 .557 .723 .343];b=axes('Parent',f,'Position',[.12 .127 .723 .274]);hold(b,'on');
    imagesc(a,x,1:size(Y,2),Y');a.YDir='reverse';grid(a,'off');axis(a,'tight');cb=colorbar(a);
    cb.Label.String='Response';cb.Position=[.865 .557 .017 .343];a.Position=[.12 .557 .723 .343];
    mu=mean(Y,2);err=std(Y,0,2)/sqrt(size(Y,2));
    band(b,x,mu-err,mu+err,P(1,:),.23);drawLine(b,x,mu,1,'',false);xlim(b,[x(1) x(end)]);
    for ax=[a b],xline(ax,0,'--','Color',ink,'LineWidth',1);end
    labelAxes(a,'','Trial','a)  Event-locked trials');labelAxes(b,xl,yl,'b)  Mean ± SE');
elseif strcmp(key,'time_dist')
    a.Position=[.106 .155 .469 .626];b=axes('Parent',f,'Position',[.663 .155 .303 .626]);hold(b,'on');
    L=lineSet(a,x,Y,h,false,false);lim=withPadding(Y,.125,.125);ylim(a,lim);ylim(b,lim);
    n=numel(x);bounds=[0 cumsum(floor(n/3)+(1:3<=mod(n,3)))];
    for i=1:3
        j=bounds(i)+1:bounds(i+1);vspan(a,x(j(1)),x(j(end)),P(i,:),.1);
        z=Y(j,:);kdeShape(b,i,z(:),P(i,:));boxGlyph(b,i,z(:),P(i,:),.13,false,false);
    end
    tickText(b,{'I','II','III'});xlim(b,[.5 3.5]);
    labelAxes(a,xl,yl,'a)  Three operating phases');labelAxes(b,'Phase','','b)  Pooled samples');
    lg=topLegend(a,L,h(2:end),6);lg.Position=[.18 .9 .67 .054];a.Position=[.106 .155 .469 .626];
elseif strcmp(key,'drift_board')
    aa=panels(f,2,1);a=aa(1);b=aa(2);
    z=Y(:,1);win=21;q=x(11:end-10);mu=rolling(z,win);sd=movstd(z,win,0,'Endpoints','discard');
    plot(a,x,z,'Color',tint(P(1,:),.37),'LineWidth',.95);plot(a,q,mu,'Color',P(2,:),'LineWidth',2.1);
    band(b,q,zeros(size(q)),sd,P(3,:),.23);plot(b,q,sd,'Color',P(3,:),'LineWidth',1.6);xlim(b,[x(1) x(end)]);
    labelAxes(a,'',yl,'a)  Raw signal and moving mean');labelAxes(b,xl,'Local SD','b)  Variation over 21 samples');
else
    a.Position=[.108 .175 .39 .642];b=axes('Parent',f,'Position',[.642 .595 .32 .264]);hold(b,'on');
    c=axes('Parent',f,'Position',[.642 .155 .32 .264]);hold(c,'on');u=D(:,2);v=D(:,3);
    vel=[gradient(u,x) gradient(v,x)];acc=[gradient(vel(:,1),x) gradient(vel(:,2),x)];
    scatter(a,u,v,17,x,'filled','MarkerEdgeColor',grey,'LineWidth',.22);
    scatter(a,u(1),v(1),118,P(2,:),'p','filled');axis(a,'equal');labelAxes(a,xl,yl,'a)  Path and start point');
    drawLine(b,x,sqrt(sum(vel.^2,2)),2,'',false,'LineStyle','-');
    drawLine(c,x,sqrt(sum(acc.^2,2)),3,'',false,'LineStyle','-');
    labelAxes(b,'Time (s)','m/s','b)  Speed');labelAxes(c,'Time (s)','m/s²','c)  Acceleration');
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
function hp=band(ax,x,lo,hi,c,alpha)
if nargin<6, alpha=.2; end
x=x(:);lo=lo(:);hi=hi(:);keep=isfinite(x+lo+hi);
x=x(keep);lo=lo(keep);hi=hi(keep);
hp=patch(ax,[x;flipud(x)],[lo;flipud(hi)],c,'FaceAlpha',alpha,'EdgeColor','none','HandleVisibility','off');
end

function hp=vspan(ax,lo,hi,c,q)
if nargin<5,q=.12;end
lim=ylim(ax);ylim(ax,lim);
hp=patch(ax,[lo hi hi lo],lim([1 1 2 2]),c,'FaceAlpha',q,'EdgeColor','none','HandleVisibility','off');
uistack(hp,'bottom');
end

function lim=withPadding(arr,lo,hi)
if nargin<2,lo=.06;end
if nargin<3,hi=.12;end
mn=min(arr,[],'all','omitnan');mx=max(arr,[],'all','omitnan');
sp=max(mx-mn,1e-8);lim=[mn-lo*sp mx+hi*sp];
end

function z=rolling(y,n)
z=conv(y(:),ones(n,1)/n,'valid');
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

function z=sampleQuant(data,p)
% 采用与 NumPy 默认一致的线性插值顺序统计量，观测按行排列。
if isvector(data),data=data(:);end
X=sort(data,1);idx=1+(size(X,1)-1)*p(:);
a=floor(idx);b=ceil(idx);w=idx-a;
z=(1-w).*X(a,:)+w.*X(b,:);
end

function y=sampleKde(x,q)
x=x(:);width=max(std(x)*numel(x)^(-.2),1e-10);
y=mean(exp(-.5*((q(:)-x')/width).^2),2)/(sqrt(2*pi)*width);
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 冲击与回稳
        h={'Time','S01'};
        xl='Time (s)'; yl='Force (N)'; pal='ember';
        D=[
        0 6.11124522;
        0.0416666667 6.38473469;
        0.0833333333 5.27042026;
        0.125 6.86876046;
        0.166666667 7.82930745;
        0.208333333 5.7802679;
        0.25 7.50957369;
        0.291666667 5.39601791;
        0.333333333 6.29065695;
        0.375 5.19135351;
        0.416666667 4.40024331;
        0.458333333 7.32519473;
        0.5 7.69365964;
        0.541666667 5.6167825;
        0.583333333 7.21814817;
        0.625 6.26911367;
        0.666666667 8.01766448;
        0.708333333 5.7738996;
        0.75 5.4009066;
        0.791666667 4.74206743;
        0.833333333 6.57635867;
        0.875 4.70275658;
        0.916666667 5.48059839;
        0.958333333 5.93987913;
        1 6.90848083;
        1.04166667 7.5185826;
        1.08333333 7.73288994;
        1.125 5.80699286;
        1.16666667 6.84878149;
        1.20833333 5.20749137;
        1.25 5.52961693;
        1.29166667 5.87408949;
        1.33333333 4.78305442;
        1.375 5.71508766;
        1.41666667 5.36114316;
        1.45833333 3.97667967;
        1.5 5.34017767;
        1.54166667 4.18313687;
        1.58333333 4.38661463;
        1.625 4.86592412;
        1.66666667 4.45386321;
        1.70833333 5.58973184;
        1.75 5.07742592;
        1.79166667 5.45985724;
        1.83333333 5.93420326;
        1.875 5.2626348;
        1.91666667 4.94793835;
        1.95833333 6.04821398;
        2 3.03505507;
        2.04166667 3.37851653;
        2.08333333 4.87757277;
        2.125 6.80025113;
        2.16666667 4.33391114;
        2.20833333 6.28527768;
        2.25 8.01743353;
        2.29166667 7.97946168;
        2.33333333 9.53140286;
        2.375 8.03206572;
        2.41666667 9.6659453;
        2.45833333 11.5770639;
        2.5 13.8878651;
        2.54166667 15.6031791;
        2.58333333 18.1334886;
        2.625 22.1584483;
        2.66666667 27.4630626;
        2.70833333 30.5386541;
        2.75 34.6381318;
        2.79166667 37.9983081;
        2.83333333 41.4875234;
        2.875 41.6821412;
        2.91666667 43.7724559;
        2.95833333 45.8218961;
        3 42.1133812;
        3.04166667 42.3752001;
        3.08333333 41.0075113;
        3.125 38.0539459;
        3.16666667 33.3246196;
        3.20833333 31.7496126;
        3.25 30.5995761;
        3.29166667 30.5508679;
        3.33333333 25.2665122;
        3.375 27.8773363;
        3.41666667 25.22311;
        3.45833333 24.5173144;
        3.5 27.6208046;
        3.54166667 26.9262185;
        3.58333333 27.1026616;
        3.625 26.8537806;
        3.66666667 26.7702187;
        3.70833333 25.695395;
        3.75 23.0051689;
        3.79166667 24.0942285;
        3.83333333 23.2735765;
        3.875 22.3476119;
        3.91666667 20.8918548;
        3.95833333 20.3854665;
        4 19.4286359;
        4.04166667 20.1663772;
        4.08333333 18.6274747;
        4.125 19.3673442;
        4.16666667 20.3732722;
        4.20833333 21.6589959;
        4.25 24.0789298;
        4.29166667 23.3438719;
        4.33333333 21.777986;
        4.375 25.3500832;
        4.41666667 25.5804442;
        4.45833333 25.4833576;
        4.5 24.3682232;
        4.54166667 25.0290661;
        4.58333333 25.2080953;
        4.625 22.1812316;
        4.66666667 22.4454707;
        4.70833333 20.2329133;
        4.75 23.483971;
        4.79166667 21.5511313;
        4.83333333 21.4902802;
        4.875 21.4057408;
        4.91666667 21.7212828;
        4.95833333 21.6454244;
        5 21.9376999;
        5.04166667 22.9311538;
        5.08333333 24.6367709;
        5.125 23.2606909;
        5.16666667 24.0762965;
        5.20833333 25.1339528;
        5.25 24.315526;
        5.29166667 24.2640771;
        5.33333333 25.7386959;
        5.375 25.6526943;
        5.41666667 24.7383654;
        5.45833333 23.9521881;
        5.5 23.374192;
        5.54166667 21.4988439;
        5.58333333 21.4682683;
        5.625 22.2478033;
        5.66666667 22.86952;
        5.70833333 21.711862;
        5.75 22.1148023;
        5.79166667 20.9849508;
        5.83333333 22.4685409;
        5.875 21.7233723;
        5.91666667 21.7501488;
        5.95833333 24.4287143;
        6 22.9900131;
        6.04166667 21.4708465;
        6.08333333 21.3030055;
        6.125 22.2999746;
        6.16666667 22.9450651;
        6.20833333 22.9277253;
        6.25 21.4110095;
        6.29166667 20.6714552;
        6.33333333 22.801235;
        6.375 22.7706504;
        6.41666667 22.3523788;
        6.45833333 21.5009878;
        6.5 22.0974737;
        6.54166667 21.70729;
        6.58333333 21.5156888;
        6.625 22.590011;
        6.66666667 23.6262364;
        6.70833333 22.7067384;
        6.75 23.2547326;
        6.79166667 23.1266992;
        6.83333333 24.2633576;
        6.875 25.1559549;
        6.91666667 26.9889673;
        6.95833333 24.8596846;
        7 25.2838802;
        7.04166667 27.4562822;
        7.08333333 25.4321832;
        7.125 27.9075209;
        7.16666667 27.8985317;
        7.20833333 28.7531237;
        7.25 28.1066498;
        7.29166667 28.2601189;
        7.33333333 30.3604284;
        7.375 28.3847507;
        7.41666667 27.687975;
        7.45833333 28.9598755;
        7.5 28.5410987;
        7.54166667 29.9571309;
        7.58333333 28.2604758;
        7.625 29.1336478;
        7.66666667 27.1755163;
        7.70833333 26.0006355;
        7.75 26.825598;
        7.79166667 23.558683;
        7.83333333 26.7603415;
        7.875 23.325429;
        7.91666667 24.1605841;
        7.95833333 24.3559065;
        8 24.8978618;
        8.04166667 23.2074661;
        8.08333333 22.4067162;
        8.125 21.5328761;
        8.16666667 22.5963006;
        8.20833333 22.3963807;
        8.25 22.1598811;
        8.29166667 21.4212185;
        8.33333333 22.0722326;
        8.375 22.1261252;
        8.41666667 21.9433171;
        8.45833333 22.1317195;
        8.5 24.4317324;
        8.54166667 21.0366616;
        8.58333333 22.4720174;
        8.625 24.5476385;
        8.66666667 21.8192661;
        8.70833333 22.6691046;
        8.75 21.4991458;
        8.79166667 21.3759657;
        8.83333333 23.7847522;
        8.875 21.2333001;
        8.91666667 22.5814449;
        8.95833333 21.0470406;
        9 21.5200518;
        9.04166667 23.8089897;
        9.08333333 23.0633788;
        9.125 22.8525102;
        9.16666667 25.7666394;
        9.20833333 21.3293521;
        9.25 22.6761033;
        9.29166667 23.1435876;
        9.33333333 23.3752238;
        9.375 22.6616311;
        9.41666667 23.0967012;
        9.45833333 22.3821275;
        9.5 24.5528783;
        9.54166667 23.4893532;
        9.58333333 22.8246284;
        9.625 23.9367476;
        9.66666667 22.9226374;
        9.70833333 23.0687198;
        9.75 22.8124066;
        9.79166667 23.3646292;
        9.83333333 24.436241;
        9.875 22.6352123;
        9.91666667 23.9621778;
        9.95833333 21.9963869;
        10 23.1210134;
        ];
    case 2  % 双峰载荷
        h={'Time','S01'};
        xl='Time (s)'; yl='Load (N)'; pal='mineral';
        D=[
        0 21.0632781;
        0.0416666667 25.3491034;
        0.0833333333 22.274813;
        0.125 24.2907737;
        0.166666667 25.8274629;
        0.208333333 24.3031929;
        0.25 28.3666286;
        0.291666667 26.6236966;
        0.333333333 26.1257689;
        0.375 28.8507469;
        0.416666667 29.3490394;
        0.458333333 27.6076451;
        0.5 30.5147353;
        0.541666667 28.9345935;
        0.583333333 26.2929974;
        0.625 26.045049;
        0.666666667 21.9716299;
        0.708333333 29.4971802;
        0.75 27.0600103;
        0.791666667 24.3000148;
        0.833333333 23.1416332;
        0.875 27.2673265;
        0.916666667 25.1972664;
        0.958333333 21.731621;
        1 26.8029262;
        1.04166667 20.4510741;
        1.08333333 25.9498812;
        1.125 20.6444699;
        1.16666667 18.0671818;
        1.20833333 23.3565962;
        1.25 20.5692706;
        1.29166667 20.6565306;
        1.33333333 18.6469741;
        1.375 20.2972287;
        1.41666667 18.9133895;
        1.45833333 21.9901502;
        1.5 21.6013238;
        1.54166667 20.7044973;
        1.58333333 18.8044216;
        1.625 22.015779;
        1.66666667 20.8918865;
        1.70833333 20.7677841;
        1.75 19.1757842;
        1.79166667 19.7158014;
        1.83333333 26.5959827;
        1.875 20.5556264;
        1.91666667 24.8868056;
        1.95833333 23.7483097;
        2 25.3449114;
        2.04166667 22.7031076;
        2.08333333 25.8798721;
        2.125 28.8008608;
        2.16666667 26.5884256;
        2.20833333 26.9008508;
        2.25 37.0733355;
        2.29166667 32.2775829;
        2.33333333 33.4951093;
        2.375 35.7008886;
        2.41666667 38.3170255;
        2.45833333 39.0917819;
        2.5 39.7312837;
        2.54166667 41.5732428;
        2.58333333 44.0571928;
        2.625 47.631259;
        2.66666667 49.0969076;
        2.70833333 51.9742254;
        2.75 54.5219751;
        2.79166667 48.3077057;
        2.83333333 62.0181775;
        2.875 56.6716437;
        2.91666667 59.7527287;
        2.95833333 51.4076185;
        3 58.8772604;
        3.04166667 57.6627976;
        3.08333333 59.4782485;
        3.125 60.3368172;
        3.16666667 53.7138293;
        3.20833333 60.7132558;
        3.25 59.4110323;
        3.29166667 61.428304;
        3.33333333 55.4107421;
        3.375 52.0566526;
        3.41666667 51.3185638;
        3.45833333 50.6367238;
        3.5 49.0663982;
        3.54166667 44.7597428;
        3.58333333 48.7856262;
        3.625 49.0810962;
        3.66666667 43.5976816;
        3.70833333 43.0752057;
        3.75 41.8798626;
        3.79166667 41.4562396;
        3.83333333 38.955267;
        3.875 40.8112984;
        3.91666667 32.6771053;
        3.95833333 32.7159538;
        4 37.0592582;
        4.04166667 30.3032621;
        4.08333333 32.2868129;
        4.125 27.8056542;
        4.16666667 30.0411476;
        4.20833333 29.4132405;
        4.25 31.2466063;
        4.29166667 26.412282;
        4.33333333 28.4798227;
        4.375 25.7322944;
        4.41666667 27.8154473;
        4.45833333 28.2806392;
        4.5 27.6172184;
        4.54166667 25.7119434;
        4.58333333 29.9519236;
        4.625 26.945834;
        4.66666667 24.5307403;
        4.70833333 24.0945688;
        4.75 25.9334186;
        4.79166667 24.334388;
        4.83333333 24.0826372;
        4.875 25.3289181;
        4.91666667 26.7347866;
        4.95833333 24.4527147;
        5 25.0427128;
        5.04166667 25.3773112;
        5.08333333 23.540043;
        5.125 26.3628685;
        5.16666667 20.0741515;
        5.20833333 21.8400827;
        5.25 24.2470769;
        5.29166667 21.9311838;
        5.33333333 23.5764601;
        5.375 24.6321368;
        5.41666667 21.4996015;
        5.45833333 15.604767;
        5.5 23.0101675;
        5.54166667 19.8781935;
        5.58333333 20.0832676;
        5.625 23.1929314;
        5.66666667 20.7238723;
        5.70833333 23.4468887;
        5.75 22.9611727;
        5.79166667 19.2996463;
        5.83333333 24.6333319;
        5.875 22.7621329;
        5.91666667 18.5456891;
        5.95833333 22.9169547;
        6 21.3474845;
        6.04166667 23.6995045;
        6.08333333 29.4378289;
        6.125 23.6501833;
        6.16666667 26.5030684;
        6.20833333 22.7562779;
        6.25 25.7913025;
        6.29166667 25.6733906;
        6.33333333 23.9930466;
        6.375 28.5867644;
        6.41666667 27.1500794;
        6.45833333 25.8131274;
        6.5 30.8792;
        6.54166667 28.4312702;
        6.58333333 30.1297474;
        6.625 27.6552291;
        6.66666667 33.0259895;
        6.70833333 33.2379167;
        6.75 41.4528043;
        6.79166667 38.7053156;
        6.83333333 35.5397953;
        6.875 36.3293618;
        6.91666667 40.6345003;
        6.95833333 40.4810502;
        7 39.5261654;
        7.04166667 43.9683488;
        7.08333333 42.5005787;
        7.125 45.3102398;
        7.16666667 45.8919195;
        7.20833333 43.5979388;
        7.25 44.3170286;
        7.29166667 43.6643645;
        7.33333333 48.4132819;
        7.375 42.5329249;
        7.41666667 40.5028314;
        7.45833333 41.4222746;
        7.5 41.7888493;
        7.54166667 39.7215517;
        7.58333333 39.7963169;
        7.625 32.3567041;
        7.66666667 36.3629211;
        7.70833333 30.8748226;
        7.75 27.1722099;
        7.79166667 33.3099889;
        7.83333333 29.5233083;
        7.875 26.1010769;
        7.91666667 26.7955231;
        7.95833333 26.555282;
        8 25.9778158;
        8.04166667 23.541066;
        8.08333333 26.0830317;
        8.125 26.6601312;
        8.16666667 26.6918743;
        8.20833333 25.8931991;
        8.25 26.8823569;
        8.29166667 28.561182;
        8.33333333 23.500373;
        8.375 25.0879637;
        8.41666667 26.9149275;
        8.45833333 22.3726911;
        8.5 22.9898238;
        8.54166667 21.365516;
        8.58333333 22.485153;
        8.625 25.0307191;
        8.66666667 25.0284684;
        8.70833333 23.4512138;
        8.75 19.3011067;
        8.79166667 21.4775513;
        8.83333333 20.9438955;
        8.875 23.6148142;
        8.91666667 26.1357316;
        8.95833333 20.6882329;
        9 22.3346245;
        9.04166667 20.5275121;
        9.08333333 23.2472864;
        9.125 23.0468712;
        9.16666667 16.9038616;
        9.20833333 22.273268;
        9.25 23.6973732;
        9.29166667 17.6813531;
        9.33333333 21.6956939;
        9.375 16.6953351;
        9.41666667 22.1410915;
        9.45833333 25.1743532;
        9.5 20.1840909;
        9.54166667 22.2952196;
        9.58333333 23.3805829;
        9.625 23.4390176;
        9.66666667 22.1807468;
        9.70833333 22.4297011;
        9.75 21.9638234;
        9.79166667 22.4506642;
        9.83333333 25.1748214;
        9.875 22.2146986;
        9.91666667 25.4189661;
        9.95833333 25.9931487;
        10 22.5006013;
        ];
    case 3  % 缓变温升
        h={'Time','S01'};
        xl='Time (s)'; yl='Temperature (C)'; pal='thermal';
        D=[
        0 21.5748843;
        0.0416666667 19.3860924;
        0.0833333333 19.9468127;
        0.125 20.4295383;
        0.166666667 22.4951995;
        0.208333333 23.2960051;
        0.25 22.3605823;
        0.291666667 22.6772873;
        0.333333333 23.1574289;
        0.375 23.7505076;
        0.416666667 24.0406383;
        0.458333333 24.5084806;
        0.5 24.8438416;
        0.541666667 23.2541792;
        0.583333333 23.3452742;
        0.625 25.1311444;
        0.666666667 24.1521471;
        0.708333333 24.2228973;
        0.75 24.8026103;
        0.791666667 24.2366108;
        0.833333333 23.3030718;
        0.875 26.1728442;
        0.916666667 24.710718;
        0.958333333 26.43376;
        1 25.1782715;
        1.04166667 24.4846957;
        1.08333333 27.1350683;
        1.125 26.0378686;
        1.16666667 25.2005142;
        1.20833333 27.4030489;
        1.25 27.562288;
        1.29166667 27.5925583;
        1.33333333 26.9890414;
        1.375 26.0007249;
        1.41666667 27.9604548;
        1.45833333 27.3388835;
        1.5 25.7086154;
        1.54166667 27.7631145;
        1.58333333 25.8978165;
        1.625 29.8373499;
        1.66666667 29.9968401;
        1.70833333 27.5355832;
        1.75 27.3661865;
        1.79166667 27.9793372;
        1.83333333 28.0803716;
        1.875 27.1655952;
        1.91666667 29.0018726;
        1.95833333 28.5237585;
        2 27.9398244;
        2.04166667 29.0229133;
        2.08333333 27.9063479;
        2.125 28.9954471;
        2.16666667 29.3741763;
        2.20833333 29.3687876;
        2.25 29.4339421;
        2.29166667 31.0227246;
        2.33333333 29.670223;
        2.375 30.3217407;
        2.41666667 31.2792027;
        2.45833333 31.2605252;
        2.5 32.0292135;
        2.54166667 32.2177237;
        2.58333333 31.8407699;
        2.625 32.0431257;
        2.66666667 31.9699448;
        2.70833333 32.319284;
        2.75 33.1702014;
        2.79166667 31.854822;
        2.83333333 32.9806543;
        2.875 32.0007061;
        2.91666667 33.5758916;
        2.95833333 32.8063877;
        3 33.8936022;
        3.04166667 34.2943625;
        3.08333333 33.0920084;
        3.125 35.5222509;
        3.16666667 32.7425061;
        3.20833333 33.3477544;
        3.25 32.9833139;
        3.29166667 32.993968;
        3.33333333 34.1248688;
        3.375 34.0225267;
        3.41666667 33.2644332;
        3.45833333 34.8125062;
        3.5 34.7101641;
        3.54166667 34.4168012;
        3.58333333 34.4860555;
        3.625 35.6199707;
        3.66666667 31.9625567;
        3.70833333 33.6466254;
        3.75 34.2192879;
        3.79166667 35.9246461;
        3.83333333 33.8549088;
        3.875 34.5195808;
        3.91666667 34.4195553;
        3.95833333 32.9972474;
        4 33.427706;
        4.04166667 34.3618156;
        4.08333333 33.1580438;
        4.125 32.9206981;
        4.16666667 33.7722607;
        4.20833333 33.8056921;
        4.25 34.2427446;
        4.29166667 34.0203956;
        4.33333333 35.8846117;
        4.375 33.1357223;
        4.41666667 36.0582854;
        4.45833333 35.1325731;
        4.5 36.4854924;
        4.54166667 35.3732949;
        4.58333333 34.8688823;
        4.625 34.8686509;
        4.66666667 35.9652833;
        4.70833333 34.7477533;
        4.75 34.9791143;
        4.79166667 36.2861993;
        4.83333333 34.0522795;
        4.875 36.2273937;
        4.91666667 36.9062878;
        4.95833333 35.996952;
        5 36.5517567;
        5.04166667 39.7713697;
        5.08333333 37.0536229;
        5.125 35.4104028;
        5.16666667 37.409833;
        5.20833333 36.8695347;
        5.25 37.2867268;
        5.29166667 37.2723102;
        5.33333333 36.083174;
        5.375 36.3341602;
        5.41666667 36.8525069;
        5.45833333 36.4058027;
        5.5 36.4284989;
        5.54166667 37.0100437;
        5.58333333 36.4323135;
        5.625 36.5255495;
        5.66666667 37.5999531;
        5.70833333 35.8350565;
        5.75 37.5013306;
        5.79166667 36.4384907;
        5.83333333 35.7320801;
        5.875 37.2841488;
        5.91666667 37.8610797;
        5.95833333 35.5618468;
        6 37.5444564;
        6.04166667 36.9829859;
        6.08333333 37.0385468;
        6.125 35.2703532;
        6.16666667 34.4469046;
        6.20833333 36.5994492;
        6.25 36.469208;
        6.29166667 36.3005637;
        6.33333333 35.8264155;
        6.375 37.3596186;
        6.41666667 36.9264774;
        6.45833333 35.2892656;
        6.5 36.4796861;
        6.54166667 36.5685502;
        6.58333333 37.3435434;
        6.625 35.5592906;
        6.66666667 35.7122207;
        6.70833333 35.3351605;
        6.75 35.556391;
        6.79166667 37.0979418;
        6.83333333 34.2601501;
        6.875 35.9832759;
        6.91666667 34.3666629;
        6.95833333 36.2477002;
        7 35.0570136;
        7.04166667 34.4298066;
        7.08333333 35.348601;
        7.125 35.8204658;
        7.16666667 33.4799228;
        7.20833333 35.6789383;
        7.25 33.6482726;
        7.29166667 33.4561844;
        7.33333333 35.5755774;
        7.375 34.8393996;
        7.41666667 34.6393881;
        7.45833333 35.2351938;
        7.5 36.7029415;
        7.54166667 34.7073682;
        7.58333333 36.4103688;
        7.625 36.3890926;
        7.66666667 35.5840446;
        7.70833333 35.1772622;
        7.75 37.3931569;
        7.79166667 35.332118;
        7.83333333 37.8196006;
        7.875 37.2230127;
        7.91666667 37.5566585;
        7.95833333 36.6903649;
        8 38.6595638;
        8.04166667 38.2442767;
        8.08333333 36.6237541;
        8.125 37.0996699;
        8.16666667 37.1305986;
        8.20833333 37.4989102;
        8.25 38.8649023;
        8.29166667 36.9352328;
        8.33333333 38.3134626;
        8.375 37.1941615;
        8.41666667 37.2458349;
        8.45833333 36.5901914;
        8.5 37.6032384;
        8.54166667 39.4843342;
        8.58333333 38.6744899;
        8.625 38.6376181;
        8.66666667 37.6054085;
        8.70833333 38.059482;
        8.75 38.0138982;
        8.79166667 38.000357;
        8.83333333 37.7249322;
        8.875 40.8691299;
        8.91666667 38.4419054;
        8.95833333 38.1827438;
        9 40.1111287;
        9.04166667 40.0542455;
        9.08333333 38.1616702;
        9.125 38.6572166;
        9.16666667 40.4863458;
        9.20833333 40.0643298;
        9.25 39.8521866;
        9.29166667 40.2112991;
        9.33333333 40.7076187;
        9.375 40.0603824;
        9.41666667 38.0114004;
        9.45833333 40.7113029;
        9.5 38.4503124;
        9.54166667 38.9976533;
        9.58333333 39.4551891;
        9.625 40.0538252;
        9.66666667 40.28949;
        9.70833333 39.2104339;
        9.75 39.5940569;
        9.79166667 37.5796231;
        9.83333333 38.3334927;
        9.875 39.9145953;
        9.91666667 39.712056;
        9.95833333 39.2944022;
        10 40.4162962;
        ];
end
end
