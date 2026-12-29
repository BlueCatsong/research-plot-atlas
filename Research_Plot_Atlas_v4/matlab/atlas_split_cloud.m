function f = atlas_split_cloud(scenario, palette, source, output, options)
% 对开雨云图  /  Split raincloud    ·   split_cloud
% 同一横坐标两侧排布配对条件的密度和原始点
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_split_cloud(2,'balance',[],'myplot.pdf');
% 例  f = atlas_split_cloud(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  近正态组   /   fusion   ·   每相邻两列为同一对象组的两种条件，四个对象组依次排列。
%   02  偏态长尾   /   balance   ·   每相邻两列为同一对象组的两种条件，四个对象组依次排列。
%   03  双峰混合   /   spectrum   ·   每相邻两列为同一对象组的两种条件，四个对象组依次排列。
% 参考入口  https://docs.scipy.org/doc/scipy/reference/stats.html  ·  https://matplotlib.org/stable/gallery/statistics/index.html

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
key='split_cloud'; s=scenario;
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
        h={'A_1','A_2','B_1','B_2','C_1','C_2','D_1','D_2'};
        xl='Group'; yl='Latency (ms)'; pal='fusion';
        D=[
        3.83372673 4.35821574 4.97520338 5.50849233 6.31042662 6.67684089 5.64098229 5.83320849;
        3.82467137 3.96263346 4.7314455 4.40264218 3.46808293 3.9363354 5.45225704 5.71345434;
        3.42490532 3.97252151 4.58115923 5.01879879 6.70894912 7.11799245 5.9896043 6.43867294;
        3.45992259 4.13516797 4.63828303 5.39427542 6.1850644 6.40288923 5.43241095 5.2521146;
        4.11549832 4.5388883 3.88863172 4.11602349 4.26233817 4.67032025 5.64601977 6.58595512;
        4.07299066 4.34880744 4.49797776 4.41957219 4.5727599 4.65455611 5.91684953 5.96972478;
        4.3155854 4.52708676 4.75316261 5.11173054 5.34028744 5.59368561 5.24343835 5.84645657;
        4.42869056 5.00221945 4.51080088 5.10391289 5.49594359 5.62720073 5.06464984 5.22765277;
        3.7957976 3.8051011 4.47669527 4.85096094 5.6252906 5.41376188 6.28061435 6.90916054;
        4.43860021 5.05032138 4.59254757 5.23892027 4.18177768 4.77350341 5.36081565 6.03336484;
        4.74100167 5.22091631 4.42320806 4.88711952 5.22887348 5.56662169 5.51804052 6.15738283;
        5.05031831 5.62689351 3.69865216 3.86148619 5.60033391 5.85688965 5.97402208 6.2201885;
        4.40820465 4.84021596 4.24922704 4.31812608 3.72818896 4.21648286 5.41561503 6.03415682;
        4.4168705 4.37811829 4.27871607 4.4115919 6.90918447 7.61392041 5.45521891 5.99567559;
        3.26232439 4.02998578 3.65756424 4.03468403 6.04864201 6.45306817 5.57955714 6.24325701;
        3.85337954 3.83822382 4.13855029 4.41046991 5.49878696 5.78533423 5.86626699 6.269385;
        3.49839862 3.9624734 4.1272401 4.19984458 4.670369 5.2349269 6.17893738 6.33811419;
        4.01934807 4.16882582 4.87233079 4.7507806 5.9516932 6.30132918 5.8035795 6.42689595;
        3.73050836 4.44424526 5.03464135 5.76579594 4.72617005 5.21763333 4.5155572 4.43758534;
        3.78605538 4.35638418 4.29423712 4.1594231 4.0275799 4.36711559 6.49683644 6.6199589;
        3.75322127 3.61196933 4.3362201 4.83644868 4.19540917 4.79455321 4.67457661 5.11293619;
        4.13509414 4.9380902 4.48436005 5.0056718 5.13213253 5.5274242 6.28091653 6.63480219;
        3.37192224 4.11756297 4.26357693 5.16505834 4.3057103 4.4226041 6.81870172 7.03380928;
        5.02850667 4.97311676 4.51702759 4.35352732 5.77655544 6.25120009 5.08747685 5.66747131;
        3.81062942 3.98174152 3.66773718 4.25898235 5.89470681 6.65711782 6.43038773 6.47723534;
        3.50159719 3.63573979 4.22890347 4.63115213 5.39948866 5.63688895 4.80862204 5.19245316;
        4.6293113 5.20490173 4.53642647 4.65610901 4.0606105 4.49331809 4.65608442 4.781053;
        4.67980494 4.76414249 4.69843666 4.6881383 5.41341092 5.81643586 5.99175235 6.46260174;
        3.3160416 3.7093064 4.75885401 5.07300304 3.73564109 4.39241979 5.80042824 5.98885254;
        3.79145313 3.6251102 4.53013458 5.41217005 5.38092914 6.06751377 5.40644705 6.05405757;
        4.42629894 4.2695197 5.04771525 5.81512137 6.33329171 6.50821902 6.03744831 5.97139592;
        3.72286425 4.34041477 4.99238346 5.51286308 4.30759177 4.9493812 5.84684663 6.2524511;
        ];
    case 2  % 偏态长尾
        h={'A_1','A_2','B_1','B_2','C_1','C_2','D_1','D_2'};
        xl='Group'; yl='Latency (ms)'; pal='balance';
        D=[
        4.35077676 5.47516604 4.44683989 4.23604249 4.47510131 5.10439097 3.91952638 4.63266138;
        3.92939679 4.17257923 3.4437795 4.28436871 3.86225649 4.15262991 3.86744182 4.0075262;
        4.36725445 4.62606527 4.32636251 5.13642966 5.02234679 5.45878669 5.17243422 5.86050541;
        3.62122648 4.09143879 4.4324762 4.50924129 3.50332238 4.13772716 4.28078549 4.26775438;
        3.97226606 4.45179564 5.0356708 5.2415433 5.05444022 5.59693022 5.61313283 6.1684588;
        4.29697293 4.23529389 3.50114634 3.64548992 5.13330321 5.91264101 4.66988549 5.31998325;
        3.23407113 3.54141194 5.19762121 6.05094129 4.71584912 4.82603778 5.0586689 5.70317371;
        3.70220785 4.49734569 4.73182246 5.12653399 4.36800587 4.89710292 4.75945964 5.23343019;
        3.51539834 3.70953658 3.35590336 3.91648163 4.44422898 4.54141657 4.24697022 4.29655732;
        3.39695634 3.33607314 4.7278809 5.02303855 4.49273627 4.7904448 4.58331734 5.24888075;
        3.20208927 3.84024619 5.30726648 5.520675 5.02587899 4.89982971 3.31182595 3.83898931;
        3.70080828 4.54356065 3.54264201 3.89143428 4.21920448 4.80233217 3.83705894 4.40424188;
        4.84048971 5.40528286 4.07084463 4.9291711 5.61288435 6.07577777 3.49109545 4.27863389;
        4.23104588 4.75544858 4.67674511 5.18083679 5.64068866 6.13712501 4.22604438 4.60553984;
        4.24930104 4.39992247 4.68354937 5.16733755 4.58784844 5.1538018 4.59543898 5.11549299;
        3.73766601 4.28597274 3.81419614 4.23231056 4.37069594 4.99455785 4.38879491 4.22736838;
        3.73441243 4.07922906 4.35670161 4.4845582 5.09036865 5.51929996 6.02157815 6.40740167;
        4.31318552 4.26829003 3.40975231 3.89932 3.59290544 4.33485101 5.85621303 6.75857744;
        3.68782731 3.97373569 6.06092434 6.29346739 3.53138403 4.13694595 6.1102902 6.62396899;
        3.2312816 3.46999448 3.92998358 3.96609082 4.54856658 4.6483346 4.53777903 4.72610458;
        4.3790233 4.53509359 2.97150138 3.13433926 3.63686506 3.80497135 3.93871651 4.20246249;
        3.69449329 3.96489334 4.60630437 5.19172144 3.75142522 4.23882349 4.13783036 4.54531567;
        4.54104807 5.08479624 3.28017113 3.62494337 4.25755245 4.38808913 6.67504901 6.95916532;
        3.3256181 3.6431356 4.98395049 5.87366524 4.02429089 4.41586518 3.42892244 3.51351591;
        4.03563861 4.72221641 3.53266444 3.59705216 4.52242557 5.17781323 4.09916099 4.24571263;
        3.9168178 4.23392718 5.42081606 5.62920238 4.12624411 4.86034254 4.23389878 4.44744252;
        3.20599509 3.70910759 3.37733539 3.80641895 3.84607296 3.5283943 4.50850958 5.19466309;
        3.77932449 3.89349577 3.2825914 3.19351859 3.80792443 4.44490719 5.37306097 5.22279936;
        3.65940128 3.7955812 4.89195004 5.35571387 4.98556699 5.02813655 3.32183947 3.71185301;
        4.07670718 4.47148914 3.39145077 3.23447567 6.09261313 5.95818066 4.66545338 5.04878161;
        4.79810862 4.90894642 4.99998064 5.43931031 5.04912396 5.15058855 4.42588153 5.08435851;
        3.8480091 4.3919592 4.72169761 4.72287578 4.34993417 5.12854136 3.76359447 4.30674213;
        3.90438579 4.23926442 4.05668733 4.22152902 4.16790132 4.75647549 4.23451527 4.49473792;
        4.15278456 4.78089385 3.45025316 3.97225365 4.96610792 5.26096661 3.54982853 4.11161094;
        3.98461997 4.23871305 3.93167745 4.68729791 4.25036249 4.4950586 4.61527395 5.1108071;
        4.74211588 5.05015216 5.4184214 5.69055491 3.97919019 4.41332763 3.37014213 3.97329298;
        4.62441437 4.95043683 3.27009356 4.2500117 4.61575356 5.18350345 7.48862653 7.83009512;
        3.91787789 4.34330834 3.63708299 4.24789443 3.57049126 4.0796188 4.3195337 5.13482505;
        4.44104324 4.50428245 3.24221996 4.31570832 3.64738355 4.33947866 3.80433599 3.91837274;
        3.49605876 3.76865372 3.35449937 3.66788736 4.58792179 4.68971382 5.91149778 6.42053067;
        3.7984838 3.89732543 4.06965045 4.24948482 4.78596962 5.14595025 3.85564565 4.23197617;
        ];
    case 3  % 双峰混合
        h={'A_1','A_2','B_1','B_2','C_1','C_2','D_1','D_2'};
        xl='Group'; yl='Latency (ms)'; pal='spectrum';
        D=[
        4.29092854 4.77598333 3.97308427 4.35075045 5.25145026 5.74053661 6.45840375 6.49841549;
        5.90706326 5.99836324 6.14751697 7.00367992 6.61889506 7.60674988 6.65494684 7.31836608;
        4.52498056 4.90262178 4.73998038 4.98495098 4.31423405 4.56279464 6.26833868 6.45852799;
        4.31178449 4.65981394 4.43121217 4.75002608 4.61999439 4.88740865 6.45579572 6.65186857;
        4.46669883 5.0424266 5.69531649 5.67843279 6.56767497 6.91254544 6.56787966 6.988856;
        4.0953561 4.46203651 5.02259219 5.5619116 5.46815862 5.75112626 5.41698821 6.08357428;
        4.36443086 4.84642697 4.94863707 5.21184769 5.54989399 5.55275811 5.127576 5.48788448;
        6.16930355 6.75617454 3.72170221 3.61206345 5.02246073 5.64389371 6.48089215 7.16427346;
        3.86794132 4.40244757 6.18617118 6.28860906 5.00267766 5.23877328 6.19483735 7.15006398;
        5.89195654 5.75130226 4.67314701 5.11389937 6.69502229 6.88182185 6.79301868 7.17011142;
        4.262547 5.03162955 6.48278177 6.97364389 3.99881563 4.52236568 6.45923154 6.86258958;
        5.75855781 6.05482901 5.91164352 6.26030589 6.16321272 6.28188996 6.46556352 7.17682237;
        5.58143844 6.31633973 4.18655642 5.12809782 7.05372939 7.53094301 6.0235384 6.47603281;
        5.80755563 5.46213739 4.90695381 4.97734471 5.12358684 5.17178087 6.43964791 7.16039107;
        5.42728828 5.92916381 6.1822514 6.75631135 4.96100834 5.58968738 6.59990385 6.8499649;
        4.23866404 4.1596944 6.22349255 6.79451577 4.25009453 4.93509154 6.37027249 7.06898755;
        4.49467871 5.03301015 4.34970808 4.39709533 4.79569358 4.99032348 4.55439953 4.59456449;
        6.01306454 5.99054806 5.18846263 5.7892651 5.98700337 6.67879748 5.16904471 5.76349754;
        4.61567873 4.67548038 5.95248652 5.96836422 5.04925466 5.8408174 6.69589244 7.2602844;
        4.37977339 4.8091843 5.06436262 5.41193417 6.15002889 6.32029568 6.33212566 6.89113623;
        5.94183009 6.40202233 4.2906311 4.52908473 6.86662866 7.32663649 6.49145817 6.69866975;
        4.40038686 4.43674151 4.1387221 4.42314881 4.28816914 4.58390293 5.02156034 5.49757254;
        5.98829906 5.89304739 5.90174424 6.08561848 5.4131554 6.26425143 6.4063476 6.80341417;
        4.27943105 4.54877351 4.22711503 5.04930108 5.05769945 5.33184921 4.98266947 4.93532152;
        6.07712251 6.89517666 5.76928847 6.07176117 6.04796212 6.72467175 6.66701865 7.28560234;
        5.47172641 5.73724074 6.05100168 6.40744356 4.35296398 4.42732335 6.28022543 6.68789645;
        5.68824605 6.2713445 5.15398437 5.41034496 5.81870957 6.61518655 5.07058177 5.36278572;
        4.25317373 4.52607747 5.65209283 5.99412106 4.40280276 4.96370839 6.53024779 7.06397673;
        4.29441707 4.78921592 6.1199215 6.45544637 6.52965804 6.6124721 6.38808447 6.60443771;
        5.93207753 6.42319146 5.26269172 5.33099375 6.19893764 6.69100097 6.69928627 6.8078214;
        4.40490851 4.6918086 5.59939026 5.95945871 5.22033406 5.76843404 6.19641248 7.06343918;
        4.57456249 5.48890362 6.15496702 6.32983531 3.88969305 3.49383025 5.04340246 5.66973002;
        4.46356223 4.83430815 4.28328036 4.58977817 5.70404633 5.64083947 5.24131473 5.91354136;
        4.15095771 4.45694491 4.71343296 5.17438316 5.22158687 5.83166929 6.24337513 6.67626187;
        4.31156499 5.171561 4.57469033 5.18321408 3.54365169 3.84657853 4.90322451 5.07143538;
        5.83965935 5.69635369 4.71685971 4.60656145 5.06550243 5.65928177 4.97137354 4.77271044;
        4.37345555 5.48202641 4.55444109 4.41712341 4.37806573 5.09783654 5.01535751 5.89354981;
        6.37316694 6.05663305 4.25932926 4.44436082 5.04328636 5.10231465 6.25364253 6.78952528;
        4.17278615 4.49831375 5.08824601 5.62198139 5.31758911 5.54939311 6.52995611 6.84437115;
        4.15146108 4.93650714 4.00657992 4.4730816 4.60478877 5.12918288 6.29872573 6.59024391;
        4.35424009 4.68064092 6.16683751 6.3167641 4.96156466 5.01907975 5.10356607 5.50176233;
        5.751155 5.62247824 4.59300463 4.57334736 4.67721965 5.05822906 6.62791322 7.08937867;
        4.42373134 4.21120122 3.73555375 3.97184578 4.61482826 4.3484468 4.76497226 5.38033511;
        4.56206062 4.82143371 6.74567491 7.26711116 5.01770594 5.28343977 6.79655939 6.76678316;
        4.2762481 4.57723076 6.00078063 6.36967433 6.1155836 6.7067798 6.4271863 6.8076059;
        4.35337673 4.72790053 6.14555773 6.63247867 4.28930577 4.61652525 6.4727169 6.51977845;
        4.25150826 4.9480194 5.9679212 6.29781385 5.78220208 5.87974425 4.68802007 4.95752321;
        4.30425207 4.70989304 3.76264175 3.78033782 6.69454119 7.71898587 6.69134931 6.73938163;
        ];
end
end
