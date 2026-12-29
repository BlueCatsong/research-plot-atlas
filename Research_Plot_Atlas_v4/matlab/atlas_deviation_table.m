function f = atlas_deviation_table(scenario, palette, source, output, options)
% 逐次偏差与排名热图  /  Ranked deviation table    ·   deviation_table
% 逐列显示相对整体均值的偏差，附均值与标准差
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_deviation_table(2,'balance',[],'myplot.pdf');
% 例  f = atlas_deviation_table(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  准确率评测   /   tide   ·   每列为一种方法，每行是一次独立试验。
%   02  工艺良品率   /   thermal   ·   每列为一种方法，每行是一次独立试验。
%   03  任务完成率   /   mist   ·   每列为一种方法，每行是一次独立试验。
%   04  多模型识别率   /   mineral   ·   每列为一种方法，每行为一次独立试验。
%   05  多站点检出率   /   spectrum   ·   每列为一种方法，每行为一次独立试验。
%   06  抗扰任务完成率   /   fusion   ·   每列为一种方法，每行为一次独立试验。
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
o.visible='on'; o.dpi=450; o.figsize=[936 460];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='deviation_table'; s=scenario;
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
n=numel(h);[~,idx]=sort(mean(D,1),'descend');
b=rowPair(f,a,n,.106,.626,.047);avg=mean(D(:));Z=D(:,idx)'-avg;lim=max(max(abs(Z(:))),1e-12);
a.Position=[.106 .239 .626 .627];b.Position=[.779 .239 .189 .627];
nt=size(D,1);step=max(1,ceil(nt/12));imagesc(a,Z,[-lim lim]);
colormap(a,interp1([0 .5 1],[P(2,:);1 1 1;P(1,:)],linspace(0,1,257)));
set(a,'XLim',[.5 nt+.5],'YLim',[.5 n+.5],'YDir','reverse','XTick',1:step:nt,'YTick',1:n,'YTickLabel',h(idx),'TickLabelInterpreter','none');
for j=1:nt-1,plot(a,[j j]+.5,[.5 n+.5],'w-','LineWidth',1.2);end
for j=1:n-1,plot(a,[.5 nt+.5],[j j]+.5,'w-','LineWidth',1.2);end
xlim(b,[0 1]);xticks(b,[]);rowFrame(b,{},n);
for i=1:n
    j=idx(i);centerLabel(b,.26,i,sprintf('%.2f',mean(D(:,j))),9.8,'center',true);
    centerLabel(b,.755,i,sprintf('%.2f',std(D(:,j))),9.6);
end
panelName(a,sprintf('Trial deviation from overall mean %.2f',avg));panelName(b,'Mean         SD');
xlabel(b,yl,'FontSize',10);pos=a.Position;
cb=colorbar(a,'southoutside');a.Position=pos;cb.Position=[.147 .087 .544 .028];cb.Ticks=[-lim 0 lim];cb.TickLabels=compose('%.2f',[-lim 0 lim]);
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
    case 1  % 准确率评测
        h={'CNN','SVM','LSTM','Fusion'};
        xl='Method'; yl='Accuracy (%)'; pal='tide';
        D=[
        80.0394403 80.374985 88.5491979 92.6255874;
        78.6067478 82.6218896 84.0247709 92.7102278;
        74.8975168 83.5199436 87.8916937 96.2915467;
        73.8832349 81.5179652 88.5976563 92.074908;
        79.71114 82.7455555 89.7352948 92.5523368;
        78.1440473 88.5214761 86.2416591 93.6601982;
        78.0541513 83.8780526 88.9126825 92.9499004;
        80.1903243 86.5827985 86.0641253 92.7601555;
        80.7225222 84.8584765 88.7454254 91.292718;
        76.3226626 81.7755079 84.8445518 91.1003734;
        78.0509787 86.1107065 85.7175863 93.7054143;
        73.85186 86.5829898 86.4494577 94.5888368;
        ];
    case 2  % 工艺良品率
        h={'Line1','Line2','Line3','Line4'};
        xl='Method'; yl='Yield (%)'; pal='thermal';
        D=[
        89.4307336 84.6296822 91.5806545 82.9432795;
        90.988138 81.0802455 92.6973995 81.9371713;
        92.7866074 85.4971674 93.8099346 85.3129591;
        91.5654469 87.2227859 91.3040058 81.5901184;
        91.4305139 83.2547208 95.3254207 81.1694619;
        92.4356826 84.7489321 94.9408843 83.231061;
        86.5363591 86.3373771 92.5840301 83.9205308;
        91.6685683 86.1019195 94.8465658 82.4199588;
        86.6427255 85.1128041 91.4759399 85.9988392;
        89.3169383 81.079361 94.1455756 85.7975326;
        90.9609112 88.778748 94.2537861 82.7719412;
        93.8720569 86.3911251 91.920342 84.1180034;
        90.9001071 84.6140616 95.132343 83.6777979;
        95.9833433 85.8716105 94.2627595 83.5991941;
        90.8741598 82.8990648 94.3008273 79.9103118;
        92.2417362 83.9319261 95.513921 85.8847688;
        91.0219301 86.1520128 90.5181134 85.7938344;
        91.118591 84.4260185 93.0288049 82.2412131;
        ];
    case 3  % 任务完成率
        h={'Arm1','Arm2','Arm3','Arm4'};
        xl='Method'; yl='Success rate (%)'; pal='mist';
        D=[
        70.2042795 86.1758621 93.2075113 90.9006846;
        71.2586649 85.6687996 95.5263363 89.4502158;
        70.375874 82.5199211 92.6376118 89.9075916;
        71.1068403 82.8175614 89.3838136 86.1847059;
        69.0251002 84.2524225 92.541116 86.0874817;
        72.1477857 82.4280867 93.6618158 90.041714;
        72.9305326 78.9934994 92.3464481 87.5490566;
        73.7246807 79.6548881 94.6300808 89.2501262;
        74.617893 84.0764429 93.8677237 86.5455628;
        68.0175447 81.2991382 92.3794909 90.3431913;
        68.6884793 83.6727997 92.7142562 85.5604266;
        67.0842086 83.0950608 93.4434844 87.4048566;
        71.7123705 82.0046269 90.7418147 85.4558486;
        72.1015115 84.0103204 92.5896078 89.2634032;
        70.303777 82.6162101 92.4635752 89.3943043;
        71.3947727 79.3447949 93.3440414 88.8196685;
        70.9679919 81.997768 92.733791 84.2999265;
        65.2958133 81.8323957 94.4409962 86.042169;
        70.8895488 83.0137539 95.8003444 86.7735055;
        69.1701434 80.7430193 93.3669059 89.0245715;
        70.0365005 83.8306237 94.4242639 89.0720251;
        67.1085256 81.1632955 96.7036907 89.0785148;
        70.5248226 81.3279987 92.3762387 88.9519674;
        72.4218545 85.8754917 90.3848582 88.9214927;
        ];
    case 4  % 多模型识别率
        h={'SVM','RF','KNN','LSTM','GRU','CNN','TCN','Fusion'};
        xl='Method'; yl='Accuracy (%)'; pal='mineral';
        D=[
        77.2222651 88.9325491 71.4714796 82.283234 87.6594665 77.6453051 89.4958581 92.9306061;
        81.1270401 86.5489734 75.4296852 88.3376413 87.4114192 81.6960258 90.5326125 90.0974856;
        79.0867415 83.0422104 74.7782079 84.1225408 88.1084168 81.1235209 89.3945119 92.5166852;
        76.0086301 82.0852581 69.075184 84.7597894 89.0691241 85.0343282 88.645916 89.8063692;
        82.9180349 79.4147896 76.2113113 87.5905445 90.4921751 79.5807032 89.5026165 93.0977001;
        80.6288303 84.8624002 75.7932224 83.2160896 93.2149718 85.2344748 89.7975382 94.1572084;
        76.3829144 86.9433638 73.5578207 86.2240402 89.3260836 84.2207857 91.4196224 91.0027936;
        79.1032447 86.9897777 72.8821119 85.0671045 86.7121641 82.2075335 87.842889 91.1762223;
        74.5275163 79.7885828 69.7276317 82.4156358 83.9122848 80.9106152 88.4184599 89.2479788;
        73.7884785 82.2236763 68.7349133 85.4388242 91.4836895 84.5607094 87.7247545 92.3779537;
        79.8385237 79.0335588 66.6768095 84.2056035 86.1830346 80.6805991 88.5800984 92.5189219;
        76.2314707 79.7208315 69.4125496 81.3696605 88.5238131 82.998285 88.6027299 89.1506818;
        79.0442385 86.145773 66.7349414 84.8808213 91.4910458 81.699237 88.0529265 94.741935;
        83.4285062 83.460327 68.4290279 81.2360994 86.0913207 81.4351056 90.1249823 93.3182866;
        81.7184113 86.4268326 72.0579043 85.5717981 90.1706517 80.3731129 90.3288646 94.4894404;
        82.0330366 78.189414 79.7670648 85.9014419 84.9047244 79.6644804 91.3193164 95.1385618;
        81.8350673 82.5618784 65.8953409 84.8646738 93.9335981 81.7179784 88.9901063 93.5344184;
        82.657349 83.5464751 74.2320525 84.6849504 90.1311935 82.7814633 90.0722567 91.4355305;
        76.2807975 84.5634499 72.8402564 82.9759779 86.8258963 78.2427796 89.8958316 95.2964643;
        80.2127876 82.3763767 73.3781027 85.2039636 91.344149 80.3361824 90.6294193 93.1405872;
        82.1382352 85.3150471 73.165589 83.7497754 82.8464591 81.0960793 89.5139584 90.909086;
        75.4058575 89.3769396 70.2064864 84.1207156 91.9327063 82.2829869 87.6014961 91.9156444;
        ];
    case 5  % 多站点检出率
        h={'North','West','South','East','Coast','Hills','Lake','City'};
        xl='Method'; yl='Recall (%)'; pal='spectrum';
        D=[
        80.5778971 86.1260126 73.886484 82.1516559 88.4213013 87.1276129 90.1605135 90.531091;
        79.9532865 78.4393329 72.9126443 85.1608602 87.5963912 73.634354 89.5606316 91.0197595;
        80.0245694 83.7673775 68.9248231 84.1451643 90.0687858 80.9157853 91.0763667 89.8271066;
        81.8243641 88.5866067 71.1895866 86.3301589 91.9725813 77.8440308 89.9489469 89.2474935;
        81.4683222 86.1774795 71.687242 84.9255051 89.7818182 76.3537927 89.3775897 88.2062146;
        82.4118713 81.1824059 68.0207332 86.0830467 89.6095771 83.8049135 90.8806916 91.579871;
        78.8451411 73.0240606 64.3579203 87.0082279 90.6356519 81.4895969 90.0257619 89.9123132;
        76.4190331 83.3495411 64.1460013 88.406617 87.3552691 82.6002029 91.1961702 88.5840555;
        77.2701721 89.952819 71.7067022 87.5943225 86.243067 76.4357304 90.7002126 92.4785473;
        77.1785931 86.0098027 70.9885651 83.6512364 88.9944284 79.2006729 90.822967 90.7871087;
        77.0981396 80.6655941 76.5341902 84.0635768 88.9603923 73.2968484 89.7539357 89.4654467;
        75.3387738 83.8766055 62.2122566 85.3802599 91.0420763 78.5794415 88.8122644 90.2857746;
        79.7723181 86.0603836 66.7150099 82.9892741 88.1612686 79.4885004 89.686764 92.3405477;
        77.0923774 79.9571076 67.9594264 82.9844556 88.8008327 79.0377698 89.4335329 91.2119894;
        75.8452287 83.4395354 72.6355823 88.6132793 93.2242976 82.7577692 89.4433463 90.8098148;
        77.7661579 82.9585496 73.2021322 83.2873745 91.4343366 79.1566479 89.8552263 93.0616322;
        77.521908 78.412606 74.6322988 84.3798093 91.52906 76.0430957 91.0414258 91.5672903;
        81.8754673 83.7019934 74.7990166 84.6696827 88.0422145 81.9838953 87.4355609 92.6844607;
        77.0599481 81.951422 72.021997 89.235532 94.080731 81.3280151 90.4855408 87.7461257;
        80.206708 78.7846352 71.3512463 84.3345495 85.9415573 81.8573825 91.7636148 90.8294832;
        77.0349938 83.5663378 67.2970567 84.6673918 94.0472995 77.367159 89.9351284 87.956742;
        74.9767207 82.9996383 70.6153008 86.8802887 89.6451717 79.2530611 89.6576586 94.1478955;
        78.9192006 82.1358913 71.7598346 86.0080551 87.4397705 76.1952817 88.522908 88.6555435;
        78.4660132 84.0476387 69.4296185 85.403515 89.267138 75.0250982 90.7557803 93.6269821;
        79.4636973 87.0445058 77.2009059 86.7218145 86.845268 82.3142016 89.6069239 90.0270003;
        82.3495809 85.8191891 66.3694217 83.7598844 85.8057059 77.1867337 89.3692814 89.8225638;
        ];
    case 6  % 抗扰任务完成率
        h={'PID','MPC','LQR','SMC','TD3','PPO','SAC','Hybrid'};
        xl='Method'; yl='Success rate (%)'; pal='fusion';
        D=[
        84.9125551 88.4684935 70.5754616 81.945124 88.3039467 79.4872195 91.0750995 93.6892915;
        82.835749 84.2604655 72.4008277 84.6028661 82.580981 84.8745664 91.0947442 95.9698609;
        83.9278413 87.6661947 76.2300573 84.2943801 90.6794563 78.0026715 91.7254919 96.1145093;
        74.7633204 87.1782305 78.5554353 86.4162325 84.7012599 79.1175835 91.3375537 89.5844388;
        77.5171721 85.1026925 74.7244354 83.5469781 86.0048247 72.9691797 88.7629976 95.0996048;
        75.0904665 84.5741981 73.8561721 87.4831437 87.9603993 86.2480281 90.2278091 90.2378572;
        79.3547672 82.4818117 75.1117498 84.1129167 80.6220069 81.7230806 88.3405087 91.5179453;
        79.8369322 83.5552502 69.2772672 84.332317 86.3080031 82.1188289 89.3958296 94.940864;
        79.2377183 84.2410555 71.2937361 85.0651145 87.076747 72.8108445 88.4627075 97.8651799;
        81.3039853 82.7801501 74.4310632 84.7976182 88.7172791 79.5990125 92.5773542 95.0236168;
        87.5893654 89.9391536 72.6446992 84.4806435 87.7985603 79.9105234 89.733259 93.1446532;
        78.8287611 86.2627715 70.2995562 85.8406754 83.8313722 82.8208862 90.2787891 94.9100084;
        76.5790797 83.6915166 74.4128262 85.7905873 89.1403696 81.6524377 89.552882 92.9791226;
        82.489398 83.9201853 76.3467391 83.68179 86.7618744 82.7311487 90.842087 92.6855497;
        78.3162202 87.2037355 70.8746283 86.6413327 87.030123 80.7376104 89.7381891 91.9418621;
        81.3141646 86.3060521 72.9336013 88.2889313 85.1189976 77.7135072 90.5464548 97.8066561;
        84.0056031 82.2916102 70.8475397 85.1494099 85.9480636 81.3011643 87.9964876 91.8875848;
        77.7360926 88.0557877 73.1941944 82.0949983 86.9973775 77.3846108 91.7455853 92.1955878;
        82.5317532 84.072422 65.8583424 86.2989983 92.3213165 80.4086766 89.8795897 97.1574871;
        81.8296656 81.3603119 72.4982 84.8390877 89.5532875 78.7341919 89.6058014 92.0947099;
        82.0198456 87.1944913 71.3088552 82.9444326 82.6670632 79.424074 87.835647 96.9666738;
        78.6424059 85.9337806 69.4673559 86.2006726 88.2882787 79.534014 91.0639289 95.4110913;
        79.2901249 85.0462059 71.7005594 82.4398379 84.757802 77.9501087 86.6409046 94.3346633;
        83.1776668 77.9700603 69.2514703 82.2854239 88.3489277 81.8775128 92.2963829 94.2486532;
        81.779723 82.421765 80.5084001 82.9368597 87.9954463 81.4057792 91.2249401 93.1627268;
        80.6817069 87.8817538 71.4899019 82.5752842 86.3525291 77.7145442 89.8523513 89.8210407;
        81.6467543 78.0732654 67.7319557 84.0052523 89.6125922 79.1274535 91.3747562 91.158302;
        81.6797019 77.255551 69.3337302 84.208308 87.4084006 84.5362292 91.1396153 93.0119598;
        75.978437 82.6658105 75.3657254 85.5074891 91.2984615 75.1973636 92.0150294 92.9719048;
        80.0337755 83.3323661 71.3390763 88.0477801 86.7429432 82.0712448 89.5624395 94.3920445;
        ];
end
end
