function f = atlas_parity(scenario, palette, source, output, options)
% 预测一致性与误差  /  Parity and residuals    ·   parity
% 实测与预测的恒等线对照及逐样本误差
% 直接运行此函数即可查看图形。全部示例都是合成数据，末尾可直接编辑。
% 例  f = atlas_parity(2,'balance',[],'myplot.pdf');
% 例  f = atlas_parity(1,'auto','my.csv','',struct('width',2.1));
% source 接受带一行表头的 CSV、数值矩阵或 []。output 可用 PNG/PDF/SVG/FIG。
%   01  随机误差   /   tide   ·   两列依次为实测与预测值，虚线为恒等线。
%   02  固定偏差   /   spectrum   ·   两列依次为实测与预测值，虚线为恒等线。
%   03  比例偏差   /   prism   ·   两列依次为实测与预测值，虚线为恒等线。
% 参考入口  https://www.statsmodels.org/stable/generated/statsmodels.graphics.agreement.mean_diff_plot.html  ·  https://github.com/thomasp85/patchwork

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
o.visible='on'; o.dpi=450; o.figsize=[906 451];
fields=fieldnames(options);
for it=1:numel(fields)
    assert(isfield(o,fields{it}),'Unknown option: %s',fields{it});
    o.(fields{it})=options.(fields{it});
end
assert(o.width>0 && o.size>0 && o.marks>=0 && ~isempty(o.styles),'Invalid styles.');
key='parity'; s=scenario;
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
x=D(:,1);y=D(:,2);res=y-x;bound=spanPad(D,.055);
a.Position=[.089 .176 .373 .70];b=axes('Parent',f,'Position',[.59 .176 .378 .70]);hold(b,'on');
set(a,'XLim',bound,'YLim',bound);
plot(a,bound,bound,'--','Color',P(2,:),'LineWidth',1.4);
scatter(a,x,y,24,'MarkerFaceColor',P(1,:),'MarkerEdgeColor','w','LineWidth',.58,'MarkerFaceAlpha',.81);
plot(b,bound,[0 0],'-','LineWidth',.95,'Color',[.32 .38 .43]);
plot(b,bound,mean(res)*[1 1],'--','LineWidth',1.5,'Color',P(2,:));
scatter(b,x,res,24,'MarkerFaceColor',P(1,:),'MarkerEdgeColor','w','LineWidth',.58,'MarkerFaceAlpha',.81);
xlim(b,bound);labelAxes(a,xl,yl);labelAxes(b,xl,'Prediction minus observation');
panelName(a,sprintf('Identity line   /   n = %d',numel(x)));
panelName(b,sprintf('MAE %.3g     RMSE %.3g',mean(abs(res)),sqrt(mean(res.^2))));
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
function lim=spanPad(v,pad)
if nargin<2,pad=.08;end
lo=min(v(:));hi=max(v(:));d=hi-lo;
if d==0,d=max(.1,abs(lo)*.1);end
lim=[lo-pad*d hi+pad*d];
end

function panelName(ax,txt)
title(ax,txt,'FontSize',11,'FontWeight','bold','Interpreter','none');
end
% -------- 独立示例数据，可直接替换 D 或读取自己的 CSV --------
function [D,h,xl,yl,pal]=demoData(s)
switch s
    case 1  % 随机误差
        h={'Measured','Predicted'};
        xl='Measured'; yl='Predicted'; pal='tide';
        D=[
        8.2244251 7.5510646;
        2.13035299 2.54814026;
        5.07331531 5.3071854;
        7.47905373 7.16020928;
        9.61076911 9.59332116;
        4.23260282 3.9024736;
        9.90787344 9.1525112;
        6.80948309 7.28158521;
        0.500749831 0.547326676;
        7.09520364 6.81329014;
        8.83782007 8.9468897;
        8.53836448 8.89878826;
        1.71866525 1.67738774;
        3.57752891 4.41048526;
        3.03296166 3.64512811;
        6.23217788 6.57977233;
        9.49741172 9.10991677;
        1.44219717 1.5491629;
        9.09085527 8.55246622;
        4.41543454 4.22430856;
        4.88721103 5.80261196;
        2.94401098 3.15182519;
        0.956211728 0.509287278;
        3.11419959 2.48399601;
        6.12424009 6.44983985;
        8.35832936 9.03011383;
        1.49621529 0.691660723;
        1.75473181 1.62222668;
        1.3515091 1.4004904;
        0.814968347 1.51020725;
        5.6056428 6.00511121;
        2.8129607 2.91736842;
        4.8560122 4.70099466;
        4.46130166 4.14192127;
        7.69665213 8.35312001;
        4.04128058 3.84162445;
        1.50868759 1.53708194;
        3.75127841 4.24608576;
        1.59078807 1.1466051;
        2.55441759 1.68077175;
        0.408831636 0.525374406;
        5.21448152 6.0435745;
        6.64121358 6.59593169;
        8.53615598 8.16458877;
        7.78593492 7.83125025;
        0.0192512465 -0.0500598189;
        6.52203221 6.66382108;
        2.19568539 2.48596784;
        4.10507524 4.2192258;
        1.70861062 1.7050068;
        2.41628878 2.62058286;
        4.36137282 5.34960485;
        8.04270993 7.85203315;
        0.882557531 0.774407158;
        7.93521498 7.66252545;
        8.48707933 8.73182487;
        1.15854585 2.20113461;
        5.19891319 5.03375737;
        0.533714377 0.577917441;
        5.21562098 5.13721973;
        2.5984976 2.25814873;
        9.29816883 9.55542617;
        1.15098725 1.19617881;
        5.95149818 5.3481858;
        3.05347554 3.36097337;
        1.86809506 1.145629;
        5.43173957 5.77785681;
        2.39087504 1.9758086;
        1.58875918 1.4904003;
        8.85464906 9.06677165;
        3.28077463 3.35079747;
        6.45490053 6.31748508;
        1.72541469 1.8779822;
        1.05022077 0.0963344814;
        6.49694112 7.32718357;
        2.48550311 2.82182754;
        9.41346869 9.47729655;
        2.39737062 1.43870834;
        1.4283262 1.0010808;
        5.17557729 4.95318084;
        7.04379073 7.22456183;
        7.57831816 7.17726645;
        7.49477398 6.96709305;
        4.4874456 4.27513061;
        4.36268672 4.57071362;
        1.24196385 1.19735629;
        1.09418741 1.25632127;
        2.88081171 3.91331866;
        3.7784214 3.61066073;
        8.63622128 8.34857898;
        7.10515731 7.28131348;
        0.470484815 0.173064096;
        3.77667572 3.96499916;
        5.79699141 5.84284175;
        7.35275678 7.03760674;
        4.49967022 4.61001633;
        5.16682444 5.40040027;
        4.84207778 4.5337878;
        0.847255563 0.537200696;
        0.0943101473 -0.00083150476;
        8.27629886 7.62296397;
        9.69323528 9.68696669;
        3.75037718 3.3101056;
        5.41042185 5.26762925;
        7.68333967 7.17121856;
        1.1180596 1.03031375;
        4.27956235 3.87788666;
        5.55546971 5.58475693;
        5.02156851 5.56158333;
        7.87876471 8.46673552;
        0.581824689 1.00414856;
        4.5823836 4.25211048;
        6.97666795 7.71965769;
        8.68528501 9.021693;
        8.49128756 8.39316857;
        8.57743389 8.81199342;
        8.18684074 8.29156476;
        7.64556069 7.64757196;
        8.44846657 8.62550773;
        2.93875033 2.39419913;
        1.73941648 1.98889338;
        6.96441071 7.81408481;
        0.950635023 1.3570303;
        9.81003373 10.6571493;
        2.34374177 1.29206576;
        9.58869674 10.2757431;
        1.6353855 1.8015191;
        9.05703728 9.3348847;
        5.7340646 5.32425699;
        9.70062599 9.17616143;
        7.38241441 6.62371618;
        8.52941976 8.40739408;
        0.220566649 0.641682255;
        2.73278436 2.67927837;
        7.06279912 7.28019271;
        0.222809951 -0.106329116;
        8.0546824 8.42712396;
        3.4426593 4.44163295;
        5.34650541 5.25104186;
        1.61127422 2.15624019;
        5.2400155 5.15429836;
        9.30761486 10.4461856;
        5.51524062 5.46707011;
        4.19612381 3.65167047;
        9.26527979 8.79168944;
        4.46295181 4.92844215;
        6.48786146 6.84950889;
        7.01850845 6.76815854;
        7.35883204 7.10152314;
        4.16647374 2.72218789;
        ];
    case 2  % 固定偏差
        h={'Measured','Predicted'};
        xl='Measured'; yl='Predicted'; pal='spectrum';
        D=[
        4.40381097 4.87582205;
        0.442422085 1.47840308;
        9.90338406 10.0311741;
        6.32830536 7.84992134;
        5.53983511 6.39976787;
        8.1465417 7.99904052;
        0.0913392885 0.315780203;
        8.13861676 8.3790748;
        6.79309522 7.46023675;
        9.77027951 9.97359839;
        0.244005732 1.51392769;
        5.5348174 6.99576748;
        9.2897437 9.32656182;
        9.78399332 11.0444907;
        0.175880776 1.30949051;
        1.07371281 0.185526972;
        5.43367389 5.97041815;
        4.14612272 3.82742024;
        7.0764463 7.59196474;
        9.99783448 10.6961133;
        1.19120868 1.67152469;
        5.08168365 5.83811157;
        3.1452077 4.69038167;
        1.81610256 3.27489554;
        2.43573202 2.52723819;
        6.19515586 6.37146008;
        7.98862578 8.11804451;
        1.82247425 3.1677853;
        0.460976607 1.20405662;
        0.499229549 1.64525269;
        3.06108864 3.87780516;
        6.03632831 7.35010239;
        5.47515909 6.51062354;
        5.09167035 6.641003;
        7.09971039 6.62680283;
        6.15217681 6.76297764;
        3.76491666 5.2474035;
        8.93758923 9.80405911;
        0.648672057 0.0115858142;
        8.78975727 9.82424009;
        1.35287772 0.875795153;
        5.81107386 6.84692673;
        6.40822948 6.79954837;
        3.34084777 4.87371039;
        2.91711765 4.25433714;
        6.42058186 6.35250833;
        3.12427909 3.35355994;
        1.47087297 1.6868062;
        1.75432836 0.468787196;
        3.89180931 4.98272274;
        1.56404702 2.94249876;
        9.13713238 8.89294358;
        2.96063426 2.61699228;
        1.68181131 2.22405626;
        4.54042741 5.5020795;
        6.65418999 8.58586841;
        8.19979059 10.3112807;
        7.06832558 7.1434835;
        0.567240967 1.59779388;
        4.9126961 4.44153147;
        9.12123625 10.4654482;
        5.02234941 6.74479689;
        1.64587114 2.91324311;
        7.66238452 8.59162042;
        6.00733501 7.84526672;
        7.94983164 7.66796234;
        1.45887229 1.69248515;
        3.13823423 3.34251097;
        5.99632766 6.08736202;
        0.452097528 -0.223684404;
        8.22841873 8.42375954;
        8.89772245 8.27943419;
        3.87247036 5.1564625;
        1.18907305 2.2155102;
        0.501478116 2.01289838;
        6.14813359 6.11707545;
        0.295225807 2.15383071;
        2.00901852 3.31326926;
        8.19326406 9.15238094;
        8.21989756 8.46518242;
        7.1149441 8.81888958;
        8.22207372 9.27026528;
        5.83150358 7.06507912;
        4.69099017 6.08840877;
        7.20466567 7.96579519;
        1.58599218 1.3326821;
        9.02802175 8.13675111;
        8.9570834 10.2193076;
        4.31023806 6.0698007;
        8.82442555 9.80058741;
        2.88849902 3.49507172;
        8.23929488 9.46305241;
        7.51695028 7.81765385;
        8.64269086 9.49606969;
        3.05371493 4.01147372;
        4.43544224 5.91133323;
        7.4400837 6.92962561;
        4.26214135 6.28225087;
        6.43105651 7.16466628;
        6.80933503 8.06784979;
        8.96987957 9.31380073;
        5.25369385 5.53283544;
        2.74154726 2.74401463;
        4.23146485 4.0110971;
        9.14304317 9.68265013;
        5.69163872 5.8398253;
        6.71547001 7.71465215;
        8.244043 8.28338918;
        4.96807814 5.00218045;
        1.20303152 3.12987498;
        4.56854772 4.97146609;
        7.27004153 9.04691128;
        0.390115345 1.25734934;
        2.19407385 2.407761;
        7.53679189 7.85651386;
        5.79375211 6.26729142;
        3.77245731 4.23351055;
        2.48178137 3.16276709;
        8.52978613 9.03693119;
        2.92689466 3.53010506;
        3.90654121 4.6288323;
        5.67681425 6.64149704;
        3.49347938 3.60151023;
        4.30545773 5.86995882;
        6.46563903 7.78222852;
        3.5087972 5.11654129;
        9.8307092 10.4000024;
        0.675232988 1.09273409;
        2.85862008 4.53042385;
        9.23521943 9.7551606;
        5.19120441 4.80547385;
        7.75853065 9.33570288;
        8.1209979 8.92412523;
        6.06238082 7.19820011;
        0.0509130527 -0.415458933;
        4.7331803 4.27757948;
        7.56320431 8.21329862;
        2.59021275 3.77536152;
        9.73591741 11.0837424;
        4.23259724 5.35766762;
        6.02540473 6.72251347;
        5.33500014 7.12924639;
        8.92127769 9.95612314;
        7.7910247 8.05675221;
        6.09182354 6.990524;
        3.17433247 4.19412668;
        6.58537813 6.86123202;
        1.90461053 3.55573765;
        2.85153483 2.61539294;
        2.29835178 2.86274303;
        ];
    case 3  % 比例偏差
        h={'Measured','Predicted'};
        xl='Measured'; yl='Predicted'; pal='prism';
        D=[
        9.7912404 11.0583099;
        6.11893927 6.07514597;
        5.44656085 4.95479658;
        9.67908523 10.9029661;
        6.96231831 6.86700023;
        9.03126252 8.93497351;
        2.05925114 1.79458897;
        4.40705538 4.03622309;
        9.45842609 10.2621153;
        7.18794782 6.93195988;
        4.91957827 4.87323362;
        7.26495632 8.04998429;
        1.91074632 1.56912701;
        3.06527973 3.16167841;
        0.656919841 0.232655865;
        4.6734269 4.79362589;
        0.578913492 0.268096949;
        1.01370741 -0.323513587;
        2.85575433 2.20178185;
        7.23452956 8.14915448;
        6.51509839 5.45156971;
        3.66545303 4.08093388;
        1.89067547 1.15041695;
        7.23789001 7.80825975;
        5.85956269 5.56599577;
        5.55968896 5.98987134;
        8.50970659 9.6808443;
        0.277186937 -0.0421873541;
        5.64945295 5.33621462;
        2.68110884 2.00056755;
        4.72967045 5.20877764;
        7.23961576 7.90823009;
        7.1217062 7.12921724;
        2.03452006 1.25126157;
        5.65372321 6.0130384;
        8.51023621 10.0274969;
        3.71931336 3.85816944;
        8.46900044 9.1610194;
        9.62916558 10.2973495;
        9.96128348 10.5808816;
        7.94402854 8.40826189;
        1.86465432 1.79207739;
        7.09641663 6.52563687;
        6.28586083 7.14806461;
        4.05289823 3.49762871;
        7.20121522 8.51373375;
        6.98639068 7.20439953;
        0.803073301 -0.673644409;
        0.603775875 -0.20471865;
        9.90081392 10.7604147;
        2.81444177 2.45407053;
        2.52414691 3.02055477;
        1.33857776 1.13026328;
        0.390787029 -0.338155304;
        9.37140694 9.57231963;
        0.0392466685 -0.898299722;
        0.317437938 -0.12189883;
        3.13645931 3.23725671;
        2.0934125 1.56356589;
        8.35187397 9.37847354;
        8.21022505 8.35414177;
        4.17687402 4.77467421;
        1.45259325 1.19631263;
        9.18834561 9.59641273;
        6.62851021 6.4898212;
        6.37259544 6.50992079;
        2.40987497 2.0447959;
        2.86942972 2.83184517;
        1.29670877 0.875464081;
        0.835876525 -0.168716249;
        8.37702592 8.20864918;
        6.86915981 7.52803318;
        3.20594594 3.1993916;
        6.82610763 6.86879232;
        6.72413629 6.49992668;
        2.16977151 1.59221744;
        6.5844712 6.58433366;
        8.66156651 8.9935869;
        1.61278323 1.12656198;
        1.03422062 0.133538276;
        0.646740321 0.00199577047;
        6.0508189 6.70008778;
        1.95499422 1.18405504;
        4.9142129 4.43053402;
        6.14418207 6.56959084;
        7.30097922 7.68732345;
        1.65539181 1.69069684;
        8.47094996 9.80685144;
        6.16042265 6.53004421;
        4.46438951 4.16220235;
        9.48690272 10.4171436;
        3.7229117 3.11886496;
        0.837160519 0.161678319;
        4.7655187 5.29664472;
        5.71888702 6.26321952;
        9.14411441 9.33056538;
        5.19930138 5.21112619;
        2.2110397 2.2644426;
        8.07792807 7.28499087;
        7.12043345 8.04823681;
        0.517187134 -0.789370829;
        8.3191369 9.21397639;
        7.3845449 7.70399435;
        4.74101875 4.61831597;
        6.07849492 6.31278141;
        7.71130328 8.34540842;
        5.74852918 6.49622344;
        8.23661105 8.7801406;
        7.52835995 8.24753855;
        7.42565531 7.75660575;
        7.85856729 8.33089937;
        4.41951325 4.90783955;
        6.44165747 6.02881753;
        9.515763 10.0651659;
        2.96135181 2.72117815;
        4.0675587 3.9636638;
        7.56457264 8.75823125;
        6.64058122 6.77997755;
        0.1228634 -0.603131213;
        9.19196853 9.10036627;
        6.34456929 6.72499247;
        1.29433065 0.685948332;
        7.52340502 7.19299395;
        5.36360795 4.78291987;
        5.30055646 5.68464087;
        1.89636679 1.67074216;
        7.75534983 8.42507921;
        5.00778699 5.6499189;
        6.55579692 5.96262247;
        9.80575617 9.69357461;
        6.01078966 6.33992785;
        0.986958808 -0.0423812419;
        7.23718093 7.30503551;
        9.60774809 10.6031185;
        7.68621603 7.32595777;
        5.99160572 5.75215054;
        0.158267592 -0.591577285;
        2.27233707 1.98560338;
        0.966750848 -0.702769312;
        2.23429301 2.2245572;
        3.85219967 4.20229178;
        9.16054788 9.74641775;
        3.4927405 2.9752081;
        5.1854391 4.92921873;
        6.45602254 6.6809957;
        1.20083076 1.08040507;
        5.33949169 5.01405472;
        0.111968278 -0.5707679;
        3.98782914 3.65304028;
        8.95311893 10.054245;
        ];
end
end
