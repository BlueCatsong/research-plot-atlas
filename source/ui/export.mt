function f=atlas_custom(source,output)
% 折线工作台 · 当前数值、标注和样式已经写入文件。
% 在 MATLAB 当前目录中直接运行。自定义读入示例
% f=atlas_custom('measurements.csv','result.pdf');
if nargin<1,source=[];end
if nargin<2,output='';end
C=jsondecode(@JSON@);
for c=1:numel(C.series)
    rgb=C.series(c).color;
    C.series(c).color=sscanf(rgb(2:end),'%2x%2x%2x',[1,3])/255;
end
if isempty(source)
    D=demoMatrix();
elseif isnumeric(source)
    D=source;
else
    D=readmatrix(source,'Delimiter',',','NumHeaderLines',1);
end
assert(size(D,1)>=2 && size(D,2)==numel(C.series)+1,'数据列数与通道配置不符。');
x=D(:,1);Y=D(:,2:end);
assert(~any(isinf(Y),'all') && all(any(isfinite(Y),1)),'每个信号至少要有一个有效数值，不能有无穷值。');
assert(all(isfinite(x)) && all(diff(x)>0),'横坐标须为严格递增的有限数值。');
visible=find([C.series.show]);assert(~isempty(visible),'请至少选择一个通道。');
f=figure('Color','white','Units','pixels','Position',[90 90 1000 650],...
    'Name','Plot Atlas 03','NumberTitle','off','InvertHardcopy','off');
set(f,'DefaultAxesFontName',C.font,'DefaultTextFontName',C.font,'DefaultTextColor',[0 0 0],...
    'DefaultAxesXColor',[0 0 0],'DefaultAxesYColor',[0 0 0],'DefaultAxesZColor',[0 0 0],...
    'DefaultAxesBox','on','DefaultAxesTickDir','in','DefaultAxesLineWidth',.98,...
    'DefaultTextInterpreter','none','DefaultAxesTickLabelInterpreter','none','DefaultLegendInterpreter','none');
a=axes('Parent',f,'Position',[.108 .13 .845 .72]);hold(a,'on');
L=plotSeries(a,x,Y,C,visible,false,[x(1) x(end)]);
labels={C.series(visible).name};
lg=legend(a,L,labels,'Location','northoutside','Box','off','NumColumns',min(numel(visible),6),'FontSize',10,'AutoUpdate','off');
a.Position=[.108 .13 .845 .72];lg.ItemTokenSize=[30 15];lg.TextColor=[0 0 0];
xlabel(a,C.xlabel);ylabel(a,C.ylabel);
if ~isempty(C.title)
    annotation(f,'textbox',[.04 .934 .92 .061],'String',C.title,'EdgeColor','none','Interpreter','none',...
        'FontName',C.font,'Color','k','FontWeight','bold','FontSize',13,'HorizontalAlignment','center');
end
lo=min(Y(:,visible),[],'all','omitnan');hi=max(Y(:,visible),[],'all','omitnan');
span=max([hi-lo abs(hi)*.001 1e-8]);top=.25;if ~isempty(C.zones),top=1.2;if numel(C.notes)>6,top=1.55;end;end
xlim(a,x([1 end]));ylim(a,[lo-.1*span hi+top*span]);
zones=C.zones;if numel(zones)==2,zones=reshape(zones,1,2);end
for k=1:size(zones,1)
    if size(zones,1)==1,pos=[.357 .578 .451 .225];else,pos=[.158+(k-1)*.407 .578 .334 .225];end
    xr=zones(k,:);sub=Y(x>=xr(1) & x<=xr(2),visible);
    if isempty(sub) || ~any(isfinite(sub),'all'),continue;end
    u=min(sub,[],'all','omitnan');v=max(sub,[],'all','omitnan');
    pad=max((v-u)*.14,.012*span);yr=[u-pad v+pad];
    b=axes('Parent',f,'Position',pos);hold(b,'on');plotSeries(b,x,Y,C,visible,true,xr);
    xlim(b,xr);ylim(b,yr);
    col=C.series(visible(min(k,numel(visible)))).color;
    rectangle(a,'Position',[xr(1) yr(1) diff(xr) diff(yr)],'EdgeColor',col,'LineStyle','--','LineWidth',1.12);
    xx=xlim(a);yy=ylim(a);ap=a.Position;
    for j=1:2
        px=[ap(1)+ap(3)*(xr(j)-xx(1))/diff(xx) pos(1)+(j-1)*pos(3)];
        py=[ap(2)+ap(4)*(yr(2)-yy(1))/diff(yy) pos(2)-.033];
        annotation(f,'line',px,py,'LineStyle','--','LineWidth',.78,'Color',col);
    end
    text(b,.035,.93,char(64+k),'Units','normalized','FontWeight','bold','FontSize',9,...
        'VerticalAlignment','top','BackgroundColor','w','Margin',.65);
end
noteText=gobjects(0);
for k=1:numel(C.notes)
    n=C.notes(k);i=n.i+1;j=n.j+1;
    if ~ismember(j,visible) || i>numel(x) || ~isfinite(Y(i,j)),continue;end
    col=C.series(j).color;xr=xlim(a);yr=ylim(a);
    tx=x(i)+n.dx/845*diff(xr);ty=Y(i,j)+n.dy/468*diff(yr);
    plot(a,[x(i) tx],[Y(i,j) ty],'Color',col,'LineWidth',1);
    scatter(a,x(i),Y(i,j),58,col,'filled','MarkerEdgeColor','w');
    noteText(end+1)=text(a,tx,ty,n.text,'HorizontalAlignment','center','Color','k','FontWeight','bold','FontSize',10,'BackgroundColor','w');
end
if ~isempty(noteText),uistack(noteText,'top');end
if ~isempty(output)
    [folder,~,ext]=fileparts(output);if ~isempty(folder) && ~isfolder(folder),mkdir(folder);end
    switch lower(ext)
        case '.fig',savefig(f,output);
        case '.pdf',exportgraphics(f,output,'ContentType','vector','BackgroundColor','white');
        case '.svg',print(f,output,'-dsvg','-vector');
        otherwise,exportgraphics(f,output,'Resolution',450,'BackgroundColor','white');
    end
end
end

function L=plotSeries(ax,x,Y,C,visible,detail,xr)
L=gobjects(1,numel(visible));
for k=1:numel(visible)
    j=visible(k);st=C.series(j);y=Y(:,j);
    L(k)=plot(ax,x,y,'Color',st.color,'LineStyle',st.ls,'LineWidth',C.width*(1-.22*detail));
    if ~strcmp(st.marker,'none') && C.marks>0
        label=lower(st.marker);code={'o','s','^','d','v','<','>','p','h','x','*','+'};
        if ~ismember(label,code),label='o';end
        pick=find(isfinite(y) & x>=xr(1) & x<=xr(2));
        gap=max(1,round(numel(pick)/C.marks));first=1+floor(gap*mod((j-1)*.381966,1));
        fc='w';if st.fill,fc=st.color;end
        if first<=numel(pick)
            set(L(k),'Marker',label,'MarkerIndices',pick(first:gap:end),'MarkerSize',C.size*(1-.25*detail),'MarkerFaceColor',fc);
        end
    end
end
set(ax,'Box','on','BoxStyle','full','TickDir','in','FontSize',11-2*detail,'LineWidth',.98,...
    'XColor','k','YColor','k','ZColor','k','Layer','top');
ax.Title.Color=[0 0 0];ax.XLabel.Color=[0 0 0];ax.YLabel.Color=[0 0 0];
if C.grid,grid(ax,'on');set(ax,'GridColor',[.86 .86 .86],'GridAlpha',.8);end
end
function D=demoMatrix()
D=[
@DATA@
];
end
