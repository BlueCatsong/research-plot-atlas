function rgb=atlas_style(ax,lines,palette,options)
% ATLAS_STYLE  给已经绘好的二维直角坐标图加黑框，按需为指定曲线换色。
%   atlas_style(gca)                          % 只统一白底、文字、刻度与四边框
%   L=plot(t,Y); atlas_style(gca,L,'duo')     % 仅更改传入的折线，按句柄顺序取色
%   atlas_style(gca,L,'tide',struct('ordered',true,'marks',7,'fill',true))
%   atlas_style(gca,L,'fusion',struct('keepStyle',true)) % 保留原有点型和线型
% 在设置标题、轴名和图例后调用。当场修改 ax 与 lines 的显示属性，不保存文件。
% 参考线、拟合线、放大窗等请按需要单独处理。第二个参数留空时只设坐标样式。
% 图形库中的独立示例已包含统一风格，直接运行即可。
if nargin<2,lines=[];end
if nargin<3 || isempty(palette),palette='duo';end
if nargin<4,options=struct();end
assert(isscalar(ax) && isgraphics(ax,'axes') && isequal(ax.View,[0 90]),'请传入一个二维直角坐标轴。');
o.width=1.65;o.size=6.3;o.marks=10;o.fill=false;o.ordered=false;o.keepStyle=false;o.font='';
o.styles={'-','--','-.',':','-','--',':','-.','-','--','-.',':'};
o.markers={'o','s','^','d','v','<','>','p','h','x','*','+'};
names=fieldnames(options);
for k=1:numel(names)
    assert(isfield(o,names{k}),'未知选项 %s。',names{k});
    o.(names{k})=options.(names{k});
end
validateattributes(o.width,{'numeric'},{'scalar','positive','finite'});
validateattributes(o.size,{'numeric'},{'scalar','positive','finite'});
validateattributes(o.marks,{'numeric'},{'scalar','integer','nonnegative','finite'});
assert(iscellstr(o.styles) && ~isempty(o.styles) && all(ismember(o.styles,{'-','--','-.',':'})),'请检查线型。');
assert(iscellstr(o.markers) && ~isempty(o.markers) && all(ismember(o.markers,{'o','s','^','d','v','<','>','p','h','x','*','+','.','none'})),'请检查点型。');
for k=1:numel(lines)
    assert(isgraphics(lines(k),'line') && isequal(ancestor(lines(k),'axes'),ax),'只可传入这个坐标轴的 plot 折线句柄。');
end
rgb=zeros(0,3);
if ~isempty(lines)
    order='lines';if o.ordered,order='raw';end
    colors=atlas_palette(palette,order);
    rgb=colors(1+mod(0:numel(lines)-1,size(colors,1)),:);
end
% 明确设置双纵轴两侧的颜色。不会切换 yyaxis 的活动侧。
black=[0 0 0];
set(ax,'Visible','on','Color','w','Box','on','BoxStyle','full','Layer','top','LineWidth',.95,...
       'TickDir','in','XColor',black,'YColor',black,'ZColor',black);
ax.Title.Color=black;ax.XLabel.Color=black;ax.YLabel.Color=black;
if isprop(ax,'Subtitle'),ax.Subtitle.Color=black;end
for side=reshape(ax.YAxis,1,[])
    side.Color=black;side.Label.Color=black;
end
if ~isempty(o.font),ax.FontName=o.font;end
if isprop(ax,'Legend') && ~isempty(ax.Legend) && isgraphics(ax.Legend)
    ax.Legend.TextColor=black;ax.Legend.Title.Color=black;
end
for j=1:numel(lines)
    L=lines(j);L.Color=rgb(j,:);
    if o.keepStyle,continue;end
    L.LineWidth=o.width;
    L.LineStyle=o.styles{mod(j-1,numel(o.styles))+1};
    L.Marker='none';
    if o.marks==0,continue;end
    valid=find(isfinite(L.YData));if isempty(valid),continue;end
    step=max(1,round(numel(valid)/o.marks));
    first=min(numel(valid),1+floor(step*mod((j-1)*.381966,1)));
    L.Marker=o.markers{mod(j-1,numel(o.markers))+1};
    L.MarkerIndices=valid(first:step:end);L.MarkerSize=o.size;
    L.MarkerEdgeColor=rgb(j,:);L.MarkerFaceColor=[1 1 1];
    if o.fill,L.MarkerFaceColor=rgb(j,:);end
end
end
