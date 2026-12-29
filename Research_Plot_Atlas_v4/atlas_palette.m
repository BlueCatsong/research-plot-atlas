function [rgb,hex,info] = atlas_palette(key,order)
% ATLAS_PALETTE  从参考色卡取得 0–1 RGB 和十六进制色号
%   T = atlas_palette()                列出 14 组参考色卡及 1 组 12 路组合
%   [C,H] = atlas_palette('balance')   按截图原序返回 N×3 RGB、N×1 HEX
%   C = atlas_palette('duo','lines')   按折线顺序返回 12 路颜色
%   colormap(gca,atlas_palette('tide'))
% 使用时请将 palettes.csv 与此函数放在同一文件夹。不会修改全局配色。
root=fileparts(mfilename('fullpath'));
P=readtable(fullfile(root,'palettes.csv'),'TextType','string','Encoding','UTF-8','VariableNamingRule','preserve');
if nargin==0 || isempty(key)
    rgb=P;hex=strings(0,1);info=P;return
end
if nargin<2 || isempty(order),order='raw';end
idx=find(strcmpi(P.id,key),1);
assert(~isempty(idx),'atlas_palette:MissingKey','色卡名称无效。用 atlas_palette() 查阅目录。');
info=P(idx,:);n=info.count;
hex=reshape(string(info{1,6:5+n}),[],1);
if strcmpi(order,'lines')
    perm=sscanf(info.series_order,'%d');hex=hex(perm);
else
    assert(strcmpi(order,'raw'),'atlas_palette:BadOrder','顺序只能为 raw 或 lines。');
end
rgb=zeros(n,3);
for i=1:n
    rgb(i,:)=sscanf(char(extractAfter(hex(i),1)),'%2x%2x%2x',[1 3])/255;
end
end
