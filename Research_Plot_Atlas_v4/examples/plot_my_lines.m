function f=plot_my_lines(csvFile,outDir)
% PLOT_MY_LINES   修改本例第一段即可使用自己的 CSV，输出可编辑 FIG 和图片。
% 在本文件所在目录运行 plot_my_lines，或输入 plot_my_lines('自己的文件.csv')。
% 首行为简短列名，第一列为递增的数值，后面是同单位的同步信号。不要放空列。
% 此例读取完整的有限值。缺测信号可用 I10 或折线工作台。
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1 || isempty(csvFile)
    csvFile=fullfile(root,'data','zoom_dual','02.csv');
end
if nargin<2 || isempty(outDir)
    outDir=tempname;   % 自动选择新目录，避免覆盖。可传入自己的目录名。
end
xLabel='Time (s)'; yLabel='Load (N)'; % 换数据后请改成真实单位
pal='balance';   % 12 路可选 'duo'
opts=struct('width',1.65,'size',6,'marks',10,'fill',false,'ordered',false);
% 清空则用信号前后两段的默认相对范围。可改为 [2.6 3.4] 等实际坐标。
opts.zoom=[];opts.zoom2=[];
opts.styles={'-','--','-.',':'};
opts.markers={'o','s','^','d','v','<','>','p','h','x','*','+'};

prior=path;guard=onCleanup(@()path(prior)); %#ok<NASGU>
addpath(root,'-begin');
assert(isfile(csvFile),'未找到指定文件。');
assert(~isfile(outDir),'输出路径须为目录。');
if ~isfolder(outDir),mkdir(outDir);end
files=fullfile(outDir,{'response.fig','response.pdf','response.png'});
assert(~any(isfile(files)),'该目录已有同名结果。请使用新目录。');
D=readmatrix(csvFile,'NumHeaderLines',1,'Delimiter',',');
assert(size(D,1)>=2 && size(D,2)>=2 && size(D,2)<=13 && all(isfinite(D),'all') && all(diff(D(:,1))>0),...
    '请提供递增的首列和 1 至 12 路有效数值。');
if size(D,2)>9 && strcmp(pal,'balance'),pal='duo';end
% 密集数据用双窗。稀疏数据无法容纳两个局部范围时保留全部数据点。
t=D(:,1);
windows={opts.zoom,opts.zoom2};ratio=[.245 .395;.66 .801];key='I01';
for j=1:2
    range0=windows{j};if isempty(range0),range0=t(1)+(t(end)-t(1))*ratio(j,:);end
    if nnz(t>=range0(1) & t<=range0(2))<2,key='I05';end
end
f=plot_atlas(key,2,pal,csvFile,'',opts);
aa=findall(f,'Type','axes');[~,k]=max(arrayfun(@(a)prod(a.Position(3:4)),aa));
xlabel(aa(k),xLabel,'Color','k');ylabel(aa(k),yLabel,'Color','k');drawnow;
savefig(f,files{1},'compact');
exportgraphics(f,files{2},'ContentType','vector','BackgroundColor','white');
exportgraphics(f,files{3},'Resolution',450,'BackgroundColor','white');
fprintf('图号 %s，结果目录 %s\n',key,char(outDir));
end
