function out=plot_atlas(chart,scenario,palette,source,output,options)
% PLOT_ATLAS  离线科研绘图模板库的统一入口
%   plot_atlas                         打开选图窗口
%   T = plot_atlas('list');            返回全部 1041 个实例的目录表
%   f = plot_atlas('zoom_dual',2);     使用英文 ID 或图形编号
%   f = plot_atlas('I01',2,'balance',[],'myplot.fig');
%   f = plot_atlas('zoom_dual',1,'fusion','my.csv','zoom.pdf',...
%                  struct('zoom',[2.6 3.4],'zoom2',[6.6 7.6]));
%   f = plot_atlas('fig','tracking_board',1);  打开已生成的图窗
%   单个函数 atlas_*.m 也能独立运行，示例数据和辅助函数已内置。
root=fileparts(mfilename('fullpath'));
if nargin==0 || isempty(chart)
    out=atlas_browser();return
end
T=readtable(fullfile(root,'MATLAB_Index.csv'),'TextType','string','Encoding','UTF-8',...
    'VariableNamingRule','preserve');
if strcmpi(chart,'list'),out=T;return;end
openSaved=strcmpi(chart,'fig');
if openSaved
    assert(nargin>=2,'plot_atlas:MissingKey','请输入要打开的图形编号。');
    chart=scenario;scenario=1;
    if nargin>=3 && ~isempty(palette),scenario=palette;end
end
assert(ischar(chart) || (isstring(chart) && isscalar(chart)),'请输入英文 ID 或编号。');
if nargin<2 || isempty(scenario),scenario=1;end
if nargin<3 || isempty(palette),palette='auto';end
if nargin<4,source=[];end
if nargin<5,output='';end
if nargin<6 || isempty(options),options=struct();end
key=strtrim(string(chart));
rows=strcmpi(T.chart_id,key) | strcmpi(T.index,key);
assert(any(rows),'plot_atlas:UnknownChart','未找到图形 %s。请用 plot_atlas(''list'') 查阅目录。',key);
validateattributes(scenario,{'numeric'},{'scalar','finite','integer','positive'});
row=find(rows & T.scenario==scenario,1);
assert(~isempty(row),'plot_atlas:BadCase','图形 %s 有 1 至 %d 号实例。',key,nnz(rows));
name=char(T.chart_id(row));
assert(~isempty(regexp(name,'^[a-z][a-z0-9_]*$','once')),'图形 ID 格式异常。');
if openSaved
    saved=fullfile(root,'fig',sprintf('%s_%02d.fig',name,scenario));
    if isfile(saved)
        out=openfig(saved,'new','visible');
        return
    end
    % The Git checkout has all templates and CSVs. Recreate an editable
    % figure when the optional original FIG archive has not been installed.
    palette='auto';
    source=[];
    output='';
    options=struct();
end
folder=fullfile(root,'matlab');entry=['atlas_' name];file=fullfile(folder,[entry '.m']);
assert(isfile(file),'缺少绘图函数 %s。请先完整解压文件包。',file);
prior=path;guard=onCleanup(@()path(prior)); %#ok<NASGU>
addpath(folder,'-begin');
assert(strcmpi(which(entry),file),'存在同名文件，请在图册根目录调用 plot_atlas。');
if isstring(source) && isscalar(source) && strlength(source)==0,source=[];end
if isstring(output) && isscalar(output),output=char(output);end
out=feval(entry,scenario,palette,source,output,options);
end
