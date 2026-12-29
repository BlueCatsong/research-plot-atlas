function result = atlas_smoke(mode)
% ATLAS_SMOKE  Render six examples, one per template ('types'), or all ('full').
% From the repository root: addpath('tests'); atlas_smoke('quick')
if nargin < 1, mode='quick'; end
mode = validatestring(mode, {'quick','types','full'});
root = fileparts(fileparts(mfilename('fullpath')));
atlas = fullfile(root,'Research_Plot_Atlas_v4');
oldPath = path;
guard = onCleanup(@()path(oldPath)); %#ok<NASGU>
addpath(atlas, fullfile(atlas,'matlab'), '-begin');
assert(strcmpi(which('plot_atlas'),fullfile(atlas,'plot_atlas.m')), 'Unexpected plot_atlas path');
T = plot_atlas('list');
assert(height(T) == 1041 && numel(unique(T.chart_id)) == 268);
assert(numel(unique(T.category)) == 11);
smoke = ["A07:4","D12:6","I01:2","I05:4","C06:1","K23:1"];
selected = ismember(T.index + ":" + string(T.scenario),smoke);
assert(nnz(selected) == numel(smoke));
switch mode
    case 'quick'
        todo = find(selected);
    case 'types'
        todo = find(T.scenario == 1);
    case 'full'
        todo = (1:height(T))';
end
started = tic;
failed = strings(0,1);
for j=1:numel(todo)
    i = todo(j);
    key = T.index(i) + "/" + string(T.scenario(i));
    try
        source = [];
        if selected(i), source = char(fullfile(atlas,T.data(i))); end
        inspectOne(T.index(i),T.scenario(i),source);
    catch err
        failed(end+1) = key; %#ok<AGROW>
        fprintf(2,'FAIL %s  %s\n',key,getReport(err,'basic','hyperlinks','off'));
    end
    if mod(j,50)==0 || j==numel(todo)
        fprintf('%d/%d checked, %d failed, %.1f s\n',j,numel(todo),numel(failed),toc(started));
    end
end
% Exercise the editable figure route without the optional archive.
inspectEditable();
result = struct('attempted',numel(todo),'failed',failed,'seconds',toc(started));
assert(isempty(failed),'Failed cases: %s',strjoin(failed,', '));
fprintf('PASS  MATLAB  %d/%d  + FIG round trip\n',numel(todo),numel(todo));
end

function inspectOne(id,n,source)
f = plot_atlas(id,n,'auto',source,'',struct('visible','off'));
guard = onCleanup(@()close(f)); %#ok<NASGU>
drawnow;
assert(isgraphics(f,'figure') && ~isempty(f.Children),'Empty figure');
axesList = findall(f,'Type','axes');
polarList = findall(f,'Type','polaraxes');
assert(~isempty(axesList) || ~isempty(polarList),'Missing axes');
for a = reshape(axesList,1,[])
    if strcmp(a.Visible,'on')
        assert(all(a.XColor==0) && all(a.YColor==0),'Axis color changed');
        assert(strcmp(a.Box,'on'),'Missing frame');
    end
end
end

function inspectEditable()
file = [tempname '.fig'];
f = plot_atlas('fig','D12',6);
guard = onCleanup(@()close(f)); %#ok<NASGU>
savefig(f,file);
removeTest = onCleanup(@()delete(file)); %#ok<NASGU>
g = openfig(file,'new','invisible');
cleanup = onCleanup(@()close(g)); %#ok<NASGU>
assert(numel(findall(g,'Type','axes'))>=2,'Expected radar and score panels');
end
