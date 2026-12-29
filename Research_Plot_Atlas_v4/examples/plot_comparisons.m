function out=plot_comparisons(out)
% PLOT_COMPARISONS  用随图册提供的合成试验表演示比较图和雷达图。
% 在图册目录中执行 addpath('examples'); plot_comparisons
% 支持指定尚不存在的新文件夹，如 plot_comparisons(fullfile(tempdir,'demo_paper'))
root=fileparts(fileparts(mfilename('fullpath')));
prior=path;restore=onCleanup(@()path(prior)); %#ok<NASGU>
addpath(root,'-begin');
if nargin<1 || isempty(out)
    out=fullfile(pwd,['comparison_DEMO_' char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'))]);
end
assert(~isfolder(out)&&~isfile(out),'请换一个尚不存在的文件夹。');
mkdir(out);
src=@(relative)fullfile(root,'data',relative);
% A07 两行按条件排列。列名是同一批方法，示例测量量为准确率百分数。
o=struct('visible','off','groups',{{'Before','After'}});
make('A07',4,'mineral',src('dumbbell/04.csv'),o);
% D12 对照、方案甲、方案乙依次三行。每个指标均为已同向化的 0–1 评分。
o=struct('visible','off','names',{{'Baseline','Model A','Model B'}});
make('D12',6,'fusion',src('radar/06.csv'),o);
% A09 示例数据为百分数，目标值 85 仅用于演示。
o=struct('visible','off','reference',85);
make('A09',4,'balance',src('diverging_bar/04.csv'),o);
fprintf('DEMO  %s\n',out);
    function make(id,num,pal,data,opts)
        file=fullfile(out,['DEMO_' id]);
        f=plot_atlas(id,num,pal,data,[file '.pdf'],opts);
        closeGuard=onCleanup(@()close(f)); %#ok<NASGU>
        f.Visible='on';
        savefig(f,[file '.fig']);
    end
end
