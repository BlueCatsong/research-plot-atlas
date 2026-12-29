# MATLAB 科研绘图图册

[比较图输入说明](比较图输入说明.md) · [设计参考与开源项目](设计参考与开源项目.md)

本库用同一套编号组织 11 类、268 种图形和 1041 个合成实例。每种图提供一个可单独运行的绘图函数，每个实例附有预览 PNG 和数值 CSV。完整包还提供预生成的 FIG。实测环境为 Windows 上的 MATLAB R2024a。

## 第一次使用

将压缩包完整解压，在 MATLAB 的“当前文件夹”里打开含 `plot_atlas.m` 的目录。输入下面的第一行即可打开选图窗口。

```matlab
plot_atlas
T = plot_atlas('list');
f = plot_atlas('I01',2,'balance');
```

![MATLAB 选图窗口](docs/nativeGUI.png)

- 左边可搜图号、中文名称、用途、英文 ID。输入后按回车，右边选择实例、配色和字体。
- 点击色块复制 HEX。勾选“截图原序”会依照色卡顺序给离散系列分配颜色。默认交错用色，以便分辨相邻曲线。
- “运行模板”按当前参数绘制。“打开可编辑 FIG”优先打开已保存的实例。代码仓库没有预存 FIG 时，会用原配色重新生成可编辑图窗。界面中的 PNG 和已保存的 FIG 保留原来的示例配色。
- “替换为我的 CSV”要求文件结构与所选模板匹配。原始示例路径和格式说明在预览下方。更换变量后，请同步改轴名、量纲、分组名和阈值。
- 离线选图可查 [完整包的 51 页图形速查](../docs/releases.md)、[一页配色卡](Research_Plot_Palettes_v4.pdf) 或 [1041 行 MATLAB 目录](MATLAB_Index.csv)。

## 比较与雷达

先运行 [比较图示例](examples/plot_comparisons.m)，核对输入与导出。A07 需要两行条件，D12 每行一种方法，A09 需要明确目标值。数字均为演示用途。

```matlab
addpath('examples')
out = plot_comparisons;
f = plot_atlas('A07',4,'mineral');
g = plot_atlas('D12',6,'fusion');
```

## 换自己的折线数据

可直接打开 [examples/plot_my_lines.m](examples/plot_my_lines.m) 运行。它使用 [含表头的四路示例](data/zoom_dual/02.csv)，自动创建新的结果目录，输出 FIG、PDF 和 450 dpi PNG。要使用自己的数据，在根目录下输入以下命令。

```matlab
addpath('examples')
f = plot_my_lines('my.csv','my_results');
```

首列为严格递增的数值横坐标，之后为 1 至 12 路同单位的同步信号。列名请用简短文本，避免包含逗号。这个入门示例要求每个观测有值。默认窗口内的采样点不足时，自动改画 I05 多路折线。修改源码开头的 `xLabel` 和 `yLabel` 可以更新单位。含缺测值时请看 I10。

| 常用图号 | 推荐用途 | 可直接打开的函数 |
| --- | --- | --- |
| I01 | 双窗对比峰形与回稳过程 | [zoom_dual](matlab/atlas_zoom_dual.m) |
| I02 | 逐路峰位与峰值 | [multipeak](matlab/atlas_multipeak.m) |
| I05 | 实例 4 含 12 路不同线型与标记的信号 | [multi_style](matlab/atlas_multi_style.m) |
| I08 | 越限区间和阈值 | [threshold_window](matlab/atlas_threshold_window.m) |
| I17 | 三组重复测量与均值置信带 | [multi_ci](matlab/atlas_multi_ci.m) |
| I31 | 有序渐变折线与色条 | [gradient_profiles](matlab/atlas_gradient_profiles.m) |
| C06 | 雨云图，保留分布与单个观测 | [raincloud](matlab/atlas_raincloud.m) |
| J01 | 配对变化与自助法区间 | [paired_boot](matlab/atlas_paired_boot.m) |
| K01 | 全程、局部、误差和分布 | [tracking_board](matlab/atlas_tracking_board.m) |
| K21 | 四模型密度回归对照 | [calibration_grid](matlab/atlas_calibration_grid.m) |
| K23 | 两工况场、差值和剖面 | [field_comparison](matlab/atlas_field_comparison.m) |

## 在脚本中调用

```matlab
f = plot_atlas('I05',4,'duo');
f = plot_atlas('fig','tracking_board',1);
opts = struct('width',1.8,'marks',8,'size',6,'fill',false);
opts.font = 'Times New Roman';
opts.styles = {'-','--','-.',':'};
opts.markers = {'o','s','^','d'};
opts.zoom = [2.6 3.4];
opts.zoom2 = [6.6 7.6];
f = plot_atlas('I01',2,'fusion','data/zoom_dual/02.csv','plots/load.fig',opts);
```

函数参数依次为图号或英文 ID、从 1 起的实例序号、色卡名、数据、输出路径、选项。数据传 `[]` 使用内置演示，传矩阵使用演示列名，传 CSV 采用文件表头。请为自己的输出指定新文件名，普通绘图函数会写入指定路径。

| 参数 | 用法 |
| --- | --- |
| `width`、`size`、`marks` | 线宽、点大小、每路目标标记数。实际间距取整并交错。0 可关闭常规折线标记 |
| `styles`、`markers`、`fill` | 线型列表、点型列表、是否填实。由图型固定的辅助线和统计标记保留语义 |
| `zoom`、`zoom2` | I01、I03 可设两窗。输入 `[xmin xmax]` 自动取纵向范围，或输入 `[xmin xmax ymin ymax]`。每窗要含至少两个采样点 |
| `font`、`fontsize`、`grid` | 字体、轴刻度基础字号、辅助网格。用中文时可选本机已安装的 `Microsoft YaHei` |
| `ordered` | `true` 使离散系列按截图原序取色。连续色带仍按顺序锚点插值 |
| `figsize`、`dpi`、`visible` | 窗口宽高，单位为像素。栅格导出默认 450 dpi。批处理可传 `'off'` |

各图的主体在对应 `matlab/atlas_*.m` 内，辅助函数和全部演示数据在同一文件。复制单个函数时保留原文件名，可在其所在目录运行，例如 `atlas_zoom_dual(2,'balance')`。独立函数不需要图册数据文件，也不要求安装 Python。

## 套用到已有图形

保留根目录内 `atlas_style.m`、`atlas_palette.m` 和 `palettes.csv` 的相对位置。以下示例可直接运行。

```matlab
D = readmatrix('data/multi_style/04.csv','NumHeaderLines',1);
figure('Color','w')
ax = axes;
L = plot(ax,D(:,1),D(:,2:end));
xlabel(ax,'Time (s)')
ylabel(ax,'Velocity (m/s)')
title(ax,'Twelve channels')
atlas_style(ax,L,'duo',struct('marks',9,'fill',true));
legend(ax,compose("S%02d",1:12),'NumColumns',4,'Location','northoutside','Box','off')
```

- `atlas_style(ax)` 为当前二维直角坐标轴统一白底、黑色标题与刻度、四边框。它在当前图窗内生效，不自动保存。
- `atlas_style(ax,L,'balance',struct('keepStyle',true))` 只给指定曲线改色，并保留线宽、线型与标记。请只传要处理的曲线，拟合线和参考线可不传。
- `[C,H] = atlas_palette('tide','raw')` 返回 0–1 RGB 和 HEX。`atlas_palette('duo','lines')` 返回 12 路折线配色。所有原始色位见 [palette_RGB.csv](palette_RGB.csv)。

## 输出与适用范围

```matlab
f = plot_atlas('I01',2,'balance',[],'plots/compare.pdf');
atlas_print(f,'plots/compare_182.pdf',182);
atlas_print(f,'plots/compare_89.png',88.9,450);
atlas_print(f,'plots/line_182.tif',182,650);
```

第 1 行使用 `exportgraphics` 生成矢量 PDF。第 2 至 4 行按毫米设定纸面宽度，在临时副本中调整版面并拒绝覆盖同名文件。图形复杂时优先选双栏。单栏导出会缩放字体、线宽和图例，请按实际刊印大小核对。

本机 MATLAB 定宽打印的 PDF 使用了未嵌入的 Times 或 Helvetica。需要嵌入字体时优先使用第 1 行，在版面软件中设宽，或按下方命令对导出的单页矢量 PDF 加 3 毫米留白并定宽。此步骤可选，仅它依赖 Python 和 pypdf。最终文件请核对字体和纸面宽度。

```text
python -m pip install -r requirements-print.txt
python paper_size.py plots/compare.pdf plots/compare_embedded.pdf --mm 182 --pad-mm 3
```

- 所有示例是合成数据。统计区间、单位、阈值和显著性仅用于演示。J15 的 Event 中 1 表示事件，0 表示删失。I17 的 24 列重复观测按 3 组、每组 8 次组织。
- t-SNE 与 UMAP 绘图读取 CSV 末两列的二维嵌入。更换六维特征后请同时更新坐标。可选工具 `embeddings.py` 使用 `requirements-embeddings.txt` 中的依赖，例如 `python embeddings.py data/umap/01.csv umap_result.csv`。字段请沿用示例表头。
- 标题、坐标与四边框保持黑色。IEEE 和 Nature 最新图件指南本轮未能核实，请按拟投期刊确认图宽、字号、格式及色彩要求。
