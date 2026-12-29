# [![Research Plot Atlas · 科研绘图图册。封面为 I33 第 5 例的八组共振曲线](docs/assets/atlas-cover.png)](docs/gallery/README.md)

<p align="center">
  <a href="README.en.md">English</a> ·
  <a href="docs/gallery/README.md"><strong>图廊</strong></a> ·
  <a href="docs/releases.md">下载</a> ·
  <a href="docs/prompts.md">Skill 选图</a> ·
  <a href="docs/validation.md">复现</a>
</p>

**11 类图形，268 种模板，1,041 组示例。** 选一张图，打开对应的 MATLAB 或 Python 脚本，换上自己的数据。两种语言共用图号、实例编号、输入表和配色名，脚本都能独立运行。

**点图名选模板，点图片放大，点 CSV 查数据。** 示例均使用[合成数据](docs/data-and-rights.md#数据来源)。[限非商业使用，发表图表须署名](LICENSE)。

想让助手帮你选图？在 Codex 打开本仓库，试试 `$plot-atlas 比较四路载荷，放大两处峰值，先给我看预览。` [更多提示词](docs/prompts.md)

| [A21 · 七个阶段的排名变化](docs/gallery/A.md#a21) | [D12 · 雷达轮廓与八项评分](docs/gallery/D.md#d12) |
| :---: | :---: |
| [![七种控制方法的名次轨迹，首尾两列标出成功率](Research_Plot_Atlas_v4/previews/python/rank_bump_03.png)](Research_Plot_Atlas_v4/previews/python/rank_bump_03.png) | [![三个方案的雷达轮廓与同向评分矩阵，方框圈出各指标最高值](Research_Plot_Atlas_v4/previews/python/radar_06.png)](Research_Plot_Atlas_v4/previews/python/radar_06.png) |
| 最后一阶段，TD3 超过 PPO，升至第 3 名。<br>[MATLAB](Research_Plot_Atlas_v4/matlab/atlas_rank_bump.m) · [Python](Research_Plot_Atlas_v4/python/atlas_rank_bump.py) · [CSV 03](Research_Plot_Atlas_v4/data/rank_bump/03.csv) | 精度评分差距最大，从 0.32 到 0.94。<br>[MATLAB](Research_Plot_Atlas_v4/matlab/atlas_radar.m) · [Python](Research_Plot_Atlas_v4/python/atlas_radar.py) · [CSV 06](Research_Plot_Atlas_v4/data/radar/06.csv) |

| [I01 · 四路载荷与双窗放大](docs/gallery/I.md#i01) | [I05 · 十二路曲线与错位标记](docs/gallery/I.md#i05) |
| :---: | :---: |
| [![四条载荷曲线，主图上方分别放大两个峰值区间](Research_Plot_Atlas_v4/previews/matlab/zoom_dual_02.png)](Research_Plot_Atlas_v4/previews/matlab/zoom_dual_02.png) | [![用颜色、线型和错开的点标记区分十二路振动信号](Research_Plot_Atlas_v4/previews/python/multi_style_04.png)](Research_Plot_Atlas_v4/previews/python/multi_style_04.png) |
| S04 的两个峰分别为 84.7 N 和 69.2 N。<br>[MATLAB](Research_Plot_Atlas_v4/matlab/atlas_zoom_dual.m) · [Python](Research_Plot_Atlas_v4/python/atlas_zoom_dual.py) · [CSV 02](Research_Plot_Atlas_v4/data/zoom_dual/02.csv) | 十二路信号共用时间轴，点标记交错排列。<br>[MATLAB](Research_Plot_Atlas_v4/matlab/atlas_multi_style.m) · [Python](Research_Plot_Atlas_v4/python/atlas_multi_style.py) · [CSV 04](Research_Plot_Atlas_v4/data/multi_style/04.csv) |

封面根据 [I33 第 5 例](docs/gallery/I.md#i33) 的 [8 组频谱](Research_Plot_Atlas_v4/data/frequency_fan/05.csv) 重新排版。转速从 600 升至 1,860 rpm 时，峰值频率从 91.7 移至 180.0 Hz。

## 从哪里开始

| 你想做什么 | 推荐入口 |
| :--- | :--- |
| 说一句话，让助手推荐或出图 | [提示词与推荐示例](docs/prompts.md) · [仓库内 Skill](.agents/skills/plot-atlas/SKILL.md) · [在独立论文中启用](docs/paper-plot.md#在-codex-中调用) |
| 在 GitHub 直接选图 | [分类图廊](docs/gallery/README.md) · [类别比较](docs/gallery/A.md) · [雷达与多变量](docs/gallery/D.md) · [局部放大](docs/gallery/I.md) · [组合诊断](docs/gallery/K.md) |
| 调线型、标峰值、框选放大区 | 下载并解压仓库，双击图册目录中的 `打开图册.html`。保留旁边的 `previews` 文件夹 |
| 直接编辑现成的 MATLAB 图窗 | [下载完整包 583.3 MB 或 MATLAB 专用包 196.1 MB](https://github.com/BlueCatsong/research-plot-atlas/releases/tag/v4.0.0) · [内容区别和校验方法](docs/releases.md) |
| 用 CSV、TSV、Excel 或 MAT 文件 | 双击 `论文绘图助手.html`，输入图意，浏览候选图并复制请求。按 [论文绘图指南](docs/paper-plot.md) 在论文目录里出图 |

离线图册位于 `Research_Plot_Atlas_v4` 目录，论文绘图助手位于仓库根目录。网页需解压后在本地打开。

## 同一份数据，画两种图

[同一张表](Research_Plot_Atlas_v4/data/contour_surface/02.csv) 记录了 1,365 个位置 `(X, Y)` 的响应值 `Z`。左图用 MATLAB 展示曲面的起伏。右图用 Python 标出最大采样值的位置 **(−0.96, −0.54) mm**，沿两个方向画出穿过峰顶的剖面。

| [H07 · 三维曲面与底面投影](docs/gallery/H.md#h07) | [K07 · 峰值位置与正交剖面](docs/gallery/K.md#k07) |
| :---: | :---: |
| [![带等高线的三维响应曲面与底面投影，显示隆起、凹陷和峰顶](Research_Plot_Atlas_v4/previews/matlab/contour_surface_02.png)](Research_Plot_Atlas_v4/previews/matlab/contour_surface_02.png) | [![左侧标出最大采样点，右侧沿两个坐标方向截取剖面](Research_Plot_Atlas_v4/previews/python/map_slices_02.png)](Research_Plot_Atlas_v4/previews/python/map_slices_02.png) |
| [MATLAB](Research_Plot_Atlas_v4/matlab/atlas_contour_surface.m) · [Python](Research_Plot_Atlas_v4/python/atlas_contour_surface.py) · [CSV 02](Research_Plot_Atlas_v4/data/contour_surface/02.csv) | [MATLAB](Research_Plot_Atlas_v4/matlab/atlas_map_slices.m) · [Python](Research_Plot_Atlas_v4/python/atlas_map_slices.py) · [CSV 02](Research_Plot_Atlas_v4/data/map_slices/02.csv) |

点击 **Code → Download ZIP** 下载并解压仓库，或运行下面的 Git 命令。出图时从仓库根目录开始。

```shell
git clone https://github.com/BlueCatsong/research-plot-atlas.git
cd research-plot-atlas
```

### MATLAB

在 MATLAB 中把当前文件夹切到仓库根目录。下面的命令重绘左图，打开可编辑图窗并另存 FIG。已在 MATLAB R2024a 验证。

```matlab
root = fullfile(pwd, 'Research_Plot_Atlas_v4');
addpath(root)
data = fullfile(root, 'data', 'contour_surface', '02.csv');
f = plot_atlas('H07', 2, 'tide', data, 'outputs/surface.fig');
```

运行 `plot_atlas` 打开选图窗口，或用 `plot_atlas('D12',6)` 查看雷达图。单独使用 MATLAB 模板无需安装 Python。[MATLAB 操作手册](Research_Plot_Atlas_v4/MATLAB_README.md)

### Python

建议在 Python 3.12 虚拟环境中安装核心依赖。用同一份 CSV 重绘右图，输出到 `outputs/sections.pdf`。

```shell
python -m pip install -r Research_Plot_Atlas_v4/requirements.txt
python Research_Plot_Atlas_v4/run_chart.py K07 --case 2 --palette mist --data Research_Plot_Atlas_v4/data/contour_surface/02.csv -o outputs/sections.pdf
```

<details>
<summary>检索雷达模板、绘制双窗放大图和十二路信号</summary>

```shell
python Research_Plot_Atlas_v4/run_chart.py --list 雷达
python Research_Plot_Atlas_v4/run_chart.py I01 --case 2 --palette fusion -o outputs/response.pdf
python Research_Plot_Atlas_v4/run_chart.py I05 --case 4 --palette duo -o outputs/signals.svg
```

</details>

<details>
<summary>下载和校验包含可编辑图窗的离线包</summary>

[完整包](https://github.com/BlueCatsong/research-plot-atlas/releases/tag/v4.0.0) 包含原尺寸 PNG、1,041 份可编辑 FIG、1,041 份单图 PDF、51 页速查和单文件图册。MATLAB 专用包包含函数和可编辑图窗。仅下载代码仓库也能从脚本重建图窗。

任选一个包，按 [校验清单](docs/SHA256SUMS.txt) 核对后解压到新的空目录。在仓库根目录运行下面的命令，把文件名换成实际下载路径。

```shell
python tools/verify_download.py --deep Research_Plot_Template_Library_v4.0.0.zip
```

</details>

## 比较读数、分布和模型表现

看调整效果时，A07 把前后读数和差值排在同一行。比较四组延迟时，C06 保留了每个观测值，便于判断分布是否有多个峰。关注误报时，E20 单独放大了 ROC 曲线最左侧的一段。

| [A07 · 调整前后的净变化](docs/gallery/A.md#a07)　[CSV 04](Research_Plot_Atlas_v4/data/dumbbell/04.csv) | [G06 · 加权连接与节点强度](docs/gallery/G.md#g06)　[CSV 02](Research_Plot_Atlas_v4/data/chord/02.csv) |
| :---: | :---: |
| [![八个模型的前后读数与按百分点排列的增减条](Research_Plot_Atlas_v4/previews/matlab/dumbbell_04.png)](Research_Plot_Atlas_v4/previews/matlab/dumbbell_04.png) | [![九个节点的弦图与按连接权重之和排序的横条](Research_Plot_Atlas_v4/previews/matlab/chord_02.png)](Research_Plot_Atlas_v4/previews/matlab/chord_02.png) |

| [C06 · 雨云图与原始观测](docs/gallery/C.md#c06)　[CSV 03](Research_Plot_Atlas_v4/data/raincloud/03.csv) | [J25 · 分箱均值与中位数](docs/gallery/J.md#j25)　[CSV 03](Research_Plot_Atlas_v4/data/gradient_boxes/03.csv) |
| :---: | :---: |
| [![雨云图并排显示四组延迟样本、箱线和估计密度](Research_Plot_Atlas_v4/previews/python/raincloud_03.png)](Research_Plot_Atlas_v4/previews/python/raincloud_03.png) | [![十二组渐变箱线图以内线表示中位数，加号表示均值](Research_Plot_Atlas_v4/previews/python/gradient_boxes_03.png)](Research_Plot_Atlas_v4/previews/python/gradient_boxes_03.png) |

| [E20 · 放大 ROC 曲线的低误报区](docs/gallery/E.md#e20)　[CSV 01](Research_Plot_Atlas_v4/data/roc_zoom/01.csv) | [K06 · 联合分布与边缘直方图](docs/gallery/K.md#k06)　[CSV 03](Research_Plot_Atlas_v4/data/joint_cloud/03.csv) |
| :---: | :---: |
| [![三条 ROC 曲线与低误报区域的局部放大图](Research_Plot_Atlas_v4/previews/python/roc_zoom_01.png)](Research_Plot_Atlas_v4/previews/python/roc_zoom_01.png) | [![三组散点、协方差椭圆与两个方向上的直方图](Research_Plot_Atlas_v4/previews/python/joint_cloud_03.png)](Research_Plot_Atlas_v4/previews/python/joint_cloud_03.png) |

<details>
<summary><strong>再看 6 张</strong>　雷达差值、同心环热图、运动轨迹、瀑布频谱与异常剖面</summary>

| [D29 · 两组雷达与逐项差值](docs/gallery/D.md#d29)　[CSV 06](Research_Plot_Atlas_v4/data/radar_delta/06.csv) | [D32 · 同心环热图与逐项对照](docs/gallery/D.md#d32)　[CSV 06](Research_Plot_Atlas_v4/data/ring_heatmap/06.csv) |
| :---: | :---: |
| [![对齐两个条件的轮廓与八项评分差值](Research_Plot_Atlas_v4/previews/python/radar_delta_06.png)](Research_Plot_Atlas_v4/previews/python/radar_delta_06.png) | [![五个方案的同心色环与右侧逐项评分折线](Research_Plot_Atlas_v4/previews/python/ring_heatmap_06.png)](Research_Plot_Atlas_v4/previews/python/ring_heatmap_06.png) |

| [B22 · 用颜色编码的运动轨迹](docs/gallery/B.md#b22)　[CSV 02](Research_Plot_Atlas_v4/data/lissajous/02.csv) | [K17 · 轨迹、速度与加速度](docs/gallery/K.md#k17)　[CSV 02](Research_Plot_Atlas_v4/data/motion_board/02.csv) |
| :---: | :---: |
| [![颜色随采样时刻递进的双周李萨如轨迹](Research_Plot_Atlas_v4/previews/python/lissajous_02.png)](Research_Plot_Atlas_v4/previews/python/lissajous_02.png) | [![运动轨迹和同步的速度与加速度曲线](Research_Plot_Atlas_v4/previews/matlab/motion_board_02.png)](Research_Plot_Atlas_v4/previews/matlab/motion_board_02.png) |

| [F13 · 八种工况下的瀑布频谱](docs/gallery/F.md#f13)　[CSV 02](Research_Plot_Atlas_v4/data/waterfall_spectrum/02.csv) | [K24 · 异常时段与深度剖面](docs/gallery/K.md#k24)　[CSV 04](Research_Plot_Atlas_v4/data/profile_events/04.csv) |
| :---: | :---: |
| [![八条三维频谱沿工况轴排列，展示主峰位置变化](Research_Plot_Atlas_v4/previews/matlab/waterfall_spectrum_02.png)](Research_Plot_Atlas_v4/previews/matlab/waterfall_spectrum_02.png) | [![上方异常时序与下方深度场共用时间轴，标出阈值轮廓](Research_Plot_Atlas_v4/previews/matlab/profile_events_04.png)](Research_Plot_Atlas_v4/previews/matlab/profile_events_04.png) |

B22 和 K17 使用同一份轨迹数据。前者以颜色表示时间，后者把运动路径、速度和加速度放在一起。

</details>

## 让助手选图和绘图

[下载含 Skill 的主分支](https://github.com/BlueCatsong/research-plot-atlas/archive/refs/heads/main.zip)，解压后在 Codex 中打开整个仓库，新建对话。支持自动匹配的客户端可以根据研究问题选择模板，也可用 `$plot-atlas` 点名调用。下面这条请求不需要准备数据。

```text
$plot-atlas 比较八个模型校准前后的识别率。我要同时看清原值和增加了几个百分点。
先给我看两个候选实例，解释各自的取舍，不出图。
```

若表格有两行，每列对应一个模型，首选 [A07](docs/gallery/A.md#a07) 可逐行对照原值和净变化。若更关心名次，改看 [A15](docs/gallery/A.md#a15)。如果每行是一位受试者，前后测各占一列，请先确认配对关系，再看 [J10](docs/gallery/J.md#j10)。

### 在自己的论文目录里使用

把仓库放在固定位置，在仓库根目录运行一次。随后在 Codex 打开**论文目录**并新建对话。已安装旧版 `$paper-plot` 也可并存。

```shell
python -m pip install -r requirements.txt
python tools/install_paper_plot.py --name plot-atlas
```

```text
$plot-atlas 用 data/实验结果.xlsx 的工况 A 画 Fig04。时间单位 ms，参考载荷和三个传感器均为 kN。
先检查采样是否同步，保留整段曲线，放大 33–49 ms 和 101–119 ms。选好模板后用 MATLAB 绘制，
保留可编辑 FIG、600 dpi PNG 和宽 182 mm 的 PDF，回读原表复核，另存新版本。
```

[复制更多提示词](docs/prompts.md) · [无须安装的调用方式](docs/paper-plot.md#在-codex-中调用) · [试跑不含模板编号的示例](论文绘图示例/按图意选图.json)

### 在命令行复现

先看 [数据字典](Research_Plot_Atlas_v4/data_dictionary.json) 和 [比较图输入说明](Research_Plot_Atlas_v4/比较图输入说明.md)。助手支持 **120 种模板直接映射**，其余 148 种需要根据研究设计调整。请在独立的论文目录中保存原表、出图结果和含数据的脚本。

```shell
python -X utf8 paper-plot/scripts/paper_plot.py recommend "四路载荷，保留总览并放大两处峰值"
python -X utf8 paper-plot/scripts/paper_plot.py plan 论文绘图示例/按图意选图.json --project 论文绘图示例
python -X utf8 paper-plot/scripts/paper_plot.py draw 论文绘图示例/按图意选图.json --project 论文绘图示例
```

`plan` 先列出选中的字段和单位。确认后，`draw` 按论文图号保存新版本，`check --live` 回读原表并核对输出。可以先试 [校准前后对比](论文绘图示例/图6.json) 和 [多指标雷达图](论文绘图示例/图7.json)。

上例使用合成数据，自动选择 [I01 第 2 例](docs/gallery/I.md#i01)。首次输出在 `论文绘图示例/figures/Fig08/v001/`，含独立脚本、图件和可复制的 `CREDIT.txt`。

<details>
<summary>查看离线选图、生成绘图请求和同数据改图对照</summary>

[![离线选图窗口，按编号、标签或配色筛选](Research_Plot_Atlas_v4/docs/home.png)](Research_Plot_Atlas_v4/docs/home.png)

[![输入校准前后的比较需求，助手推荐哑铃、斜率和镜像图](docs/assets/recommendations.png)](docs/assets/recommendations.png)

[![同一份数据的两种版式，右侧增加净变化量和逐项读数](docs/assets/comparisons.png)](docs/assets/comparisons.png)

</details>

### 统计口径与版面

- **误差棒**　A05 是均值的双侧 95% t 置信区间，C19 是样本标准差。雷达图各列须先统一到越高越好的 0–1 评分。
- **配色**　14 组参考色卡共 102 个色位。十二路折线可以选 `duo`，再用线型和点形区分。[一页色卡](Research_Plot_Atlas_v4/Research_Plot_Palettes_v4.pdf) · [HEX 和 RGB](Research_Plot_Atlas_v4/palette_RGB.csv) · [MATLAB 样式](Research_Plot_Atlas_v4/atlas_style.m) · [Python 样式](Research_Plot_Atlas_v4/atlas_style.py)
- **投稿**　默认使用黑色标题、刻度与四边框。请在最终栏宽下核对字体、线宽和标注，并查阅目标期刊的最新图件要求。

<details>
<summary>复现仓库测试</summary>

安装根目录的依赖后运行。最后一行在临时目录里验证三份合成示例，包括一次按图意自动选图。若命令行能启动 MATLAB，可在最后一行末尾加上 `--engine both` 检验两种语言。

```shell
python -X utf8 -m unittest discover -s tests -v
python -X utf8 tests/render_atlas.py --mode quick
python -X utf8 tests/paper_demo.py
```

</details>

[图册手册](Research_Plot_Atlas_v4/README.md) · [图形总表](Research_Plot_Atlas_v4/Scientific_Plot_Catalog_v4.csv) · [实例索引](Research_Plot_Atlas_v4/Scientific_Plot_Examples_v4.csv) · [测试记录](docs/validation.md) · [开发与贡献](CONTRIBUTING.md) · [变更记录](CHANGELOG.md)

## 开源项目与代码致谢

感谢以下项目的作者、维护者和示例贡献者。公开的代码和文档让读者可以从一张图追溯到具体的计算方法和绘制步骤。

**直接使用的开源代码**　Python 模板使用 [NumPy](https://numpy.org/)、[SciPy](https://scipy.org/) 和 [Matplotlib](https://matplotlib.org/) 完成数值计算、统计分析与绘图。[openpyxl](https://openpyxl.readthedocs.io/) 和 [h5py](https://www.h5py.org/) 用于读取 Excel 与 MATLAB v7.3 数据，[Pillow](https://pillow.readthedocs.io/) 和 [pypdf](https://pypdf.readthedocs.io/) 用于图像校验与 PDF 定宽。重新计算嵌入时可选用 [scikit-learn](https://scikit-learn.org/) 和 [UMAP](https://github.com/lmcinnes/umap)。脚本生成和浏览器测试分别使用 [Black](https://github.com/psf/black) 与 [Playwright](https://github.com/microsoft/playwright-python)。

**图形设计与示例**　[RainCloudPlots](https://github.com/RainCloudPlots/RainCloudPlots) 启发了把观测点和分布放在一起的做法。[spider_plot](https://github.com/NewGuy012/spider_plot) 和 [ComplexHeatmap](https://github.com/jokergoo/ComplexHeatmap) 为 D12 的雷达轮廓与读数矩阵提供了参考。[ggbump](https://github.com/davidsjoberg/ggbump) 帮助我们设计 A21 的排名轨迹。也感谢 [Matplotlib Gallery](https://matplotlib.org/stable/gallery/)、[Seaborn](https://seaborn.pydata.org/examples/)、[Python Graph Gallery](https://python-graph-gallery.com/all-charts/) 和 [R Graph Gallery](https://r-graph-gallery.com/web-extended-dumbbell-plot-ggplot2.html) 对绘图方法的讲解。

<details>
<summary>按用途查看资料索引中的 33 个 GitHub 项目</summary>

| 用途 | 项目与代码 |
| :--- | :--- |
| 科学绘图与导出 | [Scientific Visualization](https://github.com/rougier/scientific-visualization-book) · [SciencePlots](https://github.com/garrettj403/SciencePlots) · [gramm](https://github.com/piermorel/gramm) · [MATLAB Scientific Figures](https://github.com/Kkkakania/matlab-scientific-figures) · [export_fig](https://github.com/altmany/export_fig) · [patchwork](https://github.com/thomasp85/patchwork) |
| 分布与不确定性 | [RainCloudPlots](https://github.com/RainCloudPlots/RainCloudPlots) · [Violinplot-Matlab](https://github.com/bastibe/Violinplot-Matlab) · [notBoxPlot](https://github.com/raacampbell/notBoxPlot) · [shadedErrorBar](https://github.com/raacampbell/shadedErrorBar) · [statannotations](https://github.com/trevismd/statannotations) · [ggdist](https://github.com/mjskay/ggdist) · [forestplot](https://github.com/LSYS/forestplot) · [DABEST](https://github.com/ACCLAB/DABEST-python) |
| 类别比较与排序 | [ggalt](https://github.com/hrbrmstr/ggalt) · [waterfall](https://github.com/chrispaulca/waterfall) · [slopegraph](https://github.com/leeper/slopegraph) · [ggbump](https://github.com/davidsjoberg/ggbump) · [likert](https://github.com/jbryer/likert) |
| 雷达图与矩阵 | [MATLAB Special Heatmap](https://github.com/slandarer/MATLAB-special-heatmap) · [spider_plot](https://github.com/NewGuy012/spider_plot) · [ComplexHeatmap](https://github.com/jokergoo/ComplexHeatmap) · [ggradar](https://github.com/ricardo-bion/ggradar) · [corrplot](https://github.com/taiyun/corrplot) · [GGally](https://github.com/ggobi/ggally) |
| 流向、弦图与网络 | [MATLAB Sankey Plot](https://github.com/slandarer/MATLAB-sankey-plot) · [MATLAB Chord Diagram](https://github.com/slandarer/MATLAB-chord-diagram) · [circlize](https://github.com/jokergoo/circlize) · [NetworkX](https://github.com/networkx/networkx) |
| 建模、解释与交互 | [UMAP](https://github.com/lmcinnes/umap) · [SHAP](https://github.com/shap/shap) · [python-control](https://github.com/python-control/python-control) · [Plotly.py](https://github.com/plotly/plotly.py) |

</details>

[设计参考与图号对照](Research_Plot_Atlas_v4/设计参考与开源项目.md) · [参考文档及校验值](Research_Plot_Atlas_v4/设计参考索引.csv) · [完整资料索引](Research_Plot_Atlas_v4/sources.csv)

## 作者权益、署名与利益声明

**© 2026 [BlueCatsong](https://github.com/BlueCatsong) · 非商业使用 · 发表图表须署名**

本人 BlueCatsong 是 Research Plot Atlas 的作者和维护者，对本项目中由本人享有权利的原创成果保留署名权及相应经济权益。

- **允许范围**　可为非商业科研、教学与个人学习使用和修改本项目，并在这些场景中发表或展示制作的图表。
- **署名要求**　请在图注、致谢或参考文献中至少选择一处注明作者、项目名和仓库链接。多张图可统一致谢。使用者保留对自身数据、论文和研究成果的权利。
- **使用限制**　禁止商用。未经本人明确许可，不得另行分发本项目代码或修改版代码。署名不构成商用或代码分发授权。
- **第三方关系**　第三方代码和资料按各自许可使用。致谢仅说明依赖与参考来源，不代表相关作者、机构或厂商赞助、合作或背书。

可直接使用以下署名文字。

```text
本研究的部分图表使用 BlueCatsong 的 Research Plot Atlas 绘制。
https://github.com/BlueCatsong/research-plot-atlas
```

[完整使用条款](LICENSE) · [引用信息](CITATION.cff) · [数据与第三方权利](docs/data-and-rights.md)
