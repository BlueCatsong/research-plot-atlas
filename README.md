# Research Plot Atlas · 科研绘图图册

[English](README.en.md)　·　[看图选模板](docs/gallery/README.md)　·　[下载离线包](https://github.com/BlueCatsong/research-plot-atlas/releases/tag/v4.0.0)　·　[用论文数据绘图](docs/paper-plot.md)　·　[验证与复现](docs/validation.md)

**11 类图形 · 268 种模板 · 1,041 组示例 · MATLAB 和 Python 各 268 份独立脚本**

从一张示例图进入代码和输入表，再换成论文数据。每个实例都有 MATLAB 与 Python 两套实际渲染的预览。图号、案例编号和配色名在两种环境中通用。

| [A07　校准前后与净变化](docs/gallery/A.md#a07) | [D12　雷达轮廓与逐项读数](docs/gallery/D.md#d12) |
| :--- | :--- |
| [![两行条件逐项相连，右侧按有符号差值排列](Research_Plot_Atlas_v4/previews/python/dumbbell_04.png)](docs/gallery/A.md#a07) | [![三个方案的雷达图与逐项评分矩阵](Research_Plot_Atlas_v4/previews/python/radar_06.png)](docs/gallery/D.md#d12) |
| [**I01　多源信号与双窗放大**](docs/gallery/I.md#i01) | [**C06　原始观测、箱线与半密度**](docs/gallery/C.md#c06) |
| [![两处峰值的放大图和四路原始信号](Research_Plot_Atlas_v4/previews/python/zoom_dual_02.png)](docs/gallery/I.md#i01) | [![三组样本的散点、箱线与半密度](Research_Plot_Atlas_v4/previews/python/raincloud_03.png)](docs/gallery/C.md#c06) |

*点图进入对应模板，可查看每个实例的输入 CSV、源码和另一种语言的预览。页面中的所有数据均为合成演示。*

## 选择入口

| 我想做什么 | 从这里开始 |
| :--- | :--- |
| 在 GitHub 上看图选型 | 打开 [11 类可视化目录](docs/gallery/README.md)。优先看 [类别比较](docs/gallery/A.md)、[雷达与多变量](docs/gallery/D.md)、[多源折线](docs/gallery/I.md) 或 [复杂组合](docs/gallery/K.md) |
| 在电脑上交互选图 | 下载代码仓库后双击 `Research_Plot_Atlas_v4/打开图册.html`。可检索图号、对比实例、收藏、换色、标注峰值和框选两处放大窗 |
| 拿到全部可编辑 FIG 或单图 PDF | 从 [版本下载页](https://github.com/BlueCatsong/research-plot-atlas/releases/tag/v4.0.0) 选完整包 **583.3 MB** 或 MATLAB 专用包 **196.1 MB**。[包内差异与 SHA-256 校验](docs/releases.md) |
| 用论文数据出图 | 打开 `论文绘图助手.html` 生成请求，或在论文目录调用 [命令行和 Codex 助手](docs/paper-plot.md)。支持 CSV、TSV、Excel 和 MAT |
| 复用一组颜色或线型 | [一页色卡](Research_Plot_Atlas_v4/Research_Plot_Palettes_v4.pdf) · [HEX 与 RGB](Research_Plot_Atlas_v4/palette_RGB.csv) · [Python 样式](Research_Plot_Atlas_v4/atlas_style.py) · [MATLAB 样式](Research_Plot_Atlas_v4/atlas_style.m) |

## 运行第一张图

有仓库访问权的账号可从 **Code → Download ZIP** 下载并完整解压，或使用 Git。以下命令都从仓库根目录开始。

```shell
git clone https://github.com/BlueCatsong/research-plot-atlas.git
cd research-plot-atlas
```

### MATLAB

已在 MATLAB R2024a 验证。只运行 MATLAB 模板无需安装 Python。先把当前文件夹切到仓库根目录。

```matlab
addpath(fullfile(pwd, 'Research_Plot_Atlas_v4'))
f = plot_atlas('A07', 4, 'mineral');
g = plot_atlas('D12', 6, 'fusion');
plot_atlas
```

最后一行打开原生选图窗口。在代码仓库中，`plot_atlas('fig','D12',6)` 可直接重建可编辑图窗。完整包会优先打开预生成的 FIG。[MATLAB 详细用法](Research_Plot_Atlas_v4/MATLAB_README.md)

### Python

建议使用 Python 3.12 和独立虚拟环境。只画模板时安装图册的核心依赖即可。

```shell
python -m pip install -r Research_Plot_Atlas_v4/requirements.txt
python Research_Plot_Atlas_v4/run_chart.py --list 雷达
python Research_Plot_Atlas_v4/run_chart.py I01 --case 2 --palette balance -o outputs/response.pdf
python Research_Plot_Atlas_v4/run_chart.py I05 --case 4 --palette duo --ordered -o outputs/signals.svg
```

第一张图保存在 `outputs/response.pdf`，第二张展示 12 路信号。单个脚本也可取出独立运行。换 CSV 前先对照 [数据字典](Research_Plot_Atlas_v4/data_dictionary.json) 和 [比较图输入说明](Research_Plot_Atlas_v4/比较图输入说明.md)。

## 从示例切换到论文数据

```shell
python -m pip install -r requirements.txt
python -X utf8 paper-plot/scripts/paper_plot.py search 多源 --direct
python -X utf8 paper-plot/scripts/paper_plot.py show D12 --case 6
python -X utf8 paper-plot/scripts/paper_plot.py plan 论文绘图示例/图6.json --project 论文绘图示例
```

`plan` 展示字段映射和单位。`draw` 按论文图号另存版本，`check --live` 回读源文件与选列快照。已内置 **120 种直接映射**，另外 148 种需按研究条件定制。使用 [两份可复现示例](docs/paper-plot.md) 可以先试完整流程。

> 已启用 `$paper-plot` 后，可以在论文项目里说「用 data/实验结果.xlsx 的工况 A，比较参考信号和三个传感器。先检查表头、单位和采样时刻。用 I01 第 2 例画 Fig04，保留可编辑 FIG 和 182 mm 宽的 PDF，另存新版本。」

<details>
<summary>查看离线选图界面与同数据改图示例</summary>

![离线选图界面](Research_Plot_Atlas_v4/docs/home.png)

![对相同输入增加差值和可核对的逐项读数](docs/assets/comparisons.png)

</details>

## 研究与复现

- A05 表达均值的双侧 95% t 置信区间，C19 表达样本标准差。雷达图使用方向一致、基准明确的 0–1 评分。
- 图册提供 14 组参考配色、102 个色位和 12 路组合 `duo`。黑色标题与刻度、四边框是图册的默认样式。投稿请按目标期刊的实际要求核查字号、线宽和版面。
- [图册手册](Research_Plot_Atlas_v4/README.md) · [268 种图形总表](Research_Plot_Atlas_v4/Scientific_Plot_Catalog_v4.csv) · [1,041 例索引](Research_Plot_Atlas_v4/Scientific_Plot_Examples_v4.csv) · [设计参考与开源项目](Research_Plot_Atlas_v4/设计参考与开源项目.md)
- [测试与版本差异](docs/validation.md) · [开发与贡献](CONTRIBUTING.md) · [变更记录](CHANGELOG.md) · [数据与使用权限](docs/data-and-rights.md)

本仓库为私有研究工具。请将实验原表、论文和绘图结果保存在独立论文项目中，避免提交含有真实数据的快照和脚本。
