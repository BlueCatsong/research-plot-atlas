# 科研绘图图册 04

**11 类 · 268 种图形 · 1041 个合成数据实例 · MATLAB 与 Python 各 268 个独立绘图文件**

## 先选图，再换数据

| 想做什么 | 从这里开始 |
| --- | --- |
| 在电脑上快速浏览全部图形 | 双击 [打开图册.html](打开图册.html)，保留同目录的 `previews` 文件夹 |
| 随身携带一个文件 | 从[完整包](../docs/releases.md)单独复制 `Research_Plot_Atlas_v4.html`，约 265 MB，自带两种语言源码、WebP 预览、CSV、FIG 和 PDF |
| 在 MATLAB 中选图或直接改图 | 阅读 [MATLAB 操作说明](MATLAB_README.md)，将当前文件夹切换到本目录，运行 `plot_atlas` |
| 快速查看代表图 | [完整包中的 51 页图形速查](../docs/releases.md) 的第一页可跳转分类，第 2 页是色卡 |
| 选择颜色 | [一页色卡](Research_Plot_Palettes_v4.pdf) · [逐个色位 HEX 与 RGB](palette_RGB.csv) · [整组及折线顺序](palettes.csv) |
| 已经有自己的数据 | 试运行 [MATLAB 入门示例](examples/plot_my_lines.m) 或 [Python 入门示例](examples/plot_my_lines.py)，也可先用折线工作台导入 |
| 看测试明细 | [验证报告](验证报告.md) · [逐例结果](validation_cases.csv) · [机器可读摘要](validation_summary.json) |

[返回项目主页](../README.md) · [按类别看图](../docs/gallery/README.md) · [论文数据绘图](../docs/paper-plot.md)

仓库版包含全部代码、数据和压缩预览。下文截图来自完整包，下载按钮略有不同。表格里的 `matlab_figure`、`python_pdf` 是完整包中的相对路径，仓库版通过代码生成相应文件。

![离线选图库](docs/home.png)

全部图形按用途编在同一目录，每种有 3 或 6 个不同的数据场景。网页可按图形或按实例浏览，按 `/` 搜索图名、英文 ID、图号、色号或用途。图形详情中可切换 MATLAB 与 Python，点大图放大，按左右键换图。收藏保存在当前浏览器，移动文件或更换浏览器可能需要重新收藏。

| 要表达的内容 | 建议搜索的图号 |
| --- | --- |
| 先看全程，再比较两个局部范围 | I01 双窗局部放大、I03 总览与分段放大、I19 对数尾部放大 |
| 多源信号、密集轨迹、峰值与越限 | I05 的实例 4 有 12 路信号，另有 I02 峰值、I08 越限、I20 交叉点、I31 渐变峰群 |
| 重复测量的波动和均值不确定性 | I16 误差棒、I17 置信带、J27 标准差与不确定性对照 |
| 分布与配对差 | C06 雨云图、C20 显著性箱线图、J01 配对自助法、J28 配对变化与差值区间 |
| 预测模型和诊断 | D25 密度回归、E20 局部 ROC、K01 跟踪误差、K21 四模型回归 |
| 场分布、事件与剖面 | K23 双工况场与差值剖面、K24 事件分区与纵深剖面 |

按标签统计，类别对比有 165 例，雷达对比有 30 例，局部放大有 66 例。一个实例可以有多个标签。

## 选择比较图

| 比较问题 | 模板 | 输入结构 |
| --- | --- | --- |
| 前后变化和每项净差 | A07 哑铃、A15 斜率、A13 镜像 | 两行条件，每列一种方法 |
| 重复试验的差异 | A06 棒棒糖、A10 点区间、A18 极差 | 每列一种方法，行内是各组观测 |
| 多工况比较 | A02 分组柱、A16 点区间 | 第一列工况编号，其余为各方法 |
| 排名、胜率、相对基线 | A21、A24、A25 | 每行阶段或任务，每列方法 |
| 指标轮廓与真实差异 | D12 读数、D27 分面、D29 差值、D31 目标 | 各列同向 0–1 评分，按行标出方法或条件 |
| 重复测量的指标分布 | D28 四分位雷达 | 行为重复测量，列为同向 0–1 评分 |

[比较图输入说明](比较图输入说明.md) · [设计参考与开源项目](设计参考与开源项目.md)

## 在折线工作台里改图

![双窗放大、标注和配色](docs/edited.png)

1. 在“折线工作台”中选一个场景或导入 UTF-8 CSV。首列为严格递增的数值，其后为 1 至 12 路同单位信号。首行可写列名。空白、NA、NaN 或 null 视为缺测点。每路至少有一个有效值。支持逗号、分号和制表符分隔，每次最多 50,000 行、25 MiB。
2. 在“每路样式”调整显示、名称、颜色、线型、标记和实心填充。在侧栏设线宽、点大小、标记数、标题和轴名。可点“标出每路峰值”，也可单击曲线加标注，拖动文字调整位置。
3. 点击“框选 A”后在主图横向拖选，再用“框选 B”设置另一处。可在侧栏输入精确边界。每窗至少覆盖两个采样时刻且有有效数据。
4. “保存工程”会把当前数据、样式、放大窗和标注保存为本地 JSON。刷新页面或切换实例之前请先保存，之后用“打开工程”恢复。
5. 可导出 SVG、4000 × 2600 PNG、CSV 及内置数据的 MATLAB / Python 代码。SVG 和 PNG 保留当前版面。两种语言重绘时，字体、标记细节和留白可能不同。

工作台可载入 34 种模板的 171 组原始信号，用于重画多源折线。希望保留统计分析、变换、频谱或复杂面板时，请在图形库的“代码与下载”中取原图对应的独立代码。在图形库更改色卡、顺序和字体后，下载的代码会采用当前设置。原有预览、FIG 与 PDF 保留实例原配色。

本地导入的数据在页面内处理。保存工程、CSV 和工作台脚本时会写入这些数据。分享前请先检查内容。

## 配色和坐标样式

![离线配色库](docs/palette.png)

7 张参考图中的色值按印刷的 HEX 与 RGB 核对，共 14 组、102 个色位。重复色号保留在各自色卡，去重后有 95 个 HEX。8 位色号末尾的 FF 表示不透明。图 05 的 05d 与 05c 合成一组 `duo`，提供 12 路不同色号。

- 离散折线默认交错取色，点标记也错开显示。选择“截图原序”可恢复各排顺序。通道数超过色卡长度时颜色循环，建议直接选 `duo`。极浅色更适合填充。
- 热图、密度和有序渐变图按色卡锚点插值。置信带、背景区域会混白或设透明度。辅助线与数据文字可使用黑色、灰色、白色或系列色。
- 标题、轴名、刻度文字与刻度线统一为黑色，白底、内向刻度、四周全框。局部窗、双纵轴和色条也统一处理。极坐标保留圆周并加外框，三维图使用立体框，结构图保留黑框。
- 快速取色或给已有二维图换样式可用根目录的 `atlas_palette.m`、`atlas_style.m` 和 [atlas_style.py](atlas_style.py)。处理指定折线时请按图例顺序传句柄。

## 在 Python 中复现

建议在本目录使用 Python 3.12，先装绘图依赖。以下示例分别查找图形、输出双窗 PDF、输出十二路 SVG、读取 CSV 并输出三种格式。

```text
python -m pip install -r requirements.txt
python run_chart.py --list 放大
python run_chart.py I01 --case 2 --palette balance -o myplots/response.pdf
python run_chart.py I05 --case 4 --palette duo --ordered -o myplots/signals.svg
python examples/plot_my_lines.py --data data/zoom_dual/02.csv --out new_plots
```

也可以直接运行某个独立脚本。将 `python/atlas_zoom_dual.py` 复制到自己的目录即可调用以下代码。

```python
from atlas_zoom_dual import render, save

f = render(2, "fusion", zoom=[2.6, 3.4], zoom2=[6.6, 7.6],
           markers="os^D", styles=["-", "--", "-.", ":"],
           marks=8, size=5.5, width=1.8, fill=False)
f.axes[0].set(xlabel="Time (s)", ylabel="Load (N)")
save(f, "myplots/detail.pdf")
```

要改用外部数据，在 `render` 中加入 `source="my.csv"`。也可用 `--data my.csv`。常规脚本的 CSV 要求一行表头、其余行是数值，保留所选实例的列顺序与含义。推荐在输出路径使用新文件名。普通绘图脚本可能覆盖同名结果。

已有曲线可在图册根目录这样设置样式。将 `atlas_style.py` 复制到其他目录时也带上 `palettes.csv`。

```python
import numpy as np
import matplotlib.pyplot as plt
from atlas_style import atlas_palette, atlas_style

data = np.loadtxt("data/multi_style/04.csv", delimiter=",", skiprows=1)
fig, ax = plt.subplots(figsize=(9, 5))
lines = ax.plot(data[:, 0], data[:, 1:])
ax.set(xlabel="Time (s)", ylabel="Velocity (m/s)", title="Twelve channels")
atlas_style(ax, lines, "duo", marks=9, fill=True)
ax.legend(lines, [f"S{i:02d}" for i in range(1, 13)], ncol=4, frameon=False)
plt.show()
```

只传 `atlas_style(ax)` 统一坐标外观。加 `keep_style=True` 可在给选中曲线换色时保留线型和点型。若有图例，请在套色后生成。用 `atlas_palette("tide", "raw")` 获取原序 HEX 列表。

## 文件和数据约定

- [图形总表](Scientific_Plot_Catalog_v4.csv) 每种一行。[实例表](Scientific_Plot_Examples_v4.csv) 每例一行，含配色、数据结构、路径、调用方式和演示种子。[数据字典](data_dictionary.json) 按英文 ID 收纳每例的列名、轴名、单位与说明。
- `data/<ID>/NN.csv` 是双语输入，`fig/<ID>_NN.fig` 是 MATLAB 图窗，`pdf/<ID>_NN.pdf` 是 Python 单页图。预览分别在 `previews/matlab`、`previews/python`。独立脚本内含示例数据，修改同名 CSV 后需主动指定该文件。
- 每个图型内的实例数据不同。相关图型可以共用输入以方便比较，1041 份 CSV 中有 987 份内容互异。全部都是合成数据，不能作为实验结果引用。
- 统计标题和注释随示例设计设定。绘图前核实独立或配对关系、单位、阈值、分组、删失定义和区间含义。自助抽样与随机抖动在两种语言之间允许不同。t-SNE 与 UMAP 使用预先计算的末两列，如需从特征重新计算，另装 `requirements-embeddings.txt`，运行 `python embeddings.py data/umap/01.csv my_umap.csv`。

## 出图与投稿

本库保留 88.9 mm 和 182 mm 等示例输出宽度。建议优先导出矢量 PDF，在最终尺寸检查字号和字体嵌入。黑色坐标和四边框是本图册的统一样式。IEEE 和 Nature 最新图件指南本轮未能直接核实，请按拟投期刊复核。详见 [设计参考与开源项目](设计参考与开源项目.md)。

完整包随附的 1041 份单图 PDF 的文字字体已检查嵌入，部分密度、矩阵和图像层以栅格呈现。若包含高密度栅格层，建议从源码按所需终稿分辨率重新导出。不要用缩略图投稿。屏幕预览和导出尺寸有别，单栏下请重点核对标注、字号与线宽，多面板可优先考虑双栏。

```text
python -m pip install -r requirements-print.txt
python run_chart.py I01 --case 2 -o myplots/zoom_dual_02.pdf
python paper_size.py myplots/zoom_dual_02.pdf myplots/panel.pdf --mm 182
python paper_size.py matlab_vector.pdf myplots/panel_matlab.pdf --mm 182 --pad-mm 3
```

工具整体等比缩放单页 PDF，目标宽度包含可选的留白，已存在的目标文件不会覆盖。它保留源文件已有的嵌入字体，无法补嵌缺失字体。MATLAB 定宽打印的字体差异和输出示例见 [MATLAB 说明](MATLAB_README.md)。

[资料索引](sources.csv) 包含绘图库文档、公开项目和出版方指引。模板用公开绘图接口编写，色卡来自提供的 7 张参考图。使用网页内的外部链接需要联网。
