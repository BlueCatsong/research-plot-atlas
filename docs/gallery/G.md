# G · 组成、流程与网络

**Composition and networks**　12 种图形 · 36 个实例

[全部类别](README.md) · [数据映射](../paper-plot.md) · [项目首页](../../README.md)

说明份额、来源去向与节点关系。 下方展示 Python 实绘示例。点缩略图查看原尺寸，点 MATLAB 预览核对另一种实现。所有数据为合成演示。直接映射仍需确认列名、单位与统计假设。

[G01](#g01) · [G02](#g02) · [G03](#g03) · [G04](#g04) · [G05](#g05) · [G06](#g06) · [G07](#g07) · [G08](#g08) · [G09](#g09) · [G10](#g10) · [G11](#g11) · [G12](#g12)

<a name="g01"></a>

### G01　饼图与绝对量对照

Pie and quantity comparison · `pie` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/pie_01.png" alt="G01 · 饼图与绝对量对照 · 较均衡构成" width="460">](../../Research_Plot_Atlas_v4/previews/python/pie_01.png) | 将份额映射到扇区，按绝对量排序核对<br><br>**实例 01**　较均衡构成<br>一行非负数值，程序计算占比。两级旭日图将每两个相邻子项合并为一个父项。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_pie.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_pie.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/pie_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/pie/01.csv) · [02](../../Research_Plot_Atlas_v4/data/pie/02.csv) · [03](../../Research_Plot_Atlas_v4/data/pie/03.csv) |

<a name="g02"></a>

### G02　环形图与组成排名

Donut and ranked shares · `donut` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/donut_01.png" alt="G02 · 环形图与组成排名 · 较均衡构成" width="460">](../../Research_Plot_Atlas_v4/previews/python/donut_01.png) | 总量、各分量占比与按大小排序的读数<br><br>**实例 01**　较均衡构成<br>一行非负数值，程序计算占比。两级旭日图将每两个相邻子项合并为一个父项。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_donut.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_donut.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/donut_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/donut/01.csv) · [02](../../Research_Plot_Atlas_v4/data/donut/02.csv) · [03](../../Research_Plot_Atlas_v4/data/donut/03.csv) |

<a name="g03"></a>

### G03　矩形树图

Treemap-like partition · `treemap` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/treemap_01.png" alt="G03 · 矩形树图 · 较均衡构成" width="460">](../../Research_Plot_Atlas_v4/previews/python/treemap_01.png) | 层级构成；固定分组示例<br><br>**实例 01**　较均衡构成<br>一行非负数值，程序计算占比。两级旭日图将每两个相邻子项合并为一个父项。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_treemap.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_treemap.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/treemap_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/treemap/01.csv) · [02](../../Research_Plot_Atlas_v4/data/treemap/02.csv) · [03](../../Research_Plot_Atlas_v4/data/treemap/03.csv) |

<a name="g04"></a>

### G04　华夫格图

Waffle chart · `waffle` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/waffle_01.png" alt="G04 · 华夫格图 · 较均衡构成" width="460">](../../Research_Plot_Atlas_v4/previews/python/waffle_01.png) | 百分比网格<br><br>**实例 01**　较均衡构成<br>一行非负数值，程序计算占比。两级旭日图将每两个相邻子项合并为一个父项。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_waffle.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_waffle.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/waffle_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/waffle/01.csv) · [02](../../Research_Plot_Atlas_v4/data/waffle/02.csv) · [03](../../Research_Plot_Atlas_v4/data/waffle/03.csv) |

<a name="g05"></a>

### G05　桑基图

Sankey diagram · `sankey` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/sankey_01.png" alt="G05 · 桑基图 · 交叉流动" width="460">](../../Research_Plot_Atlas_v4/previews/python/sankey_01.png) | 守恒流量与流程分配<br><br>**实例 01**　交叉流动<br>前三列给出路径节点编号，最后一列为非负路径总量。两阶段桑基图将路径按前两列汇总。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_sankey.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_sankey.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/sankey_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/sankey/01.csv) · [02](../../Research_Plot_Atlas_v4/data/sankey/02.csv) · [03](../../Research_Plot_Atlas_v4/data/sankey/03.csv) |

<a name="g06"></a>

### G06　弦图与连接权重

Chord view and weighted degree · `chord` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/chord_02.png" alt="G06 · 弦图与连接权重 · 9 个有序节点" width="460">](../../Research_Plot_Atlas_v4/previews/python/chord_02.png) | 对称非负连接的弦图与节点强度排名<br><br>**实例 02**　9 个有序节点<br>输入对称邻接矩阵，对角元为 0。正权重映射为连接宽度。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_chord.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_chord.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/chord_02.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/chord/01.csv) · [02](../../Research_Plot_Atlas_v4/data/chord/02.csv) · [03](../../Research_Plot_Atlas_v4/data/chord/03.csv) |

<a name="g07"></a>

### G07　节点网络与邻接热图

Node-link and adjacency matrix · `network` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/network_03.png" alt="G07 · 节点网络与邻接热图 · 11 个有序节点" width="460">](../../Research_Plot_Atlas_v4/previews/python/network_03.png) | 对照节点连接与邻接权重矩阵<br><br>**实例 03**　11 个有序节点<br>输入对称邻接矩阵，对角元为 0。正权重映射为连接宽度。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_network.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_network.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/network_03.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/network/01.csv) · [02](../../Research_Plot_Atlas_v4/data/network/02.csv) · [03](../../Research_Plot_Atlas_v4/data/network/03.csv) |

<a name="g08"></a>

### G08　树状聚类图

Dendrogram · `dendrogram` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/dendrogram_01.png" alt="G08 · 树状聚类图 · 弱分群" width="460">](../../Research_Plot_Atlas_v4/previews/python/dendrogram_01.png) | 层次聚类结构<br><br>**实例 01**　弱分群<br>十二个样本各有四项特征，使用欧氏距离和平均链接聚类。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_dendrogram.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_dendrogram.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/dendrogram_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/dendrogram/01.csv) · [02](../../Research_Plot_Atlas_v4/data/dendrogram/02.csv) · [03](../../Research_Plot_Atlas_v4/data/dendrogram/03.csv) |

<a name="g09"></a>

### G09　集合交集图

UpSet-style plot · `upset` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/upset_01.png" alt="G09 · 集合交集图 · 单集合为主" width="460">](../../Research_Plot_Atlas_v4/previews/python/upset_01.png) | 多条件集合交集计数<br><br>**实例 01**　单集合为主<br>前三列为所属集合的 0/1 标记，末列是互斥区域的观测数。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_upset.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_upset.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/upset_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/upset/01.csv) · [02](../../Research_Plot_Atlas_v4/data/upset/02.csv) · [03](../../Research_Plot_Atlas_v4/data/upset/03.csv) |

<a name="g10"></a>

### G10　多阶段流带图

Multi-stage alluvial chart · `alluvial` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/alluvial_01.png" alt="G10 · 多阶段流带图 · 交叉流动" width="460">](../../Research_Plot_Atlas_v4/previews/python/alluvial_01.png) | 按路径计数展示不同阶段间的流向<br><br>**实例 01**　交叉流动<br>前三列给出路径节点编号，最后一列为非负路径总量。两阶段桑基图将路径按前两列汇总。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_alluvial.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_alluvial.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/alluvial_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/alluvial/01.csv) · [02](../../Research_Plot_Atlas_v4/data/alluvial/02.csv) · [03](../../Research_Plot_Atlas_v4/data/alluvial/03.csv) |

<a name="g11"></a>

### G11　两级旭日图

Two-level sunburst · `sunburst` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/sunburst_01.png" alt="G11 · 两级旭日图 · 较均衡构成" width="460">](../../Research_Plot_Atlas_v4/previews/python/sunburst_01.png) | 以内外环的共同角度范围编码父子占比<br><br>**实例 01**　较均衡构成<br>一行非负数值，程序计算占比。两级旭日图将每两个相邻子项合并为一个父项。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_sunburst.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_sunburst.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/sunburst_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/sunburst/01.csv) · [02](../../Research_Plot_Atlas_v4/data/sunburst/02.csv) · [03](../../Research_Plot_Atlas_v4/data/sunburst/03.csv) |

<a name="g12"></a>

### G12　弧线图与节点负载

Arc diagram with node strength · `arc_links` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/arc_links_02.png" alt="G12 · 弧线图与节点负载 · 9 个有序节点" width="460">](../../Research_Plot_Atlas_v4/previews/python/arc_links_02.png) | 节点按原序排列，逐点对齐连接权重之和<br><br>**实例 02**　9 个有序节点<br>输入对称邻接矩阵，对角元为 0。正权重映射为连接宽度。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_arc_links.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_arc_links.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/arc_links_02.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/arc_links/01.csv) · [02](../../Research_Plot_Atlas_v4/data/arc_links/02.csv) · [03](../../Research_Plot_Atlas_v4/data/arc_links/03.csv) |

[回到选图目录](README.md)
