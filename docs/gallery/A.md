# A · 类别比较与排名

**Comparisons and ranking**　25 种图形 · 150 个实例

[全部类别](README.md) · [数据映射](../paper-plot.md) · [项目首页](../../README.md)

按组比较表现、展示变化或解释排名。 下方展示 Python 实绘示例。点缩略图查看原尺寸，点 MATLAB 预览核对另一种实现。所有数据为合成演示。直接映射仍需确认列名、单位与统计假设。

[A01](#a01) · [A02](#a02) · [A03](#a03) · [A04](#a04) · [A05](#a05) · [A06](#a06) · [A07](#a07) · [A08](#a08) · [A09](#a09) · [A10](#a10) · [A11](#a11) · [A12](#a12) · [A13](#a13) · [A14](#a14) · [A15](#a15) · [A16](#a16) · [A17](#a17) · [A18](#a18) · [A19](#a19) · [A20](#a20) · [A21](#a21) · [A22](#a22) · [A23](#a23) · [A24](#a24) · [A25](#a25)

<a name="a01"></a>

### A01　均值柱与试验点

Means and individual observations · `bar` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/bar_04.png" alt="A01 · 均值柱与试验点 · 多模型识别率" width="460">](../../Research_Plot_Atlas_v4/previews/python/bar_04.png) | 零起点柱图与试验分布并排，保留均值与所有观测<br><br>**实例 04**　多模型识别率<br>每列为一种方法，每行为一次独立试验。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_bar.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_bar.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/bar_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/bar/01.csv) · [02](../../Research_Plot_Atlas_v4/data/bar/02.csv) · [03](../../Research_Plot_Atlas_v4/data/bar/03.csv) · [04](../../Research_Plot_Atlas_v4/data/bar/04.csv) · [05](../../Research_Plot_Atlas_v4/data/bar/05.csv) · [06](../../Research_Plot_Atlas_v4/data/bar/06.csv) |

<a name="a02"></a>

### A02　分组柱与工况差异

Grouped bars and condition profiles · `grouped_bar` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/grouped_bar_06.png" alt="A02 · 分组柱与工况差异 · 抗扰任务完成率" width="460">](../../Research_Plot_Atlas_v4/previews/python/grouped_bar_06.png) | 按工况比较各方法的均值，配同尺度局部曲线<br><br>**实例 06**　抗扰任务完成率<br>第一列为工况编号；每个工况内同行是真实重复观测的合成示例，后续各列为不同方法。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_grouped_bar.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_grouped_bar.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/grouped_bar_06.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/grouped_bar/01.csv) · [02](../../Research_Plot_Atlas_v4/data/grouped_bar/02.csv) · [03](../../Research_Plot_Atlas_v4/data/grouped_bar/03.csv) · [04](../../Research_Plot_Atlas_v4/data/grouped_bar/04.csv) · [05](../../Research_Plot_Atlas_v4/data/grouped_bar/05.csv) · [06](../../Research_Plot_Atlas_v4/data/grouped_bar/06.csv) |

<a name="a03"></a>

### A03　分阶段堆叠柱

Stacked cost breakdown · `stacked_bar` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/stacked_bar_04.png" alt="A03 · 分阶段堆叠柱 · 处理时延分解" width="460">](../../Research_Plot_Atlas_v4/previews/python/stacked_bar_04.png) | 逐段标出用量和总量，识别成本来源<br><br>**实例 04**　处理时延分解<br>每列为一种方法。三行依次为采集、处理和输出的非负用量。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_stacked_bar.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_stacked_bar.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/stacked_bar_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/stacked_bar/01.csv) · [02](../../Research_Plot_Atlas_v4/data/stacked_bar/02.csv) · [03](../../Research_Plot_Atlas_v4/data/stacked_bar/03.csv) · [04](../../Research_Plot_Atlas_v4/data/stacked_bar/04.csv) · [05](../../Research_Plot_Atlas_v4/data/stacked_bar/05.csv) · [06](../../Research_Plot_Atlas_v4/data/stacked_bar/06.csv) |

<a name="a04"></a>

### A04　横向排名柱与波动

Ranked bars and dispersion · `horizontal_bar` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/horizontal_bar_04.png" alt="A04 · 横向排名柱与波动 · 多模型识别率" width="460">](../../Research_Plot_Atlas_v4/previews/python/horizontal_bar_04.png) | 零起点绝对量与标准差并列，区分均值和稳定性<br><br>**实例 04**　多模型识别率<br>每列为一种方法，每行为一次独立试验。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_horizontal_bar.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_horizontal_bar.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/horizontal_bar_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/horizontal_bar/01.csv) · [02](../../Research_Plot_Atlas_v4/data/horizontal_bar/02.csv) · [03](../../Research_Plot_Atlas_v4/data/horizontal_bar/03.csv) · [04](../../Research_Plot_Atlas_v4/data/horizontal_bar/04.csv) · [05](../../Research_Plot_Atlas_v4/data/horizontal_bar/05.csv) · [06](../../Research_Plot_Atlas_v4/data/horizontal_bar/06.csv) |

<a name="a05"></a>

### A05　误差棒柱与均值区间

Bar chart with confidence intervals · `error_bar` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/error_bar_04.png" alt="A05 · 误差棒柱与均值区间 · 多模型识别率" width="460">](../../Research_Plot_Atlas_v4/previews/python/error_bar_04.png) | 均值和 95% t 区间，配区间细节与原始观测<br><br>**实例 04**　多模型识别率<br>每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_error_bar.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_error_bar.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/error_bar_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/error_bar/01.csv) · [02](../../Research_Plot_Atlas_v4/data/error_bar/02.csv) · [03](../../Research_Plot_Atlas_v4/data/error_bar/03.csv) · [04](../../Research_Plot_Atlas_v4/data/error_bar/04.csv) · [05](../../Research_Plot_Atlas_v4/data/error_bar/05.csv) · [06](../../Research_Plot_Atlas_v4/data/error_bar/06.csv) |

<a name="a06"></a>

### A06　排序棒棒糖与重复观测

Ranked lollipops with replicates · `lollipop` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/lollipop_04.png" alt="A06 · 排序棒棒糖与重复观测 · 多模型识别率" width="460">](../../Research_Plot_Atlas_v4/previews/python/lollipop_04.png) | 以全体均值为参照，对齐每组样本、均值和离散程度<br><br>**实例 04**　多模型识别率<br>每列为一种方法，每行为一次独立试验。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_lollipop.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_lollipop.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/lollipop_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/lollipop/01.csv) · [02](../../Research_Plot_Atlas_v4/data/lollipop/02.csv) · [03](../../Research_Plot_Atlas_v4/data/lollipop/03.csv) · [04](../../Research_Plot_Atlas_v4/data/lollipop/04.csv) · [05](../../Research_Plot_Atlas_v4/data/lollipop/05.csv) · [06](../../Research_Plot_Atlas_v4/data/lollipop/06.csv) |

<a name="a07"></a>

### A07　前后哑铃与净变化

Dumbbell and change bars · `dumbbell` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/dumbbell_04.png" alt="A07 · 前后哑铃与净变化 · 多模型识别率" width="460">](../../Research_Plot_Atlas_v4/previews/python/dumbbell_04.png) | 连接同一对象的两个读数，右侧对齐有符号变化量<br><br>**实例 04**　多模型识别率<br>每列为一种方法。第一行为调整前，第二行为调整后；差值为后减前，百分比之差按百分点读取。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_dumbbell.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_dumbbell.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/dumbbell_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/dumbbell/01.csv) · [02](../../Research_Plot_Atlas_v4/data/dumbbell/02.csv) · [03](../../Research_Plot_Atlas_v4/data/dumbbell/03.csv) · [04](../../Research_Plot_Atlas_v4/data/dumbbell/04.csv) · [05](../../Research_Plot_Atlas_v4/data/dumbbell/05.csv) · [06](../../Research_Plot_Atlas_v4/data/dumbbell/06.csv) |

<a name="a08"></a>

### A08　增减瀑布与累计轨迹

Running totals and contributions · `waterfall` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/waterfall_04.png" alt="A08 · 增减瀑布与累计轨迹 · 模块贡献拆解" width="460">](../../Research_Plot_Atlas_v4/previews/python/waterfall_04.png) | 起始量、逐步贡献和累计值，保留零基线<br><br>**实例 04**　模块贡献拆解<br>首列为起点，各后续列为有符号增量；总量为该行之和。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_waterfall.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_waterfall.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/waterfall_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/waterfall/01.csv) · [02](../../Research_Plot_Atlas_v4/data/waterfall/02.csv) · [03](../../Research_Plot_Atlas_v4/data/waterfall/03.csv) · [04](../../Research_Plot_Atlas_v4/data/waterfall/04.csv) · [05](../../Research_Plot_Atlas_v4/data/waterfall/05.csv) · [06](../../Research_Plot_Atlas_v4/data/waterfall/06.csv) |

<a name="a09"></a>

### A09　基准偏差与达标比例

Diverging bars and target attainment · `diverging_bar` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/diverging_bar_04.png" alt="A09 · 基准偏差与达标比例 · 多模型识别率" width="460">](../../Research_Plot_Atlas_v4/previews/python/diverging_bar_04.png) | 差值围绕指定阈值，附均值 95% t 区间和达标次数<br><br>**实例 04**　多模型识别率<br>每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 区间为各组均值的双侧 95% Student t 区间。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_diverging_bar.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_diverging_bar.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/diverging_bar_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/diverging_bar/01.csv) · [02](../../Research_Plot_Atlas_v4/data/diverging_bar/02.csv) · [03](../../Research_Plot_Atlas_v4/data/diverging_bar/03.csv) · [04](../../Research_Plot_Atlas_v4/data/diverging_bar/04.csv) · [05](../../Research_Plot_Atlas_v4/data/diverging_bar/05.csv) · [06](../../Research_Plot_Atlas_v4/data/diverging_bar/06.csv) |

<a name="a10"></a>

### A10　点区间与森林读数表

Dot intervals with estimates · `dot_interval` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/dot_interval_04.png" alt="A10 · 点区间与森林读数表 · 多模型识别率" width="460">](../../Research_Plot_Atlas_v4/previews/python/dot_interval_04.png) | 独立重复观测、均值和 95% t 区间，逐行对齐读数<br><br>**实例 04**　多模型识别率<br>每列为一种方法，每行为一次独立试验。 区间为各组均值的双侧 95% Student t 区间。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_dot_interval.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_dot_interval.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/dot_interval_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/dot_interval/01.csv) · [02](../../Research_Plot_Atlas_v4/data/dot_interval/02.csv) · [03](../../Research_Plot_Atlas_v4/data/dot_interval/03.csv) · [04](../../Research_Plot_Atlas_v4/data/dot_interval/04.csv) · [05](../../Research_Plot_Atlas_v4/data/dot_interval/05.csv) · [06](../../Research_Plot_Atlas_v4/data/dot_interval/06.csv) |

<a name="a11"></a>

### A11　目标子弹图与分位带

Bullet plot and quantiles · `bullet` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/bullet_04.png" alt="A11 · 目标子弹图与分位带 · 多模型识别率" width="460">](../../Research_Plot_Atlas_v4/previews/python/bullet_04.png) | 以观测范围、四分位距和均值核对目标值<br><br>**实例 04**　多模型识别率<br>每列为一种方法，每行为一次独立试验。 演示目标为 85%；替换数据必须用 reference 指定自己的目标。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_bullet.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_bullet.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/bullet_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/bullet/01.csv) · [02](../../Research_Plot_Atlas_v4/data/bullet/02.csv) · [03](../../Research_Plot_Atlas_v4/data/bullet/03.csv) · [04](../../Research_Plot_Atlas_v4/data/bullet/04.csv) · [05](../../Research_Plot_Atlas_v4/data/bullet/05.csv) · [06](../../Research_Plot_Atlas_v4/data/bullet/06.csv) |

<a name="a12"></a>

### A12　百分比堆叠与总用量

Composition and absolute totals · `percent_stacked` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/percent_stacked_04.png" alt="A12 · 百分比堆叠与总用量 · 处理时延分解" width="460">](../../Research_Plot_Atlas_v4/previews/python/percent_stacked_04.png) | 按方案核对各分量占比和绝对规模<br><br>**实例 04**　处理时延分解<br>每列为一种方法。三行依次为采集、处理和输出的非负用量。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_percent_stacked.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_percent_stacked.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/percent_stacked_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/percent_stacked/01.csv) · [02](../../Research_Plot_Atlas_v4/data/percent_stacked/02.csv) · [03](../../Research_Plot_Atlas_v4/data/percent_stacked/03.csv) · [04](../../Research_Plot_Atlas_v4/data/percent_stacked/04.csv) · [05](../../Research_Plot_Atlas_v4/data/percent_stacked/05.csv) · [06](../../Research_Plot_Atlas_v4/data/percent_stacked/06.csv) |

<a name="a13"></a>

### A13　双侧镜像与增减量

Back-to-back bars with differences · `butterfly` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/butterfly_04.png" alt="A13 · 双侧镜像与增减量 · 多模型识别率" width="460">](../../Research_Plot_Atlas_v4/previews/python/butterfly_04.png) | 共用量尺，逐项核对两个条件的水平及其差值<br><br>**实例 04**　多模型识别率<br>每列为一种方法。第一行为调整前，第二行为调整后；差值为后减前，百分比之差按百分点读取。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_butterfly.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_butterfly.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/butterfly_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/butterfly/01.csv) · [02](../../Research_Plot_Atlas_v4/data/butterfly/02.csv) · [03](../../Research_Plot_Atlas_v4/data/butterfly/03.csv) · [04](../../Research_Plot_Atlas_v4/data/butterfly/04.csv) · [05](../../Research_Plot_Atlas_v4/data/butterfly/05.csv) · [06](../../Research_Plot_Atlas_v4/data/butterfly/06.csv) |

<a name="a14"></a>

### A14　帕累托累计贡献图

Pareto chart and cumulative share · `pareto_chart` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/pareto_chart_04.png" alt="A14 · 帕累托累计贡献图 · 停机来源" width="460">](../../Research_Plot_Atlas_v4/previews/python/pareto_chart_04.png) | 频数和累计占比纵向对齐，标记累计首次达到 80% 的类别<br><br>**实例 04**　停机来源<br>一行非负计数，按频数从高到低显示贡献和累计百分比。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_pareto_chart.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_pareto_chart.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/pareto_chart_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/pareto_chart/01.csv) · [02](../../Research_Plot_Atlas_v4/data/pareto_chart/02.csv) · [03](../../Research_Plot_Atlas_v4/data/pareto_chart/03.csv) · [04](../../Research_Plot_Atlas_v4/data/pareto_chart/04.csv) · [05](../../Research_Plot_Atlas_v4/data/pareto_chart/05.csv) · [06](../../Research_Plot_Atlas_v4/data/pareto_chart/06.csv) |

<a name="a15"></a>

### A15　双端直标斜率与排名

Directly labelled slopegraph · `slope` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/slope_04.png" alt="A15 · 双端直标斜率与排名 · 多模型识别率" width="460">](../../Research_Plot_Atlas_v4/previews/python/slope_04.png) | 前后数值、排序和净变化，密集标签依次避让<br><br>**实例 04**　多模型识别率<br>每列为一种方法。第一行为调整前，第二行为调整后；差值为后减前，百分比之差按百分点读取。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_slope.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_slope.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/slope_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/slope/01.csv) · [02](../../Research_Plot_Atlas_v4/data/slope/02.csv) · [03](../../Research_Plot_Atlas_v4/data/slope/03.csv) · [04](../../Research_Plot_Atlas_v4/data/slope/04.csv) · [05](../../Research_Plot_Atlas_v4/data/slope/05.csv) · [06](../../Research_Plot_Atlas_v4/data/slope/06.csv) |

<a name="a16"></a>

### A16　多工况分组点区间

Faceted group intervals · `group_interval` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/group_interval_06.png" alt="A16 · 多工况分组点区间 · 抗扰任务完成率" width="460">](../../Research_Plot_Atlas_v4/previews/python/group_interval_06.png) | 按工况分面，在共用纵轴上核对每种方法的均值、标准误和重复观测<br><br>**实例 06**　抗扰任务完成率<br>第一列为工况编号；每个工况内同行是真实重复观测的合成示例，后续各列为不同方法。 误差棒为均值 ± 1 个标准误。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_group_interval.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_group_interval.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/group_interval_06.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/group_interval/01.csv) · [02](../../Research_Plot_Atlas_v4/data/group_interval/02.csv) · [03](../../Research_Plot_Atlas_v4/data/group_interval/03.csv) · [04](../../Research_Plot_Atlas_v4/data/group_interval/04.csv) · [05](../../Research_Plot_Atlas_v4/data/group_interval/05.csv) · [06](../../Research_Plot_Atlas_v4/data/group_interval/06.csv) |

<a name="a17"></a>

### A17　变宽堆叠与面积比较

Marimekko composition · `marimekko` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/marimekko_04.png" alt="A17 · 变宽堆叠与面积比较 · 处理时延分解" width="460">](../../Research_Plot_Atlas_v4/previews/python/marimekko_04.png) | 宽度表示总量，高度表示组内比例，面积表示分量<br><br>**实例 04**　处理时延分解<br>每列为一种方法。三行依次为采集、处理和输出的非负用量。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_marimekko.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_marimekko.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/marimekko_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/marimekko/01.csv) · [02](../../Research_Plot_Atlas_v4/data/marimekko/02.csv) · [03](../../Research_Plot_Atlas_v4/data/marimekko/03.csv) · [04](../../Research_Plot_Atlas_v4/data/marimekko/04.csv) · [05](../../Research_Plot_Atlas_v4/data/marimekko/05.csv) · [06](../../Research_Plot_Atlas_v4/data/marimekko/06.csv) |

<a name="a18"></a>

### A18　极差柱与分布区间

Range and interquartile bars · `range_bar` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/range_bar_04.png" alt="A18 · 极差柱与分布区间 · 多模型识别率" width="460">](../../Research_Plot_Atlas_v4/previews/python/range_bar_04.png) | 原始点、极差、四分位距、中位数和均值分层显示<br><br>**实例 04**　多模型识别率<br>每列为一种方法，每行为一次独立试验。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_range_bar.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_range_bar.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/range_bar_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/range_bar/01.csv) · [02](../../Research_Plot_Atlas_v4/data/range_bar/02.csv) · [03](../../Research_Plot_Atlas_v4/data/range_bar/03.csv) · [04](../../Research_Plot_Atlas_v4/data/range_bar/04.csv) · [05](../../Research_Plot_Atlas_v4/data/range_bar/05.csv) · [06](../../Research_Plot_Atlas_v4/data/range_bar/06.csv) |

<a name="a19"></a>

### A19　逐次偏差与排名热图

Ranked deviation table · `deviation_table` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/deviation_table_04.png" alt="A19 · 逐次偏差与排名热图 · 多模型识别率" width="460">](../../Research_Plot_Atlas_v4/previews/python/deviation_table_04.png) | 逐列显示相对整体均值的偏差，附均值与标准差<br><br>**实例 04**　多模型识别率<br>每列为一种方法，每行为一次独立试验。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_deviation_table.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_deviation_table.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/deviation_table_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/deviation_table/01.csv) · [02](../../Research_Plot_Atlas_v4/data/deviation_table/02.csv) · [03](../../Research_Plot_Atlas_v4/data/deviation_table/03.csv) · [04](../../Research_Plot_Atlas_v4/data/deviation_table/04.csv) · [05](../../Research_Plot_Atlas_v4/data/deviation_table/05.csv) · [06](../../Research_Plot_Atlas_v4/data/deviation_table/06.csv) |

<a name="a20"></a>

### A20　多指标基准矩阵

Benchmark matrix and column leaders · `metric_matrix` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/metric_matrix_04.png" alt="A20 · 多指标基准矩阵 · 多模型指标权衡" width="460">](../../Research_Plot_Atlas_v4/previews/python/metric_matrix_04.png) | 各列独立比较同向指标，标出列最高值与每个方案的范围<br><br>**实例 04**　多模型指标权衡<br>每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_metric_matrix.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_metric_matrix.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/metric_matrix_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/metric_matrix/01.csv) · [02](../../Research_Plot_Atlas_v4/data/metric_matrix/02.csv) · [03](../../Research_Plot_Atlas_v4/data/metric_matrix/03.csv) · [04](../../Research_Plot_Atlas_v4/data/metric_matrix/04.csv) · [05](../../Research_Plot_Atlas_v4/data/metric_matrix/05.csv) · [06](../../Research_Plot_Atlas_v4/data/metric_matrix/06.csv) |

<a name="a21"></a>

### A21　多阶段排名轨迹

Rank trajectories · `rank_bump` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/rank_bump_04.png" alt="A21 · 多阶段排名轨迹 · 负载排名" width="460">](../../Research_Plot_Atlas_v4/previews/python/rank_bump_04.png) | 按各阶段数值降序排名，连接名次并保留端点实测值<br><br>**实例 04**　负载排名<br>每行为一个按时序排列的阶段，每列为一种方法。指标越大越好，按各阶段降序排名。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_rank_bump.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_rank_bump.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/rank_bump_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/rank_bump/01.csv) · [02](../../Research_Plot_Atlas_v4/data/rank_bump/02.csv) · [03](../../Research_Plot_Atlas_v4/data/rank_bump/03.csv) · [04](../../Research_Plot_Atlas_v4/data/rank_bump/04.csv) · [05](../../Research_Plot_Atlas_v4/data/rank_bump/05.csv) · [06](../../Research_Plot_Atlas_v4/data/rank_bump/06.csv) |

<a name="a22"></a>

### A22　双向量表构成

Diverging Likert responses · `likert_share` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/likert_share_04.png" alt="A22 · 双向量表构成 · 在线评估" width="460">](../../Research_Plot_Atlas_v4/previews/python/likert_share_04.png) | 中性选项居中，五级回答占比与每项样本量对照<br><br>**实例 04**　在线评估<br>五行按强烈反对、反对、中性、赞同、强烈赞同排列，各列为一项的非负整数计数。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_likert_share.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_likert_share.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/likert_share_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/likert_share/01.csv) · [02](../../Research_Plot_Atlas_v4/data/likert_share/02.csv) · [03](../../Research_Plot_Atlas_v4/data/likert_share/03.csv) · [04](../../Research_Plot_Atlas_v4/data/likert_share/04.csv) · [05](../../Research_Plot_Atlas_v4/data/likert_share/05.csv) · [06](../../Research_Plot_Atlas_v4/data/likert_share/06.csv) |

<a name="a23"></a>

### A23　配对差值森林与原始变化

Paired changes with intervals · `paired_forest` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/paired_forest_04.png" alt="A23 · 配对差值森林与原始变化 · 模型校准效果" width="460">](../../Research_Plot_Atlas_v4/previews/python/paired_forest_04.png) | 同一受试对象配对相减，分组展示变化分布与均值区间<br><br>**实例 04**　模型校准效果<br>第一列为组号，每行一个独立对象，第二、三列依次为同一对象调整前后读数。按组计算配对差及其均值的 95% t 区间。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_paired_forest.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_paired_forest.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/paired_forest_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/paired_forest/01.csv) · [02](../../Research_Plot_Atlas_v4/data/paired_forest/02.csv) · [03](../../Research_Plot_Atlas_v4/data/paired_forest/03.csv) · [04](../../Research_Plot_Atlas_v4/data/paired_forest/04.csv) · [05](../../Research_Plot_Atlas_v4/data/paired_forest/05.csv) · [06](../../Research_Plot_Atlas_v4/data/paired_forest/06.csv) |

<a name="a24"></a>

### A24　两两胜率与平均胜率

Pairwise win fractions · `win_matrix` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/win_matrix_04.png" alt="A24 · 两两胜率与平均胜率 · 多模型识别率" width="460">](../../Research_Plot_Atlas_v4/previews/python/win_matrix_04.png) | 同任务逐对比较，平局计半，主对角线留空<br><br>**实例 04**　多模型识别率<br>每行为同一个任务下的成组比较，各列方法的原始分数越大越好。同分各计半胜。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_win_matrix.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_win_matrix.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/win_matrix_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/win_matrix/01.csv) · [02](../../Research_Plot_Atlas_v4/data/win_matrix/02.csv) · [03](../../Research_Plot_Atlas_v4/data/win_matrix/03.csv) · [04](../../Research_Plot_Atlas_v4/data/win_matrix/04.csv) · [05](../../Research_Plot_Atlas_v4/data/win_matrix/05.csv) · [06](../../Research_Plot_Atlas_v4/data/win_matrix/06.csv) |

<a name="a25"></a>

### A25　多任务相对基线热图

Task-wise baseline differences · `task_delta` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/task_delta_04.png" alt="A25 · 多任务相对基线热图 · 多模型识别率" width="460">](../../Research_Plot_Atlas_v4/previews/python/task_delta_04.png) | 相对首列基线逐任务计算有符号差与平均差<br><br>**实例 04**　多模型识别率<br>每行为同一个任务下的成组比较，各列方法的原始分数越大越好。首列为基线。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_task_delta.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_task_delta.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/task_delta_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/task_delta/01.csv) · [02](../../Research_Plot_Atlas_v4/data/task_delta/02.csv) · [03](../../Research_Plot_Atlas_v4/data/task_delta/03.csv) · [04](../../Research_Plot_Atlas_v4/data/task_delta/04.csv) · [05](../../Research_Plot_Atlas_v4/data/task_delta/05.csv) · [06](../../Research_Plot_Atlas_v4/data/task_delta/06.csv) |

[回到选图目录](README.md)
