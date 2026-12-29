# C · 分布与统计推断

**Distributions and inference**　24 种图形 · 72 个实例

[全部类别](README.md) · [数据映射](../paper-plot.md) · [项目首页](../../README.md)

同时展示样本、分布形态和推断结果。 下方展示 Python 实绘示例。点缩略图查看原尺寸，点 MATLAB 预览核对另一种实现。所有数据为合成演示。直接映射仍需确认列名、单位与统计假设。

[C01](#c01) · [C02](#c02) · [C03](#c03) · [C04](#c04) · [C05](#c05) · [C06](#c06) · [C07](#c07) · [C08](#c08) · [C09](#c09) · [C10](#c10) · [C11](#c11) · [C12](#c12) · [C13](#c13) · [C14](#c14) · [C15](#c15) · [C16](#c16) · [C17](#c17) · [C18](#c18) · [C19](#c19) · [C20](#c20) · [C21](#c21) · [C22](#c22) · [C23](#c23) · [C24](#c24)

<a name="c01"></a>

### C01　箱线图

Box plot · `box` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/box_01.png" alt="C01 · 箱线图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/box_01.png) | 中位数和四分位数<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_box.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_box.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/box_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/box/01.csv) · [02](../../Research_Plot_Atlas_v4/data/box/02.csv) · [03](../../Research_Plot_Atlas_v4/data/box/03.csv) |

<a name="c02"></a>

### C02　分组箱线图

Grouped box plot · `grouped_box` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/grouped_box_01.png" alt="C02 · 分组箱线图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/grouped_box_01.png) | 方法×工况分布<br><br>**实例 01**　近正态组<br>每相邻两列为同一对象组的两种条件，四个对象组依次排列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_grouped_box.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_grouped_box.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/grouped_box_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/grouped_box/01.csv) · [02](../../Research_Plot_Atlas_v4/data/grouped_box/02.csv) · [03](../../Research_Plot_Atlas_v4/data/grouped_box/03.csv) |

<a name="c03"></a>

### C03　箱线图与散点

Box + jitter · `box_jitter` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/box_jitter_01.png" alt="C03 · 箱线图与散点 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/box_jitter_01.png) | 显示小样本原始观测<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_box_jitter.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_box_jitter.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/box_jitter_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/box_jitter/01.csv) · [02](../../Research_Plot_Atlas_v4/data/box_jitter/02.csv) · [03](../../Research_Plot_Atlas_v4/data/box_jitter/03.csv) |

<a name="c04"></a>

### C04　小提琴图

Violin plot · `violin` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/violin_01.png" alt="C04 · 小提琴图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/violin_01.png) | 展示概率密度<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_violin.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_violin.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/violin_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/violin/01.csv) · [02](../../Research_Plot_Atlas_v4/data/violin/02.csv) · [03](../../Research_Plot_Atlas_v4/data/violin/03.csv) |

<a name="c05"></a>

### C05　半小提琴图

Half violin plot · `half_violin` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/half_violin_01.png" alt="C05 · 半小提琴图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/half_violin_01.png) | 紧凑分布比较<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_half_violin.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_half_violin.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/half_violin_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/half_violin/01.csv) · [02](../../Research_Plot_Atlas_v4/data/half_violin/02.csv) · [03](../../Research_Plot_Atlas_v4/data/half_violin/03.csv) |

<a name="c06"></a>

### C06　雨云图

Raincloud plot · `raincloud` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/raincloud_01.png" alt="C06 · 雨云图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/raincloud_01.png) | 密度、分位数和原始点<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_raincloud.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_raincloud.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/raincloud_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/raincloud/01.csv) · [02](../../Research_Plot_Atlas_v4/data/raincloud/02.csv) · [03](../../Research_Plot_Atlas_v4/data/raincloud/03.csv) |

<a name="c07"></a>

### C07　箱增强图

Boxen plot · `boxen` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/boxen_01.png" alt="C07 · 箱增强图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/boxen_01.png) | 大样本多层分位数<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_boxen.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_boxen.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/boxen_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/boxen/01.csv) · [02](../../Research_Plot_Atlas_v4/data/boxen/02.csv) · [03](../../Research_Plot_Atlas_v4/data/boxen/03.csv) |

<a name="c08"></a>

### C08　蜂群点与中位分布

Beeswarm with marginal density · `beeswarm` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/beeswarm_01.png" alt="C08 · 蜂群点与中位分布 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/beeswarm_01.png) | 各组观测点沿值轴排开，叠加中位数及四分位范围，配半密度轮廓<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_beeswarm.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_beeswarm.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/beeswarm_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/beeswarm/01.csv) · [02](../../Research_Plot_Atlas_v4/data/beeswarm/02.csv) · [03](../../Research_Plot_Atlas_v4/data/beeswarm/03.csv) |

<a name="c09"></a>

### C09　山脊图

Ridgeline plot · `ridgeline` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/ridgeline_01.png" alt="C09 · 山脊图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/ridgeline_01.png) | 多工况分布变化<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_ridgeline.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_ridgeline.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/ridgeline_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/ridgeline/01.csv) · [02](../../Research_Plot_Atlas_v4/data/ridgeline/02.csv) · [03](../../Research_Plot_Atlas_v4/data/ridgeline/03.csv) |

<a name="c10"></a>

### C10　核密度图

Kernel density plot · `kde` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/kde_01.png" alt="C10 · 核密度图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/kde_01.png) | 连续分布估计<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_kde.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_kde.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/kde_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/kde/01.csv) · [02](../../Research_Plot_Atlas_v4/data/kde/02.csv) · [03](../../Research_Plot_Atlas_v4/data/kde/03.csv) |

<a name="c11"></a>

### C11　经验累积分布图

ECDF · `ecdf` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/ecdf_01.png" alt="C11 · 经验累积分布图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/ecdf_01.png) | 误差或延迟累计概率<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_ecdf.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_ecdf.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/ecdf_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/ecdf/01.csv) · [02](../../Research_Plot_Atlas_v4/data/ecdf/02.csv) · [03](../../Research_Plot_Atlas_v4/data/ecdf/03.csv) |

<a name="c12"></a>

### C12　配对轨迹与变化分布

Paired observations and changes · `paired` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/paired_01.png" alt="C12 · 配对轨迹与变化分布 · 固定正偏移" width="460">](../../Research_Plot_Atlas_v4/previews/python/paired_01.png) | 同一对象连线、两个边缘分布和配对变化<br><br>**实例 01**　固定正偏移<br>每行对应同一对象的前后测量。差值为后测减前测，配对重抽样按对象抽取。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_paired.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_paired.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/paired_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/paired/01.csv) · [02](../../Research_Plot_Atlas_v4/data/paired/02.csv) · [03](../../Research_Plot_Atlas_v4/data/paired/03.csv) |

<a name="c13"></a>

### C13　独立组差异森林图

Welch forest and raw distributions · `forest` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/forest_01.png" alt="C13 · 独立组差异森林图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/forest_01.png) | 独立样本相对首组的均值差及 95% Welch 区间，配原始分布<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_forest.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_forest.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/forest_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/forest/01.csv) · [02](../../Research_Plot_Atlas_v4/data/forest/02.csv) · [03](../../Research_Plot_Atlas_v4/data/forest/03.csv) |

<a name="c14"></a>

### C14　正态 Q–Q 与偏离量

Normal Q-Q and departures · `qq` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/qq_01.png" alt="C14 · 正态 Q–Q 与偏离量 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/qq_01.png) | 分位数对照与直线拟合残差，定位尾部偏离<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_qq.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_qq.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/qq_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/qq/01.csv) · [02](../../Research_Plot_Atlas_v4/data/qq/02.csv) · [03](../../Research_Plot_Atlas_v4/data/qq/03.csv) |

<a name="c15"></a>

### C15　直方图

Histogram · `histogram` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/histogram_01.png" alt="C15 · 直方图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/histogram_01.png) | 频数分布<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_histogram.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_histogram.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/histogram_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/histogram/01.csv) · [02](../../Research_Plot_Atlas_v4/data/histogram/02.csv) · [03](../../Research_Plot_Atlas_v4/data/histogram/03.csv) |

<a name="c16"></a>

### C16　直方图与密度曲线

Histogram + KDE · `hist_kde` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/hist_kde_01.png" alt="C16 · 直方图与密度曲线 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/hist_kde_01.png) | 密度形状与样本分布<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_hist_kde.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_hist_kde.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/hist_kde_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/hist_kde/01.csv) · [02](../../Research_Plot_Atlas_v4/data/hist_kde/02.csv) · [03](../../Research_Plot_Atlas_v4/data/hist_kde/03.csv) |

<a name="c17"></a>

### C17　地毯图与分组密度

Rug plots by group · `rug` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/rug_01.png" alt="C17 · 地毯图与分组密度 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/rug_01.png) | 对齐各组原始测量刻线和核密度轮廓，直接读出中位数位置<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_rug.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_rug.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/rug_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/rug/01.csv) · [02](../../Research_Plot_Atlas_v4/data/rug/02.csv) · [03](../../Research_Plot_Atlas_v4/data/rug/03.csv) |

<a name="c18"></a>

### C18　经验生存曲线

Empirical survival · `survival` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/survival_01.png" alt="C18 · 经验生存曲线 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/survival_01.png) | 无删失寿命/超过阈值概率<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_survival.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_survival.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/survival_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/survival/01.csv) · [02](../../Research_Plot_Atlas_v4/data/survival/02.csv) · [03](../../Research_Plot_Atlas_v4/data/survival/03.csv) |

<a name="c19"></a>

### C19　标准差与组内波动

Means and sample variation · `mean_sd` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/mean_sd_01.png" alt="C19 · 标准差与组内波动 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/mean_sd_01.png) | 均值 ± 1 个样本标准差，原始点与组内波动并列，保留数值读数<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_mean_sd.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_mean_sd.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/mean_sd_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/mean_sd/01.csv) · [02](../../Research_Plot_Atlas_v4/data/mean_sd/02.csv) · [03](../../Research_Plot_Atlas_v4/data/mean_sd/03.csv) |

<a name="c20"></a>

### C20　带统计显著性标注箱线图

Annotated box plot · `significance` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/significance_01.png" alt="C20 · 带统计显著性标注箱线图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/significance_01.png) | 两独立样本 Welch 双侧检验，在括号处标明实际 p 值<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_significance.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_significance.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/significance_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/significance/01.csv) · [02](../../Research_Plot_Atlas_v4/data/significance/02.csv) · [03](../../Research_Plot_Atlas_v4/data/significance/03.csv) |

<a name="c21"></a>

### C21　嵌套分位箱线图

Letter-value intervals · `letter_value` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/letter_value_01.png" alt="C21 · 嵌套分位箱线图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/letter_value_01.png) | 从四分位扩展到更深尾部分位，并标示极端点<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_letter_value.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_letter_value.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/letter_value_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/letter_value/01.csv) · [02](../../Research_Plot_Atlas_v4/data/letter_value/02.csv) · [03](../../Research_Plot_Atlas_v4/data/letter_value/03.csv) |

<a name="c22"></a>

### C22　镜像直方图

Back-to-back histograms · `mirrored_hist` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/mirrored_hist_01.png" alt="C22 · 镜像直方图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/mirrored_hist_01.png) | 使用共用分箱比较两组频数<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_mirrored_hist.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_mirrored_hist.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/mirrored_hist_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/mirrored_hist/01.csv) · [02](../../Research_Plot_Atlas_v4/data/mirrored_hist/02.csv) · [03](../../Research_Plot_Atlas_v4/data/mirrored_hist/03.csv) |

<a name="c23"></a>

### C23　正态 P–P 与概率差

Normal P-P and probability residuals · `normal_pp` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/normal_pp_01.png" alt="C23 · 正态 P–P 与概率差 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/normal_pp_01.png) | 拟合概率、经验概率和逐点偏差<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_normal_pp.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_normal_pp.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/normal_pp_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/normal_pp/01.csv) · [02](../../Research_Plot_Atlas_v4/data/normal_pp/02.csv) · [03](../../Research_Plot_Atlas_v4/data/normal_pp/03.csv) |

<a name="c24"></a>

### C24　环形分位带与区间对照

Radial intervals and quantile profiles · `rad_box` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/rad_box_01.png" alt="C24 · 环形分位带与区间对照 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/rad_box_01.png) | 周期分组中位数、四分位带与逐组观测<br><br>**实例 01**　近正态组<br>十二列代表一个周期内的十二个时段，每列为非负重复观测。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_rad_box.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_rad_box.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/rad_box_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/rad_box/01.csv) · [02](../../Research_Plot_Atlas_v4/data/rad_box/02.csv) · [03](../../Research_Plot_Atlas_v4/data/rad_box/03.csv) |

[回到选图目录](README.md)
