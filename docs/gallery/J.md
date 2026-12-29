# J · 统计估计与区间

**Estimates and intervals**　28 种图形 · 96 个实例

[全部类别](README.md) · [数据映射](../paper-plot.md) · [项目首页](../../README.md)

解释效应大小、不确定性与配对关系。 下方展示 Python 实绘示例。点缩略图查看原尺寸，点 MATLAB 预览核对另一种实现。所有数据为合成演示。直接映射仍需确认列名、单位与统计假设。

[J01](#j01) · [J02](#j02) · [J03](#j03) · [J04](#j04) · [J05](#j05) · [J06](#j06) · [J07](#j07) · [J08](#j08) · [J09](#j09) · [J10](#j10) · [J11](#j11) · [J12](#j12) · [J13](#j13) · [J14](#j14) · [J15](#j15) · [J16](#j16) · [J17](#j17) · [J18](#j18) · [J19](#j19) · [J20](#j20) · [J21](#j21) · [J22](#j22) · [J23](#j23) · [J24](#j24) · [J25](#j25) · [J26](#j26) · [J27](#j27) · [J28](#j28)

<a name="j01"></a>

### J01　配对差值估计图

Paired estimation plot · `paired_boot` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/paired_boot_01.png" alt="J01 · 配对差值估计图 · 固定正偏移" width="460">](../../Research_Plot_Atlas_v4/previews/python/paired_boot_01.png) | 保留配对连线，用自助法展示均值差和百分位区间<br><br>**实例 01**　固定正偏移<br>每行对应同一对象的前后测量。差值为后测减前测，配对重抽样按对象抽取。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_paired_boot.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_paired_boot.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/paired_boot_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/paired_boot/01.csv) · [02](../../Research_Plot_Atlas_v4/data/paired_boot/02.csv) · [03](../../Research_Plot_Atlas_v4/data/paired_boot/03.csv) |

<a name="j02"></a>

### J02　对开雨云图

Split raincloud · `split_cloud` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/split_cloud_01.png" alt="J02 · 对开雨云图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/split_cloud_01.png) | 同一横坐标两侧排布配对条件的密度和原始点<br><br>**实例 01**　近正态组<br>每相邻两列为同一对象组的两种条件，四个对象组依次排列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_split_cloud.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_split_cloud.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/split_cloud_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/split_cloud/01.csv) · [02](../../Research_Plot_Atlas_v4/data/split_cloud/02.csv) · [03](../../Research_Plot_Atlas_v4/data/split_cloud/03.csv) |

<a name="j03"></a>

### J03　分位数位移图

Quantile shift function · `shift_function` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/shift_function_01.png" alt="J03 · 分位数位移图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/shift_function_01.png) | 对比两个独立样本在 10% 至 90% 分位处的差异和点区间<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_shift_function.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_shift_function.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/shift_function_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/shift_function/01.csv) · [02](../../Research_Plot_Atlas_v4/data/shift_function/02.csv) · [03](../../Research_Plot_Atlas_v4/data/shift_function/03.csv) |

<a name="j04"></a>

### J04　分位点堆积图

Quantile dot plot · `quantile_dots` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/quantile_dots_01.png" alt="J04 · 分位点堆积图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/quantile_dots_01.png) | 每个点代表相同概率质量，比较分布宽度和尾部<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_quantile_dots.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_quantile_dots.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/quantile_dots_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/quantile_dots/01.csv) · [02](../../Research_Plot_Atlas_v4/data/quantile_dots/02.csv) · [03](../../Research_Plot_Atlas_v4/data/quantile_dots/03.csv) |

<a name="j05"></a>

### J05　组均值区间与试验分布

Means with confidence limits and raw trials · `mean_ci_raw` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/mean_ci_raw_01.png" alt="J05 · 组均值区间与试验分布 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/mean_ci_raw_01.png) | 并排展示各组实测值、分布与样本均值的双侧 95% t 置信区间<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_mean_ci_raw.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_mean_ci_raw.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/mean_ci_raw_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/mean_ci_raw/01.csv) · [02](../../Research_Plot_Atlas_v4/data/mean_ci_raw/02.csv) · [03](../../Research_Plot_Atlas_v4/data/mean_ci_raw/03.csv) |

<a name="j06"></a>

### J06　经验分布与同时带

ECDF with DKW bands · `ecdf_band` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/ecdf_band_01.png" alt="J06 · 经验分布与同时带 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/ecdf_band_01.png) | 使用 DKW 不等式为各组独立样本的分布函数构造同时带<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_ecdf_band.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_ecdf_band.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/ecdf_band_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/ecdf_band/01.csv) · [02](../../Research_Plot_Atlas_v4/data/ecdf_band/02.csv) · [03](../../Research_Plot_Atlas_v4/data/ecdf_band/03.csv) |

<a name="j07"></a>

### J07　双样本分布差异图

ECDF differences · `ecdf_delta` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/ecdf_delta_01.png" alt="J07 · 双样本分布差异图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/ecdf_delta_01.png) | 标明两条经验分布函数的最大绝对距离<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_ecdf_delta.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_ecdf_delta.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/ecdf_delta_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/ecdf_delta/01.csv) · [02](../../Research_Plot_Atlas_v4/data/ecdf_delta/02.csv) · [03](../../Research_Plot_Atlas_v4/data/ecdf_delta/03.csv) |

<a name="j08"></a>

### J08　自助法抽样分布

Bootstrap sampling distribution · `bootstrap_dist` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/bootstrap_dist_01.png" alt="J08 · 自助法抽样分布 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/bootstrap_dist_01.png) | 显示自助法均值的分布、原估计和百分位区间<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_bootstrap_dist.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_bootstrap_dist.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/bootstrap_dist_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/bootstrap_dist/01.csv) · [02](../../Research_Plot_Atlas_v4/data/bootstrap_dist/02.csv) · [03](../../Research_Plot_Atlas_v4/data/bootstrap_dist/03.csv) |

<a name="j09"></a>

### J09　置换零分布图

Permutation null · `permutation` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/permutation_01.png" alt="J09 · 置换零分布图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/permutation_01.png) | 比较独立可交换样本的观测均值差与双侧置换零分布<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_permutation.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_permutation.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/permutation_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/permutation/01.csv) · [02](../../Research_Plot_Atlas_v4/data/permutation/02.csv) · [03](../../Research_Plot_Atlas_v4/data/permutation/03.csv) |

<a name="j10"></a>

### J10　个体变化与差值排序

Paired slopes with sorted changes · `paired_slope` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/paired_slope_01.png" alt="J10 · 个体变化与差值排序 · 固定正偏移" width="460">](../../Research_Plot_Atlas_v4/previews/python/paired_slope_01.png) | 联查每个对象的前后测量和有符号变化<br><br>**实例 01**　固定正偏移<br>每行对应同一对象的前后测量。差值为后测减前测，配对重抽样按对象抽取。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_paired_slope.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_paired_slope.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/paired_slope_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/paired_slope/01.csv) · [02](../../Research_Plot_Atlas_v4/data/paired_slope/02.csv) · [03](../../Research_Plot_Atlas_v4/data/paired_slope/03.csv) |

<a name="j11"></a>

### J11　多层区间与观测分布

Nested intervals with trials · `nested_intervals` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/nested_intervals_01.png" alt="J11 · 多层区间与观测分布 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/nested_intervals_01.png) | 原始点、中位数、中央 50% 与 90% 经验区间<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_nested_intervals.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_nested_intervals.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/nested_intervals_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/nested_intervals/01.csv) · [02](../../Research_Plot_Atlas_v4/data/nested_intervals/02.csv) · [03](../../Research_Plot_Atlas_v4/data/nested_intervals/03.csv) |

<a name="j12"></a>

### J12　精度漏斗图

Funnel plot · `funnel_precision` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/funnel_precision_01.png" alt="J12 · 精度漏斗图 · 共同效应" width="460">](../../Research_Plot_Atlas_v4/previews/python/funnel_precision_01.png) | 展示估计与标准误，标出固定效应中心和近似界限<br><br>**实例 01**　共同效应<br>各行是独立估计和正的标准误。逆方差合并以共同效应为前提，后两例用于辨别异质性。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_funnel_precision.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_funnel_precision.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/funnel_precision_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/funnel_precision/01.csv) · [02](../../Research_Plot_Atlas_v4/data/funnel_precision/02.csv) · [03](../../Research_Plot_Atlas_v4/data/funnel_precision/03.csv) |

<a name="j13"></a>

### J13　逆方差加权森林图

Inverse-variance forest with weights · `meta_forest` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/meta_forest_01.png" alt="J13 · 逆方差加权森林图 · 共同效应" width="460">](../../Research_Plot_Atlas_v4/previews/python/meta_forest_01.png) | 共同效应、逐项权重、效应量及 95% 正态区间<br><br>**实例 01**　共同效应<br>各行是独立估计和正的标准误。逆方差合并以共同效应为前提，后两例用于辨别异质性。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_meta_forest.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_meta_forest.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/meta_forest_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/meta_forest/01.csv) · [02](../../Research_Plot_Atlas_v4/data/meta_forest/02.csv) · [03](../../Research_Plot_Atlas_v4/data/meta_forest/03.csv) |

<a name="j14"></a>

### J14　二项比例与威尔逊区间

Wilson intervals with observed counts · `wilson_rate` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/wilson_rate_01.png" alt="J14 · 二项比例与威尔逊区间 · 不同样本量" width="460">](../../Research_Plot_Atlas_v4/previews/python/wilson_rate_01.png) | 双侧 95% Wilson 区间、成功次数与总次数逐行对照<br><br>**实例 01**　不同样本量<br>输入二项试验的成功次数和总次数，每行一个独立组。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_wilson_rate.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_wilson_rate.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/wilson_rate_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/wilson_rate/01.csv) · [02](../../Research_Plot_Atlas_v4/data/wilson_rate/02.csv) · [03](../../Research_Plot_Atlas_v4/data/wilson_rate/03.csv) |

<a name="j15"></a>

### J15　含删失的生存曲线

Kaplan–Meier with censoring · `km_censored` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/km_censored_01.png" alt="J15 · 含删失的生存曲线 · 较少删失" width="460">](../../Research_Plot_Atlas_v4/previews/python/km_censored_01.png) | 从时间、事件及分组计算生存概率，单列删失点和风险人数<br><br>**实例 01**　较少删失<br>每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_km_censored.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_km_censored.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/km_censored_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/km_censored/01.csv) · [02](../../Research_Plot_Atlas_v4/data/km_censored/02.csv) · [03](../../Research_Plot_Atlas_v4/data/km_censored/03.csv) |

<a name="j16"></a>

### J16　累积风险与在险人数

Cumulative hazard with risk counts · `hazard_steps` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/hazard_steps_01.png" alt="J16 · 累积风险与在险人数 · 较少删失" width="460">](../../Research_Plot_Atlas_v4/previews/python/hazard_steps_01.png) | Nelson–Aalen 阶梯估计，另表逐组对齐各时点前仍在险的样本数<br><br>**实例 01**　较少删失<br>每行记录观察时长、事件标记及组号。1 为发生，0 为右删失。假设删失与事件时间独立。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_hazard_steps.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_hazard_steps.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/hazard_steps_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/hazard_steps/01.csv) · [02](../../Research_Plot_Atlas_v4/data/hazard_steps/02.csv) · [03](../../Research_Plot_Atlas_v4/data/hazard_steps/03.csv) |

<a name="j17"></a>

### J17　趋势型一致性分析

Bland–Altman with trend · `ba_trend` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/ba_trend_01.png" alt="J17 · 趋势型一致性分析 · 固定正偏移" width="460">](../../Research_Plot_Atlas_v4/previews/python/ba_trend_01.png) | 显示差值、平均偏倚和一致性界限，检查比例偏差<br><br>**实例 01**　固定正偏移<br>每行对应同一对象的前后测量。差值为后测减前测，配对重抽样按对象抽取。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_ba_trend.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_ba_trend.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/ba_trend_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/ba_trend/01.csv) · [02](../../Research_Plot_Atlas_v4/data/ba_trend/02.csv) · [03](../../Research_Plot_Atlas_v4/data/ba_trend/03.csv) |

<a name="j18"></a>

### J18　位置与离散度联图

Location and dispersion · `variance_profile` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/variance_profile_01.png" alt="J18 · 位置与离散度联图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/variance_profile_01.png) | 对比组均值、标准差及中位绝对偏差<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_variance_profile.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_variance_profile.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/variance_profile_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/variance_profile/01.csv) · [02](../../Research_Plot_Atlas_v4/data/variance_profile/02.csv) · [03](../../Research_Plot_Atlas_v4/data/variance_profile/03.csv) |

<a name="j19"></a>

### J19　优势概率矩阵

Probability of superiority · `prob_superiority` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/prob_superiority_01.png" alt="J19 · 优势概率矩阵 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/prob_superiority_01.png) | 计算各组随机观测胜过另一组的比例，平局各计一半<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_prob_superiority.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_prob_superiority.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/prob_superiority_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/prob_superiority/01.csv) · [02](../../Research_Plot_Atlas_v4/data/prob_superiority/02.csv) · [03](../../Research_Plot_Atlas_v4/data/prob_superiority/03.csv) |

<a name="j20"></a>

### J20　洛伦兹曲线与均等差距

Lorenz and equality gaps · `lorenz` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/lorenz_01.png" alt="J20 · 洛伦兹曲线与均等差距 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/lorenz_01.png) | 各组累计份额、基尼系数及与完全均等线的差距<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_lorenz.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_lorenz.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/lorenz_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/lorenz/01.csv) · [02](../../Research_Plot_Atlas_v4/data/lorenz/02.csv) · [03](../../Research_Plot_Atlas_v4/data/lorenz/03.csv) |

<a name="j21"></a>

### J21　横向小提琴与区间

Horizontal violins · `violin_horizontal` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/violin_horizontal_01.png" alt="J21 · 横向小提琴与区间 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/violin_horizontal_01.png) | 横向并置核密度、四分位数及中位数<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_violin_horizontal.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_violin_horizontal.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/violin_horizontal_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/violin_horizontal/01.csv) · [02](../../Research_Plot_Atlas_v4/data/violin_horizontal/02.csv) · [03](../../Research_Plot_Atlas_v4/data/violin_horizontal/03.csv) |

<a name="j22"></a>

### J22　概率密度与分布函数联图

Density and cumulative panels · `ridgeline_cdf` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/ridgeline_cdf_01.png" alt="J22 · 概率密度与分布函数联图 · 近正态组" width="460">](../../Research_Plot_Atlas_v4/previews/python/ridgeline_cdf_01.png) | 对照密度与经验累积概率，区分高峰和长尾<br><br>**实例 01**　近正态组<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_ridgeline_cdf.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_ridgeline_cdf.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/ridgeline_cdf_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/ridgeline_cdf/01.csv) · [02](../../Research_Plot_Atlas_v4/data/ridgeline_cdf/02.csv) · [03](../../Research_Plot_Atlas_v4/data/ridgeline_cdf/03.csv) |

<a name="j23"></a>

### J23　回归置信带与预测带

Confidence and prediction bands · `pi_ci` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/pi_ci_01.png" alt="J23 · 回归置信带与预测带 · 同方差噪声" width="460">](../../Research_Plot_Atlas_v4/previews/python/pi_ci_01.png) | 区分均值估计和单次新观测的 95% 区间<br><br>**实例 01**　同方差噪声<br>每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_pi_ci.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_pi_ci.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/pi_ci_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/pi_ci/01.csv) · [02](../../Research_Plot_Atlas_v4/data/pi_ci/02.csv) · [03](../../Research_Plot_Atlas_v4/data/pi_ci/03.csv) |

<a name="j24"></a>

### J24　自助法排名与均值分布

Bootstrap ranks and mean distributions · `simultaneous_rank` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/simultaneous_rank_03.png" alt="J24 · 自助法排名与均值分布 · 双峰混合" width="460">](../../Research_Plot_Atlas_v4/previews/python/simultaneous_rank_03.png) | 各组重抽样均值分布与名次频率联合查看<br><br>**实例 03**　双峰混合<br>每列为一个独立样本组，行内不做配对。每组保留原始观测值，单位 ms。重采样只用于示范。两种语言使用独立的固定伪随机序列，模拟估计会略有不同。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_simultaneous_rank.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_simultaneous_rank.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/simultaneous_rank_03.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/simultaneous_rank/01.csv) · [02](../../Research_Plot_Atlas_v4/data/simultaneous_rank/02.csv) · [03](../../Research_Plot_Atlas_v4/data/simultaneous_rank/03.csv) |

<a name="j25"></a>

### J25　有序分箱渐变箱线图

Box plots across ordered bins · `gradient_boxes` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/gradient_boxes_01.png" alt="J25 · 有序分箱渐变箱线图 · 递减组" width="460">](../../Research_Plot_Atlas_v4/previews/python/gradient_boxes_01.png) | 按连续分箱显示样本分布，同时标出中位数与均值<br><br>**实例 01**　递减组<br>一列对应一个分箱，每行一个观测，箱体取四分位数，须线延伸到 1.5 IQR 内最远的观测。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_gradient_boxes.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_gradient_boxes.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/gradient_boxes_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/gradient_boxes/01.csv) · [02](../../Research_Plot_Atlas_v4/data/gradient_boxes/02.csv) · [03](../../Research_Plot_Atlas_v4/data/gradient_boxes/03.csv) · [04](../../Research_Plot_Atlas_v4/data/gradient_boxes/04.csv) · [05](../../Research_Plot_Atlas_v4/data/gradient_boxes/05.csv) · [06](../../Research_Plot_Atlas_v4/data/gradient_boxes/06.csv) |

<a name="j26"></a>

### J26　对数剂量响应与区间

Log-dose response with intervals · `dose_response` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/dose_response_01.png" alt="J26 · 对数剂量响应与区间 · 正向响应" width="460">](../../Research_Plot_Atlas_v4/previews/python/dose_response_01.png) | 在对数浓度轴比较四组重复试验，标示共同的 50% 响应水平<br><br>**实例 01**　正向响应<br>首列为严格递增的正剂量。其后每 8 列是一组独立重复，共 4 组。绘制逐点均值与 95% t 区间，50% 虚线只作参照。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_dose_response.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_dose_response.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/dose_response_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/dose_response/01.csv) · [02](../../Research_Plot_Atlas_v4/data/dose_response/02.csv) · [03](../../Research_Plot_Atlas_v4/data/dose_response/03.csv) · [04](../../Research_Plot_Atlas_v4/data/dose_response/04.csv) · [05](../../Research_Plot_Atlas_v4/data/dose_response/05.csv) · [06](../../Research_Plot_Atlas_v4/data/dose_response/06.csv) |

<a name="j27"></a>

### J27　标准差与不确定性对照

Range, SD, SE and confidence intervals · `interval_compare` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/interval_compare_01.png" alt="J27 · 标准差与不确定性对照 · 递减组" width="460">](../../Research_Plot_Atlas_v4/previews/python/interval_compare_01.png) | 同一批观测上对照极差、标准差、标准误和均值置信区间<br><br>**实例 01**　递减组<br>每列为一组独立测量。SD 和 SE 围绕均值，95% CI 使用双侧 t 区间，Range 是样本极差。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_interval_compare.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_interval_compare.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/interval_compare_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/interval_compare/01.csv) · [02](../../Research_Plot_Atlas_v4/data/interval_compare/02.csv) · [03](../../Research_Plot_Atlas_v4/data/interval_compare/03.csv) · [04](../../Research_Plot_Atlas_v4/data/interval_compare/04.csv) · [05](../../Research_Plot_Atlas_v4/data/interval_compare/05.csv) · [06](../../Research_Plot_Atlas_v4/data/interval_compare/06.csv) |

<a name="j28"></a>

### J28　组内配对变化与增减构成

Paired differences and direction counts · `paired_change` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/paired_change_01.png" alt="J28 · 组内配对变化与增减构成 · 正负变化并存" width="460">](../../Research_Plot_Atlas_v4/previews/python/paired_change_01.png) | 保留每个对象的后测减前测，按组给出均值 95% t 区间及增减、持平人数<br><br>**实例 01**　正负变化并存<br>每行一个对象，三列为组号、前测、后测。先按行相减，再对组内差值估计均值及 95% t 区间。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_paired_change.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_paired_change.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/paired_change_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/paired_change/01.csv) · [02](../../Research_Plot_Atlas_v4/data/paired_change/02.csv) · [03](../../Research_Plot_Atlas_v4/data/paired_change/03.csv) · [04](../../Research_Plot_Atlas_v4/data/paired_change/04.csv) · [05](../../Research_Plot_Atlas_v4/data/paired_change/05.csv) · [06](../../Research_Plot_Atlas_v4/data/paired_change/06.csv) |

[回到选图目录](README.md)
