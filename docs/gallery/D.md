# D · 相关、矩阵与多变量

**Correlation and multivariate data**　32 种图形 · 126 个实例

[全部类别](README.md) · [数据映射](../paper-plot.md) · [项目首页](../../README.md)

比较多个指标，识别变量关联。 下方展示 Python 实绘示例。点缩略图查看原尺寸，点 MATLAB 预览核对另一种实现。所有数据为合成演示。直接映射仍需确认列名、单位与统计假设。

[D01](#d01) · [D02](#d02) · [D03](#d03) · [D04](#d04) · [D05](#d05) · [D06](#d06) · [D07](#d07) · [D08](#d08) · [D09](#d09) · [D10](#d10) · [D11](#d11) · [D12](#d12) · [D13](#d13) · [D14](#d14) · [D15](#d15) · [D16](#d16) · [D17](#d17) · [D18](#d18) · [D19](#d19) · [D20](#d20) · [D21](#d21) · [D22](#d22) · [D23](#d23) · [D24](#d24) · [D25](#d25) · [D26](#d26) · [D27](#d27) · [D28](#d28) · [D29](#d29) · [D30](#d30) · [D31](#d31) · [D32](#d32)

<a name="d01"></a>

### D01　散点图

Scatter plot · `scatter` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/scatter_01.png" alt="D01 · 散点图 · 同向簇" width="460">](../../Research_Plot_Atlas_v4/previews/python/scatter_01.png) | 两个物理量关联<br><br>**实例 01**　同向簇<br>每行一对输入和响应，第三列为分组编号 1–3。非分组图仅使用前两列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_scatter.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_scatter.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/scatter_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/scatter/01.csv) · [02](../../Research_Plot_Atlas_v4/data/scatter/02.csv) · [03](../../Research_Plot_Atlas_v4/data/scatter/03.csv) |

<a name="d02"></a>

### D02　回归区间与残差诊断

Regression and residual checks · `regression` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/regression_01.png" alt="D02 · 回归区间与残差诊断 · 同方差噪声" width="460">](../../Research_Plot_Atlas_v4/previews/python/regression_01.png) | 回归直线与均值 95% 置信带，另列残差和样本量，检查趋势与拟合偏离<br><br>**实例 01**　同方差噪声<br>每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_regression.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_regression.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/regression_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/regression/01.csv) · [02](../../Research_Plot_Atlas_v4/data/regression/02.csv) · [03](../../Research_Plot_Atlas_v4/data/regression/03.csv) |

<a name="d03"></a>

### D03　气泡图

Bubble chart · `bubble` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/bubble_01.png" alt="D03 · 气泡图 · 正相关样本" width="460">](../../Research_Plot_Atlas_v4/previews/python/bubble_01.png) | 三变量关系<br><br>**实例 01**　正相关样本<br>横坐标、纵坐标、颜色、点面积四列，面积必须为正。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_bubble.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_bubble.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/bubble_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/bubble/01.csv) · [02](../../Research_Plot_Atlas_v4/data/bubble/02.csv) · [03](../../Research_Plot_Atlas_v4/data/bubble/03.csv) |

<a name="d04"></a>

### D04　密度散点图

Density scatter · `density_scatter` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/density_scatter_01.png" alt="D04 · 密度散点图 · 正相关样本" width="460">](../../Research_Plot_Atlas_v4/previews/python/density_scatter_01.png) | 密集样本着色<br><br>**实例 01**　正相关样本<br>每行一对输入和响应，第三列为分组编号 1–3。非分组图仅使用前两列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_density_scatter.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_density_scatter.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/density_scatter_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/density_scatter/01.csv) · [02](../../Research_Plot_Atlas_v4/data/density_scatter/02.csv) · [03](../../Research_Plot_Atlas_v4/data/density_scatter/03.csv) |

<a name="d05"></a>

### D05　六边形密度图

Hexbin plot · `hexbin` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/hexbin_01.png" alt="D05 · 六边形密度图 · 正相关样本" width="460">](../../Research_Plot_Atlas_v4/previews/python/hexbin_01.png) | 大规模点云密度<br><br>**实例 01**　正相关样本<br>每行一对输入和响应，第三列为分组编号 1–3。非分组图仅使用前两列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_hexbin.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_hexbin.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/hexbin_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/hexbin/01.csv) · [02](../../Research_Plot_Atlas_v4/data/hexbin/02.csv) · [03](../../Research_Plot_Atlas_v4/data/hexbin/03.csv) |

<a name="d06"></a>

### D06　边缘分布散点图

Joint plot · `joint` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/joint_01.png" alt="D06 · 边缘分布散点图 · 正相关样本" width="460">](../../Research_Plot_Atlas_v4/previews/python/joint_01.png) | 相关及边缘分布<br><br>**实例 01**　正相关样本<br>每行一对输入和响应，第三列为分组编号 1–3。非分组图仅使用前两列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_joint.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_joint.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/joint_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/joint/01.csv) · [02](../../Research_Plot_Atlas_v4/data/joint/02.csv) · [03](../../Research_Plot_Atlas_v4/data/joint/03.csv) |

<a name="d07"></a>

### D07　散点矩阵图

Pair plot · `pairplot` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/pairplot_01.png" alt="D07 · 散点矩阵图 · 正相关样本" width="460">](../../Research_Plot_Atlas_v4/previews/python/pairplot_01.png) | 多特征联合分布<br><br>**实例 01**　正相关样本<br>每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_pairplot.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_pairplot.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/pairplot_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/pairplot/01.csv) · [02](../../Research_Plot_Atlas_v4/data/pairplot/02.csv) · [03](../../Research_Plot_Atlas_v4/data/pairplot/03.csv) |

<a name="d08"></a>

### D08　相关性热图

Correlation heatmap · `correlation` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/correlation_01.png" alt="D08 · 相关性热图 · 正相关样本" width="460">](../../Research_Plot_Atlas_v4/previews/python/correlation_01.png) | 特征相关性<br><br>**实例 01**　正相关样本<br>每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_correlation.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_correlation.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/correlation_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/correlation/01.csv) · [02](../../Research_Plot_Atlas_v4/data/correlation/02.csv) · [03](../../Research_Plot_Atlas_v4/data/correlation/03.csv) |

<a name="d09"></a>

### D09　聚类热图

Cluster map · `clustermap` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/clustermap_01.png" alt="D09 · 聚类热图 · 正相关样本" width="460">](../../Research_Plot_Atlas_v4/previews/python/clustermap_01.png) | 行列层次聚类<br><br>**实例 01**　正相关样本<br>每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_clustermap.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_clustermap.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/clustermap_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/clustermap/01.csv) · [02](../../Research_Plot_Atlas_v4/data/clustermap/02.csv) · [03](../../Research_Plot_Atlas_v4/data/clustermap/03.csv) |

<a name="d10"></a>

### D10　三角相关热图与散点

Triangle correlation matrix and scatter · `triangular_heatmap` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/triangular_heatmap_02.png" alt="D10 · 三角相关热图与散点 · 负相关样本" width="460">](../../Research_Plot_Atlas_v4/previews/python/triangular_heatmap_02.png) | 下三角 Pearson 相关、上三角原始点、对角线直方图<br><br>**实例 02**　负相关样本<br>每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_triangular_heatmap.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_triangular_heatmap.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/triangular_heatmap_02.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/triangular_heatmap/01.csv) · [02](../../Research_Plot_Atlas_v4/data/triangular_heatmap/02.csv) · [03](../../Research_Plot_Atlas_v4/data/triangular_heatmap/03.csv) |

<a name="d11"></a>

### D11　气泡相关与数值矩阵

Bubble correlogram and coefficients · `bubble_corr` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/bubble_corr_03.png" alt="D11 · 气泡相关与数值矩阵 · 非线性样本" width="460">](../../Research_Plot_Atlas_v4/previews/python/bubble_corr_03.png) | 面积编码相关强度，逐对报告系数，对角线显示分布<br><br>**实例 03**　非线性样本<br>每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_bubble_corr.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_bubble_corr.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/bubble_corr_03.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/bubble_corr/01.csv) · [02](../../Research_Plot_Atlas_v4/data/bubble_corr/02.csv) · [03](../../Research_Plot_Atlas_v4/data/bubble_corr/03.csv) |

<a name="d12"></a>

### D12　雷达轮廓与指标读数

Radar and score matrix · `radar` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/radar_06.png" alt="D12 · 雷达轮廓与指标读数 · 导航与能耗评分" width="460">](../../Research_Plot_Atlas_v4/previews/python/radar_06.png) | 同向 0–1 评分，多方法雷达叠加，右侧矩阵可直接读数<br><br>**实例 06**　导航与能耗评分<br>每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_radar.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_radar.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/radar_06.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/radar/01.csv) · [02](../../Research_Plot_Atlas_v4/data/radar/02.csv) · [03](../../Research_Plot_Atlas_v4/data/radar/03.csv) · [04](../../Research_Plot_Atlas_v4/data/radar/04.csv) · [05](../../Research_Plot_Atlas_v4/data/radar/05.csv) · [06](../../Research_Plot_Atlas_v4/data/radar/06.csv) |

<a name="d13"></a>

### D13　平行坐标与逐项领先差

Parallel coordinates and gaps · `parallel` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/parallel_05.png" alt="D13 · 平行坐标与逐项领先差 · 巡检性能指标" width="460">](../../Research_Plot_Atlas_v4/previews/python/parallel_05.png) | 同向量表的指标轮廓与相对逐项最高分的差距<br><br>**实例 05**　巡检性能指标<br>每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_parallel.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_parallel.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/parallel_05.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/parallel/01.csv) · [02](../../Research_Plot_Atlas_v4/data/parallel/02.csv) · [03](../../Research_Plot_Atlas_v4/data/parallel/03.csv) · [04](../../Research_Plot_Atlas_v4/data/parallel/04.csv) · [05](../../Research_Plot_Atlas_v4/data/parallel/05.csv) · [06](../../Research_Plot_Atlas_v4/data/parallel/06.csv) |

<a name="d14"></a>

### D14　一致性界限与差值分布

Bland-Altman and difference histogram · `bland_altman` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/bland_altman_01.png" alt="D14 · 一致性界限与差值分布 · 固定正偏移" width="460">](../../Research_Plot_Atlas_v4/previews/python/bland_altman_01.png) | 偏倚、均值 ± 1.96 SD 一致性界限和差值频数<br><br>**实例 01**　固定正偏移<br>每行对应同一对象的前后测量。差值为后测减前测，配对重抽样按对象抽取。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_bland_altman.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_bland_altman.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/bland_altman_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/bland_altman/01.csv) · [02](../../Research_Plot_Atlas_v4/data/bland_altman/02.csv) · [03](../../Research_Plot_Atlas_v4/data/bland_altman/03.csv) |

<a name="d15"></a>

### D15　三元相图

Ternary plot · `ternary` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/ternary_01.png" alt="D15 · 三元相图 · 均衡配比" width="460">](../../Research_Plot_Atlas_v4/previews/python/ternary_01.png) | 三组分比例<br><br>**实例 01**　均衡配比<br>每行三个非负组分，程序归一化至总和 1。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_ternary.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_ternary.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/ternary_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/ternary/01.csv) · [02](../../Research_Plot_Atlas_v4/data/ternary/02.csv) · [03](../../Research_Plot_Atlas_v4/data/ternary/03.csv) |

<a name="d16"></a>

### D16　矩阵热图

Matrix heatmap · `matrix_heatmap` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/matrix_heatmap_01.png" alt="D16 · 矩阵热图 · 五个工况" width="460">](../../Research_Plot_Atlas_v4/previews/python/matrix_heatmap_01.png) | 工况×参数性能矩阵<br><br>**实例 01**　五个工况<br>行表示工况，列表示参数。色块是实际计数。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_matrix_heatmap.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_matrix_heatmap.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/matrix_heatmap_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/matrix_heatmap/01.csv) · [02](../../Research_Plot_Atlas_v4/data/matrix_heatmap/02.csv) · [03](../../Research_Plot_Atlas_v4/data/matrix_heatmap/03.csv) |

<a name="d17"></a>

### D17　二维密度等高线

2D KDE contour · `density_contour` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/density_contour_01.png" alt="D17 · 二维密度等高线 · 正相关样本" width="460">](../../Research_Plot_Atlas_v4/previews/python/density_contour_01.png) | 二维概率密度<br><br>**实例 01**　正相关样本<br>每行一对输入和响应，第三列为分组编号 1–3。非分组图仅使用前两列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_density_contour.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_density_contour.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/density_contour_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/density_contour/01.csv) · [02](../../Research_Plot_Atlas_v4/data/density_contour/02.csv) · [03](../../Research_Plot_Atlas_v4/data/density_contour/03.csv) |

<a name="d18"></a>

### D18　二维直方图

2D histogram · `hist2d` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/hist2d_01.png" alt="D18 · 二维直方图 · 正相关样本" width="460">](../../Research_Plot_Atlas_v4/previews/python/hist2d_01.png) | 二维样本计数<br><br>**实例 01**　正相关样本<br>每行一对输入和响应，第三列为分组编号 1–3。非分组图仅使用前两列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_hist2d.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_hist2d.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/hist2d_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/hist2d/01.csv) · [02](../../Research_Plot_Atlas_v4/data/hist2d/02.csv) · [03](../../Research_Plot_Atlas_v4/data/hist2d/03.csv) |

<a name="d19"></a>

### D19　分箱散点与箱内分布

Binned scatter and within-bin spread · `binned_scatter` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/binned_scatter_01.png" alt="D19 · 分箱散点与箱内分布 · 正相关样本" width="460">](../../Research_Plot_Atlas_v4/previews/python/binned_scatter_01.png) | 等频分箱，比较响应均值的 95% t 区间和每箱样本四分位数<br><br>**实例 01**　正相关样本<br>取前两列，按横轴排序后连续分为十组，前组优先多分一行。左图展示组均值 95% t 区间，右图展示中间 50% 样本。相同横坐标可能被分入相邻组。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_binned_scatter.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_binned_scatter.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/binned_scatter_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/binned_scatter/01.csv) · [02](../../Research_Plot_Atlas_v4/data/binned_scatter/02.csv) · [03](../../Research_Plot_Atlas_v4/data/binned_scatter/03.csv) |

<a name="d20"></a>

### D20　散点和边缘箱线图

Joint scatter with boxplots · `marginal_box` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/marginal_box_01.png" alt="D20 · 散点和边缘箱线图 · 正相关样本" width="460">](../../Research_Plot_Atlas_v4/previews/python/marginal_box_01.png) | 联合关系及边缘四分位数<br><br>**实例 01**　正相关样本<br>每行一对输入和响应，第三列为分组编号 1–3。非分组图仅使用前两列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_marginal_box.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_marginal_box.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/marginal_box_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/marginal_box/01.csv) · [02](../../Research_Plot_Atlas_v4/data/marginal_box/02.csv) · [03](../../Research_Plot_Atlas_v4/data/marginal_box/03.csv) |

<a name="d21"></a>

### D21　散点与覆盖椭圆

Covariance ellipses · `scatter_ellipse` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/scatter_ellipse_01.png" alt="D21 · 散点与覆盖椭圆 · 同向簇" width="460">](../../Research_Plot_Atlas_v4/previews/python/scatter_ellipse_01.png) | 用二维正态近似绘制每组 95% 数据椭圆<br><br>**实例 01**　同向簇<br>每行一对输入和响应，第三列为分组编号 1–3。非分组图仅使用前两列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_scatter_ellipse.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_scatter_ellipse.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/scatter_ellipse_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/scatter_ellipse/01.csv) · [02](../../Research_Plot_Atlas_v4/data/scatter_ellipse/02.csv) · [03](../../Research_Plot_Atlas_v4/data/scatter_ellipse/03.csv) |

<a name="d22"></a>

### D22　偏相关矩阵

Partial correlations · `partial_corr` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/partial_corr_01.png" alt="D22 · 偏相关矩阵 · 正相关样本" width="460">](../../Research_Plot_Atlas_v4/previews/python/partial_corr_01.png) | 从精度矩阵估计控制其他变量后的相关<br><br>**实例 01**　正相关样本<br>每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_partial_corr.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_partial_corr.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/partial_corr_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/partial_corr/01.csv) · [02](../../Research_Plot_Atlas_v4/data/partial_corr/02.csv) · [03](../../Research_Plot_Atlas_v4/data/partial_corr/03.csv) |

<a name="d23"></a>

### D23　混合相关矩阵图

Mixed correlogram · `correlogram` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/correlogram_01.png" alt="D23 · 混合相关矩阵图 · 正相关样本" width="460">](../../Research_Plot_Atlas_v4/previews/python/correlogram_01.png) | 上三角显示相关系数，下三角显示散点，对角显示分布<br><br>**实例 01**　正相关样本<br>每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_correlogram.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_correlogram.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/correlogram_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/correlogram/01.csv) · [02](../../Research_Plot_Atlas_v4/data/correlogram/02.csv) · [03](../../Research_Plot_Atlas_v4/data/correlogram/03.csv) |

<a name="d24"></a>

### D24　主成分双标图

PCA biplot · `pca_biplot` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/pca_biplot_01.png" alt="D24 · 主成分双标图 · 清晰分群" width="460">](../../Research_Plot_Atlas_v4/previews/python/pca_biplot_01.png) | 同时绘制标准化数据的主成分得分和载荷方向<br><br>**实例 01**　清晰分群<br>首列为类别编号 1–3，随后六列为合成特征。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_pca_biplot.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_pca_biplot.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/pca_biplot_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/pca_biplot/01.csv) · [02](../../Research_Plot_Atlas_v4/data/pca_biplot/02.csv) · [03](../../Research_Plot_Atlas_v4/data/pca_biplot/03.csv) |

<a name="d25"></a>

### D25　密度散点与回归指标

Density fit with agreement diagnostics · `density_fit` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/density_fit_01.png" alt="D25 · 密度散点与回归指标 · 紧密一致" width="460">](../../Research_Plot_Atlas_v4/previews/python/density_fit_01.png) | 以等宽格的观测数给散点着色，叠加回归线、恒等线与误差指标<br><br>**实例 01**　紧密一致<br>首列为参考测量，其余每列为一个模型的估计。颜色表示二维等宽分箱计数。偏差为估计减参考，决定系数来自含截距回归。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_density_fit.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_density_fit.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/density_fit_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/density_fit/01.csv) · [02](../../Research_Plot_Atlas_v4/data/density_fit/02.csv) · [03](../../Research_Plot_Atlas_v4/data/density_fit/03.csv) · [04](../../Research_Plot_Atlas_v4/data/density_fit/04.csv) · [05](../../Research_Plot_Atlas_v4/data/density_fit/05.csv) · [06](../../Research_Plot_Atlas_v4/data/density_fit/06.csv) |

<a name="d26"></a>

### D26　分组气泡与双图例

Categorical bubbles with a size key · `class_bubble` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/class_bubble_01.png" alt="D26 · 分组气泡与双图例 · 紧密一致" width="460">](../../Research_Plot_Atlas_v4/previews/python/class_bubble_01.png) | 用色相区分组别、点面积对应样本量，给出可核对的两套图例<br><br>**实例 01**　紧密一致<br>依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_class_bubble.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_class_bubble.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/class_bubble_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/class_bubble/01.csv) · [02](../../Research_Plot_Atlas_v4/data/class_bubble/02.csv) · [03](../../Research_Plot_Atlas_v4/data/class_bubble/03.csv) · [04](../../Research_Plot_Atlas_v4/data/class_bubble/04.csv) · [05](../../Research_Plot_Atlas_v4/data/class_bubble/05.csv) · [06](../../Research_Plot_Atlas_v4/data/class_bubble/06.csv) |

<a name="d27"></a>

### D27　同尺度分面雷达

Small-multiple radar charts · `radar_facets` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/radar_facets_04.png" alt="D27 · 同尺度分面雷达 · 多模型指标权衡" width="460">](../../Research_Plot_Atlas_v4/previews/python/radar_facets_04.png) | 逐个方案与相同的首行基线对照，各面板固定 0–1<br><br>**实例 04**　多模型指标权衡<br>每列为已同向化的 0–1 评分，越大越好。第一行为共同基线，其余为候选方案。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_radar_facets.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_radar_facets.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/radar_facets_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/radar_facets/01.csv) · [02](../../Research_Plot_Atlas_v4/data/radar_facets/02.csv) · [03](../../Research_Plot_Atlas_v4/data/radar_facets/03.csv) · [04](../../Research_Plot_Atlas_v4/data/radar_facets/04.csv) · [05](../../Research_Plot_Atlas_v4/data/radar_facets/05.csv) · [06](../../Research_Plot_Atlas_v4/data/radar_facets/06.csv) |

<a name="d28"></a>

### D28　重复测量四分位雷达

Quantile envelope radar · `radar_band` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/radar_band_04.png" alt="D28 · 重复测量四分位雷达 · 多模型指标权衡" width="460">](../../Research_Plot_Atlas_v4/previews/python/radar_band_04.png) | 同向评分的中位轮廓与四分位带，配逐指标原始点<br><br>**实例 04**　多模型指标权衡<br>每列为已同向化的 0–1 评分，越大越好。每行是一次重复测量；四分位带描述分布，并非置信区间。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_radar_band.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_radar_band.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/radar_band_04.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/radar_band/01.csv) · [02](../../Research_Plot_Atlas_v4/data/radar_band/02.csv) · [03](../../Research_Plot_Atlas_v4/data/radar_band/03.csv) · [04](../../Research_Plot_Atlas_v4/data/radar_band/04.csv) · [05](../../Research_Plot_Atlas_v4/data/radar_band/05.csv) · [06](../../Research_Plot_Atlas_v4/data/radar_band/06.csv) |

<a name="d29"></a>

### D29　两条件雷达与逐项差值

Paired radar with signed changes · `radar_delta` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/radar_delta_06.png" alt="D29 · 两条件雷达与逐项差值 · 导航与能耗评分" width="460">](../../Research_Plot_Atlas_v4/previews/python/radar_delta_06.png) | 保留两组完整轮廓，对齐逐项增减及数值<br><br>**实例 06**　导航与能耗评分<br>每列为已同向化的 0–1 评分，越大越好。两行依次为调整前、调整后。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_radar_delta.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_radar_delta.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/radar_delta_06.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/radar_delta/01.csv) · [02](../../Research_Plot_Atlas_v4/data/radar_delta/02.csv) · [03](../../Research_Plot_Atlas_v4/data/radar_delta/03.csv) · [04](../../Research_Plot_Atlas_v4/data/radar_delta/04.csv) · [05](../../Research_Plot_Atlas_v4/data/radar_delta/05.csv) · [06](../../Research_Plot_Atlas_v4/data/radar_delta/06.csv) |

<a name="d30"></a>

### D30　径向分组柱与读数表

Grouped polar bars and values · `radial_groups` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/radial_groups_06.png" alt="D30 · 径向分组柱与读数表 · 导航与能耗评分" width="460">](../../Research_Plot_Atlas_v4/previews/python/radial_groups_06.png) | 共用零点的成组径向柱，附同尺度精确读数<br><br>**实例 06**　导航与能耗评分<br>每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_radial_groups.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_radial_groups.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/radial_groups_06.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/radial_groups/01.csv) · [02](../../Research_Plot_Atlas_v4/data/radial_groups/02.csv) · [03](../../Research_Plot_Atlas_v4/data/radial_groups/03.csv) · [04](../../Research_Plot_Atlas_v4/data/radial_groups/04.csv) · [05](../../Research_Plot_Atlas_v4/data/radial_groups/05.csv) · [06](../../Research_Plot_Atlas_v4/data/radial_groups/06.csv) |

<a name="d31"></a>

### D31　目标雷达与缺口分解

Target radar and deficits · `radar_target` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/radar_target_05.png" alt="D31 · 目标雷达与缺口分解 · 巡检性能指标" width="460">](../../Research_Plot_Atlas_v4/previews/python/radar_target_05.png) | 首行为逐指标目标，逐方案对比超出量与缺口<br><br>**实例 05**　巡检性能指标<br>每列为已同向化的 0–1 评分，越大越好。第一行为每项预设目标，后两行为两个候选方案。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_radar_target.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_radar_target.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/radar_target_05.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/radar_target/01.csv) · [02](../../Research_Plot_Atlas_v4/data/radar_target/02.csv) · [03](../../Research_Plot_Atlas_v4/data/radar_target/03.csv) · [04](../../Research_Plot_Atlas_v4/data/radar_target/04.csv) · [05](../../Research_Plot_Atlas_v4/data/radar_target/05.csv) · [06](../../Research_Plot_Atlas_v4/data/radar_target/06.csv) |

<a name="d32"></a>

### D32　同心环热图与线性对照

Ring heatmap with profiles · `ring_heatmap` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/ring_heatmap_06.png" alt="D32 · 同心环热图与线性对照 · 导航与能耗评分" width="460">](../../Research_Plot_Atlas_v4/previews/python/ring_heatmap_06.png) | 同心层表示方法，扇区表示指标，旁列折线供精确比较<br><br>**实例 06**　导航与能耗评分<br>每列为已同向化的 0–1 评分，越大越好。每行一种方法，行名可用 names 指定。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_ring_heatmap.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_ring_heatmap.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/ring_heatmap_06.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/ring_heatmap/01.csv) · [02](../../Research_Plot_Atlas_v4/data/ring_heatmap/02.csv) · [03](../../Research_Plot_Atlas_v4/data/ring_heatmap/03.csv) · [04](../../Research_Plot_Atlas_v4/data/ring_heatmap/04.csv) · [05](../../Research_Plot_Atlas_v4/data/ring_heatmap/05.csv) · [06](../../Research_Plot_Atlas_v4/data/ring_heatmap/06.csv) |

[回到选图目录](README.md)
