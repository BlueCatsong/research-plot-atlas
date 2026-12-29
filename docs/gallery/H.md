# H · 高级复合与扩展

**Advanced layouts**　10 种图形 · 30 个实例

[全部类别](README.md) · [数据映射](../paper-plot.md) · [项目首页](../../README.md)

用复合布局展示局部结构。 下方展示 Python 实绘示例。点缩略图查看原尺寸，点 MATLAB 预览核对另一种实现。所有数据为合成演示。直接映射仍需确认列名、单位与统计假设。

[H01](#h01) · [H02](#h02) · [H03](#h03) · [H04](#h04) · [H05](#h05) · [H06](#h06) · [H07](#h07) · [H08](#h08) · [H09](#h09) · [H10](#h10)

<a name="h01"></a>

### H01　小倍数面板图

Small multiples · `small_multiples` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/small_multiples_01.png" alt="H01 · 小倍数面板图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/small_multiples_01.png) | 多工况共享坐标轴<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_small_multiples.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_small_multiples.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/small_multiples_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/small_multiples/01.csv) · [02](../../Research_Plot_Atlas_v4/data/small_multiples/02.csv) · [03](../../Research_Plot_Atlas_v4/data/small_multiples/03.csv) |

<a name="h02"></a>

### H02　测量剖面与区间

Profile with uncertainty · `profile_band` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/profile_band_01.png" alt="H02 · 测量剖面与区间 · 偏置单峰" width="460">](../../Research_Plot_Atlas_v4/previews/python/profile_band_01.png) | 物理剖面与误差区间<br><br>**实例 01**　偏置单峰<br>规则网格长表，先固定 Y 再递增 X。每个位置仅一行，后续列为标量或向量的两个分量。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_profile_band.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_profile_band.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/profile_band_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/profile_band/01.csv) · [02](../../Research_Plot_Atlas_v4/data/profile_band/02.csv) · [03](../../Research_Plot_Atlas_v4/data/profile_band/03.csv) |

<a name="h03"></a>

### H03　时域与频域组合图

Time–frequency panels · `spectrum_time_combo` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/spectrum_time_combo_01.png" alt="H03 · 时域与频域组合图 · 低频主峰" width="460">](../../Research_Plot_Atlas_v4/previews/python/spectrum_time_combo_01.png) | 信号响应和频谱联动<br><br>**实例 01**　低频主峰<br>首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_spectrum_time_combo.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_spectrum_time_combo.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/spectrum_time_combo_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/spectrum_time_combo/01.csv) · [02](../../Research_Plot_Atlas_v4/data/spectrum_time_combo/02.csv) · [03](../../Research_Plot_Atlas_v4/data/spectrum_time_combo/03.csv) |

<a name="h04"></a>

### H04　事件时间轴与持续时间

Timeline and duration bars · `interval_timeline` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/interval_timeline_03.png" alt="H04 · 事件时间轴与持续时间 · 10 个时间段" width="460">](../../Research_Plot_Atlas_v4/previews/python/interval_timeline_03.png) | 每项的起止区间与时长直接对齐<br><br>**实例 03**　10 个时间段<br>每行一个事件，开始时刻必须早于结束时刻。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_interval_timeline.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_interval_timeline.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/interval_timeline_03.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/interval_timeline/01.csv) · [02](../../Research_Plot_Atlas_v4/data/interval_timeline/02.csv) · [03](../../Research_Plot_Atlas_v4/data/interval_timeline/03.csv) |

<a name="h05"></a>

### H05　日历热图

Calendar heatmap · `calendar_heatmap` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/calendar_heatmap_01.png" alt="H05 · 日历热图 · 稀疏记录" width="460">](../../Research_Plot_Atlas_v4/previews/python/calendar_heatmap_01.png) | 实验日程和运行次数<br><br>**实例 01**　稀疏记录<br>每行一周，从周一到周日录入事件计数。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_calendar_heatmap.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_calendar_heatmap.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/calendar_heatmap_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/calendar_heatmap/01.csv) · [02](../../Research_Plot_Atlas_v4/data/calendar_heatmap/02.csv) · [03](../../Research_Plot_Atlas_v4/data/calendar_heatmap/03.csv) |

<a name="h06"></a>

### H06　方向玫瑰与角度直方图

Rose and angular histogram · `polar_hist` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/polar_hist_01.png" alt="H06 · 方向玫瑰与角度直方图 · 东北方向" width="460">](../../Research_Plot_Atlas_v4/previews/python/polar_hist_01.png) | 同一分箱的方向分布与角度频数，零度向右、逆时针增加<br><br>**实例 01**　东北方向<br>各行是方向角，单位 rad，逆时针为正，右方为零。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_polar_hist.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_polar_hist.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/polar_hist_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/polar_hist/01.csv) · [02](../../Research_Plot_Atlas_v4/data/polar_hist/02.csv) · [03](../../Research_Plot_Atlas_v4/data/polar_hist/03.csv) |

<a name="h07"></a>

### H07　等高线投影曲面

Surface with contour projection · `contour_surface` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/contour_surface_01.png" alt="H07 · 等高线投影曲面 · 偏置单峰" width="460">](../../Research_Plot_Atlas_v4/previews/python/contour_surface_01.png) | 三维与二维联合表示<br><br>**实例 01**　偏置单峰<br>规则网格长表，先固定 Y 再递增 X。每个位置仅一行，后续列为标量或向量的两个分量。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_contour_surface.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_contour_surface.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/contour_surface_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/contour_surface/01.csv) · [02](../../Research_Plot_Atlas_v4/data/contour_surface/02.csv) · [03](../../Research_Plot_Atlas_v4/data/contour_surface/03.csv) |

<a name="h08"></a>

### H08　回归诊断多面板

Regression diagnostics · `qq_residual` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/qq_residual_01.png" alt="H08 · 回归诊断多面板 · 同方差噪声" width="460">](../../Research_Plot_Atlas_v4/previews/python/qq_residual_01.png) | 残差、Q-Q、预测一致性<br><br>**实例 01**　同方差噪声<br>每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_qq_residual.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_qq_residual.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/qq_residual_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/qq_residual/01.csv) · [02](../../Research_Plot_Atlas_v4/data/qq_residual/02.csv) · [03](../../Research_Plot_Atlas_v4/data/qq_residual/03.csv) |

<a name="h09"></a>

### H09　热图与行列汇总

Heatmap with marginal totals · `matrix_tracks` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/matrix_tracks_01.png" alt="H09 · 热图与行列汇总 · 五个工况" width="460">](../../Research_Plot_Atlas_v4/previews/python/matrix_tracks_01.png) | 将矩阵与行总量、列总量精确对齐<br><br>**实例 01**　五个工况<br>行表示工况，列表示参数。色块是实际计数。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_matrix_tracks.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_matrix_tracks.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/matrix_tracks_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/matrix_tracks/01.csv) · [02](../../Research_Plot_Atlas_v4/data/matrix_tracks/02.csv) · [03](../../Research_Plot_Atlas_v4/data/matrix_tracks/03.csv) |

<a name="h10"></a>

### H10　散点簇与局部放大

Scatter detail window · `scatter_zoom` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/scatter_zoom_01.png" alt="H10 · 散点簇与局部放大 · 同向簇" width="460">](../../Research_Plot_Atlas_v4/previews/python/scatter_zoom_01.png) | 框选密集区域并放大局部分布<br><br>**实例 01**　同向簇<br>每行一对输入和响应，第三列为分组编号 1–3。非分组图仅使用前两列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_scatter_zoom.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_scatter_zoom.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/scatter_zoom_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/scatter_zoom/01.csv) · [02](../../Research_Plot_Atlas_v4/data/scatter_zoom/02.csv) · [03](../../Research_Plot_Atlas_v4/data/scatter_zoom/03.csv) |

[回到选图目录](README.md)
