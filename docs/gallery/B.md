# B · 曲线、时序与轨迹

**Time series and trajectories**　22 种图形 · 66 个实例

[全部类别](README.md) · [数据映射](../paper-plot.md) · [项目首页](../../README.md)

展示趋势、响应、轨迹和周期。 下方展示 Python 实绘示例。点缩略图查看原尺寸，点 MATLAB 预览核对另一种实现。所有数据为合成演示。直接映射仍需确认列名、单位与统计假设。

[B01](#b01) · [B02](#b02) · [B03](#b03) · [B04](#b04) · [B05](#b05) · [B06](#b06) · [B07](#b07) · [B08](#b08) · [B09](#b09) · [B10](#b10) · [B11](#b11) · [B12](#b12) · [B13](#b13) · [B14](#b14) · [B15](#b15) · [B16](#b16) · [B17](#b17) · [B18](#b18) · [B19](#b19) · [B20](#b20) · [B21](#b21) · [B22](#b22)

<a name="b01"></a>

### B01　多组折线图

Multi-line plot · `multiline` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/multiline_01.png" alt="B01 · 多组折线图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/multiline_01.png) | 多个算法变化趋势<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_multiline.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_multiline.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/multiline_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/multiline/01.csv) · [02](../../Research_Plot_Atlas_v4/data/multiline/02.csv) · [03](../../Research_Plot_Atlas_v4/data/multiline/03.csv) |

<a name="b02"></a>

### B02　函数曲线图

Function curve · `function_curve` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/function_curve_01.png" alt="B02 · 函数曲线图 · 低频衰减" width="460">](../../Research_Plot_Atlas_v4/previews/python/function_curve_01.png) | 解析物理模型曲线<br><br>**实例 01**　低频衰减<br>首列为时间，四列曲线来自不同衰减率的余弦函数。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_function_curve.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_function_curve.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/function_curve_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/function_curve/01.csv) · [02](../../Research_Plot_Atlas_v4/data/function_curve/02.csv) · [03](../../Research_Plot_Atlas_v4/data/function_curve/03.csv) |

<a name="b03"></a>

### B03　带标记折线图

Line with markers · `marker_line` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/marker_line_01.png" alt="B03 · 带标记折线图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/marker_line_01.png) | 离散试验点趋势<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_marker_line.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_marker_line.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/marker_line_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/marker_line/01.csv) · [02](../../Research_Plot_Atlas_v4/data/marker_line/02.csv) · [03](../../Research_Plot_Atlas_v4/data/marker_line/03.csv) |

<a name="b04"></a>

### B04　置信区间曲线图

Confidence band · `confidence_band` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/confidence_band_01.png" alt="B04 · 置信区间曲线图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/confidence_band_01.png) | 重复实验逐点 95% t 区间<br><br>**实例 01**　冲击与回稳<br>首列为时间，后续每 8 列为同一组的独立重复轨迹，共 3 组。保留每组的实际试次。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_confidence_band.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_confidence_band.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/confidence_band_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/confidence_band/01.csv) · [02](../../Research_Plot_Atlas_v4/data/confidence_band/02.csv) · [03](../../Research_Plot_Atlas_v4/data/confidence_band/03.csv) |

<a name="b05"></a>

### B05　局部放大图

Inset zoom · `inset_zoom` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/inset_zoom_01.png" alt="B05 · 局部放大图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/inset_zoom_01.png) | 碰撞瞬时或局部差异<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_inset_zoom.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_inset_zoom.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/inset_zoom_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/inset_zoom/01.csv) · [02](../../Research_Plot_Atlas_v4/data/inset_zoom/02.csv) · [03](../../Research_Plot_Atlas_v4/data/inset_zoom/03.csv) |

<a name="b06"></a>

### B06　面积图

Area chart · `area` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/area_01.png" alt="B06 · 面积图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/area_01.png) | 累积量或包络<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_area.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_area.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/area_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/area/01.csv) · [02](../../Research_Plot_Atlas_v4/data/area/02.csv) · [03](../../Research_Plot_Atlas_v4/data/area/03.csv) |

<a name="b07"></a>

### B07　阶梯命令与逐段积分

Steps and interval integrals · `step_plot` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/step_plot_03.png" alt="B07 · 阶梯命令与逐段积分 · 脉冲指令" width="460">](../../Research_Plot_Atlas_v4/previews/python/step_plot_03.png) | 显示设定值、各段积分和时间加权均值<br><br>**实例 03**　脉冲指令<br>每行是一次设定值及其起始时间，按右连续阶梯绘制，末行给出终止时刻。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_step_plot.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_step_plot.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/step_plot_03.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/step_plot/01.csv) · [02](../../Research_Plot_Atlas_v4/data/step_plot/02.csv) · [03](../../Research_Plot_Atlas_v4/data/step_plot/03.csv) |

<a name="b08"></a>

### B08　多通道堆叠时序

Stacked time series · `stacked_timeseries` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/stacked_timeseries_01.png" alt="B08 · 多通道堆叠时序 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/stacked_timeseries_01.png) | 六关节信号对齐对比<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_stacked_timeseries.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_stacked_timeseries.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/stacked_timeseries_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/stacked_timeseries/01.csv) · [02](../../Research_Plot_Atlas_v4/data/stacked_timeseries/02.csv) · [03](../../Research_Plot_Atlas_v4/data/stacked_timeseries/03.csv) |

<a name="b09"></a>

### B09　双纵轴与同步观测关系

Dual axes and paired measurements · `dual_axis` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/dual_axis_01.png" alt="B09 · 双纵轴与同步观测关系 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/dual_axis_01.png) | 保留电流与力的不同单位，另用同步散点展示两者关系及时间顺序<br><br>**实例 01**　冲击与回稳<br>第二列为电流，第三列为力。两轴单位不同，请避免按交点作定量比较。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_dual_axis.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_dual_axis.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/dual_axis_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/dual_axis/01.csv) · [02](../../Research_Plot_Atlas_v4/data/dual_axis/02.csv) · [03](../../Research_Plot_Atlas_v4/data/dual_axis/03.csv) |

<a name="b10"></a>

### B10　半对数曲线

Semilog plot · `semilog` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/semilog_01.png" alt="B10 · 半对数曲线 · 多速率衰减" width="460">](../../Research_Plot_Atlas_v4/previews/python/semilog_01.png) | 泄漏和收敛<br><br>**实例 01**　多速率衰减<br>正值误差随尺度或迭代变化，首列是横坐标。对数轴要求正数。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_semilog.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_semilog.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/semilog_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/semilog/01.csv) · [02](../../Research_Plot_Atlas_v4/data/semilog/02.csv) · [03](../../Research_Plot_Atlas_v4/data/semilog/03.csv) |

<a name="b11"></a>

### B11　双对数曲线

Log-log plot · `loglog` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/loglog_01.png" alt="B11 · 双对数曲线 · 多速率衰减" width="460">](../../Research_Plot_Atlas_v4/previews/python/loglog_01.png) | 幂律拟合<br><br>**实例 01**　多速率衰减<br>正值误差随尺度或迭代变化，首列是横坐标。对数轴要求正数。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_loglog.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_loglog.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/loglog_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/loglog/01.csv) · [02](../../Research_Plot_Atlas_v4/data/loglog/02.csv) · [03](../../Research_Plot_Atlas_v4/data/loglog/03.csv) |

<a name="b12"></a>

### B12　扇形区间图

Uncertainty fan chart · `fan_chart` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/fan_chart_01.png" alt="B12 · 扇形区间图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/fan_chart_01.png) | 多次轨迹的中央 50%、80% 与 95% 样本范围<br><br>**实例 01**　冲击与回稳<br>首列为时间，后续每 40 列为同一组的独立重复轨迹，共 1 组。保留每组的实际试次。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_fan_chart.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_fan_chart.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/fan_chart_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/fan_chart/01.csv) · [02](../../Research_Plot_Atlas_v4/data/fan_chart/02.csv) · [03](../../Research_Plot_Atlas_v4/data/fan_chart/03.csv) |

<a name="b13"></a>

### B13　残差时序图

Residual time series · `residual_curve` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/residual_curve_01.png" alt="B13 · 残差时序图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/residual_curve_01.png) | 预测偏差随时间<br><br>**实例 01**　冲击与回稳<br>残差按观测值减预测值计算。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_residual_curve.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_residual_curve.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/residual_curve_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/residual_curve/01.csv) · [02](../../Research_Plot_Atlas_v4/data/residual_curve/02.csv) · [03](../../Research_Plot_Atlas_v4/data/residual_curve/03.csv) |

<a name="b14"></a>

### B14　二维轨迹对比图

2D trajectory · `trajectory2d` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/trajectory2d_01.png" alt="B14 · 二维轨迹对比图 · 单周轨迹" width="460">](../../Research_Plot_Atlas_v4/previews/python/trajectory2d_01.png) | 参考与跟踪路径<br><br>**实例 01**　单周轨迹<br>按时间顺序输入参考与测量的位置，单位为米。二维图只取平面坐标。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_trajectory2d.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_trajectory2d.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/trajectory2d_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/trajectory2d/01.csv) · [02](../../Research_Plot_Atlas_v4/data/trajectory2d/02.csv) · [03](../../Research_Plot_Atlas_v4/data/trajectory2d/03.csv) |

<a name="b15"></a>

### B15　移动均值与局部波动

Moving mean and local variation · `rolling_trend` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/rolling_trend_01.png" alt="B15 · 移动均值与局部波动 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/rolling_trend_01.png) | 15 点居中移动均值及样本标准差带，下方对齐原值与局部均值的差<br><br>**实例 01**　冲击与回稳<br>第一列时间递增，第二列为观测值。以 15 个样本为居中窗口，带宽为窗口内一个样本标准差。两端无法形成完整窗口的点不参与计算。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_rolling_trend.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_rolling_trend.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/rolling_trend_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/rolling_trend/01.csv) · [02](../../Research_Plot_Atlas_v4/data/rolling_trend/02.csv) · [03](../../Research_Plot_Atlas_v4/data/rolling_trend/03.csv) |

<a name="b16"></a>

### B16　事件栅格与边际频数

Event raster and counts · `event_raster` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/event_raster_01.png" alt="B16 · 事件栅格与边际频数 · 6 次试验" width="460">](../../Research_Plot_Atlas_v4/previews/python/event_raster_01.png) | 时间直方图和各试次计数对应到单个事件<br><br>**实例 01**　6 次试验<br>每行一个事件，首列为试次编号，次列为发生时间。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_event_raster.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_event_raster.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/event_raster_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/event_raster/01.csv) · [02](../../Research_Plot_Atlas_v4/data/event_raster/02.csv) · [03](../../Research_Plot_Atlas_v4/data/event_raster/03.csv) |

<a name="b17"></a>

### B17　自相关图

Autocorrelation plot · `autocorrelation` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/autocorrelation_01.png" alt="B17 · 自相关图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/autocorrelation_01.png) | 序列周期及依赖<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_autocorrelation.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_autocorrelation.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/autocorrelation_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/autocorrelation/01.csv) · [02](../../Research_Plot_Atlas_v4/data/autocorrelation/02.csv) · [03](../../Research_Plot_Atlas_v4/data/autocorrelation/03.csv) |

<a name="b18"></a>

### B18　断轴曲线图

Broken-axis line plot · `broken_axis` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/broken_axis_01.png" alt="B18 · 断轴曲线图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/broken_axis_01.png) | 明确分隔的量级区间<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_broken_axis.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_broken_axis.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/broken_axis_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/broken_axis/01.csv) · [02](../../Research_Plot_Atlas_v4/data/broken_axis/02.csv) · [03](../../Research_Plot_Atlas_v4/data/broken_axis/03.csv) |

<a name="b19"></a>

### B19　折叠分层时序图

Horizon graph · `horizon` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/horizon_01.png" alt="B19 · 折叠分层时序图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/horizon_01.png) | 将正负波动按幅度折叠成同高色带，压缩纵向空间<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_horizon.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_horizon.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/horizon_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/horizon/01.csv) · [02](../../Research_Plot_Atlas_v4/data/horizon/02.csv) · [03](../../Research_Plot_Atlas_v4/data/horizon/03.csv) |

<a name="b20"></a>

### B20　滑窗滞后相关热图

Moving lag correlation · `lead_lag` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/lead_lag_01.png" alt="B20 · 滑窗滞后相关热图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/lead_lag_01.png) | 在多个时间窗内估计两路信号的滞后相关<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_lead_lag.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_lead_lag.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/lead_lag_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/lead_lag/01.csv) · [02](../../Research_Plot_Atlas_v4/data/lead_lag/02.csv) · [03](../../Research_Plot_Atlas_v4/data/lead_lag/03.csv) |

<a name="b21"></a>

### B21　双曲线差值填充图

Signed difference area · `difference_fill` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/difference_fill_01.png" alt="B21 · 双曲线差值填充图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/difference_fill_01.png) | 用两种填充区分正负差值<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_difference_fill.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_difference_fill.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/difference_fill_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/difference_fill/01.csv) · [02](../../Research_Plot_Atlas_v4/data/difference_fill/02.csv) · [03](../../Research_Plot_Atlas_v4/data/difference_fill/03.csv) |

<a name="b22"></a>

### B22　李萨如轨迹与时间编码

Time-coded Lissajous · `lissajous` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/lissajous_01.png" alt="B22 · 李萨如轨迹与时间编码 · 单周轨迹" width="460">](../../Research_Plot_Atlas_v4/previews/python/lissajous_01.png) | 用颜色标明轨迹随时间的前进方向<br><br>**实例 01**　单周轨迹<br>按时间顺序输入参考与测量的位置，单位为米。二维图只取平面坐标。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_lissajous.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_lissajous.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/lissajous_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/lissajous/01.csv) · [02](../../Research_Plot_Atlas_v4/data/lissajous/02.csv) · [03](../../Research_Plot_Atlas_v4/data/lissajous/03.csv) |

[回到选图目录](README.md)
