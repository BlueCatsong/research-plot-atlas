# I · 多源折线与放大

**Multiple series and zooms**　34 种图形 · 204 个实例

[全部类别](README.md) · [数据映射](../paper-plot.md) · [项目首页](../../README.md)

一图展示多路信号、峰值、时窗及放大区。 下方展示 Python 实绘示例。点缩略图查看原尺寸，点 MATLAB 预览核对另一种实现。所有数据为合成演示。直接映射仍需确认列名、单位与统计假设。

[I01](#i01) · [I02](#i02) · [I03](#i03) · [I04](#i04) · [I05](#i05) · [I06](#i06) · [I07](#i07) · [I08](#i08) · [I09](#i09) · [I10](#i10) · [I11](#i11) · [I12](#i12) · [I13](#i13) · [I14](#i14) · [I15](#i15) · [I16](#i16) · [I17](#i17) · [I18](#i18) · [I19](#i19) · [I20](#i20) · [I21](#i21) · [I22](#i22) · [I23](#i23) · [I24](#i24) · [I25](#i25) · [I26](#i26) · [I27](#i27) · [I28](#i28) · [I29](#i29) · [I30](#i30) · [I31](#i31) · [I32](#i32) · [I33](#i33) · [I34](#i34)

<a name="i01"></a>

### I01　双窗局部放大折线图

Twin zoom windows · `zoom_dual` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/zoom_dual_01.png" alt="I01 · 双窗局部放大折线图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/zoom_dual_01.png) | 在同一张图中比较瞬态尖峰和稳定段的细微差异<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_zoom_dual.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_zoom_dual.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/zoom_dual_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/zoom_dual/01.csv) · [02](../../Research_Plot_Atlas_v4/data/zoom_dual/02.csv) · [03](../../Research_Plot_Atlas_v4/data/zoom_dual/03.csv) · [04](../../Research_Plot_Atlas_v4/data/zoom_dual/04.csv) · [05](../../Research_Plot_Atlas_v4/data/zoom_dual/05.csv) · [06](../../Research_Plot_Atlas_v4/data/zoom_dual/06.csv) |

<a name="i02"></a>

### I02　多源峰值追踪图

Labelled multi-peak traces · `multipeak` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/multipeak_01.png" alt="I02 · 多源峰值追踪图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/multipeak_01.png) | 分离峰值点和数值标签，比较各通道的最大响应<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_multipeak.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_multipeak.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/multipeak_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/multipeak/01.csv) · [02](../../Research_Plot_Atlas_v4/data/multipeak/02.csv) · [03](../../Research_Plot_Atlas_v4/data/multipeak/03.csv) · [04](../../Research_Plot_Atlas_v4/data/multipeak/04.csv) · [05](../../Research_Plot_Atlas_v4/data/multipeak/05.csv) · [06](../../Research_Plot_Atlas_v4/data/multipeak/06.csv) |

<a name="i03"></a>

### I03　总览与分段放大图

Overview and detail strips · `zoom_stack` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/zoom_stack_01.png" alt="I03 · 总览与分段放大图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/zoom_stack_01.png) | 主图标出两个时间段，下方并排展开细节<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_zoom_stack.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_zoom_stack.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/zoom_stack_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/zoom_stack/01.csv) · [02](../../Research_Plot_Atlas_v4/data/zoom_stack/02.csv) · [03](../../Research_Plot_Atlas_v4/data/zoom_stack/03.csv) · [04](../../Research_Plot_Atlas_v4/data/zoom_stack/04.csv) · [05](../../Research_Plot_Atlas_v4/data/zoom_stack/05.csv) · [06](../../Research_Plot_Atlas_v4/data/zoom_stack/06.csv) |

<a name="i04"></a>

### I04　曲线末端直标图

Direct end labels · `end_label` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/end_label_01.png" alt="I04 · 曲线末端直标图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/end_label_01.png) | 错开相邻末端文字，快速识别密集曲线<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_end_label.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_end_label.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/end_label_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/end_label/01.csv) · [02](../../Research_Plot_Atlas_v4/data/end_label/02.csv) · [03](../../Research_Plot_Atlas_v4/data/end_label/03.csv) · [04](../../Research_Plot_Atlas_v4/data/end_label/04.csv) · [05](../../Research_Plot_Atlas_v4/data/end_label/05.csv) · [06](../../Research_Plot_Atlas_v4/data/end_label/06.csv) |

<a name="i05"></a>

### I05　多源线型与点标记图

Multi-source line and marker plot · `multi_style` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/multi_style_01.png" alt="I05 · 多源线型与点标记图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/multi_style_01.png) | 用颜色、线型和错位标记共同编码多路传感器<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_multi_style.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_multi_style.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/multi_style_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/multi_style/01.csv) · [02](../../Research_Plot_Atlas_v4/data/multi_style/02.csv) · [03](../../Research_Plot_Atlas_v4/data/multi_style/03.csv) · [04](../../Research_Plot_Atlas_v4/data/multi_style/04.csv) · [05](../../Research_Plot_Atlas_v4/data/multi_style/05.csv) · [06](../../Research_Plot_Atlas_v4/data/multi_style/06.csv) |

<a name="i06"></a>

### I06　多源基线偏差图

Deviation from a reference · `relative_base` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/relative_base_01.png" alt="I06 · 多源基线偏差图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/relative_base_01.png) | 共用时间轴显示绝对值和相对首通道的偏差<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_relative_base.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_relative_base.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/relative_base_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/relative_base/01.csv) · [02](../../Research_Plot_Atlas_v4/data/relative_base/02.csv) · [03](../../Research_Plot_Atlas_v4/data/relative_base/03.csv) · [04](../../Research_Plot_Atlas_v4/data/relative_base/04.csv) · [05](../../Research_Plot_Atlas_v4/data/relative_base/05.csv) · [06](../../Research_Plot_Atlas_v4/data/relative_base/06.csv) |

<a name="i07"></a>

### I07　多源包络与中心线

Range and median bundle · `envelope_bundle` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/envelope_bundle_01.png" alt="I07 · 多源包络与中心线 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/envelope_bundle_01.png) | 用逐时刻极差和四分位带概括多条同步曲线<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_envelope_bundle.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_envelope_bundle.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/envelope_bundle_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/envelope_bundle/01.csv) · [02](../../Research_Plot_Atlas_v4/data/envelope_bundle/02.csv) · [03](../../Research_Plot_Atlas_v4/data/envelope_bundle/03.csv) · [04](../../Research_Plot_Atlas_v4/data/envelope_bundle/04.csv) · [05](../../Research_Plot_Atlas_v4/data/envelope_bundle/05.csv) · [06](../../Research_Plot_Atlas_v4/data/envelope_bundle/06.csv) |

<a name="i08"></a>

### I08　越限区间标注图

Threshold excursions · `threshold_window` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/threshold_window_01.png" alt="I08 · 越限区间标注图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/threshold_window_01.png) | 给出报警线，突出首通道越限片段及首次越限时刻<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_threshold_window.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_threshold_window.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/threshold_window_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/threshold_window/01.csv) · [02](../../Research_Plot_Atlas_v4/data/threshold_window/02.csv) · [03](../../Research_Plot_Atlas_v4/data/threshold_window/03.csv) · [04](../../Research_Plot_Atlas_v4/data/threshold_window/04.csv) · [05](../../Research_Plot_Atlas_v4/data/threshold_window/05.csv) · [06](../../Research_Plot_Atlas_v4/data/threshold_window/06.csv) |

<a name="i09"></a>

### I09　同基期指数折线图

Indexed trajectories · `index_lines` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/index_lines_01.png" alt="I09 · 同基期指数折线图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/index_lines_01.png) | 以各通道起点为 100 比较相对变化，起点不能为零<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_index_lines.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_index_lines.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/index_lines_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/index_lines/01.csv) · [02](../../Research_Plot_Atlas_v4/data/index_lines/02.csv) · [03](../../Research_Plot_Atlas_v4/data/index_lines/03.csv) · [04](../../Research_Plot_Atlas_v4/data/index_lines/04.csv) · [05](../../Research_Plot_Atlas_v4/data/index_lines/05.csv) · [06](../../Research_Plot_Atlas_v4/data/index_lines/06.csv) |

<a name="i10"></a>

### I10　缺测区间折线图

Gaps and missing samples · `line_gaps` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/line_gaps_01.png" alt="I10 · 缺测区间折线图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/line_gaps_01.png) | 缺测保留断线，标记每个中断边界<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。缺失值填 NaN，曲线在缺口断开。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_line_gaps.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_line_gaps.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/line_gaps_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/line_gaps/01.csv) · [02](../../Research_Plot_Atlas_v4/data/line_gaps/02.csv) · [03](../../Research_Plot_Atlas_v4/data/line_gaps/03.csv) · [04](../../Research_Plot_Atlas_v4/data/line_gaps/04.csv) · [05](../../Research_Plot_Atlas_v4/data/line_gaps/05.csv) · [06](../../Research_Plot_Atlas_v4/data/line_gaps/06.csv) |

<a name="i11"></a>

### I11　异步传感器采样图

Asynchronous samples · `async_lines` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/async_lines_01.png" alt="I11 · 异步传感器采样图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/async_lines_01.png) | 以各自的时间戳展示不同采样频率，不强行对齐<br><br>**实例 01**　冲击与回稳<br>每两列为一组时间和测量值，短列末尾填 NaN，各组保持原采样时间。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_async_lines.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_async_lines.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/async_lines_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/async_lines/01.csv) · [02](../../Research_Plot_Atlas_v4/data/async_lines/02.csv) · [03](../../Research_Plot_Atlas_v4/data/async_lines/03.csv) · [04](../../Research_Plot_Atlas_v4/data/async_lines/04.csv) · [05](../../Research_Plot_Atlas_v4/data/async_lines/05.csv) · [06](../../Research_Plot_Atlas_v4/data/async_lines/06.csv) |

<a name="i12"></a>

### I12　峰值对齐前后图

Peak registration · `align_peak` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/align_peak_01.png" alt="I12 · 峰值对齐前后图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/align_peak_01.png) | 对齐每条曲线的主峰，观察滞后和响应形状<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_align_peak.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_align_peak.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/align_peak_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/align_peak/01.csv) · [02](../../Research_Plot_Atlas_v4/data/align_peak/02.csv) · [03](../../Research_Plot_Atlas_v4/data/align_peak/03.csv) · [04](../../Research_Plot_Atlas_v4/data/align_peak/04.csv) · [05](../../Research_Plot_Atlas_v4/data/align_peak/05.csv) · [06](../../Research_Plot_Atlas_v4/data/align_peak/06.csv) |

<a name="i13"></a>

### I13　等距错层多通道图

Offset strip traces · `cascade_lines` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/cascade_lines_01.png" alt="I13 · 等距错层多通道图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/cascade_lines_01.png) | 中心化后纵向错开，保留共用时间轴与幅值比例<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_cascade_lines.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_cascade_lines.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/cascade_lines_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/cascade_lines/01.csv) · [02](../../Research_Plot_Atlas_v4/data/cascade_lines/02.csv) · [03](../../Research_Plot_Atlas_v4/data/cascade_lines/03.csv) · [04](../../Research_Plot_Atlas_v4/data/cascade_lines/04.csv) · [05](../../Research_Plot_Atlas_v4/data/cascade_lines/05.csv) · [06](../../Research_Plot_Atlas_v4/data/cascade_lines/06.csv) |

<a name="i14"></a>

### I14　单路高亮与背景曲线

Focus and context · `focus_context` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/focus_context_01.png" alt="I14 · 单路高亮与背景曲线 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/focus_context_01.png) | 保留全部对照趋势，强调选定通道与背景中位数<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_focus_context.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_focus_context.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/focus_context_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/focus_context/01.csv) · [02](../../Research_Plot_Atlas_v4/data/focus_context/02.csv) · [03](../../Research_Plot_Atlas_v4/data/focus_context/03.csv) · [04](../../Research_Plot_Atlas_v4/data/focus_context/04.csv) · [05](../../Research_Plot_Atlas_v4/data/focus_context/05.csv) · [06](../../Research_Plot_Atlas_v4/data/focus_context/06.csv) |

<a name="i15"></a>

### I15　分面多源对照图

One channel per panel · `line_facet` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/line_facet_01.png" alt="I15 · 分面多源对照图 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/line_facet_01.png) | 各个子图共享纵轴范围，并叠加总体中位数<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_line_facet.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_line_facet.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/line_facet_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/line_facet/01.csv) · [02](../../Research_Plot_Atlas_v4/data/line_facet/02.csv) · [03](../../Research_Plot_Atlas_v4/data/line_facet/03.csv) · [04](../../Research_Plot_Atlas_v4/data/line_facet/04.csv) · [05](../../Research_Plot_Atlas_v4/data/line_facet/05.csv) · [06](../../Research_Plot_Atlas_v4/data/line_facet/06.csv) |

<a name="i16"></a>

### I16　重复测量误差棒折线

Replicate means with SD · `interval_lines` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/interval_lines_01.png" alt="I16 · 重复测量误差棒折线 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/interval_lines_01.png) | 按采样点显示重复试验均值和样本标准差<br><br>**实例 01**　冲击与回稳<br>首列为时间，后续每 8 列为同一组的独立重复轨迹，共 3 组。保留每组的实际试次。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_interval_lines.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_interval_lines.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/interval_lines_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/interval_lines/01.csv) · [02](../../Research_Plot_Atlas_v4/data/interval_lines/02.csv) · [03](../../Research_Plot_Atlas_v4/data/interval_lines/03.csv) · [04](../../Research_Plot_Atlas_v4/data/interval_lines/04.csv) · [05](../../Research_Plot_Atlas_v4/data/interval_lines/05.csv) · [06](../../Research_Plot_Atlas_v4/data/interval_lines/06.csv) |

<a name="i17"></a>

### I17　多组均值与置信带

Pointwise t intervals · `multi_ci` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/multi_ci_01.png" alt="I17 · 多组均值与置信带 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/multi_ci_01.png) | 重复测量的逐点双侧 95% t 区间，非同时置信带<br><br>**实例 01**　冲击与回稳<br>首列为时间，后续每 8 列为同一组的独立重复轨迹，共 3 组。保留每组的实际试次。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_multi_ci.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_multi_ci.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/multi_ci_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/multi_ci/01.csv) · [02](../../Research_Plot_Atlas_v4/data/multi_ci/02.csv) · [03](../../Research_Plot_Atlas_v4/data/multi_ci/03.csv) · [04](../../Research_Plot_Atlas_v4/data/multi_ci/04.csv) · [05](../../Research_Plot_Atlas_v4/data/multi_ci/05.csv) · [06](../../Research_Plot_Atlas_v4/data/multi_ci/06.csv) |

<a name="i18"></a>

### I18　多次试验轨迹与均值

Ensemble trajectories · `ensemble_lines` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/ensemble_lines_01.png" alt="I18 · 多次试验轨迹与均值 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/ensemble_lines_01.png) | 展示各次轨迹，突出每组均值及重复次数<br><br>**实例 01**　冲击与回稳<br>首列为时间，后续每 8 列为同一组的独立重复轨迹，共 3 组。保留每组的实际试次。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_ensemble_lines.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_ensemble_lines.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/ensemble_lines_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/ensemble_lines/01.csv) · [02](../../Research_Plot_Atlas_v4/data/ensemble_lines/02.csv) · [03](../../Research_Plot_Atlas_v4/data/ensemble_lines/03.csv) · [04](../../Research_Plot_Atlas_v4/data/ensemble_lines/04.csv) · [05](../../Research_Plot_Atlas_v4/data/ensemble_lines/05.csv) · [06](../../Research_Plot_Atlas_v4/data/ensemble_lines/06.csv) |

<a name="i19"></a>

### I19　收敛尾部放大图

Log convergence with tail zoom · `log_tail` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/log_tail_01.png" alt="I19 · 收敛尾部放大图 · 多速率衰减" width="460">](../../Research_Plot_Atlas_v4/previews/python/log_tail_01.png) | 对数纵轴比较多算法误差，放大末段的收敛差异<br><br>**实例 01**　多速率衰减<br>正值误差随尺度或迭代变化，首列是横坐标。对数轴要求正数。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_log_tail.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_log_tail.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/log_tail_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/log_tail/01.csv) · [02](../../Research_Plot_Atlas_v4/data/log_tail/02.csv) · [03](../../Research_Plot_Atlas_v4/data/log_tail/03.csv) · [04](../../Research_Plot_Atlas_v4/data/log_tail/04.csv) · [05](../../Research_Plot_Atlas_v4/data/log_tail/05.csv) · [06](../../Research_Plot_Atlas_v4/data/log_tail/06.csv) |

<a name="i20"></a>

### I20　交叉点与领先区间

Crossings and lead intervals · `cross_lines` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/cross_lines_01.png" alt="I20 · 交叉点与领先区间 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/cross_lines_01.png) | 比较两条曲线领先区间，线性插值定位交点<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_cross_lines.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_cross_lines.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/cross_lines_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/cross_lines/01.csv) · [02](../../Research_Plot_Atlas_v4/data/cross_lines/02.csv) · [03](../../Research_Plot_Atlas_v4/data/cross_lines/03.csv) · [04](../../Research_Plot_Atlas_v4/data/cross_lines/04.csv) · [05](../../Research_Plot_Atlas_v4/data/cross_lines/05.csv) · [06](../../Research_Plot_Atlas_v4/data/cross_lines/06.csv) |

<a name="i21"></a>

### I21　动态排名与原始读数

Rank traces and measured values · `rank_trace` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/rank_trace_03.png" alt="I21 · 动态排名与原始读数 · 缓变温升" width="460">](../../Research_Plot_Atlas_v4/previews/python/rank_trace_03.png) | 各时刻按数值从大到小排序，附同时间轴的信号读数<br><br>**实例 03**　缓变温升<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。各时刻按数值从高到低排名，同值按原列序排列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_rank_trace.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_rank_trace.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/rank_trace_03.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/rank_trace/01.csv) · [02](../../Research_Plot_Atlas_v4/data/rank_trace/02.csv) · [03](../../Research_Plot_Atlas_v4/data/rank_trace/03.csv) · [04](../../Research_Plot_Atlas_v4/data/rank_trace/04.csv) · [05](../../Research_Plot_Atlas_v4/data/rank_trace/05.csv) · [06](../../Research_Plot_Atlas_v4/data/rank_trace/06.csv) |

<a name="i22"></a>

### I22　工况分区多源折线

Phase bands and transitions · `phase_lines` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/phase_lines_01.png" alt="I22 · 工况分区多源折线 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/phase_lines_01.png) | 用背景分区标出三个运行阶段<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。按横轴跨度的 30% 和 70% 分隔三个工况。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_phase_lines.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_phase_lines.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/phase_lines_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/phase_lines/01.csv) · [02](../../Research_Plot_Atlas_v4/data/phase_lines/02.csv) · [03](../../Research_Plot_Atlas_v4/data/phase_lines/03.csv) · [04](../../Research_Plot_Atlas_v4/data/phase_lines/04.csv) · [05](../../Research_Plot_Atlas_v4/data/phase_lines/05.csv) · [06](../../Research_Plot_Atlas_v4/data/phase_lines/06.csv) |

<a name="i23"></a>

### I23　局部变化率对照

Levels and local derivatives · `slope_track` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/slope_track_01.png" alt="I23 · 局部变化率对照 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/slope_track_01.png) | 在均匀采样下对比测量值及其数值导数<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_slope_track.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_slope_track.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/slope_track_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/slope_track/01.csv) · [02](../../Research_Plot_Atlas_v4/data/slope_track/02.csv) · [03](../../Research_Plot_Atlas_v4/data/slope_track/03.csv) · [04](../../Research_Plot_Atlas_v4/data/slope_track/04.csv) · [05](../../Research_Plot_Atlas_v4/data/slope_track/05.csv) · [06](../../Research_Plot_Atlas_v4/data/slope_track/06.csv) |

<a name="i24"></a>

### I24　累计量对照曲线

Cumulative exposure · `cumsum_lines` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/cumsum_lines_01.png" alt="I24 · 累计量对照曲线 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/cumsum_lines_01.png) | 梯形积分对比各通道随时间的累计响应<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_cumsum_lines.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_cumsum_lines.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/cumsum_lines_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/cumsum_lines/01.csv) · [02](../../Research_Plot_Atlas_v4/data/cumsum_lines/02.csv) · [03](../../Research_Plot_Atlas_v4/data/cumsum_lines/03.csv) · [04](../../Research_Plot_Atlas_v4/data/cumsum_lines/04.csv) · [05](../../Research_Plot_Atlas_v4/data/cumsum_lines/05.csv) · [06](../../Research_Plot_Atlas_v4/data/cumsum_lines/06.csv) |

<a name="i25"></a>

### I25　滑动均方根对照

Rolling RMS traces · `rolling_rms` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/rolling_rms_01.png" alt="I25 · 滑动均方根对照 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/rolling_rms_01.png) | 同窗长提取波动强度，边界使用完整窗口<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_rolling_rms.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_rolling_rms.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/rolling_rms_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/rolling_rms/01.csv) · [02](../../Research_Plot_Atlas_v4/data/rolling_rms/02.csv) · [03](../../Research_Plot_Atlas_v4/data/rolling_rms/03.csv) · [04](../../Research_Plot_Atlas_v4/data/rolling_rms/04.csv) · [05](../../Research_Plot_Atlas_v4/data/rolling_rms/05.csv) · [06](../../Research_Plot_Atlas_v4/data/rolling_rms/06.csv) |

<a name="i26"></a>

### I26　多路残差热图联排

Traces with residual map · `residual_map` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/residual_map_01.png" alt="I26 · 多路残差热图联排 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/residual_map_01.png) | 将密集折线与相对通道中位数的残差矩阵对齐<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_residual_map.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_residual_map.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/residual_map_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/residual_map/01.csv) · [02](../../Research_Plot_Atlas_v4/data/residual_map/02.csv) · [03](../../Research_Plot_Atlas_v4/data/residual_map/03.csv) · [04](../../Research_Plot_Atlas_v4/data/residual_map/04.csv) · [05](../../Research_Plot_Atlas_v4/data/residual_map/05.csv) · [06](../../Research_Plot_Atlas_v4/data/residual_map/06.csv) |

<a name="i27"></a>

### I27　实测与预测双编码

Paired observed and fitted lines · `paired_sources` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/paired_sources_01.png" alt="I27 · 实测与预测双编码 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/paired_sources_01.png) | 颜色代表对象，实虚线区分实测及预测<br><br>**实例 01**　冲击与回稳<br>首列为时间，每两列成对排列各对象的实测值与预测值。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_paired_sources.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_paired_sources.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/paired_sources_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/paired_sources/01.csv) · [02](../../Research_Plot_Atlas_v4/data/paired_sources/02.csv) · [03](../../Research_Plot_Atlas_v4/data/paired_sources/03.csv) · [04](../../Research_Plot_Atlas_v4/data/paired_sources/04.csv) · [05](../../Research_Plot_Atlas_v4/data/paired_sources/05.csv) · [06](../../Research_Plot_Atlas_v4/data/paired_sources/06.csv) |

<a name="i28"></a>

### I28　错时阶跃与变化量

Staggered steps and increments · `stagger_step` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/stagger_step_01.png" alt="I28 · 错时阶跃与变化量 · 4 路 · 10 个指令时刻" width="460">](../../Research_Plot_Atlas_v4/previews/python/stagger_step_01.png) | 阶梯触发时刻及各次指令跳变量<br><br>**实例 01**　4 路 · 10 个指令时刻<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_stagger_step.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_stagger_step.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/stagger_step_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/stagger_step/01.csv) · [02](../../Research_Plot_Atlas_v4/data/stagger_step/02.csv) · [03](../../Research_Plot_Atlas_v4/data/stagger_step/03.csv) · [04](../../Research_Plot_Atlas_v4/data/stagger_step/04.csv) · [05](../../Research_Plot_Atlas_v4/data/stagger_step/05.csv) · [06](../../Research_Plot_Atlas_v4/data/stagger_step/06.csv) |

<a name="i29"></a>

### I29　故障片段局部放大

Dropout detail · `dropout_zoom` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/dropout_zoom_01.png" alt="I29 · 故障片段局部放大 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/dropout_zoom_01.png) | 框选传感器短时跌落，展开故障附近采样点<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。首路在 7.25 s 附近有短时故障。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_dropout_zoom.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_dropout_zoom.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/dropout_zoom_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/dropout_zoom/01.csv) · [02](../../Research_Plot_Atlas_v4/data/dropout_zoom/02.csv) · [03](../../Research_Plot_Atlas_v4/data/dropout_zoom/03.csv) · [04](../../Research_Plot_Atlas_v4/data/dropout_zoom/04.csv) · [05](../../Research_Plot_Atlas_v4/data/dropout_zoom/05.csv) · [06](../../Research_Plot_Atlas_v4/data/dropout_zoom/06.csv) |

<a name="i30"></a>

### I30　历史与多模型预测带

Forecast splice and ribbons · `ribbon_forecast` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/ribbon_forecast_01.png" alt="I30 · 历史与多模型预测带 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/ribbon_forecast_01.png) | 区分历史观测、各模型预测和给定上下界<br><br>**实例 01**　冲击与回稳<br>首两列为时间、观测，之后每三列为预测、下限、上限。用 NaN 区分时段，边界为演示输入。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_ribbon_forecast.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_ribbon_forecast.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/ribbon_forecast_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/ribbon_forecast/01.csv) · [02](../../Research_Plot_Atlas_v4/data/ribbon_forecast/02.csv) · [03](../../Research_Plot_Atlas_v4/data/ribbon_forecast/03.csv) · [04](../../Research_Plot_Atlas_v4/data/ribbon_forecast/04.csv) · [05](../../Research_Plot_Atlas_v4/data/ribbon_forecast/05.csv) · [06](../../Research_Plot_Atlas_v4/data/ribbon_forecast/06.csv) |

<a name="i31"></a>

### I31　分组渐变峰群折线图

Ordered response profiles · `gradient_profiles` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/gradient_profiles_01.png" alt="I31 · 分组渐变峰群折线图 · 单峰响应" width="460">](../../Research_Plot_Atlas_v4/previews/python/gradient_profiles_01.png) | 横向对比连续工况的响应峰，按工况次序在色带上定位每条线<br><br>**实例 01**　单峰响应<br>首列为位置，随后是由低到高的有序工况。颜色按工况次序连续取样。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_gradient_profiles.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_gradient_profiles.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/gradient_profiles_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/gradient_profiles/01.csv) · [02](../../Research_Plot_Atlas_v4/data/gradient_profiles/02.csv) · [03](../../Research_Plot_Atlas_v4/data/gradient_profiles/03.csv) · [04](../../Research_Plot_Atlas_v4/data/gradient_profiles/04.csv) · [05](../../Research_Plot_Atlas_v4/data/gradient_profiles/05.csv) · [06](../../Research_Plot_Atlas_v4/data/gradient_profiles/06.csv) |

<a name="i32"></a>

### I32　四组响应与置信带

Four response ribbons · `profile_ribbons` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/profile_ribbons_01.png" alt="I32 · 四组响应与置信带 · 正向响应" width="460">](../../Research_Plot_Atlas_v4/previews/python/profile_ribbons_01.png) | 展示四组测量均值、逐点置信区间与共同参考水平<br><br>**实例 01**　正向响应<br>首列为递增时间。其后每 8 列是一组独立重复，共 4 组。绘制逐点均值与 95% t 区间，50% 虚线只作参照。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_profile_ribbons.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_profile_ribbons.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/profile_ribbons_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/profile_ribbons/01.csv) · [02](../../Research_Plot_Atlas_v4/data/profile_ribbons/02.csv) · [03](../../Research_Plot_Atlas_v4/data/profile_ribbons/03.csv) · [04](../../Research_Plot_Atlas_v4/data/profile_ribbons/04.csv) · [05](../../Research_Plot_Atlas_v4/data/profile_ribbons/05.csv) · [06](../../Research_Plot_Atlas_v4/data/profile_ribbons/06.csv) |

<a name="i33"></a>

### I33　多转速共振峰迁移图

Resonance peak migration · `frequency_fan` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/frequency_fan_01.png" alt="I33 · 多转速共振峰迁移图 · 主峰上移" width="460">](../../Research_Plot_Atlas_v4/previews/python/frequency_fan_01.png) | 沿不同转速的峰值连线读出主频漂移，并标注首末峰频率<br><br>**实例 01**　主峰上移<br>首列为递增频率，后面各列为一个转速下的幅值。列名为转速值，单位 rpm。峰值取每列最大采样点。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_frequency_fan.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_frequency_fan.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/frequency_fan_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/frequency_fan/01.csv) · [02](../../Research_Plot_Atlas_v4/data/frequency_fan/02.csv) · [03](../../Research_Plot_Atlas_v4/data/frequency_fan/03.csv) · [04](../../Research_Plot_Atlas_v4/data/frequency_fan/04.csv) · [05](../../Research_Plot_Atlas_v4/data/frequency_fan/05.csv) · [06](../../Research_Plot_Atlas_v4/data/frequency_fan/06.csv) |

<a name="i34"></a>

### I34　多源周期叠加与分段放大

Cycle overlay and detail · `event_cycle` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/event_cycle_01.png" alt="I34 · 多源周期叠加与分段放大 · 单峰响应" width="460">](../../Research_Plot_Atlas_v4/previews/python/event_cycle_01.png) | 以相位百分比对齐多条周期曲线，标记最高点并查看指定相位区间<br><br>**实例 01**　单峰响应<br>首列为递增的周期相位，单位 %。其余列为同一量纲的多源同步载荷。默认放大整组最高峰附近的区间。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_event_cycle.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_event_cycle.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/event_cycle_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/event_cycle/01.csv) · [02](../../Research_Plot_Atlas_v4/data/event_cycle/02.csv) · [03](../../Research_Plot_Atlas_v4/data/event_cycle/03.csv) · [04](../../Research_Plot_Atlas_v4/data/event_cycle/04.csv) · [05](../../Research_Plot_Atlas_v4/data/event_cycle/05.csv) · [06](../../Research_Plot_Atlas_v4/data/event_cycle/06.csv) |

[回到选图目录](README.md)
