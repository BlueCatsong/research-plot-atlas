# F · 工程、控制与信号

**Engineering and signals**　32 种图形 · 99 个实例

[全部类别](README.md) · [数据映射](../paper-plot.md) · [项目首页](../../README.md)

分析频域特征、控制响应或机械信号。 下方展示 Python 实绘示例。点缩略图查看原尺寸，点 MATLAB 预览核对另一种实现。所有数据为合成演示。直接映射仍需确认列名、单位与统计假设。

[F01](#f01) · [F02](#f02) · [F03](#f03) · [F04](#f04) · [F05](#f05) · [F06](#f06) · [F07](#f07) · [F08](#f08) · [F09](#f09) · [F10](#f10) · [F11](#f11) · [F12](#f12) · [F13](#f13) · [F14](#f14) · [F15](#f15) · [F16](#f16) · [F17](#f17) · [F18](#f18) · [F19](#f19) · [F20](#f20) · [F21](#f21) · [F22](#f22) · [F23](#f23) · [F24](#f24) · [F25](#f25) · [F26](#f26) · [F27](#f27) · [F28](#f28) · [F29](#f29) · [F30](#f30) · [F31](#f31) · [F32](#f32)

<a name="f01"></a>

### F01　功率谱与主峰频带

Welch spectrum and peak band · `psd` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/psd_01.png" alt="F01 · 功率谱与主峰频带 · 低频主峰" width="460">](../../Research_Plot_Atlas_v4/previews/python/psd_01.png) | 相同分段设置下核对输入和响应的 Welch 功率谱，单独放大输入主峰附近频段<br><br>**实例 01**　低频主峰<br>首列是等间隔时间（秒），第二、三列依次为同单位的输入与响应。用 256 点 Hann 窗及 128 点步长求 Welch 功率谱，右图按输入谱主峰定位。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_psd.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_psd.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/psd_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/psd/01.csv) · [02](../../Research_Plot_Atlas_v4/data/psd/02.csv) · [03](../../Research_Plot_Atlas_v4/data/psd/03.csv) |

<a name="f02"></a>

### F02　全频谱与峰值细节

FFT overview and peak detail · `fft` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/fft_02.png" alt="F02 · 全频谱与峰值细节 · 中频主峰" width="460">](../../Research_Plot_Atlas_v4/previews/python/fft_02.png) | 单边幅值全谱、主要峰值和低幅分量，保留原始频率分辨率<br><br>**实例 02**　中频主峰<br>首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_fft.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_fft.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/fft_02.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/fft/01.csv) · [02](../../Research_Plot_Atlas_v4/data/fft/02.csv) · [03](../../Research_Plot_Atlas_v4/data/fft/03.csv) |

<a name="f03"></a>

### F03　短时傅里叶时频图

STFT spectrogram · `stft` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/stft_01.png" alt="F03 · 短时傅里叶时频图 · 低频主峰" width="460">](../../Research_Plot_Atlas_v4/previews/python/stft_01.png) | 瞬时频率变化<br><br>**实例 01**　低频主峰<br>首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_stft.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_stft.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/stft_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/stft/01.csv) · [02](../../Research_Plot_Atlas_v4/data/stft/02.csv) · [03](../../Research_Plot_Atlas_v4/data/stft/03.csv) |

<a name="f04"></a>

### F04　连续小波时频图

Morlet scalogram · `cwt` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/cwt_01.png" alt="F04 · 连续小波时频图 · 低频主峰" width="460">](../../Research_Plot_Atlas_v4/previews/python/cwt_01.png) | 瞬态时频特征<br><br>**实例 01**　低频主峰<br>首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_cwt.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_cwt.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/cwt_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/cwt/01.csv) · [02](../../Research_Plot_Atlas_v4/data/cwt/02.csv) · [03](../../Research_Plot_Atlas_v4/data/cwt/03.csv) |

<a name="f05"></a>

### F05　阶跃响应与稳态局部

Step response and settling detail · `step_response` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/step_response_02.png" alt="F05 · 阶跃响应与稳态局部 · 中固有频率" width="460">](../../Research_Plot_Atlas_v4/previews/python/step_response_02.png) | 欠阻尼模型的阶跃响应、主要峰值和稳态误差放大<br><br>**实例 02**　中固有频率<br>每行定义一个单位直流增益的欠阻尼二阶系统，阻尼比在 0 与 1 之间，固有角频率单位 rad/s。性能标注取首行。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_step_response.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_step_response.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/step_response_02.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/step_response/01.csv) · [02](../../Research_Plot_Atlas_v4/data/step_response/02.csv) · [03](../../Research_Plot_Atlas_v4/data/step_response/03.csv) |

<a name="f06"></a>

### F06　伯德图

Bode plot · `bode` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/bode_01.png" alt="F06 · 伯德图 · 低固有频率" width="460">](../../Research_Plot_Atlas_v4/previews/python/bode_01.png) | 开环频率响应<br><br>**实例 01**　低固有频率<br>每行定义一个单位直流增益的欠阻尼二阶系统，阻尼比在 0 与 1 之间，固有角频率单位 rad/s。性能标注取首行。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_bode.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_bode.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/bode_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/bode/01.csv) · [02](../../Research_Plot_Atlas_v4/data/bode/02.csv) · [03](../../Research_Plot_Atlas_v4/data/bode/03.csv) |

<a name="f07"></a>

### F07　相平面图

Phase portrait · `phase` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/phase_01.png" alt="F07 · 相平面图 · 弱阻尼相平面" width="460">](../../Research_Plot_Atlas_v4/previews/python/phase_01.png) | 状态演化与矢量场<br><br>**实例 01**　弱阻尼相平面<br>规则网格长表，先固定 Y 再递增 X。每个位置仅一行，后续列为标量或向量的两个分量。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_phase.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_phase.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/phase_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/phase/01.csv) · [02](../../Research_Plot_Atlas_v4/data/phase/02.csv) · [03](../../Research_Plot_Atlas_v4/data/phase/03.csv) |

<a name="f08"></a>

### F08　三维响应曲面图

3D response surface · `surface` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/surface_01.png" alt="F08 · 三维响应曲面图 · 偏置单峰" width="460">](../../Research_Plot_Atlas_v4/previews/python/surface_01.png) | 多参数响应<br><br>**实例 01**　偏置单峰<br>规则网格长表，先固定 Y 再递增 X。每个位置仅一行，后续列为标量或向量的两个分量。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_surface.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_surface.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/surface_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/surface/01.csv) · [02](../../Research_Plot_Atlas_v4/data/surface/02.csv) · [03](../../Research_Plot_Atlas_v4/data/surface/03.csv) |

<a name="f09"></a>

### F09　三维轨迹对比

3D trajectory · `trajectory3d` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/trajectory3d_01.png" alt="F09 · 三维轨迹对比 · 单周轨迹" width="460">](../../Research_Plot_Atlas_v4/previews/python/trajectory3d_01.png) | 机械臂空间运动<br><br>**实例 01**　单周轨迹<br>按时间顺序输入参考与测量的位置，单位为米。二维图只取平面坐标。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_trajectory3d.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_trajectory3d.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/trajectory3d_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/trajectory3d/01.csv) · [02](../../Research_Plot_Atlas_v4/data/trajectory3d/02.csv) · [03](../../Research_Plot_Atlas_v4/data/trajectory3d/03.csv) |

<a name="f10"></a>

### F10　填充等高线图

Filled contour · `contour` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/contour_01.png" alt="F10 · 填充等高线图 · 偏置单峰" width="460">](../../Research_Plot_Atlas_v4/previews/python/contour_01.png) | 压力或温度场<br><br>**实例 01**　偏置单峰<br>规则网格长表，先固定 Y 再递增 X。每个位置仅一行，后续列为标量或向量的两个分量。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_contour.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_contour.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/contour_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/contour/01.csv) · [02](../../Research_Plot_Atlas_v4/data/contour/02.csv) · [03](../../Research_Plot_Atlas_v4/data/contour/03.csv) |

<a name="f11"></a>

### F11　矢量场图

Vector field · `quiver` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/quiver_01.png" alt="F11 · 矢量场图 · 缓变场" width="460">](../../Research_Plot_Atlas_v4/previews/python/quiver_01.png) | 流动/位移方向<br><br>**实例 01**　缓变场<br>规则网格长表，先固定 Y 再递增 X。每个位置仅一行，后续列为标量或向量的两个分量。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_quiver.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_quiver.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/quiver_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/quiver/01.csv) · [02](../../Research_Plot_Atlas_v4/data/quiver/02.csv) · [03](../../Research_Plot_Atlas_v4/data/quiver/03.csv) |

<a name="f12"></a>

### F12　流线图

Streamline plot · `streamline` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/streamline_01.png" alt="F12 · 流线图 · 缓变场" width="460">](../../Research_Plot_Atlas_v4/previews/python/streamline_01.png) | 流场可视化<br><br>**实例 01**　缓变场<br>规则网格长表，先固定 Y 再递增 X。每个位置仅一行，后续列为标量或向量的两个分量。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_streamline.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_streamline.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/streamline_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/streamline/01.csv) · [02](../../Research_Plot_Atlas_v4/data/streamline/02.csv) · [03](../../Research_Plot_Atlas_v4/data/streamline/03.csv) |

<a name="f13"></a>

### F13　瀑布频谱图

Waterfall spectrum · `waterfall_spectrum` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/waterfall_spectrum_01.png" alt="F13 · 瀑布频谱图 · 上移主频" width="460">](../../Research_Plot_Atlas_v4/previews/python/waterfall_spectrum_01.png) | 多工况频谱<br><br>**实例 01**　上移主频<br>首列为频率，随后八列为不同工况下的频谱幅值。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_waterfall_spectrum.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_waterfall_spectrum.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/waterfall_spectrum_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/waterfall_spectrum/01.csv) · [02](../../Research_Plot_Atlas_v4/data/waterfall_spectrum/02.csv) · [03](../../Research_Plot_Atlas_v4/data/waterfall_spectrum/03.csv) |

<a name="f14"></a>

### F14　帕累托前沿与效率损失

Pareto frontier and shortfall · `pareto_front` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/pareto_front_01.png" alt="F14 · 帕累托前沿与效率损失 · 时延与精度" width="460">](../../Research_Plot_Atlas_v4/previews/python/pareto_front_01.png) | 以相同时延预算下的最佳准确率为参照，显示候选落差<br><br>**实例 01**　时延与精度<br>每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_pareto_front.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_pareto_front.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/pareto_front_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/pareto_front/01.csv) · [02](../../Research_Plot_Atlas_v4/data/pareto_front/02.csv) · [03](../../Research_Plot_Atlas_v4/data/pareto_front/03.csv) |

<a name="f15"></a>

### F15　灵敏度与极端跨度

Sensitivity and endpoint ranges · `sensitivity` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/sensitivity_01.png" alt="F15 · 灵敏度与极端跨度 · 压力主导" width="460">](../../Research_Plot_Atlas_v4/previews/python/sensitivity_01.png) | 顺序比较低值及高值下的响应变化与跨度<br><br>**实例 01**　压力主导<br>五行依次为压力、温度、粗糙度、间隙和负载，列为低值及高值下的相对变化。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_sensitivity.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_sensitivity.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/sensitivity_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/sensitivity/01.csv) · [02](../../Research_Plot_Atlas_v4/data/sensitivity/02.csv) · [03](../../Research_Plot_Atlas_v4/data/sensitivity/03.csv) |

<a name="f16"></a>

### F16　脉冲响应与衰减细节

Impulse response and decay detail · `impulse` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/impulse_01.png" alt="F16 · 脉冲响应与衰减细节 · 低固有频率" width="460">](../../Research_Plot_Atlas_v4/previews/python/impulse_01.png) | 多阻尼比系统使用共用时间尺度并单列衰减尾部<br><br>**实例 01**　低固有频率<br>每行定义一个单位直流增益的欠阻尼二阶系统，阻尼比在 0 与 1 之间，固有角频率单位 rad/s。性能标注取首行。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_impulse.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_impulse.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/impulse_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/impulse/01.csv) · [02](../../Research_Plot_Atlas_v4/data/impulse/02.csv) · [03](../../Research_Plot_Atlas_v4/data/impulse/03.csv) |

<a name="f17"></a>

### F17　奈奎斯特与频率响应

Nyquist and distance to the critical point · `nyquist` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/nyquist_01.png" alt="F17 · 奈奎斯特与频率响应 · 低固有频率" width="460">](../../Research_Plot_Atlas_v4/previews/python/nyquist_01.png) | 保留正负频率支路，配对数频率下响应到临界点的距离，标记采样最小值<br><br>**实例 01**　低固有频率<br>每行是一个单位直流增益二阶系统的阻尼比和固有角频率（rad/s）。临界点距离为所示频率网格上的最小值，不能替代完整稳定性判定。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_nyquist.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_nyquist.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/nyquist_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/nyquist/01.csv) · [02](../../Research_Plot_Atlas_v4/data/nyquist/02.csv) · [03](../../Research_Plot_Atlas_v4/data/nyquist/03.csv) |

<a name="f18"></a>

### F18　根轨迹与稳定裕量趋势

Root locus and spectral abscissa · `root_locus` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/root_locus_01.png" alt="F18 · 根轨迹与稳定裕量趋势 · 等距开环极点" width="460">](../../Research_Plot_Atlas_v4/previews/python/root_locus_01.png) | 增益扫描、极点轨迹及最大实部过零位置<br><br>**实例 01**　等距开环极点<br>三次特征多项式的三次、二次及一次系数各占一列，常数项为扫描增益。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_root_locus.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_root_locus.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/root_locus_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/root_locus/01.csv) · [02](../../Research_Plot_Atlas_v4/data/root_locus/02.csv) · [03](../../Research_Plot_Atlas_v4/data/root_locus/03.csv) |

<a name="f19"></a>

### F19　频域相干图

Coherence spectrum · `coherence` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/coherence_01.png" alt="F19 · 频域相干图 · 低频主峰" width="460">](../../Research_Plot_Atlas_v4/previews/python/coherence_01.png) | 传感器间频率相关性<br><br>**实例 01**　低频主峰<br>首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_coherence.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_coherence.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/coherence_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/coherence/01.csv) · [02](../../Research_Plot_Atlas_v4/data/coherence/02.csv) · [03](../../Research_Plot_Atlas_v4/data/coherence/03.csv) |

<a name="f20"></a>

### F20　互相关延迟图

Cross-correlation · `crosscorrelation` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/crosscorrelation_01.png" alt="F20 · 互相关延迟图 · 低频主峰" width="460">](../../Research_Plot_Atlas_v4/previews/python/crosscorrelation_01.png) | 信号时延<br><br>**实例 01**　低频主峰<br>首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_crosscorrelation.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_crosscorrelation.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/crosscorrelation_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/crosscorrelation/01.csv) · [02](../../Research_Plot_Atlas_v4/data/crosscorrelation/02.csv) · [03](../../Research_Plot_Atlas_v4/data/crosscorrelation/03.csv) |

<a name="f21"></a>

### F21　滞回回线图

Hysteresis loop · `hysteresis` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/hysteresis_01.png" alt="F21 · 滞回回线图 · 窄回线" width="460">](../../Research_Plot_Atlas_v4/previews/python/hysteresis_01.png) | 加载卸载滞回<br><br>**实例 01**　窄回线<br>第一列为位移，之后为各加载速率对应的力。保留采样顺序。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_hysteresis.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_hysteresis.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/hysteresis_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/hysteresis/01.csv) · [02](../../Research_Plot_Atlas_v4/data/hysteresis/02.csv) · [03](../../Research_Plot_Atlas_v4/data/hysteresis/03.csv) |

<a name="f22"></a>

### F22　三维网格图

3D wireframe · `surface_mesh` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/surface_mesh_01.png" alt="F22 · 三维网格图 · 偏置单峰" width="460">](../../Research_Plot_Atlas_v4/previews/python/surface_mesh_01.png) | 响应曲面网格<br><br>**实例 01**　偏置单峰<br>规则网格长表，先固定 Y 再递增 X。每个位置仅一行，后续列为标量或向量的两个分量。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_surface_mesh.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_surface_mesh.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/surface_mesh_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/surface_mesh/01.csv) · [02](../../Research_Plot_Atlas_v4/data/surface_mesh/02.csv) · [03](../../Research_Plot_Atlas_v4/data/surface_mesh/03.csv) |

<a name="f23"></a>

### F23　三维散点云

3D scatter cloud · `scatter3d` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/scatter3d_01.png" alt="F23 · 三维散点云 · 正倾斜点云" width="460">](../../Research_Plot_Atlas_v4/previews/python/scatter3d_01.png) | 点云/参数空间<br><br>**实例 01**　正倾斜点云<br>每行代表三维空间中的一个点，颜色也用来编码 Z。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_scatter3d.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_scatter3d.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/scatter3d_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/scatter3d/01.csv) · [02](../../Research_Plot_Atlas_v4/data/scatter3d/02.csv) · [03](../../Research_Plot_Atlas_v4/data/scatter3d/03.csv) |

<a name="f24"></a>

### F24　极坐标与展开方向响应

Polar and unwrapped profiles · `polar` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/polar_03.png" alt="F24 · 极坐标与展开方向响应 · 六瓣响应" width="460">](../../Research_Plot_Atlas_v4/previews/python/polar_03.png) | 径向方向图配同数据线性角度对照<br><br>**实例 03**　六瓣响应<br>首列为弧度，后三列为各传感器的非负方向响应。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_polar.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_polar.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/polar_03.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/polar/01.csv) · [02](../../Research_Plot_Atlas_v4/data/polar/02.csv) · [03](../../Research_Plot_Atlas_v4/data/polar/03.csv) |

<a name="f25"></a>

### F25　空间误差等值图

Signed error field · `error_field` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/error_field_01.png" alt="F25 · 空间误差等值图 · 偏置单峰" width="460">](../../Research_Plot_Atlas_v4/previews/python/error_field_01.png) | 正负预测误差<br><br>**实例 01**　偏置单峰<br>规则网格长表，先固定 Y 再递增 X。每个位置仅一行，后续列为标量或向量的两个分量。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_error_field.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_error_field.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/error_field_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/error_field/01.csv) · [02](../../Research_Plot_Atlas_v4/data/error_field/02.csv) · [03](../../Research_Plot_Atlas_v4/data/error_field/03.csv) |

<a name="f26"></a>

### F26　变速阶次谱图

Order map · `order_map` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/order_map_01.png" alt="F26 · 变速阶次谱图 · 二阶谐波" width="460">](../../Research_Plot_Atlas_v4/previews/python/order_map_01.png) | 从等角度采样信号计算不同转速下的阶次幅值<br><br>**实例 01**　二阶谐波<br>每行一个转速，第一列为 rpm，随后是每转 64 点、总计四转的等角度采样。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_order_map.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_order_map.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/order_map_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/order_map/01.csv) · [02](../../Research_Plot_Atlas_v4/data/order_map/02.csv) · [03](../../Research_Plot_Atlas_v4/data/order_map/03.csv) |

<a name="f27"></a>

### F27　坎贝尔图与交叉转速

Campbell diagram and crossings · `campbell` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/campbell_02.png" alt="F27 · 坎贝尔图与交叉转速 · 中等刚度" width="460">](../../Research_Plot_Atlas_v4/previews/python/campbell_02.png) | 按模态、阶次和转速列出交点，供排查潜在共振<br><br>**实例 02**　中等刚度<br>首列为转速，另两列是给定模态频率。与 1–3 倍转频的交点仅表示可能的共振。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_campbell.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_campbell.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/campbell_02.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/campbell/01.csv) · [02](../../Research_Plot_Atlas_v4/data/campbell/02.csv) · [03](../../Research_Plot_Atlas_v4/data/campbell/03.csv) |

<a name="f28"></a>

### F28　时频脊线追踪图

Spectrogram ridge · `spectrogram_ridge` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/spectrogram_ridge_01.png" alt="F28 · 时频脊线追踪图 · 上扫频" width="460">](../../Research_Plot_Atlas_v4/previews/python/spectrogram_ridge_01.png) | 提取各时间窗的最大能量频点，叠加在短时频谱上<br><br>**实例 01**　上扫频<br>首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_spectrogram_ridge.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_spectrogram_ridge.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/spectrogram_ridge_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/spectrogram_ridge/01.csv) · [02](../../Research_Plot_Atlas_v4/data/spectrogram_ridge/02.csv) · [03](../../Research_Plot_Atlas_v4/data/spectrogram_ridge/03.csv) |

<a name="f29"></a>

### F29　多系统频响与共振峰

Multi-system Bode plot · `bode_multi` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/bode_multi_01.png" alt="F29 · 多系统频响与共振峰 · 低固有频率" width="460">](../../Research_Plot_Atlas_v4/previews/python/bode_multi_01.png) | 对比阻尼和固有频率不同的系统，并标明峰值<br><br>**实例 01**　低固有频率<br>每行定义一个单位直流增益的欠阻尼二阶系统，阻尼比在 0 与 1 之间，固有角频率单位 rad/s。性能标注取首行。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_bode_multi.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_bode_multi.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/bode_multi_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/bode_multi/01.csv) · [02](../../Research_Plot_Atlas_v4/data/bode_multi/02.csv) · [03](../../Research_Plot_Atlas_v4/data/bode_multi/03.csv) |

<a name="f30"></a>

### F30　阶跃超调与调节过程

Peak overshoot and settling detail · `step_specs` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/step_specs_01.png" alt="F30 · 阶跃超调与调节过程 · 低固有频率" width="460">](../../Research_Plot_Atlas_v4/previews/python/step_specs_01.png) | 标出首个峰值、2% 稳态带及进入稳态带的采样时刻，右侧局部放大<br><br>**实例 01**　低固有频率<br>首行是欠阻尼系统的阻尼比与固有角频率（rad/s），其余行不参与本图。超调和调节时间均由响应采样估计。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_step_specs.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_step_specs.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/step_specs_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/step_specs/01.csv) · [02](../../Research_Plot_Atlas_v4/data/step_specs/02.csv) · [03](../../Research_Plot_Atlas_v4/data/step_specs/03.csv) |

<a name="f31"></a>

### F31　标量场与矢量场叠加图

Scalar field with vectors · `vect_stream` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/vect_stream_01.png" alt="F31 · 标量场与矢量场叠加图 · 缓变场" width="460">](../../Research_Plot_Atlas_v4/previews/python/vect_stream_01.png) | 叠加速度模长与抽稀的方向箭头<br><br>**实例 01**　缓变场<br>规则网格长表，先固定 Y 再递增 X。每个位置仅一行，后续列为标量或向量的两个分量。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_vect_stream.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_vect_stream.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/vect_stream_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/vect_stream/01.csv) · [02](../../Research_Plot_Atlas_v4/data/vect_stream/02.csv) · [03](../../Research_Plot_Atlas_v4/data/vect_stream/03.csv) |

<a name="f32"></a>

### F32　正负异常剖面与阈值轮廓

Signed anomaly section · `anomaly_band` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/anomaly_band_01.png" alt="F32 · 正负异常剖面与阈值轮廓 · 窄带正异常" width="460">](../../Research_Plot_Atlas_v4/previews/python/anomaly_band_01.png) | 使用以零为中心的发散色带区分正负异常，叠加正负等值线和极值定位<br><br>**实例 01**　窄带正异常<br>首列为递增时间，后面各列名为 Z 加深度米数，由浅至深等距排列。数据为有符号温度异常，轮廓为 ±1 °C，时序阴影按表层 ±0.6 °C 判定。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_anomaly_band.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_anomaly_band.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/anomaly_band_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/anomaly_band/01.csv) · [02](../../Research_Plot_Atlas_v4/data/anomaly_band/02.csv) · [03](../../Research_Plot_Atlas_v4/data/anomaly_band/03.csv) · [04](../../Research_Plot_Atlas_v4/data/anomaly_band/04.csv) · [05](../../Research_Plot_Atlas_v4/data/anomaly_band/05.csv) · [06](../../Research_Plot_Atlas_v4/data/anomaly_band/06.csv) |

[回到选图目录](README.md)
