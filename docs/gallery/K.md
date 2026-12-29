# K · 复杂组合与诊断

**Panels and diagnostics**　25 种图形 · 90 个实例

[全部类别](README.md) · [数据映射](../paper-plot.md) · [项目首页](../../README.md)

把主结果、误差、剖面和诊断并排呈现。 下方展示 Python 实绘示例。点缩略图查看原尺寸，点 MATLAB 预览核对另一种实现。所有数据为合成演示。直接映射仍需确认列名、单位与统计假设。

[K01](#k01) · [K02](#k02) · [K03](#k03) · [K04](#k04) · [K05](#k05) · [K06](#k06) · [K07](#k07) · [K08](#k08) · [K09](#k09) · [K10](#k10) · [K11](#k11) · [K12](#k12) · [K13](#k13) · [K14](#k14) · [K15](#k15) · [K16](#k16) · [K17](#k17) · [K18](#k18) · [K19](#k19) · [K20](#k20) · [K21](#k21) · [K22](#k22) · [K23](#k23) · [K24](#k24) · [K25](#k25)

<a name="k01"></a>

### K01　跟踪误差与局部细节

Tracking diagnostics · `tracking_board` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/tracking_board_01.png" alt="K01 · 跟踪误差与局部细节 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/tracking_board_01.png) | 联排参考轨迹、局部放大、误差时序及误差直方图<br><br>**实例 01**　冲击与回稳<br>第二列为参考轨迹，后面各列为实测轨迹。差值按实测减参考计算。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_tracking_board.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_tracking_board.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/tracking_board_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/tracking_board/01.csv) · [02](../../Research_Plot_Atlas_v4/data/tracking_board/02.csv) · [03](../../Research_Plot_Atlas_v4/data/tracking_board/03.csv) |

<a name="k02"></a>

### K02　冲击过程与峰值分析

Impact diagnostics · `impact_board` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/impact_board_01.png" alt="K02 · 冲击过程与峰值分析 · 短时冲击" width="460">](../../Research_Plot_Atlas_v4/previews/python/impact_board_01.png) | 定位冲击峰、展开局部时间窗并比较累计冲量<br><br>**实例 01**　短时冲击<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_impact_board.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_impact_board.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/impact_board_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/impact_board/01.csv) · [02](../../Research_Plot_Atlas_v4/data/impact_board/02.csv) · [03](../../Research_Plot_Atlas_v4/data/impact_board/03.csv) |

<a name="k03"></a>

### K03　波形、频谱与时频联图

Waveform and spectrogram · `spectral_board` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/spectral_board_01.png" alt="K03 · 波形、频谱与时频联图 · 低频主峰" width="460">](../../Research_Plot_Atlas_v4/previews/python/spectral_board_01.png) | 关联原始波形、短时频谱与整段频谱<br><br>**实例 01**　低频主峰<br>首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_spectral_board.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_spectral_board.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/spectral_board_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/spectral_board/01.csv) · [02](../../Research_Plot_Atlas_v4/data/spectral_board/02.csv) · [03](../../Research_Plot_Atlas_v4/data/spectral_board/03.csv) |

<a name="k04"></a>

### K04　分类性能四联图

Classification dashboard · `model_board` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/model_board_01.png" alt="K04 · 分类性能四联图 · 均衡类别" width="460">](../../Research_Plot_Atlas_v4/previews/python/model_board_01.png) | 同一份标签及概率下的 ROC、PR、校准和混淆矩阵<br><br>**实例 01**　均衡类别<br>首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_model_board.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_model_board.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/model_board_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/model_board/01.csv) · [02](../../Research_Plot_Atlas_v4/data/model_board/02.csv) · [03](../../Research_Plot_Atlas_v4/data/model_board/03.csv) |

<a name="k05"></a>

### K05　回归影响诊断四联图

Influence diagnostics · `residual_board` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/residual_board_01.png" alt="K05 · 回归影响诊断四联图 · 同方差噪声" width="460">](../../Research_Plot_Atlas_v4/previews/python/residual_board_01.png) | 核对残差、杠杆值和 Cook 距离，定位高影响点<br><br>**实例 01**　同方差噪声<br>每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_residual_board.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_residual_board.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/residual_board_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/residual_board/01.csv) · [02](../../Research_Plot_Atlas_v4/data/residual_board/02.csv) · [03](../../Research_Plot_Atlas_v4/data/residual_board/03.csv) |

<a name="k06"></a>

### K06　分组联合密度与边缘分布

Grouped joint density · `joint_cloud` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/joint_cloud_01.png" alt="K06 · 分组联合密度与边缘分布 · 同向簇" width="460">](../../Research_Plot_Atlas_v4/previews/python/joint_cloud_01.png) | 对照分组散点、边缘直方图及协方差椭圆<br><br>**实例 01**　同向簇<br>每行一对输入和响应，第三列为分组编号 1–3。非分组图仅使用前两列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_joint_cloud.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_joint_cloud.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/joint_cloud_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/joint_cloud/01.csv) · [02](../../Research_Plot_Atlas_v4/data/joint_cloud/02.csv) · [03](../../Research_Plot_Atlas_v4/data/joint_cloud/03.csv) |

<a name="k07"></a>

### K07　二维场与正交剖面

Field and orthogonal slices · `map_slices` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/map_slices_01.png" alt="K07 · 二维场与正交剖面 · 偏置单峰" width="460">](../../Research_Plot_Atlas_v4/previews/python/map_slices_01.png) | 选取场峰值的行列，展示正交切面及位置<br><br>**实例 01**　偏置单峰<br>规则网格长表，先固定 Y 再递增 X。每个位置仅一行，后续列为标量或向量的两个分量。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_map_slices.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_map_slices.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/map_slices_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/map_slices/01.csv) · [02](../../Research_Plot_Atlas_v4/data/map_slices/02.csv) · [03](../../Research_Plot_Atlas_v4/data/map_slices/03.csv) |

<a name="k08"></a>

### K08　轨迹与代价等高线

Paths on a cost surface · `contour_paths` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/contour_paths_01.png" alt="K08 · 轨迹与代价等高线 · 水平起步" width="460">](../../Research_Plot_Atlas_v4/previews/python/contour_paths_01.png) | 对照多条迭代路径和沿程目标值<br><br>**实例 01**　水平起步<br>每两列为一条迭代路径的横纵坐标。示例代价函数为 x² + 1.7y²，在代码中修改。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_contour_paths.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_contour_paths.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/contour_paths_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/contour_paths/01.csv) · [02](../../Research_Plot_Atlas_v4/data/contour_paths/02.csv) · [03](../../Research_Plot_Atlas_v4/data/contour_paths/03.csv) |

<a name="k09"></a>

### K09　消融收益与三项开销

Ablation gains and resources · `ablation_board` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/ablation_board_01.png" alt="K09 · 消融收益与三项开销 · 时延与精度" width="460">](../../Research_Plot_Atlas_v4/previews/python/ablation_board_01.png) | 相对基准的准确率增益，对照各配置的时延、内存和能耗<br><br>**实例 01**　时延与精度<br>每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_ablation_board.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_ablation_board.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/ablation_board_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/ablation_board/01.csv) · [02](../../Research_Plot_Atlas_v4/data/ablation_board/02.csv) · [03](../../Research_Plot_Atlas_v4/data/ablation_board/03.csv) |

<a name="k10"></a>

### K10　平面误差与方向直方图

Error direction diagnostics · `error_rose` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/error_rose_01.png" alt="K10 · 平面误差与方向直方图 · 同向簇" width="460">](../../Research_Plot_Atlas_v4/previews/python/error_rose_01.png) | 用误差向量、方向频数与长度分布排查偏移<br><br>**实例 01**　同向簇<br>每行一对输入和响应，第三列为分组编号 1–3。非分组图仅使用前两列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_error_rose.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_error_rose.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/error_rose_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/error_rose/01.csv) · [02](../../Research_Plot_Atlas_v4/data/error_rose/02.csv) · [03](../../Research_Plot_Atlas_v4/data/error_rose/03.csv) |

<a name="k11"></a>

### K11　频谱多峰与频段放大

Spectral peak details · `spectrum_peaks` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/spectrum_peaks_01.png" alt="K11 · 频谱多峰与频段放大 · 低频主峰" width="460">](../../Research_Plot_Atlas_v4/previews/python/spectrum_peaks_01.png) | 标出主要频率，展开最强峰附近频段与低频范围<br><br>**实例 01**　低频主峰<br>首列为等间隔时间，后两列为输入及含延迟的响应。单路图只使用输入列，采样率由时间差计算。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_spectrum_peaks.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_spectrum_peaks.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/spectrum_peaks_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/spectrum_peaks/01.csv) · [02](../../Research_Plot_Atlas_v4/data/spectrum_peaks/02.csv) · [03](../../Research_Plot_Atlas_v4/data/spectrum_peaks/03.csv) |

<a name="k12"></a>

### K12　双混淆矩阵与差值

Confusion matrix comparison · `confusion_pair` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/confusion_pair_01.png" alt="K12 · 双混淆矩阵与差值 · 改进明显" width="460">](../../Research_Plot_Atlas_v4/previews/python/confusion_pair_01.png) | 同一批样本的两个分类器按行归一化后作差<br><br>**实例 01**　改进明显<br>四分类编号为 1–4。三列为真值与两个模型的预测类别，差值按行归一化后相减。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_confusion_pair.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_confusion_pair.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/confusion_pair_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/confusion_pair/01.csv) · [02](../../Research_Plot_Atlas_v4/data/confusion_pair/02.csv) · [03](../../Research_Plot_Atlas_v4/data/confusion_pair/03.csv) |

<a name="k13"></a>

### K13　训练曲线与泛化差距

Training dynamics · `learn_board` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/learn_board_01.png" alt="K13 · 训练曲线与泛化差距 · 稳定收敛" width="460">](../../Research_Plot_Atlas_v4/previews/python/learn_board_01.png) | 联排损失、准确率和泛化差距，标出验证损失最低轮<br><br>**实例 01**　稳定收敛<br>每行一轮，损失和准确率为合成学习轨迹，指标列可单独替换。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_learn_board.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_learn_board.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/learn_board_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/learn_board/01.csv) · [02](../../Research_Plot_Atlas_v4/data/learn_board/02.csv) · [03](../../Research_Plot_Atlas_v4/data/learn_board/03.csv) |

<a name="k14"></a>

### K14　多目标筛选与平行坐标

Selection across objectives · `grouped_trade` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/grouped_trade_01.png" alt="K14 · 多目标筛选与平行坐标 · 时延与精度" width="460">](../../Research_Plot_Atlas_v4/previews/python/grouped_trade_01.png) | 在成本与精度平面选取前沿，回看各项指标<br><br>**实例 01**　时延与精度<br>每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_grouped_trade.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_grouped_trade.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/grouped_trade_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/grouped_trade/01.csv) · [02](../../Research_Plot_Atlas_v4/data/grouped_trade/02.csv) · [03](../../Research_Plot_Atlas_v4/data/grouped_trade/03.csv) |

<a name="k15"></a>

### K15　分阶段时程与统计分布

Phased series and distributions · `time_dist` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/time_dist_01.png" alt="K15 · 分阶段时程与统计分布 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/time_dist_01.png) | 按运行阶段汇总多通道分布，与原曲线对应<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_time_dist.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_time_dist.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/time_dist_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/time_dist/01.csv) · [02](../../Research_Plot_Atlas_v4/data/time_dist/02.csv) · [03](../../Research_Plot_Atlas_v4/data/time_dist/03.csv) |

<a name="k16"></a>

### K16　漂移与滑窗诊断

Drift monitoring · `drift_board` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/drift_board_01.png" alt="K16 · 漂移与滑窗诊断 · 冲击与回稳" width="460">](../../Research_Plot_Atlas_v4/previews/python/drift_board_01.png) | 对照原始数据、滑动中心和离散度随时间变化<br><br>**实例 01**　冲击与回稳<br>首列为递增时间，其余列为同单位的同步信号。首行列名作为图例。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_drift_board.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_drift_board.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/drift_board_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/drift_board/01.csv) · [02](../../Research_Plot_Atlas_v4/data/drift_board/02.csv) · [03](../../Research_Plot_Atlas_v4/data/drift_board/03.csv) |

<a name="k17"></a>

### K17　平面运动学联图

Planar kinematics · `motion_board` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/motion_board_01.png" alt="K17 · 平面运动学联图 · 单周轨迹" width="460">](../../Research_Plot_Atlas_v4/previews/python/motion_board_01.png) | 同时显示轨迹、速度模长和加速度模长<br><br>**实例 01**　单周轨迹<br>按时间顺序输入参考与测量的位置，单位为米。二维图只取平面坐标。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_motion_board.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_motion_board.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/motion_board_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/motion_board/01.csv) · [02](../../Research_Plot_Atlas_v4/data/motion_board/02.csv) · [03](../../Research_Plot_Atlas_v4/data/motion_board/03.csv) |

<a name="k18"></a>

### K18　噪声鲁棒性与相对退化

Robustness profiles · `robustness_board` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/robustness_board_01.png" alt="K18 · 噪声鲁棒性与相对退化 · 线性退化" width="460">](../../Research_Plot_Atlas_v4/previews/python/robustness_board_01.png) | 跨噪声等级比较多个模型得分与相对基线的下降<br><br>**实例 01**　线性退化<br>首列是噪声强度，首行给出无噪声基准，后续各列为模型得分。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_robustness_board.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_robustness_board.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/robustness_board_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/robustness_board/01.csv) · [02](../../Research_Plot_Atlas_v4/data/robustness_board/02.csv) · [03](../../Research_Plot_Atlas_v4/data/robustness_board/03.csv) |

<a name="k19"></a>

### K19　相关矩阵与选中变量

Correlation drilldown · `corr_board` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/corr_board_01.png" alt="K19 · 相关矩阵与选中变量 · 正相关样本" width="460">](../../Research_Plot_Atlas_v4/previews/python/corr_board_01.png) | 矩阵定位最强非对角相关项，展开散点及残差<br><br>**实例 01**　正相关样本<br>每行一个样本，列为不同特征。相关矩阵使用 Pearson 相关；偏相关控制其他列。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_corr_board.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_corr_board.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/corr_board_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/corr_board/01.csv) · [02](../../Research_Plot_Atlas_v4/data/corr_board/02.csv) · [03](../../Research_Plot_Atlas_v4/data/corr_board/03.csv) |

<a name="k20"></a>

### K20　事件锁定平均与试次矩阵

Event-locked trials · `event_board` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/event_board_01.png" alt="K20 · 事件锁定平均与试次矩阵 · 低抖动" width="460">](../../Research_Plot_Atlas_v4/previews/python/event_board_01.png) | 同一时标下对齐试次热图、均值和逐点标准误<br><br>**实例 01**　低抖动<br>首列为相对事件时刻，其他列为独立试次轨迹，时间零点表示触发。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_event_board.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_event_board.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/event_board_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/event_board/01.csv) · [02](../../Research_Plot_Atlas_v4/data/event_board/02.csv) · [03](../../Research_Plot_Atlas_v4/data/event_board/03.csv) |

<a name="k21"></a>

### K21　四模型密度回归对照

Density regression matrix · `calibration_grid` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/calibration_grid_01.png" alt="K21 · 四模型密度回归对照 · 紧密一致" width="460">](../../Research_Plot_Atlas_v4/previews/python/calibration_grid_01.png) | 同尺度对照四种测量方法，图内标出决定系数、偏差与均方根误差<br><br>**实例 01**　紧密一致<br>首列为参考测量，其余每列为一个模型的估计。颜色表示二维等宽分箱计数。偏差为估计减参考，决定系数来自含截距回归。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_calibration_grid.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_calibration_grid.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/calibration_grid_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/calibration_grid/01.csv) · [02](../../Research_Plot_Atlas_v4/data/calibration_grid/02.csv) · [03](../../Research_Plot_Atlas_v4/data/calibration_grid/03.csv) · [04](../../Research_Plot_Atlas_v4/data/calibration_grid/04.csv) · [05](../../Research_Plot_Atlas_v4/data/calibration_grid/05.csv) · [06](../../Research_Plot_Atlas_v4/data/calibration_grid/06.csv) |

<a name="k22"></a>

### K22　双条件分组气泡回归

Paired condition bubble regressions · `bubble_pairs` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/bubble_pairs_01.png" alt="K22 · 双条件分组气泡回归 · 紧密一致" width="460">](../../Research_Plot_Atlas_v4/previews/python/bubble_pairs_01.png) | 对照两个工况中分组测量的线性关系和样本权重，实线为普通最小二乘拟合<br><br>**实例 01**　紧密一致<br>依次为参考、测量、组号 1–8、样本量，气泡面积与样本量成比例。第 5 列为条件 B 的测量，回归按各点等权拟合。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_bubble_pairs.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_bubble_pairs.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/bubble_pairs_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/bubble_pairs/01.csv) · [02](../../Research_Plot_Atlas_v4/data/bubble_pairs/02.csv) · [03](../../Research_Plot_Atlas_v4/data/bubble_pairs/03.csv) · [04](../../Research_Plot_Atlas_v4/data/bubble_pairs/04.csv) · [05](../../Research_Plot_Atlas_v4/data/bubble_pairs/05.csv) · [06](../../Research_Plot_Atlas_v4/data/bubble_pairs/06.csv) |

<a name="k23"></a>

### K23　双工况场与差值剖面

Pair of fields and difference profile · `field_comparison` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/field_comparison_01.png" alt="K23 · 双工况场与差值剖面 · 左侧增强" width="460">](../../Research_Plot_Atlas_v4/previews/python/field_comparison_01.png) | 两个工况共用色阶，对比空间差值及最大差异所在行的剖面<br><br>**实例 01**　左侧增强<br>每行是 X、Y、场 A 和场 B，必须覆盖完整矩形网格。两幅场使用同一色阶，差值为 B 减 A，沿最大绝对差值所在行切片。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_field_comparison.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_field_comparison.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/field_comparison_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/field_comparison/01.csv) · [02](../../Research_Plot_Atlas_v4/data/field_comparison/02.csv) · [03](../../Research_Plot_Atlas_v4/data/field_comparison/03.csv) · [04](../../Research_Plot_Atlas_v4/data/field_comparison/04.csv) · [05](../../Research_Plot_Atlas_v4/data/field_comparison/05.csv) · [06](../../Research_Plot_Atlas_v4/data/field_comparison/06.csv) |

<a name="k24"></a>

### K24　事件分区与纵深剖面

Events and depth profiles · `profile_events` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/profile_events_01.png" alt="K24 · 事件分区与纵深剖面 · 窄带正异常" width="460">](../../Research_Plot_Atlas_v4/previews/python/profile_events_01.png) | 把越界时段、深度异常和阈值等值线按同一时间轴对齐<br><br>**实例 01**　窄带正异常<br>首列为递增时间，后面各列名为 Z 加深度米数，由浅至深等距排列。数据为有符号温度异常，轮廓为 ±1 °C，时序阴影按表层 ±0.6 °C 判定。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_profile_events.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_profile_events.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/profile_events_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/profile_events/01.csv) · [02](../../Research_Plot_Atlas_v4/data/profile_events/02.csv) · [03](../../Research_Plot_Atlas_v4/data/profile_events/03.csv) · [04](../../Research_Plot_Atlas_v4/data/profile_events/04.csv) · [05](../../Research_Plot_Atlas_v4/data/profile_events/05.csv) · [06](../../Research_Plot_Atlas_v4/data/profile_events/06.csv) |

<a name="k25"></a>

### K25　双指标分箱与趋势联图

Two aligned box-plot trends · `trend_boxes` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/trend_boxes_01.png" alt="K25 · 双指标分箱与趋势联图 · 递减组" width="460">](../../Research_Plot_Atlas_v4/previews/python/trend_boxes_01.png) | 以相同分箱并列两个响应量的分布和中位数走势<br><br>**实例 01**　递减组<br>一列对应一个分箱，每行一个观测，箱体取四分位数，须线延伸到 1.5 IQR 内最远的观测。前后两半分别为指标 A 与 B，分箱顺序相同。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_trend_boxes.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_trend_boxes.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/trend_boxes_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/trend_boxes/01.csv) · [02](../../Research_Plot_Atlas_v4/data/trend_boxes/02.csv) · [03](../../Research_Plot_Atlas_v4/data/trend_boxes/03.csv) · [04](../../Research_Plot_Atlas_v4/data/trend_boxes/04.csv) · [05](../../Research_Plot_Atlas_v4/data/trend_boxes/05.csv) · [06](../../Research_Plot_Atlas_v4/data/trend_boxes/06.csv) |

[回到选图目录](README.md)
