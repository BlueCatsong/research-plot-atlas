# E · 机器学习与模型评价

**Model evaluation**　24 种图形 · 72 个实例

[全部类别](README.md) · [数据映射](../paper-plot.md) · [项目首页](../../README.md)

评估分类器、预测误差与泛化。 下方展示 Python 实绘示例。点缩略图查看原尺寸，点 MATLAB 预览核对另一种实现。所有数据为合成演示。直接映射仍需确认列名、单位与统计假设。

[E01](#e01) · [E02](#e02) · [E03](#e03) · [E04](#e04) · [E05](#e05) · [E06](#e06) · [E07](#e07) · [E08](#e08) · [E09](#e09) · [E10](#e10) · [E11](#e11) · [E12](#e12) · [E13](#e13) · [E14](#e14) · [E15](#e15) · [E16](#e16) · [E17](#e17) · [E18](#e18) · [E19](#e19) · [E20](#e20) · [E21](#e21) · [E22](#e22) · [E23](#e23) · [E24](#e24)

<a name="e01"></a>

### E01　ROC曲线

ROC curve · `roc` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/roc_01.png" alt="E01 · ROC曲线 · 均衡类别" width="460">](../../Research_Plot_Atlas_v4/previews/python/roc_01.png) | 二分类接收者工作特征<br><br>**实例 01**　均衡类别<br>首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_roc.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_roc.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/roc_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/roc/01.csv) · [02](../../Research_Plot_Atlas_v4/data/roc/02.csv) · [03](../../Research_Plot_Atlas_v4/data/roc/03.csv) |

<a name="e02"></a>

### E02　PR曲线

Precision–recall curve · `pr` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/pr_01.png" alt="E02 · PR曲线 · 均衡类别" width="460">](../../Research_Plot_Atlas_v4/previews/python/pr_01.png) | 不平衡分类评估<br><br>**实例 01**　均衡类别<br>首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_pr.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_pr.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/pr_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/pr/01.csv) · [02](../../Research_Plot_Atlas_v4/data/pr/02.csv) · [03](../../Research_Plot_Atlas_v4/data/pr/03.csv) |

<a name="e03"></a>

### E03　多模型混淆矩阵对照

Confusion matrices by model · `confusion` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/confusion_02.png" alt="E03 · 多模型混淆矩阵对照 · 正例约两成" width="460">](../../Research_Plot_Atlas_v4/previews/python/confusion_02.png) | 同一批样本、同一阈值，核对计数与按真值归一化的比例<br><br>**实例 02**　正例约两成<br>首列为 0/1 真值，其余为同一批样本的各模型正类概率。逐模型并列，默认概率达到 0.5 判为正，百分比按真实类别逐行计算。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_confusion.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_confusion.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/confusion_02.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/confusion/01.csv) · [02](../../Research_Plot_Atlas_v4/data/confusion/02.csv) · [03](../../Research_Plot_Atlas_v4/data/confusion/03.csv) |

<a name="e04"></a>

### E04　训练损失与验证准确率

Loss and accuracy by epoch · `loss` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/loss_01.png" alt="E04 · 训练损失与验证准确率 · 稳定收敛" width="460">](../../Research_Plot_Atlas_v4/previews/python/loss_01.png) | 联看训练与验证轨迹，同步标记最小验证损失所在轮次及对应准确率<br><br>**实例 01**　稳定收敛<br>依次为轮次、训练损失、验证损失、训练准确率和验证准确率。准确率按 0–1 输入，竖线标记第一次取得最小验证损失的轮次。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_loss.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_loss.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/loss_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/loss/01.csv) · [02](../../Research_Plot_Atlas_v4/data/loss/02.csv) · [03](../../Research_Plot_Atlas_v4/data/loss/03.csv) |

<a name="e05"></a>

### E05　学习曲线

Learning curve · `learning` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/learning_01.png" alt="E05 · 学习曲线 · 快速饱和" width="460">](../../Research_Plot_Atlas_v4/previews/python/learning_01.png) | 样本量与泛化性能<br><br>**实例 01**　快速饱和<br>前三列为样本量、训练和验证得分，末列给定验证得分的重复试验标准差。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_learning.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_learning.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/learning_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/learning/01.csv) · [02](../../Research_Plot_Atlas_v4/data/learning/02.csv) · [03](../../Research_Plot_Atlas_v4/data/learning/03.csv) |

<a name="e06"></a>

### E06　t-SNE 特征分布

t-SNE embedding · `tsne` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/tsne_01.png" alt="E06 · t-SNE 特征分布 · 清晰分群" width="460">](../../Research_Plot_Atlas_v4/previews/python/tsne_01.png) | 高维特征可视化<br><br>**实例 01**　清晰分群<br>首列为类别编号 1–3，随后六列为合成特征。末两列是实际降维结果。更换特征后用 embeddings.py 重算，或直接填入已有嵌入坐标。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_tsne.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_tsne.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/tsne_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/tsne/01.csv) · [02](../../Research_Plot_Atlas_v4/data/tsne/02.csv) · [03](../../Research_Plot_Atlas_v4/data/tsne/03.csv) |

<a name="e07"></a>

### E07　UMAP 嵌入与组特征

UMAP and standardized feature profiles · `umap` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/umap_01.png" alt="E07 · UMAP 嵌入与组特征 · 清晰分群" width="460">](../../Research_Plot_Atlas_v4/previews/python/umap_01.png) | 投影坐标和各类原始特征的平均标准分并排，避免仅凭投影距离解释分组<br><br>**实例 01**　清晰分群<br>首列为类别编号 1–3，随后六列为合成特征。末两列是实际降维结果。更换特征后用 embeddings.py 重算，或直接填入已有嵌入坐标。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_umap.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_umap.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/umap_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/umap/01.csv) · [02](../../Research_Plot_Atlas_v4/data/umap/02.csv) · [03](../../Research_Plot_Atlas_v4/data/umap/03.csv) |

<a name="e08"></a>

### E08　SHAP 特征贡献蜂群图

SHAP beeswarm · `shap` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/shap_01.png" alt="E08 · SHAP 特征贡献蜂群图 · 清晰分群" width="460">](../../Research_Plot_Atlas_v4/previews/python/shap_01.png) | 独立均值基线下线性模型的加性归因<br><br>**实例 01**　清晰分群<br>首列为类别编号 1–3，随后六列为合成特征。示例为独立均值基线的线性模型，六个权重写在绘图代码中。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_shap.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_shap.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/shap_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/shap/01.csv) · [02](../../Research_Plot_Atlas_v4/data/shap/02.csv) · [03](../../Research_Plot_Atlas_v4/data/shap/03.csv) |

<a name="e09"></a>

### E09　特征贡献与样本分布

Global and per-sample linear contributions · `feature_importance` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/feature_importance_01.png" alt="E09 · 特征贡献与样本分布 · 清晰分群" width="460">](../../Research_Plot_Atlas_v4/previews/python/feature_importance_01.png) | 指定线性模型的平均绝对贡献和每个样本的有符号贡献<br><br>**实例 01**　清晰分群<br>首列为类别编号 1–3，随后六列为合成特征。示例为独立均值基线的线性模型，六个权重写在绘图代码中。 使用自己的模型时请将 reference 替换为对应的真实线性模型系数。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_feature_importance.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_feature_importance.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/feature_importance_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/feature_importance/01.csv) · [02](../../Research_Plot_Atlas_v4/data/feature_importance/02.csv) · [03](../../Research_Plot_Atlas_v4/data/feature_importance/03.csv) |

<a name="e10"></a>

### E10　特征相关性热图

Feature-correlation matrix · `feature_corr` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/feature_corr_01.png" alt="E10 · 特征相关性热图 · 清晰分群" width="460">](../../Research_Plot_Atlas_v4/previews/python/feature_corr_01.png) | 识别特征冗余<br><br>**实例 01**　清晰分群<br>首列为类别编号 1–3，随后六列为合成特征。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_feature_corr.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_feature_corr.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/feature_corr_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/feature_corr/01.csv) · [02](../../Research_Plot_Atlas_v4/data/feature_corr/02.csv) · [03](../../Research_Plot_Atlas_v4/data/feature_corr/03.csv) |

<a name="e11"></a>

### E11　校准曲线

Calibration curve · `calibration` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/calibration_01.png" alt="E11 · 校准曲线 · 均衡类别" width="460">](../../Research_Plot_Atlas_v4/previews/python/calibration_01.png) | 分类概率可靠性<br><br>**实例 01**　均衡类别<br>首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_calibration.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_calibration.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/calibration_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/calibration/01.csv) · [02](../../Research_Plot_Atlas_v4/data/calibration/02.csv) · [03](../../Research_Plot_Atlas_v4/data/calibration/03.csv) |

<a name="e12"></a>

### E12　精度与资源开销

Accuracy versus resources · `efficiency` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/efficiency_01.png" alt="E12 · 精度与资源开销 · 时延与精度" width="460">](../../Research_Plot_Atlas_v4/previews/python/efficiency_01.png) | 时延与精度关系，配每个方法的内存及能耗<br><br>**实例 01**　时延与精度<br>每行一个方案。时延、内存、能耗越小越好，准确率越大越好。对照基线为首行。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_efficiency.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_efficiency.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/efficiency_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/efficiency/01.csv) · [02](../../Research_Plot_Atlas_v4/data/efficiency/02.csv) · [03](../../Research_Plot_Atlas_v4/data/efficiency/03.csv) |

<a name="e13"></a>

### E13　分类阈值与指标权衡

Threshold sweep and precision–recall trade-off · `threshold_sweep` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/threshold_sweep_01.png" alt="E13 · 分类阈值与指标权衡 · 均衡类别" width="460">](../../Research_Plot_Atlas_v4/previews/python/threshold_sweep_01.png) | 在同一阈值格点上检查精确率、召回率和 F1，同时列出最优点与对应计数<br><br>**实例 01**　均衡类别<br>第一列为 0/1 真值，只使用最后一列的正类概率。对 0.01 至 0.99 的 121 个阈值做描述性比较。相同 F1 时取较小阈值，测试集不能用来调阈值。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_threshold_sweep.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_threshold_sweep.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/threshold_sweep_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/threshold_sweep/01.csv) · [02](../../Research_Plot_Atlas_v4/data/threshold_sweep/02.csv) · [03](../../Research_Plot_Atlas_v4/data/threshold_sweep/03.csv) |

<a name="e14"></a>

### E14　误报与漏报局部对照

Detection error trade-off at low false-positive rates · `det` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/det_01.png" alt="E14 · 误报与漏报局部对照 · 均衡类别" width="460">](../../Research_Plot_Atlas_v4/previews/python/det_01.png) | 共用全域误报与漏报量尺，分出低误报区间，按真实阈值逐一计算各模型阶梯轨迹<br><br>**实例 01**　均衡类别<br>首列为 0/1 真值，其余为同一批样本各模型的正类评分。同分同时改变分类，横纵轴按原始错误率，连接线仅作引导。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_det.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_det.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/det_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/det/01.csv) · [02](../../Research_Plot_Atlas_v4/data/det/02.csv) · [03](../../Research_Plot_Atlas_v4/data/det/03.csv) |

<a name="e15"></a>

### E15　预测一致性与误差

Parity and residuals · `parity` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/parity_01.png" alt="E15 · 预测一致性与误差 · 随机误差" width="460">](../../Research_Plot_Atlas_v4/previews/python/parity_01.png) | 实测与预测的恒等线对照及逐样本误差<br><br>**实例 01**　随机误差<br>两列依次为实测与预测值，虚线为恒等线。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_parity.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_parity.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/parity_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/parity/01.csv) · [02](../../Research_Plot_Atlas_v4/data/parity/02.csv) · [03](../../Research_Plot_Atlas_v4/data/parity/03.csv) |

<a name="e16"></a>

### E16　回归残差与边际分布

Residuals with a marginal histogram · `residual_model` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/residual_model_01.png" alt="E16 · 回归残差与边际分布 · 同方差噪声" width="460">](../../Research_Plot_Atlas_v4/previews/python/residual_model_01.png) | 用共同纵轴对齐拟合残差与样本直方图，标出零线和均方根误差<br><br>**实例 01**　同方差噪声<br>每行一组输入与观测值。经典回归区间假定线性、独立、等方差及正态误差，后两例用于诊断假设偏离。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_residual_model.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_residual_model.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/residual_model_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/residual_model/01.csv) · [02](../../Research_Plot_Atlas_v4/data/residual_model/02.csv) · [03](../../Research_Plot_Atlas_v4/data/residual_model/03.csv) |

<a name="e17"></a>

### E17　PCA 得分图

PCA score plot · `pca` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/pca_01.png" alt="E17 · PCA 得分图 · 清晰分群" width="460">](../../Research_Plot_Atlas_v4/previews/python/pca_01.png) | 线性降维与分布<br><br>**实例 01**　清晰分群<br>首列为类别编号 1–3，随后六列为合成特征。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_pca.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_pca.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/pca_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/pca/01.csv) · [02](../../Research_Plot_Atlas_v4/data/pca/02.csv) · [03](../../Research_Plot_Atlas_v4/data/pca/03.csv) |

<a name="e18"></a>

### E18　轮廓系数图

Silhouette plot · `silhouette` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/silhouette_01.png" alt="E18 · 轮廓系数图 · 清晰分群" width="460">](../../Research_Plot_Atlas_v4/previews/python/silhouette_01.png) | 聚类质量<br><br>**实例 01**　清晰分群<br>首列为类别编号 1–3，随后六列为合成特征。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_silhouette.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_silhouette.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/silhouette_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/silhouette/01.csv) · [02](../../Research_Plot_Atlas_v4/data/silhouette/02.csv) · [03](../../Research_Plot_Atlas_v4/data/silhouette/03.csv) |

<a name="e19"></a>

### E19　超参数搜索热图

Hyperparameter heatmap · `hyperparam` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/hyperparam_01.png" alt="E19 · 超参数搜索热图 · 中央最优" width="460">](../../Research_Plot_Atlas_v4/previews/python/hyperparam_01.png) | 模型调参表现<br><br>**实例 01**　中央最优<br>首列为网络宽度，后续每列为对应学习率下的验证得分。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_hyperparam.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_hyperparam.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/hyperparam_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/hyperparam/01.csv) · [02](../../Research_Plot_Atlas_v4/data/hyperparam/02.csv) · [03](../../Research_Plot_Atlas_v4/data/hyperparam/03.csv) |

<a name="e20"></a>

### E20　低误报区 ROC 放大图

Low-FPR ROC detail · `roc_zoom` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/roc_zoom_01.png" alt="E20 · 低误报区 ROC 放大图 · 均衡类别" width="460">](../../Research_Plot_Atlas_v4/previews/python/roc_zoom_01.png) | 突出低误报区内三种模型的表现<br><br>**实例 01**　均衡类别<br>首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_roc_zoom.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_roc_zoom.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/roc_zoom_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/roc_zoom/01.csv) · [02](../../Research_Plot_Atlas_v4/data/roc_zoom/02.csv) · [03](../../Research_Plot_Atlas_v4/data/roc_zoom/03.csv) |

<a name="e21"></a>

### E21　等 F1 线与 PR 曲线

Iso-F1 precision–recall · `pr_iso` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/pr_iso_01.png" alt="E21 · 等 F1 线与 PR 曲线 · 均衡类别" width="460">](../../Research_Plot_Atlas_v4/previews/python/pr_iso_01.png) | 沿 PR 曲线标记最佳 F1 点，并绘制参考等值线<br><br>**实例 01**　均衡类别<br>首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_pr_iso.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_pr_iso.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/pr_iso_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/pr_iso/01.csv) · [02](../../Research_Plot_Atlas_v4/data/pr_iso/02.csv) · [03](../../Research_Plot_Atlas_v4/data/pr_iso/03.csv) |

<a name="e22"></a>

### E22　提升与累计增益曲线

Lift and cumulative gain · `lift_gain` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/lift_gain_01.png" alt="E22 · 提升与累计增益曲线 · 均衡类别" width="460">](../../Research_Plot_Atlas_v4/previews/python/lift_gain_01.png) | 按预测分数排序，评估优先检查样本的收益<br><br>**实例 01**　均衡类别<br>首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_lift_gain.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_lift_gain.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/lift_gain_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/lift_gain/01.csv) · [02](../../Research_Plot_Atlas_v4/data/lift_gain/02.csv) · [03](../../Research_Plot_Atlas_v4/data/lift_gain/03.csv) |

<a name="e23"></a>

### E23　可靠性图与分箱样本量

Reliability and support · `reliability_hist` · 需定制

| [<img src="../../Research_Plot_Atlas_v4/previews/python/reliability_hist_01.png" alt="E23 · 可靠性图与分箱样本量 · 均衡类别" width="460">](../../Research_Plot_Atlas_v4/previews/python/reliability_hist_01.png) | 检查预测概率校准程度和每箱样本数<br><br>**实例 01**　均衡类别<br>首列是 0/1 真值，另三列是同一批样本的正类概率。单模型面板取最后一列，默认阈值 0.5。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_reliability_hist.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_reliability_hist.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/reliability_hist_01.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/reliability_hist/01.csv) · [02](../../Research_Plot_Atlas_v4/data/reliability_hist/02.csv) · [03](../../Research_Plot_Atlas_v4/data/reliability_hist/03.csv) |

<a name="e24"></a>

### E24　交叉验证配对与折间差

Matched folds and score differences · `cv_folds` · 可直接映射

| [<img src="../../Research_Plot_Atlas_v4/previews/python/cv_folds_03.png" alt="E24 · 交叉验证配对与折间差 · 10 折共用划分" width="460">](../../Research_Plot_Atlas_v4/previews/python/cv_folds_03.png) | 保留同一测试折的连线和相对首列模型的逐折差值<br><br>**实例 03**　10 折共用划分<br>每行对应同一测试折。各折并不独立，折间波动仅作描述。 |
| :--- | :--- |
| [MATLAB](../../Research_Plot_Atlas_v4/matlab/atlas_cv_folds.m) · [Python](../../Research_Plot_Atlas_v4/python/atlas_cv_folds.py) · [MATLAB 预览](../../Research_Plot_Atlas_v4/previews/matlab/cv_folds_03.png) | CSV　[01](../../Research_Plot_Atlas_v4/data/cv_folds/01.csv) · [02](../../Research_Plot_Atlas_v4/data/cv_folds/02.csv) · [03](../../Research_Plot_Atlas_v4/data/cv_folds/03.csv) |

[回到选图目录](README.md)
