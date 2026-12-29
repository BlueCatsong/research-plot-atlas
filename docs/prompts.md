# 一句话选图

[项目首页](../README.md) · [English prompts](#english-prompts) · [论文出图与安装](paper-plot.md) · [完整图廊](gallery/README.md)

先说希望读者从图中看出什么。**只选图可以不提供数据。** 需要绘图时，再给出文件、字段含义、单位、目标图号与输出格式。你可以让助手完成选列、配置、绘制和回读。

## 第一次使用

- **已经打开仓库**　在 Codex 打开完整的最新代码仓库，新建对话。支持自动匹配的客户端可以直接理解绘图请求。写上 `$plot-atlas` 可明确指定仓库的 [绘图 Skill](../.agents/skills/plot-atlas/SKILL.md)。
- **在其他论文目录中**　按 [安装说明](paper-plot.md#在-codex-中调用) 创建跨项目入口，或把本地仓库中 `paper-plot/SKILL.md` 的实际路径发给助手。保留图册位置，每篇论文有自己的输入与图号。
- **还没有下载**　可把下面这段话交给能联网、访问工作区并运行 Python 的编程助手。只读的聊天窗口或 GitHub 网页无法直接打开本机 Excel、调用 MATLAB 或安装工具。

```text
请使用 https://github.com/BlueCatsong/research-plot-atlas 的最新主分支。
若本地已有完整仓库就复用，否则克隆到当前工作区中的独立目录，不覆盖已有文件。
阅读 paper-plot/SKILL.md 和 LICENSE，检查当前 Python 环境是否具备仓库要求的依赖。
我想比较四组响应延迟，既要看每个观测，又要看分布形状。
请直接调用图册，展示两张合成预览，说明各适合回答什么问题。只推荐，先不出图。
```

上例可先看 [C06 雨云图](gallery/C.md#c06)。原始点、箱体和密度在同一组旁边。如果每组只有几次测量，优先看 [C03 箱线与散点](gallery/C.md#c03)，避免过度解释平滑密度的峰形。

## 两种布局怎样选

```text
$plot-atlas 八个模型各有校准前、后的识别率。保留两个读数，还要看到净增减。
给我比较最合适的两个实例，先看图，不出图。
```

| [A07 · 比较差多少](gallery/A.md#a07) | [A15 · 比较次序怎么变](gallery/A.md#a15) |
| :---: | :---: |
| [![前后读数与净变化并排](../Research_Plot_Atlas_v4/previews/python/dumbbell_04.png)](../Research_Plot_Atlas_v4/previews/python/dumbbell_04.png) | [![两端数值和排名由斜率线关联](../Research_Plot_Atlas_v4/previews/python/slope_04.png)](../Research_Plot_Atlas_v4/previews/python/slope_04.png) |
| 每种方法占一行，右栏显示后减前，百分数之差按百分点读。 | 连线交叉能看出名次互换。若读者主要想查精确差值，优先选左图。 |

两张图都取第 4 例的合成数据。如果每行是一名受试者的两次测量，改用 [J10](gallery/J.md#j10) 看个体变化，或用 [J01](gallery/J.md#j01) 估计配对均值差。行列的含义会影响选择。

## 试一张不用准备数据的图

```text
$plot-atlas 使用论文绘图示例/按图意选图.json，在论文绘图示例目录运行四路载荷、两处峰值放大的合成演示。
先说明自动匹配的图号与理由，再用 Python 绘制并检查源数据和两个窗口。
把 PNG、宽 182 mm 的 PDF、脚本和署名说明的路径发给我。
```

[该任务](../论文绘图示例/按图意选图.json) 提供四路同步载荷和两个时间范围，省略了模板编号。首选 [I01 第 2 例](gallery/I.md#i01) 在主图上方显示两处细节。若上方曲线密集，备选 [I03](gallery/I.md#i03) 将放大区单独放到下排。

| [I01 · 主图内双窗](gallery/I.md#i01) | [I03 · 下排分段放大](gallery/I.md#i03) |
| :---: | :---: |
| [![四路载荷和两个嵌入窗口](../Research_Plot_Atlas_v4/previews/python/zoom_dual_02.png)](../Research_Plot_Atlas_v4/previews/python/zoom_dual_02.png) | [![整体曲线与并排的两个细节区](../Research_Plot_Atlas_v4/previews/python/zoom_stack_02.png)](../Research_Plot_Atlas_v4/previews/python/zoom_stack_02.png) |

图册预览与演示任务使用合成数据。绘制论文图时只使用论文项目中明确指定的输入。

## 换成自己的数据

下列路径、列名、时间范围和单位都可以修改。只希望推荐时，最后加一句“给我看候选预览，先不要生成文件”。

### 多源信号与局部放大

```text
$plot-atlas 读取 data/信号.xlsx 的工况 A。时间列是 t_ms，参考载荷和测点甲、乙、丙均为 kN。
检查各列是否同步、有无缺测。保留全程，放大 33–49 ms 和 101–119 ms。
选图后直接用 MATLAB 绘制 Fig04，输出可编辑 FIG、600 dpi PNG、宽 182 mm 的 PDF。
保留原表，另存新版本，回读每路信号与窗口内的采样点。
```

### 十二路振动和线型

```text
$plot-atlas 用 data/vibration.csv 绘制 Fig05。第一列为时间 (s)，S01 到 S12 为速度 (mm/s)。
各通道共用时间轴，区分颜色、线型和错位点标记。先比较叠加与分面的可读性。
采用适合双栏宽度的方案，用 Python 出图，给出脚本和 PDF。
```

十二路信号可先看 [I05 第 4 例](gallery/I.md#i05)。如果分面，需核实每张图的通道数。I15 单张支持 2、4、6 或 8 路。

### 雷达图与读数矩阵

```text
$plot-atlas 用 data/scores.xlsx 的评估表。每行一种方法，第一列为方法名。
其余六列已按同一规则转成 0–1 评分，越大越好。比较三种算法，既看整体轮廓，也看准确得分。
说明为什么选择这张图。核实数据后用 Python 画 Fig06，并标出每项的最高分。
```

三种方法可看 [D12](gallery/D.md#d12)，方法较多优先看 [A20](gallery/A.md#a20)。若源表是原始功耗、准确率和时间，需要先明确评分基准与方向，避免把不同量纲直接放在同一评分轴上。

### 样本波动与均值的不确定性

```text
$plot-atlas 读取 data/repeats.csv，每列一种方法，每行一次独立重复试验，单位为 ms。
我要展示样本均值和双侧 95% t 置信区间，保留每个观测，核对每组样本数。
推荐模板并用 Python 画 Fig07，复算区间端点。
```

看均值的不确定性可选 [A05](gallery/A.md#a05) 或 [J05](gallery/J.md#j05)。若要表示组内波动，换成 [C19 样本标准差](gallery/C.md#c19)。如果每行是同一对象在不同条件下的读数，请先说明配对关系。

### 分类评测和低误报区域

```text
$plot-atlas 使用 data/test_scores.csv，truth 为 0/1 真值，1 为阳性。
model_a 和 model_b 是同一批测试样本的连续阳性评分，越大越偏向阳性。
比较低误报区的 ROC 并保留全曲线，放大横轴 0–0.10、纵轴 0.40–1.00。
先核对正类和轴限，若有效点被裁掉请说明，再绘制 Fig08。不要用测试集选阈值。
```

可看 [E20](gallery/E.md#e20) 的局部放大。若关心稀少正类的查准率和召回率，比较 [E02](gallery/E.md#e02)。只有预测类别时不能把标签当作连续评分。

### 已选定模板，后续只改图

```text
$plot-atlas 复用 Fig04 上一版的原始数据和字段映射，保留原来的图号与模板。
只把配色换成 fusion，核对两处放大范围，保留黑色刻度和四边框。
沿用上次的栏宽，另存为下一个版本，说明数据有没有变化。
```

## 离线选择

下载仓库后双击 [论文绘图助手.html](../论文绘图助手.html)。左侧输入图意，候选卡片列出模板、理由、实例和适配方式。点击卡片可以切换实例与配色。右侧选择“只推荐”或“核对后绘图”，复制请求到 Codex。这个网页只按文字匹配，不读取本地数据文件。

[![输入校准前后的目标后，离线显示三个候选及可复制的请求](assets/recommendations.png)](assets/recommendations.png)

## English prompts

Open the complete repository in a fresh Codex session. After installing the root requirements, use ordinary language or explicitly invoke `$plot-atlas`. To use it in a separate paper project, keep the checkout in place and run the following once from its root.

```shell
python -m pip install -r requirements.txt
python tools/install_paper_plot.py --name plot-atlas
```

Open your paper directory in a new session. Without installing an entry you can also give a local coding assistant the absolute path to [paper-plot/SKILL.md](../paper-plot/SKILL.md). The browser-based picker uses text only. Checking a file and running Python or MATLAB require access to your local environment.

```text
$plot-atlas Compare the accuracy of eight models before and after calibration.
Show two previews, one for exact changes in percentage points and one for rank changes.
Explain which comparison each supports. Do not create files.
```

```text
$plot-atlas Use data/signals.csv. Time is in ms, and the reference and three sensor
loads are in kN. Check alignment, missing values and units. Show the full traces and
zoom into 33–49 ms and 101–119 ms. Choose the layout and create Fig04 with MATLAB.
Save the editable FIG, a 600 dpi PNG and a 182 mm PDF. Verify against the source.
```

```text
$plot-atlas Each row in data/metrics.csv is a method. The first column contains names.
Six normalized metrics share a 0–1 scale with higher scores preferred.
Compare three methods and show the precise values beside each profile. Choose a layout,
draw Fig06 with Python, and check the per-metric maxima against the original table.
```

## 发表时署名

限非商业科研、教学和个人学习。请在图注、致谢或参考文献中注明 BlueCatsong、Research Plot Atlas 和仓库链接。每个新版本的 `CREDIT.txt` 提供可复制的中英文文字。禁止商用和擅自分发代码。详见 [使用条款](../LICENSE) 和 [引用信息](../CITATION.cff)。
