# 用自己的论文数据绘图

[项目首页](../README.md) · [按图选模板](gallery/README.md) · [比较图输入说明](../Research_Plot_Atlas_v4/比较图输入说明.md) · [命令行入口](../paper-plot/scripts/paper_plot.py)

同一套图册可以服务多篇论文。建议把仓库放在固定位置，每篇论文都有独立的数据目录、任务文件和版本记录。图册的编号如 `I01` 表示图型，`Fig04` 表示这篇论文中的图号，`v001` 是这张图的一次输出。

## 在 Codex 中调用

**打开仓库就能选图。** 下载或克隆完整代码仓库，保留隐藏目录 `.agents`、`paper-plot` 和 `Research_Plot_Atlas_v4`。在 Python 环境中安装根目录的依赖，随后在 Codex 打开仓库并新建对话。支持仓库 Skill 的客户端会发现 [`$plot-atlas`](../.agents/skills/plot-atlas/SKILL.md)。可直接说想比较什么，或用名字明确调用。

```text
$plot-atlas 我有 3 种控制器、6 项已同向化的 0–1 得分。先比较两种布局，
给我看预览、读图方法和适用条件，不绘制研究图。
```

**跨论文复用。** 将仓库放在固定位置。下面的命令在仓库根目录运行，安装后在独立的论文项目中新建对话。

```shell
python -m pip install -r requirements.txt
python tools/install_paper_plot.py --name plot-atlas --dry-run
python tools/install_paper_plot.py --name plot-atlas
```

默认安装到 `$CODEX_HOME/skills/plot-atlas`，未设置时位于用户主目录的 `.codex/skills/plot-atlas`。入口记录当前仓库位置，原数据和图册留在原处。已有同名入口时会拒绝覆盖。省略 `--name plot-atlas` 可安装兼容入口 `$paper-plot`。使用旧版本或移动仓库后，可直接指定新仓库里 [paper-plot/SKILL.md](../paper-plot/SKILL.md) 的绝对路径。

**不安装也可在其他项目调用。** 给能够访问本地文件和运行 Python 的助手指定完整仓库路径，请它遵循该仓库中的 `paper-plot/SKILL.md`，使用图册的绝对脚本路径，在你的论文目录处理数据。网页上的 GitHub 链接本身不能读取本地文件。

[查看中英文提示词](prompts.md) · [选图输入与研究设计](../Research_Plot_Atlas_v4/比较图输入说明.md)

## 先试三张合成图

从仓库根目录安装依赖。Python 3.12 和 Windows 上的 MATLAB R2024a 已实测。下列临时演示默认用 Python 画出前后对比、雷达和双窗放大图。加上 `--engine both` 可同时验证 MATLAB。

```shell
python -m pip install -r requirements.txt
python tests/paper_demo.py
```

上面的测试会在临时目录运行并清理演示结果。想保留结果，运行下列命令。图 6、图 7 的 `engine` 都是 `both`，只有 Python 时先复制一份 JSON，把 `engine` 改成 `python`，仍保留 `"demo": true`。图 8 默认只用 Python。

```shell
python -X utf8 paper-plot/scripts/paper_plot.py show A07 --case 4
python -X utf8 paper-plot/scripts/paper_plot.py plan 论文绘图示例/图6.json --project 论文绘图示例
python -X utf8 paper-plot/scripts/paper_plot.py draw 论文绘图示例/图6.json --project 论文绘图示例
python -X utf8 paper-plot/scripts/paper_plot.py check 论文绘图示例/figures/Fig06/v001 --project 论文绘图示例 --live
```

以 `draw` 打印的文件夹为准。第二次运行会写入 `v002`。`plan` 只预览映射，`check --live` 对照当前源文件、选列快照和输出校验值。

| 可以照着改的例子 | 输入和任务 | 定宽 PDF |
|---|---|---|
| A07 前后对比，差值为后减前 | [两行八列](../论文绘图示例/data/演示前后对比.csv) · [图 6](../论文绘图示例/图6.json) | [MATLAB 成品](examples/Fig06-matlab.pdf) |
| D12 雷达加读数矩阵 | [三行六列](../论文绘图示例/data/演示指标评分.csv) · [图 7](../论文绘图示例/图7.json) | [Python 成品](examples/Fig07-python.pdf) |

原始表还包含一列行名。任务中的 `columns` 只选参与统计或绘图的数值列。

## 从图意到实际出图

选图时可以只说研究问题。`recommend` 只读匹配图意，在给定表格时复用出图程序的数据检查。候选的 `paths` 包含 MATLAB 和 Python 的真实预览及源代码路径，`excluded` 解释哪些图不适用，`questions` 列出需核实的前提。

```shell
python -X utf8 paper-plot/scripts/paper_plot.py recommend "校准前后准确率的净变化" --source 论文绘图示例/data/演示前后对比.csv --limit 2
python -X utf8 paper-plot/scripts/paper_plot.py recommend "A07/4 和 A15/4"
python -X utf8 paper-plot/scripts/paper_plot.py recommend "多指标雷达" --source 论文绘图示例/data/演示指标评分.csv --direct
python -X utf8 paper-plot/scripts/paper_plot.py plan 论文绘图示例/按图意选图.json --project 论文绘图示例
python -X utf8 paper-plot/scripts/paper_plot.py draw 论文绘图示例/按图意选图.json --project 论文绘图示例
python -X utf8 paper-plot/scripts/paper_plot.py check 论文绘图示例/figures/Fig08/v001 --project 论文绘图示例 --live
```

最后三行使用 [图 8 的合成任务](../论文绘图示例/按图意选图.json)。该任务只写 `goal` 和真实的演示输入设置，由程序选定 I01 第 2 例。运行 `check` 时请使用本次 `draw` 返回的版本目录。换成论文数据时请在论文项目内配置源文件与字段，勿把演示任务当成真实研究。

| 推荐状态 | 接下来应核实什么 |
|---|---|
| `unverified` | 只有图意，或者还需要指定工作表或变量。预览使用合成数据 |
| `structure_checked` | 所选数值结构通过检查。仍需核实单位、分组、统计设计、图注和放大窗口 |
| `custom` | 仅供选型。使用 `prepare` 后按研究设计定制并核验 |

`--source` 可与 `--sheet`、`--header-row`、`--mat-variable`、`--columns` 或 `--positions` 配合。列号从 1 开始。未选列时若首列全是文字，推荐结果会列出暂时排除的标签列。绘图必须显式给出数值列及顺序。不要把未经核对的标签、数字编号或样本 ID 当成测量值。

有明确模板时请填写 `template` 和 `case`，这两个字段优先于 `goal`。只有明确的单一图意且支持直接映射时，才建议由程序推断模板。任务会保存已解析的编号与实例，避免重绘时随规则变化。遇到复杂否定、多个目标或信息不足，请先逐项推荐再选定图号。

例如，同一工况重复 40 次、每次都有完整时间序列时，[B12 扇形区间](gallery/B.md#b12) 可用每个时刻的中位线和三层样本范围概括波动，横轴之后每列放一次试验。要回答“均值估计有多精确”时可改看 [I17](gallery/I.md#i17) 的逐点 95% t 置信区间。若每列是不同传感器，保留各自的名称和曲线，[I05](gallery/I.md#i05) 每张图可放 12 路。

在 Codex 中打开**论文项目目录**，新建对话。下面是请求范例，请把列名、单位、时间范围和目标宽度换成真实信息。

> $plot-atlas 读取 data/实验结果.xlsx 的工况 A。第一列是时间，单位 ms。比较参考载荷、测点甲和测点乙，单位 kN。先核对字段和缺测情况，画 Fig04，放大 33–49 ms 和 101–119 ms。用 MATLAB 画图，保留可编辑 FIG、600 dpi PNG 和宽 182 mm 的 PDF。不要改原表。

也可以下载后双击 [论文绘图助手.html](../论文绘图助手.html)。输入图意后页面在本地显示候选和理由。点选实例后可切换配色，选择“只推荐”或“核对后绘图”，将请求复制到已启用图册的对话。网页不读取所填路径、不上传原表，也不会启动 MATLAB。把请求交给其他工具时，应遵守论文数据的使用权限。

![输入图意后自动推荐三个前后对比模板，并生成请求](assets/recommendations.png)

## 在命令行里出论文图

以下是 PowerShell 示例。先在仓库根目录把脚本位置存入变量，然后切换到真实论文项目。普通终端也可以直接调用脚本的完整路径。

```powershell
$pp = (Resolve-Path -LiteralPath './paper-plot/scripts/paper_plot.py').Path
Set-Location -LiteralPath '你的论文项目路径'
python -X utf8 $pp inspect 'data/实验结果.xlsx'
python -X utf8 $pp inspect 'data/实验结果.xlsx' --sheet '工况 A'
python -X utf8 $pp recommend '放大两处峰值，保留总览' --source 'data/实验结果.xlsx' --sheet '工况 A' --columns '时间_ms' '参考载荷' '测点甲' '测点乙'
python -X utf8 $pp search '多源' --direct
python -X utf8 $pp show I01 --case 2
```

按实际表头准备 `figures/requests/Fig04.json`。此配置仅说明结构，时间区间必须位于你的有效采样范围内，三路载荷必须同单位。

```json
{
  "figure": "Fig04",
  "template": "I01",
  "case": 2,
  "engine": "matlab",
  "source": "data/实验结果.xlsx",
  "sheet": "工况 A",
  "columns": ["时间_ms", "参考载荷", "测点甲", "测点乙"],
  "labels": ["Time", "Reference", "Sensor A", "Sensor B"],
  "xlabel": "Time (ms)",
  "ylabel": "Load (kN)",
  "palette": "fusion",
  "dpi": 600,
  "width_mm": 182,
  "options": {
    "zoom": [33, 49],
    "zoom2": [101, 119],
    "markers": "os^",
    "styles": ["-", "--", "-."]
  }
}
```

```powershell
python -X utf8 $pp plan 'figures/requests/Fig04.json'
python -X utf8 $pp draw 'figures/requests/Fig04.json'
python -X utf8 $pp check 'figures/Fig04/v001' --live
```

`source` 相对于论文项目根目录，JSON 的路径相对于当前工作目录。两者不同时，用 `--project` 指定论文根目录。`engine` 可选 `python`、`matlab` 或 `both`。

| 输入 | 需要先核对 |
|---|---|
| CSV、TSV | 编码、分隔符、唯一列名和缺失标记。必要时指定 `encoding`、`delimiter`、`header_row` |
| XLSX、XLSM | 工作表名及表头行。公式需要确认计算结果，建议另存只含值的副本。助手不执行宏 |
| MAT | 先检查变量，再指定 `mat_variable` 矩阵名或等长向量名列表。矩阵列名通常为 `C1`、`C2` 等 |
| 多源或重复测量 | 横轴顺序、单位、采样对齐和重复次数。说明独立与配对关系 |
| 模型评测 | 正类定义、评分方向、阈值和独立测试集。雷达评分须已按共同基准转为越高越好的 0–1 值 |

## 输出、核验和定制

新建的每个版本都附有 `CREDIT.txt`。使用 BlueCatsong 的图册发表或展示图表时，请在图注、致谢或参考文献中署名。限非商业科研、教学与个人学习，禁止商用和未经许可分发代码。详见 [使用条款](../LICENSE)。

每次出图写入 `figures/<图号>/vNNN/`。`job.json` 记录请求，`figure.json` 保存绘图参数，`data.csv` 是实际选中的数值，`provenance.json` 记录映射与摘要，`checks.json` 用于核验。图和独立脚本在相应引擎目录中。不要上传含有真实数据的整个版本目录。存档前核对关键点值、符号、统计区间、文字和最终宽度。

- 120 种图有直接映射规则。A05 使用均值的双侧 95% t 置信区间，C19 显示样本标准差。两种误差线回答的问题不同。
- 其余 148 种支持选图和提取源码。用 `prepare` 代替 `draw` 创建带选列快照的定制副本。先完成单位、计算、标签和布局适配，核实后才解除 `requires_review`，在该版本目录运行对应脚本，再用 `finalize` 记录核验信息。禁止跳过数据错误。
- 示例 CSV 仅供演示，生成的标题带有 DEMO 标记。实际论文图请明确绑定自己的数据和业务含义，不能把示例作为研究证据。
- 对同一张图改样式时，先检查原版本的参数、来源和人工修改，再给新版本运行 `check --live`。该命令能识别输入变化，但无法判定研究设计是否合理。
