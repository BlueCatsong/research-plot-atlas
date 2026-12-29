# 用自己的论文数据绘图

[项目首页](../README.md) · [按图选模板](gallery/README.md) · [比较图输入说明](../Research_Plot_Atlas_v4/比较图输入说明.md) · [命令行入口](../paper-plot/scripts/paper_plot.py)

同一套图册可以服务多篇论文。建议把仓库放在固定位置，每篇论文都有独立的数据目录、任务文件和版本记录。图册的编号如 `I01` 表示图型，`Fig04` 表示这篇论文中的图号，`v001` 是这张图的一次输出。

## 先试两张合成图

从仓库根目录安装依赖。Python 3.12 和 Windows 上的 MATLAB R2024a 已实测。两份示例的 `engine` 都是 `both`，没有 MATLAB 时可直接运行只用 Python 的临时演示。

```shell
python -m pip install -r requirements.txt
python tests/paper_demo.py
```

上面的测试会在临时目录运行并清理演示结果。想保留结果，运行下列命令。有 MATLAB 时可原样使用，只有 Python 时先复制一份 JSON，把 `engine` 改成 `python`，仍保留 `"demo": true`。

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

## 在 Codex 中调用

1. 下载或克隆代码仓库，保留 `Research_Plot_Atlas_v4`、`paper-plot` 与网页的相对位置。在准备出图的 Python 环境中安装根目录依赖。
2. 可以直接把本仓库 [paper-plot/SKILL.md](../paper-plot/SKILL.md) 的绝对路径告诉 Codex。如果希望在其他论文项目中用 `$paper-plot` 直接调用，先从仓库根目录运行下面的预览命令，核对路径后按需安装。
3. 安装只会在本地 Codex 的 `skills/paper-plot` 下写入入口和界面说明，代码与数据仍在原处。若已有同名入口，程序拒绝覆盖。此时可以继续用原入口，也可以在对话中明确指定本仓库的绝对路径。

```shell
python tools/install_paper_plot.py --dry-run
python tools/install_paper_plot.py
```

默认位置为 `$CODEX_HOME/skills`，未设置时使用用户主目录下的 `.codex/skills`。固定仓库位置后再安装。移走仓库会导致已安装入口中的绝对路径失效。这个步骤不需要 GitHub 凭据。

在 Codex 中打开**论文项目目录**，新建对话。下面是请求范例，请把列名、单位、时间范围和目标宽度换成真实信息。

> $paper-plot 读取 data/实验结果.xlsx 的工况 A。第一列是时间，单位 ms。用参考载荷、测点甲和测点乙比较跟踪误差，载荷单位 kN。先核对字段和缺测情况，用 I01 第 2 例画 Fig04，放大 33–49 ms 和 101–119 ms。用 MATLAB 画图，保留可编辑 FIG、600 dpi PNG 和宽 182 mm 的 PDF。不要改原表。

也可以在本地双击 [论文绘图助手.html](../论文绘图助手.html)，看预览、选择实例和配色，再复制请求。这个页面只生成请求文本。点击网页链接不会自动运行 MATLAB，也不会自动读取你填写的文件。把请求交给其他工具时，应遵守论文数据的使用权限。

![离线模板选择与请求生成示例](assets/assistant.png)

## 在命令行里出论文图

以下是 PowerShell 示例。先在仓库根目录把脚本位置存入变量，然后切换到真实论文项目。普通终端也可以直接调用脚本的完整路径。

```powershell
$pp = (Resolve-Path -LiteralPath './paper-plot/scripts/paper_plot.py').Path
Set-Location -LiteralPath '你的论文项目路径'
python -X utf8 $pp inspect 'data/实验结果.xlsx'
python -X utf8 $pp inspect 'data/实验结果.xlsx' --sheet '工况 A'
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

每次出图写入 `figures/<图号>/vNNN/`。`job.json` 记录请求，`figure.json` 保存绘图参数，`data.csv` 是实际选中的数值，`provenance.json` 记录映射与摘要，`checks.json` 用于核验。图和独立脚本在相应引擎目录中。不要上传含有真实数据的整个版本目录。存档前核对关键点值、符号、统计区间、文字和最终宽度。

- 120 种图有直接映射规则。A05 使用均值的双侧 95% t 置信区间，C19 显示样本标准差。两种误差线回答的问题不同。
- 其余 148 种支持选图和提取源码。用 `prepare` 代替 `draw` 创建带选列快照的定制副本。先完成单位、计算、标签和布局适配，核实后才解除 `requires_review`，在该版本目录运行对应脚本，再用 `finalize` 记录核验信息。禁止跳过数据错误。
- 示例 CSV 仅供演示，生成的标题带有 DEMO 标记。实际论文图请明确绑定自己的数据和业务含义，不能把示例作为研究证据。
- 对同一张图改样式时，先检查原版本的参数、来源和人工修改，再给新版本运行 `check --live`。该命令能识别输入变化，但无法判定研究设计是否合理。
