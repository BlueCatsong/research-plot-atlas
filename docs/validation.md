# 测试和复现

[项目首页](../README.md) · [开发说明](../CONTRIBUTING.md) · [完整包的原始验收报告](../Research_Plot_Atlas_v4/验证报告.md)

## 主分支的选图和出图验证

在 Windows、Python 3.12、MATLAB R2024a 和 Edge 上使用合成数据。下面的结果对应当前主分支的新入口。

| 检查 | 实测结果 |
|---|---|
| 仓库与安装入口 | 本机 Codex 在仓库中发现并启用 `$plot-atlas`。在隔离的临时环境中安装后，从独立论文目录可发现 `$plot-atlas` 和兼容名称 `$paper-plot`。已有入口不会被覆盖 |
| 选型和数据 | 30 项测试通过。覆盖两种语言的首页提示词、图号和实例定位、268 种图的中英文名称、1,041 组实际预览路径。120 种直接映射图型的 513 组示例按各自要求选列并通过结构检查 |
| 网页 | 在断网条件下完成候选切换、合成预览、只推荐和核对后绘图两种请求的复制。使用测试剪贴板核对文字。网页在 320、390、900、1,440 像素宽度下无横向页面溢出 |
| 独立论文目录 | 不指定模板号或实例号，按图意命中 A07/4、D12/4、I01/2。两种引擎均输出宽 182 mm 的单页 PDF，重开三个 MATLAB 图窗，核对 I01 四条曲线。逐值检查源表、快照和版本内的署名文字 |
| B12 扇形区间 | 同一工况 40 次重复、91 个采样时刻。独立计算中位数与中央 50%、80%、95% 经验区间。Python 图形对象与重开的 MATLAB FIG 共七条统计序列逐点相符 |

结构检查无法判断研究设计或量纲是否合理。自动匹配还会受到客户端设置与上下文影响，必要时用 `$plot-atlas` 明确调用。下面的全册复绘记录属于 v4.0.0。

## v4.0.0 仓库版实测

以下检查使用合成案例。主要环境为 Windows、Python 3.12、MATLAB R2024a、Microsoft Edge。另用独立安装的 Python 3.12 环境复查依赖和输出。

| 检查 | 实际范围 | 结果 |
|---|---|---|
| 独立源码重建 | 从配对绘图定义、数据字典和 CSV 重新生成 268 个 Python 脚本与 268 个 MATLAB 函数 | 536 个文件与仓库版逐字节一致 |
| Python 全册 | 调用每个实例的 `render`，绘制画布，检查坐标文字和边框颜色 | 1,041 / 1,041 通过 |
| MATLAB 全册 | 逐例调用 `plot_atlas`，检查图窗和坐标对象，另将 D12 保存为 FIG 再重开 | 1,041 / 1,041 通过，FIG 回读通过 |
| 数据一致性 | 压缩数据块、两种脚本内置数值、目录、数据字典、CSV 和 2,082 个 PNG 的格式及完整性 | 通过 |
| 网页 | 禁用网络后，搜索 A07 和 D12、切换引擎、下载脚本与 CSV、导入时间序列、标注峰值、输出 SVG、生成助手请求 | 通过，未产生 HTTP 请求 |
| 论文项目 | 在临时项目运行 A07 与 D12，核对 16 + 18 个源值、两种引擎、182 mm 定宽、版本和源文件变化检测 | 通过 |
| 兼容性 | 原环境使用 Matplotlib 3.10.7、pypdf 5.3.0，新环境使用 Matplotlib 3.11.2、pypdf 7.4.2 | 两组环境均通过 14 项测试、全部 Python 实例和定宽 PDF 导出 |
| 离线包 | 逐项核对完整包 5,782 个条目和 MATLAB 包 3,418 个条目的清单与摘要 | 两个压缩包中解出的定宽脚本分别通过两个环境的 182 mm 输出验证 |

全量复绘检查的是脚本能否运行、图形对象和选定样式属性。它不能替代每张研究图的数值复算、标签和版式审阅。完整包另有 [逐例运行记录](../Research_Plot_Atlas_v4/validation_cases.csv) 和 [机器可读摘要](../Research_Plot_Atlas_v4/validation_summary.json)，其中原始像素尺寸和 PDF、FIG 检查针对完整包。

## 本地复现

命令均从仓库根目录运行。日常维护可先运行下列测试。Python 使用标准库 unittest。

```shell
python -m pip install -r requirements.txt
python -X utf8 -m unittest discover -s tests -v
python -X utf8 tests/render_atlas.py
python -X utf8 tests/paper_demo.py
```

`render_atlas.py` 的默认快速测试包含前后对比、雷达、两个局部放大区、十二路曲线、雨云和双工况场。`types` 每种图跑一例，`full` 逐例绘制。根据内存与处理器数量选择进程数。

```shell
python -X utf8 tests/render_atlas.py --mode types --workers 2
python -X utf8 tests/render_atlas.py --mode full --workers 4
```

在 MATLAB 的仓库根目录运行。默认使用不可见图窗，最后额外测试可编辑 FIG 的重开。

```matlab
addpath('tests')
atlas_smoke('quick')
atlas_smoke('types')
atlas_smoke('full')
```

MATLAB 已在 PATH 时，可从终端验证完整的双语出图链路。

```shell
python -X utf8 tests/paper_demo.py --engine both
```

脚本会复制三份演示表到临时目录。图 6 和图 7 固定模板，图 8 先调用 `recommend` 再按图意选择。三张图均运行 `plan`、`draw` 和 `check --live`，核对选列、定宽、署名与源表变化检测。处理结束后临时文件会自动清理。

### 离线浏览

网页测试需要 Python 的 Playwright 和 Chromium 系浏览器。可用 `--executable` 指向已有的 Edge 或 Chrome，或安装 Playwright 自带的 Chromium。

```shell
python -m pip install playwright
python -m playwright install chromium
python -X utf8 tests/browser.py --snapshots build/screens
```

### 版本区别

- 代码仓库用缩小的 PNG 加速浏览，轻量入口不依赖预生成的 FIG 和 PDF。打开可编辑 FIG 时，若原文件不存在，MATLAB 会使用对应的脚本重建。
- 完整包保留上一轮验收过的原始输出。仓库版对文本换行和少量尾随空格做了整理，五个 MATLAB 脚本中的共用直方图分支与绘图定义同步，这五个模板本身走其他分支。GitHub 的两个 v4.0.0 压缩包与原始第四版逐文件比对，仅更新了可选的 `paper_size.py` 定宽工具以兼容 pypdf 7。请使用本仓库的 [校验清单](SHA256SUMS.txt)。
- 色卡、导出分辨率、字体和目标页宽须在最终版面复核。更换字体或软件版本时可能出现渲染差异。本项目未宣称 IEEE、Nature 或其他出版方认证。
