# 获取完整图册

[返回项目主页](../README.md) · [v4.0.0 下载页](https://github.com/BlueCatsong/research-plot-atlas/releases/tag/v4.0.0) · [署名与使用条款](../LICENSE)

**要使用自动推荐，请[直接下载含 Skill 的主分支 ZIP](https://github.com/BlueCatsong/research-plot-atlas/archive/refs/heads/main.zip)，或克隆最新仓库。** 新版 [绘图 Skill](prompts.md) 与可复制提示词随主分支提供。此前发布的 v4.0.0 压缩包和该标签的源代码保持原样。

需要预生成的 FIG 或单图 PDF 时，进入版本页的 **Assets**。两个压缩包内容重叠，通常只需下载一个。GitHub 自动生成的 Source code 压缩包不含预生成的 FIG 和单图 PDF。

| 文件 | 适用场景 | 文件数 | 大小 |
|---|---|---:|---:|
| `Research_Plot_Template_Library_v4.0.0.zip` | 离线浏览、双语脚本、完整 PNG、FIG、单图 PDF、51 页速查和单文件图册 | 5,782 | 583.3 MB |
| `Research_Plot_MATLAB_v4.0.0.zip` | 只用 MATLAB 选图、载入数据、二次编辑原始 FIG | 3,418 | 196.1 MB |

请把压缩包解压到**新建的空目录**。两包使用同名顶层文件夹。请勿覆盖自己的工作副本。

- 完整包优先双击 `Research_Plot_Atlas_v4/打开图册.html`。它读取同级目录的图片、PDF 和 FIG。
- 需要只带一个文件时，可复制完整包里的 `Research_Plot_Atlas_v4.html`，约 265 MB。该页面内嵌全部样例和脚本。
- 只用 MATLAB 时，将当前目录切换到解压后的 `Research_Plot_Atlas_v4`，运行 `plot_atlas`。
- 论文绘图助手、跨论文复用的脚本和开发工具在代码仓库中。下载任意一个图册包都不影响独立使用代码仓库。
- 本版本的网页可以离线工作。务必先下载并解压，直接打开 GitHub 文件预览无法运行交互页面。

## 检查文件

在仓库根目录运行以下命令。文件路径换为实际下载位置。Python 3.11 及以上即可，无第三方依赖。

```shell
python tools/verify_download.py --deep Research_Plot_Template_Library_v4.0.0.zip
python tools/verify_download.py --deep Research_Plot_MATLAB_v4.0.0.zip
```

校验程序读取仓库中的 [SHA256SUMS.txt](SHA256SUMS.txt)，检查下载文件名、SHA-256 和包内文件数。`--deep` 还会逐个核对压缩包内文件的 CRC。校验失败时请停止解压，重新下载。仅使用 MATLAB 的电脑也可以在 PowerShell 中执行 `Get-FileHash -Algorithm SHA256 .\Research_Plot_MATLAB_v4.0.0.zip`，对照清单核实。

## 数据与使用范围

图册展示的是合成数值。示例设置、组别、置信区间和单位必须按实际研究重新确认。只在可信来源下载后运行脚本或打开 FIG。论文项目的原始数据、导出的快照和含数据的脚本应留在论文目录。
