# 维护与贡献

[项目首页](README.md) · [运行验证](docs/validation.md) · [数据与权限](docs/data-and-rights.md)

修改前选择一个可以复现问题的图号和实例号。举例时使用最小的合成输入。若需保留定制论文图，请在论文项目中另建版本。

## 目录

| 位置 | 用途 |
|---|---|
| [Research_Plot_Atlas_v4](Research_Plot_Atlas_v4) | 可直接运行的独立脚本、CSV、轻量预览、图形与配色索引 |
| [source/recipes](source/recipes) 与 [source/v4/recipes](source/v4/recipes) | 双语绘图主体。每段以 `@@` 标出英文 ID，`%%` 分隔 Python 与 MATLAB。第四版重绘的图优先使用第四版定义 |
| [source/support](source/support) 与 [source/v4/support](source/v4/support) | 公共函数、颜色处理与独立模板骨架 |
| [source/catalog.py](source/catalog.py) 与 [source/v4/edition.py](source/v4/edition.py) | 类别、名称、默认实例、搜索词、参考入口和版面参数 |
| [source/ui](source/ui) | 离线图册、折线工作台和脚本导出 |
| [source/assistant_ui.py](source/assistant_ui.py) 与 [网页模板](source/assistant_ui.html) | 论文助手选图页和字段提示 |
| [paper-plot/scripts](paper-plot/scripts) | 文件读取、选列、统计口径、导出及版本复核 |
| [图意词表](paper-plot/scripts/goals.json) 与 [选型逻辑](paper-plot/scripts/recommend.py) | 中英文匹配规则、实例偏好、输入兼容性与待核实条件 |
| [tests](tests) | 索引与输入一致性、Python 和 MATLAB 复绘、离线浏览、真实调用路径的合成测试 |

## 从源码重新生成脚本

从仓库根目录运行。推荐 Python 3.12，新建环境避免影响日常论文工具。开发依赖中固定了用于生成独立脚本的 Black 版本。

```shell
python -m venv .venv
```

在 PowerShell 运行 `.venv\Scripts\Activate.ps1`，在 macOS 或 Linux 运行 `source .venv/bin/activate`。也可以用虚拟环境内的 Python 完整路径执行下列命令。

```shell
python -m pip install -r requirements-dev.txt
python -m source.rebuild A07 D12 I01 --out build/selected
python -m source.rebuild --out build/all
```

输出目录必须是新目录，以免覆盖正在核对的文件。生成器读取已核实的 CSV 与 `data_dictionary.json`，给每种图写出一份独立 Python 脚本和 MATLAB 函数，并报告与仓库版本的差异。它不自动覆盖当前模板，也不生成整套原始报告、FIG、PDF 或 ZIP。

若修改了绘图主体，先比较 `build/selected` 与现有脚本，检查两种语言的样本含义和输出。再把确认过的两种脚本、重绘后的预览和必要的说明一起更新。若有统计定义变化，应独立复算关键读数并补充回归测试。不要只改网页内嵌的代码。

## 更新网页和 GitHub 图廊

以下命令会重新生成对应的跟踪文件。请先确认没有只存在于这些成品中的改动。

```shell
python -m source.web
python -m source.assistant_ui
python -m source.gallery
```

`source.web` 使用受版本控制的图表定义、脚本、实例 CSV 和网页资源，重新打包 `打开图册.html`。其中数据块经过 gzip 压缩，跨运行环境的压缩结果可能不同。测试会解包后按实际内容核对。`source.assistant_ui` 更新 `论文绘图助手.html`。`source.gallery` 更新 [GitHub 分类目录](docs/gallery/README.md)。

新增图型时请给它分配稳定编号和英文 ID，补齐双语脚本、每组 CSV、数据字典、索引与预览，再更新统计总数和测试。只有实现并验证了输入约束和真实数据映射，才能加入可直接绘图集合。

## 更新提示词与选型

[仓库入口](.agents/skills/plot-atlas/SKILL.md) 复用 [论文绘图流程](paper-plot/SKILL.md)。修改选图规则时，在 `goals.json` 中将研究设计明确的条件放在通用关键词前面。`all` 中所有模式都满足才会命中。规则要能在 Python 和现代浏览器中同时运行。更新后用 `python -m source.assistant_ui` 重建助手，补充中英文实例、歧义和不兼容输入测试。新选型不得改变原始数据或跳过实际绘图的检查。

开始修改前请阅读[使用及署名条款](LICENSE)。公开报告问题时可提供图号、预期结果和合成数据。未经作者明确许可，请勿另行分发项目代码或修改版代码。

## 提交前

1. 执行 [相应的验证命令](docs/validation.md)，浏览新图、图廊、MATLAB 和 Python 两套输出。保留失败案例，说明未验证的平台。
2. 检查 `git diff --check`、`git diff --cached --stat` 和 `git status --short`。只加入本次所需文件。请勿提交源表、凭据、绝对电脑路径、运行缓存或未授权图件。
3. 修改说明应写清图号、输入形状、统计含义、变化原因和验证结果。修复视觉问题时附一张基于同一合成输入的对照图。
4. 仓库中只维护轻量预览和可运行材料。大体积成品单独发布，文件名和 SHA-256 清单随版本记录。
