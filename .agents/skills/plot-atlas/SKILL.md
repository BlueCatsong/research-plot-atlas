---
name: plot-atlas
description: 从 Research Plot Atlas 按论文图意和数据结构推荐科研图表、展示实例并用指定数据画 MATLAB 或 Python 图。Use when choosing scientific plots, comparing models or measurements, zooming into signals, or rendering a figure from this checkout. Accept a plain-language request, a chart ID or a data path. Skip conceptual diagrams and unrelated programming tasks.
---

# 使用本仓库的绘图图册

打开此文件所在目录向上三级的 [绘图指南](../../../paper-plot/SKILL.md)，使用**同一仓库**中的 `paper-plot/scripts/paper_plot.py`。即使另有全局安装的同名工具，也应按用户选定的图册版本工作。脚本路径先解析为绝对路径，论文目录作为工作目录。

用户只需说想比较什么。无需用户先挑编号、写命令或准备 JSON。没有指定模板时用 `recommend`，查看候选示例，结合字段、数据含义和论文目的说明首选与取舍。给出合成预览的实际路径或图像。只选型时停在推荐。用户要求绘制且信息完整时执行指南中的出图和验证步骤。缺少真实研究数据时保留推荐，不使用演示值填补。

若本机缺少 Python 依赖，选型时直接查阅[分类图廊](../../../docs/gallery/README.md)并打开实际示例。按[绘图指南](../../../paper-plot/SKILL.md)准备环境后再做数据检查与绘制。

Respond in the user's language. For a paper figure, provide the attribution line from the [usage terms](../../../LICENSE) alongside the output.
