# Research Plot Atlas · 科研绘图图册

**268 种图形 · 1,041 组示例 · MATLAB 与 Python 双版本**

用同一份数据比较不同图型，找到适合论文问题的表达方式。每个模板都能单独运行，示例为合成数据。

[完整包与 MATLAB 专用包](docs/releases.md) · [图形目录](Research_Plot_Atlas_v4/Scientific_Plot_Catalog_v4.csv) · [数据字典](Research_Plot_Atlas_v4/data_dictionary.json) · [比较图输入说明](Research_Plot_Atlas_v4/比较图输入说明.md)

![类别对比、排名、雷达与置信区间实例](docs/assets/atlas.png)

## 第一次运行

在仓库根目录，用 Python 3.12 导出一张双窗局部放大图。

```shell
python -m pip install -r Research_Plot_Atlas_v4/requirements.txt
python Research_Plot_Atlas_v4/run_chart.py I01 --case 2 --palette balance -o outputs/response.pdf
```

在 MATLAB R2024a 中从仓库根目录运行。

```matlab
addpath(fullfile(pwd,'Research_Plot_Atlas_v4'))
f = plot_atlas('A07',4,'mineral');
```

[设计参考与来源](Research_Plot_Atlas_v4/设计参考与开源项目.md) · [色卡](Research_Plot_Atlas_v4/Research_Plot_Palettes_v4.pdf)

本项目为私有研究工具。未授予公开分发许可。投稿前请按目标期刊和原始数据复核统计定义、单位与版面。
