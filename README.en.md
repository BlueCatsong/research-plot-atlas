# [![Research Plot Atlas · Eight resonance spectra from I33, case 5](docs/assets/atlas-cover.png)](docs/gallery/README.md)

<p align="center">
  <a href="README.md">中文</a> ·
  <a href="docs/gallery/README.md"><strong>Gallery</strong></a> ·
  <a href="https://github.com/BlueCatsong/research-plot-atlas/archive/refs/heads/main.zip">Download</a> ·
  <a href="docs/prompts.md#english-prompts">Skill</a> ·
  <a href="docs/validation.md">Tests</a>
</p>

**268 templates in 11 categories, with 1,041 worked examples.** Choose a figure, open its MATLAB or Python script and replace the example data. Both versions run independently and share chart IDs, case numbers, CSV files and palette names.

**Select a title for all cases, an image for a larger view or a CSV for the plotted values.** All examples use [synthetic data](docs/data-and-rights.md#数据来源). [Noncommercial use only. Credit required for published figures.](LICENSE)

Open the repository in Codex and try `$plot-atlas Show me two ways to magnify both peaks in four load signals.` [More prompts](docs/prompts.md#english-prompts)

| [A21 · Rank changes across seven stages](docs/gallery/A.md#a21) | [D12 · Radar profiles and eight scores](docs/gallery/D.md#d12) |
| :---: | :---: |
| [![Seven controllers ranked by stage, with initial and final success rates](Research_Plot_Atlas_v4/previews/python/rank_bump_03.png)](Research_Plot_Atlas_v4/previews/python/rank_bump_03.png) | [![Three profiles with a score matrix highlighting the best value per metric](Research_Plot_Atlas_v4/previews/python/radar_06.png)](Research_Plot_Atlas_v4/previews/python/radar_06.png) |
| TD3 overtakes PPO to finish third.<br>[MATLAB](Research_Plot_Atlas_v4/matlab/atlas_rank_bump.m) · [Python](Research_Plot_Atlas_v4/python/atlas_rank_bump.py) · [CSV 03](Research_Plot_Atlas_v4/data/rank_bump/03.csv) | Precision varies most, from 0.32 to 0.94.<br>[MATLAB](Research_Plot_Atlas_v4/matlab/atlas_radar.m) · [Python](Research_Plot_Atlas_v4/python/atlas_radar.py) · [CSV 06](Research_Plot_Atlas_v4/data/radar/06.csv) |

| [I01 · Four load signals with two zooms](docs/gallery/I.md#i01) | [I05 · Twelve traces with staggered markers](docs/gallery/I.md#i05) |
| :---: | :---: |
| [![Four load traces with each peak magnified above the full signal](Research_Plot_Atlas_v4/previews/matlab/zoom_dual_02.png)](Research_Plot_Atlas_v4/previews/matlab/zoom_dual_02.png) | [![Twelve vibration signals distinguished by color, line style and marker placement](Research_Plot_Atlas_v4/previews/python/multi_style_04.png)](Research_Plot_Atlas_v4/previews/python/multi_style_04.png) |
| S04 peaks at 84.7 N and 69.2 N.<br>[MATLAB](Research_Plot_Atlas_v4/matlab/atlas_zoom_dual.m) · [Python](Research_Plot_Atlas_v4/python/atlas_zoom_dual.py) · [CSV 02](Research_Plot_Atlas_v4/data/zoom_dual/02.csv) | Staggered markers separate the twelve traces.<br>[MATLAB](Research_Plot_Atlas_v4/matlab/atlas_multi_style.m) · [Python](Research_Plot_Atlas_v4/python/atlas_multi_style.py) · [CSV 04](Research_Plot_Atlas_v4/data/multi_style/04.csv) |

The cover adapts [I33, case 5](docs/gallery/I.md#i33). Across [eight spectra](Research_Plot_Atlas_v4/data/frequency_fan/05.csv), the peak shifts from 91.7 to 180.0 Hz as rotational speed increases from 600 to 1,860 rpm.

## Where to start

| Goal | Entry point |
| :--- | :--- |
| Get a chart recommendation or a finished figure | [Prompt examples](docs/prompts.md#english-prompts) · [Repository skill](.agents/skills/plot-atlas/SKILL.md) · [Paper workflow](docs/paper-plot.md) |
| Find a chart on GitHub | [Visual index](docs/gallery/README.md) · [Comparisons](docs/gallery/A.md) · [Radar charts](docs/gallery/D.md) · [Signals and insets](docs/gallery/I.md) · [Multi-panel figures](docs/gallery/K.md) |
| Edit lines and zoom into peaks | Open `打开图册.html` inside the atlas folder in a desktop browser. Keep the adjacent `previews` folder in place. |
| Edit a saved MATLAB figure | [Download the full archive (583.3 MB) or MATLAB archive (196.1 MB)](https://github.com/BlueCatsong/research-plot-atlas/releases/tag/v4.0.0) · [Contents and checksums](docs/releases.md) |
| Plot a CSV, TSV, Excel or MAT file | Open `论文绘图助手.html`, describe the comparison, preview the candidates and copy the request into Codex. |

The offline atlas is in `Research_Plot_Atlas_v4`. The interface and most guides are in Chinese. The gallery includes English chart names, IDs and links to all 536 standalone scripts.

## One dataset, two views

[This CSV](Research_Plot_Atlas_v4/data/contour_surface/02.csv) records a response `Z` at 1,365 locations `(X, Y)`. The MATLAB surface on the left shows the shape of the field. The Python map on the right locates the sampled maximum at **(−0.96, −0.54) mm** and shows two perpendicular sections through it.

| [H07 · Surface with a projected map](docs/gallery/H.md#h07) | [K07 · Peak location and cross sections](docs/gallery/K.md#k07) |
| :---: | :---: |
| [![MATLAB surface with contour lines and a projection on the base plane](Research_Plot_Atlas_v4/previews/matlab/contour_surface_02.png)](Research_Plot_Atlas_v4/previews/matlab/contour_surface_02.png) | [![Python field map with two perpendicular profiles through the sampled maximum](Research_Plot_Atlas_v4/previews/python/map_slices_02.png)](Research_Plot_Atlas_v4/previews/python/map_slices_02.png) |
| [MATLAB](Research_Plot_Atlas_v4/matlab/atlas_contour_surface.m) · [Python](Research_Plot_Atlas_v4/python/atlas_contour_surface.py) · [CSV 02](Research_Plot_Atlas_v4/data/contour_surface/02.csv) | [MATLAB](Research_Plot_Atlas_v4/matlab/atlas_map_slices.m) · [Python](Research_Plot_Atlas_v4/python/atlas_map_slices.py) · [CSV 02](Research_Plot_Atlas_v4/data/map_slices/02.csv) |

Use **Code → Download ZIP** and extract the archive, or clone the repository with Git. Run the plotting examples from the repository root.

```shell
git clone https://github.com/BlueCatsong/research-plot-atlas.git
cd research-plot-atlas
```

### MATLAB

Set MATLAB's current folder to the repository root. This example recreates the surface, opens an editable figure and saves a FIG file. Tested with MATLAB R2024a.

```matlab
root = fullfile(pwd, 'Research_Plot_Atlas_v4');
addpath(root)
data = fullfile(root, 'data', 'contour_surface', '02.csv');
f = plot_atlas('H07', 2, 'tide', data, 'outputs/surface.fig');
```

Run `plot_atlas` for the graphical selector or `plot_atlas('D12',6)` for the radar example. The MATLAB templates work without Python. See the [MATLAB guide](Research_Plot_Atlas_v4/MATLAB_README.md).

### Python

Install the plotting dependencies in a Python 3.12 virtual environment. The command below uses the same CSV and writes the map and sections to `outputs/sections.pdf`.

```shell
python -m pip install -r Research_Plot_Atlas_v4/requirements.txt
python Research_Plot_Atlas_v4/run_chart.py K07 --case 2 --palette mist --data Research_Plot_Atlas_v4/data/contour_surface/02.csv -o outputs/sections.pdf
```

<details>
<summary>Find radar charts, magnify two peaks and plot twelve signals</summary>

```shell
python Research_Plot_Atlas_v4/run_chart.py --list radar
python Research_Plot_Atlas_v4/run_chart.py I01 --case 2 --palette fusion -o outputs/response.pdf
python Research_Plot_Atlas_v4/run_chart.py I05 --case 4 --palette duo -o outputs/signals.svg
```

</details>

<details>
<summary>Choose and verify an offline archive</summary>

The [full archive](https://github.com/BlueCatsong/research-plot-atlas/releases/tag/v4.0.0) includes original PNGs, 1,041 editable FIGs, 1,041 individual PDFs, a 51-page guide and a portable HTML atlas. The MATLAB archive includes the functions and editable figures. The Git checkout can rebuild the figures on demand.

Verify the [checksum](docs/SHA256SUMS.txt) from the repository root, replacing the filename with the path to your download. Extract the verified archive into a new folder.

```shell
python tools/verify_download.py --deep Research_Plot_Template_Library_v4.0.0.zip
```

</details>

## Comparing values, distributions and models

A07 aligns each pair of measurements with its signed change. C06 shows individual observations alongside the distribution for each group. E20 enlarges the left edge of the ROC curve to show what happens at low false positive rates.

| [A07 · Before, after and net change](docs/gallery/A.md#a07)　[CSV 04](Research_Plot_Atlas_v4/data/dumbbell/04.csv) | [G06 · Weighted links and node strength](docs/gallery/G.md#g06)　[CSV 02](Research_Plot_Atlas_v4/data/chord/02.csv) |
| :---: | :---: |
| [![Paired accuracy values with signed changes in percentage points](Research_Plot_Atlas_v4/previews/matlab/dumbbell_04.png)](Research_Plot_Atlas_v4/previews/matlab/dumbbell_04.png) | [![A nine-node chord diagram beside a ranking of total link weights](Research_Plot_Atlas_v4/previews/matlab/chord_02.png)](Research_Plot_Atlas_v4/previews/matlab/chord_02.png) |

| [C06 · Rainclouds and individual values](docs/gallery/C.md#c06)　[CSV 03](Research_Plot_Atlas_v4/data/raincloud/03.csv) | [J25 · Means and medians by bin](docs/gallery/J.md#j25)　[CSV 03](Research_Plot_Atlas_v4/data/gradient_boxes/03.csv) |
| :---: | :---: |
| [![Four groups of latency measurements shown as dots, box plots and density curves](Research_Plot_Atlas_v4/previews/python/raincloud_03.png)](Research_Plot_Atlas_v4/previews/python/raincloud_03.png) | [![Twelve ordered box plots showing medians as lines and means as crosses](Research_Plot_Atlas_v4/previews/python/gradient_boxes_03.png)](Research_Plot_Atlas_v4/previews/python/gradient_boxes_03.png) |

| [E20 · ROC curves with a low-FPR inset](docs/gallery/E.md#e20)　[CSV 01](Research_Plot_Atlas_v4/data/roc_zoom/01.csv) | [K06 · Joint and marginal distributions](docs/gallery/K.md#k06)　[CSV 03](Research_Plot_Atlas_v4/data/joint_cloud/03.csv) |
| :---: | :---: |
| [![Three ROC curves and an enlarged view at low false positive rates](Research_Plot_Atlas_v4/previews/python/roc_zoom_01.png)](Research_Plot_Atlas_v4/previews/python/roc_zoom_01.png) | [![Three scatter groups, covariance ellipses and two marginal histograms](Research_Plot_Atlas_v4/previews/python/joint_cloud_03.png)](Research_Plot_Atlas_v4/previews/python/joint_cloud_03.png) |

<details>
<summary><strong>Six more examples</strong> · Radar differences, concentric heatmaps, motion, spectra and depth profiles</summary>

| [D29 · Two profiles and signed differences](docs/gallery/D.md#d29)　[CSV 06](Research_Plot_Atlas_v4/data/radar_delta/06.csv) | [D32 · Ring heatmap and score profiles](docs/gallery/D.md#d32)　[CSV 06](Research_Plot_Atlas_v4/data/ring_heatmap/06.csv) |
| :---: | :---: |
| [![Two radar profiles with signed differences for eight metrics](Research_Plot_Atlas_v4/previews/python/radar_delta_06.png)](Research_Plot_Atlas_v4/previews/python/radar_delta_06.png) | [![Five concentric score rings beside one profile per method](Research_Plot_Atlas_v4/previews/python/ring_heatmap_06.png)](Research_Plot_Atlas_v4/previews/python/ring_heatmap_06.png) |

| [B22 · Trajectory colored by time](docs/gallery/B.md#b22)　[CSV 02](Research_Plot_Atlas_v4/data/lissajous/02.csv) | [K17 · Path, speed and acceleration](docs/gallery/K.md#k17)　[CSV 02](Research_Plot_Atlas_v4/data/motion_board/02.csv) |
| :---: | :---: |
| [![Lissajous trajectory colored by sample time](Research_Plot_Atlas_v4/previews/python/lissajous_02.png)](Research_Plot_Atlas_v4/previews/python/lissajous_02.png) | [![A planar path with aligned speed and acceleration plots](Research_Plot_Atlas_v4/previews/matlab/motion_board_02.png)](Research_Plot_Atlas_v4/previews/matlab/motion_board_02.png) |

| [F13 · Spectra across eight conditions](docs/gallery/F.md#f13)　[CSV 02](Research_Plot_Atlas_v4/data/waterfall_spectrum/02.csv) | [K24 · Anomaly intervals and depth profiles](docs/gallery/K.md#k24)　[CSV 04](Research_Plot_Atlas_v4/data/profile_events/04.csv) |
| :---: | :---: |
| [![Stacked spectra showing a shift in peak frequency with condition](Research_Plot_Atlas_v4/previews/matlab/waterfall_spectrum_02.png)](Research_Plot_Atlas_v4/previews/matlab/waterfall_spectrum_02.png) | [![Temperature anomalies and a depth section sharing the same time axis](Research_Plot_Atlas_v4/previews/matlab/profile_events_04.png)](Research_Plot_Atlas_v4/previews/matlab/profile_events_04.png) |

B22 and K17 use identical position data. B22 encodes time with color. K17 pairs the path with speed and acceleration.

</details>

## Ask for a chart in plain language

[Download the main branch with the skill](https://github.com/BlueCatsong/research-plot-atlas/archive/refs/heads/main.zip), extract the folder and open it in a new Codex session. Clients that support implicit skill selection can match a request automatically. Use `$plot-atlas` to invoke the skill explicitly. This prompt needs no data file.

```text
$plot-atlas I have the accuracy of eight models before and after calibration.
Show two previews that preserve the readings and changes in percentage points.
Explain when to use each. Do not generate a figure yet.
```

For two rows of measurements with one column per model, [A07](docs/gallery/A.md#a07) aligns each pair with its signed change. [A15](docs/gallery/A.md#a15) makes shifts in rank easier to follow. For individual participants with paired before and after columns, verify the pairing and consider [J10](docs/gallery/J.md#j10).

### Use the skill in a separate paper project

Keep the checkout in a fixed location. Run these commands once at its root, then start a new Codex session in your **paper directory**. An existing `$paper-plot` entry can stay in place.

```shell
python -m pip install -r requirements.txt
python tools/install_paper_plot.py --name plot-atlas
```

```text
$plot-atlas Read sheet A in data/results.xlsx. Time is in ms. The reference and three
sensor loads are in kN. Check that the timestamps align. Select a template for Fig04
with an overview and insets at 33–49 and 101–119 ms. Use MATLAB. Save an editable FIG,
a 600 dpi PNG and a 182 mm PDF as a new version. Check the values against the source.
```

[More prompts and setup options](docs/prompts.md#english-prompts) · [Example job without a template ID](论文绘图示例/按图意选图.json)

### Run the example from the command line

Start with the [data dictionary](Research_Plot_Atlas_v4/data_dictionary.json) and [comparison inputs](Research_Plot_Atlas_v4/比较图输入说明.md). The assistant maps **120 templates directly**. The other 148 need study-specific adjustments. Keep your measurements, outputs and scripts containing data in a separate paper project.

```shell
python -X utf8 paper-plot/scripts/paper_plot.py recommend "Four load traces with two zoomed peaks"
python -X utf8 paper-plot/scripts/paper_plot.py plan 论文绘图示例/按图意选图.json --project 论文绘图示例
python -X utf8 paper-plot/scripts/paper_plot.py draw 论文绘图示例/按图意选图.json --project 论文绘图示例
```

`plan` shows column mappings and units. After reviewing them, use `draw` to save a new version and `check --live` to compare the selected values with the source file. Try the [paired comparison](论文绘图示例/图6.json) or the [radar chart](论文绘图示例/图7.json).

This synthetic example selects [I01, case 2](docs/gallery/I.md#i01). Its first run creates `论文绘图示例/figures/Fig08/v001/` with a standalone script, figures and a ready-to-use attribution in `CREDIT.txt`.

<details>
<summary>Preview the chart selector, request builder and side-by-side redesign</summary>

[![Offline chart selector with filters for ID, tags and palettes](Research_Plot_Atlas_v4/docs/home.png)](Research_Plot_Atlas_v4/docs/home.png)

[![The assistant compares dumbbell, slope and mirrored charts for a before-and-after request](docs/assets/recommendations.png)](docs/assets/recommendations.png)

[![The same data with a signed change panel and a matrix of exact values](docs/assets/comparisons.png)](docs/assets/comparisons.png)

</details>

### Statistics and print layout

- **Uncertainty.** A05 shows a two-sided 95% Student’s t confidence interval for the mean. C19 shows the sample standard deviation. Radar charts expect scores on a common 0–1 scale with higher values preferred.
- **Colors.** The 14 reference palettes contain 102 color entries. For twelve signals, try `duo` with different markers and line styles. [Palette sheet](Research_Plot_Atlas_v4/Research_Plot_Palettes_v4.pdf) · [HEX and RGB](Research_Plot_Atlas_v4/palette_RGB.csv) · [MATLAB styles](Research_Plot_Atlas_v4/atlas_style.m) · [Python styles](Research_Plot_Atlas_v4/atlas_style.py)
- **Print.** Titles, ticks and all four frame edges are black by default. Check text, annotations and line widths at the final print size against your journal’s current requirements.

<details>
<summary>Reproduce the repository checks</summary>

Run after installing the root requirements. The paper demo uses a temporary copy of the synthetic examples. Add `--engine both` to its command to include MATLAB when available on your path.

```shell
python -X utf8 -m unittest discover -s tests -v
python -X utf8 tests/render_atlas.py --mode quick
python -X utf8 tests/paper_demo.py
```

</details>

[Atlas guide](Research_Plot_Atlas_v4/README.md) · [Chart catalog](Research_Plot_Atlas_v4/Scientific_Plot_Catalog_v4.csv) · [Case index](Research_Plot_Atlas_v4/Scientific_Plot_Examples_v4.csv) · [Validation](docs/validation.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

## Acknowledgments

Thank you to the authors, maintainers and example contributors who publish code and documentation that connect each figure to the calculations behind it.

**Libraries and tools.** The Python templates use [NumPy](https://numpy.org/), [SciPy](https://scipy.org/) and [Matplotlib](https://matplotlib.org/) for numerical work, statistics and plotting. [openpyxl](https://openpyxl.readthedocs.io/) and [h5py](https://www.h5py.org/) read Excel and MATLAB v7.3 files. [Pillow](https://pillow.readthedocs.io/) supports image checks and [pypdf](https://pypdf.readthedocs.io/) sets PDF page widths. Optional embedding calculations use [scikit-learn](https://scikit-learn.org/) and [UMAP](https://github.com/lmcinnes/umap). [Black](https://github.com/psf/black) formats generated code and [Playwright](https://github.com/microsoft/playwright-python) runs browser tests.

**Figure design and examples.** [RainCloudPlots](https://github.com/RainCloudPlots/RainCloudPlots) illustrates how to pair individual observations with distributions. [spider_plot](https://github.com/NewGuy012/spider_plot) and [ComplexHeatmap](https://github.com/jokergoo/ComplexHeatmap) informed the radar profiles and score matrix in D12. [ggbump](https://github.com/davidsjoberg/ggbump) informed the rank trajectories in A21. We also thank the contributors to the [Matplotlib Gallery](https://matplotlib.org/stable/gallery/), [Seaborn](https://seaborn.pydata.org/examples/), [Python Graph Gallery](https://python-graph-gallery.com/all-charts/) and [R Graph Gallery](https://r-graph-gallery.com/web-extended-dumbbell-plot-ggplot2.html) for their worked examples.

<details>
<summary>Browse all 33 GitHub projects in the source index by topic</summary>

| Area | Projects and code |
| :--- | :--- |
| Figure design and export | [Scientific Visualization](https://github.com/rougier/scientific-visualization-book) · [SciencePlots](https://github.com/garrettj403/SciencePlots) · [gramm](https://github.com/piermorel/gramm) · [MATLAB Scientific Figures](https://github.com/Kkkakania/matlab-scientific-figures) · [export_fig](https://github.com/altmany/export_fig) · [patchwork](https://github.com/thomasp85/patchwork) |
| Distributions and uncertainty | [RainCloudPlots](https://github.com/RainCloudPlots/RainCloudPlots) · [Violinplot-Matlab](https://github.com/bastibe/Violinplot-Matlab) · [notBoxPlot](https://github.com/raacampbell/notBoxPlot) · [shadedErrorBar](https://github.com/raacampbell/shadedErrorBar) · [statannotations](https://github.com/trevismd/statannotations) · [ggdist](https://github.com/mjskay/ggdist) · [forestplot](https://github.com/LSYS/forestplot) · [DABEST](https://github.com/ACCLAB/DABEST-python) |
| Comparisons and ranking | [ggalt](https://github.com/hrbrmstr/ggalt) · [waterfall](https://github.com/chrispaulca/waterfall) · [slopegraph](https://github.com/leeper/slopegraph) · [ggbump](https://github.com/davidsjoberg/ggbump) · [likert](https://github.com/jbryer/likert) |
| Radar, matrices and correlation | [MATLAB Special Heatmap](https://github.com/slandarer/MATLAB-special-heatmap) · [spider_plot](https://github.com/NewGuy012/spider_plot) · [ComplexHeatmap](https://github.com/jokergoo/ComplexHeatmap) · [ggradar](https://github.com/ricardo-bion/ggradar) · [corrplot](https://github.com/taiyun/corrplot) · [GGally](https://github.com/ggobi/ggally) |
| Flows and networks | [MATLAB Sankey Plot](https://github.com/slandarer/MATLAB-sankey-plot) · [MATLAB Chord Diagram](https://github.com/slandarer/MATLAB-chord-diagram) · [circlize](https://github.com/jokergoo/circlize) · [NetworkX](https://github.com/networkx/networkx) |
| Modeling and interaction | [UMAP](https://github.com/lmcinnes/umap) · [SHAP](https://github.com/shap/shap) · [python-control](https://github.com/python-control/python-control) · [Plotly.py](https://github.com/plotly/plotly.py) |

</details>

[Design sources by chart](Research_Plot_Atlas_v4/设计参考与开源项目.md) · [Document references and checksums](Research_Plot_Atlas_v4/设计参考索引.csv) · [Full source index](Research_Plot_Atlas_v4/sources.csv)

## Author rights, attribution and disclosure

**© 2026 [BlueCatsong](https://github.com/BlueCatsong) · Noncommercial use · Attribution required for published figures**

I am BlueCatsong, the author and maintainer of Research Plot Atlas. I retain attribution and economic rights in my original contributions to this project.

- **Permitted uses.** You may use and modify the project for noncommercial research, teaching and personal study and share figures made for these purposes.
- **Attribution.** When publishing or publicly displaying a figure, credit the author, project name and repository URL in a caption, the acknowledgments or the references. A single acknowledgment may cover several figures. You retain your rights in your own data, manuscripts and research results.
- **Restrictions.** Commercial use is prohibited. Redistribution of project code or modified versions requires my express permission. Attribution alone does not authorize commercial use or code redistribution.
- **Third-party relationships.** Project names and links identify dependencies and design sources. Acknowledgment does not imply a partnership, sponsorship or endorsement by the authors, institutions or vendors mentioned.

Suggested credit

```text
Selected figures were created with Research Plot Atlas by BlueCatsong.
https://github.com/BlueCatsong/research-plot-atlas
```

[Full terms](LICENSE) · [Citation metadata](CITATION.cff) · [Data and third-party rights](docs/data-and-rights.md)
