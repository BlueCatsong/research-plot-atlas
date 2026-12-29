# Research Plot Atlas

[中文首页](README.md) · [Visual index](docs/gallery/README.md) · [Offline downloads](https://github.com/BlueCatsong/research-plot-atlas/releases/tag/v4.0.0) · [Validation](docs/validation.md)

**268 chart types across 11 categories, 1,041 synthetic examples, 536 standalone scripts.**

Choose a chart, inspect its CSV, then run the MATLAB or Python version. Both implementations share chart IDs, case numbers and palette names. The interactive browser is in Chinese. The gallery includes English chart titles and links to both source files for every chart.

| [A07 · Before, after and change](docs/gallery/A.md#a07) | [D12 · Profiles and exact scores](docs/gallery/D.md#d12) |
|---|---|
| [![Paired readings and signed changes](Research_Plot_Atlas_v4/previews/python/dumbbell_04.png)](docs/gallery/A.md#a07) | [![Radar profiles and a score matrix](Research_Plot_Atlas_v4/previews/python/radar_06.png)](docs/gallery/D.md#d12) |
| [**I01 · Two zoom windows**](docs/gallery/I.md#i01) | [**C06 · Raincloud plot**](docs/gallery/C.md#c06) |
| [![Multi-series signals with two zoom windows](Research_Plot_Atlas_v4/previews/python/zoom_dual_02.png)](docs/gallery/I.md#i01) | [![Individual values, box plots and densities](Research_Plot_Atlas_v4/previews/python/raincloud_03.png)](docs/gallery/C.md#c06) |

## Get started

Use an account with access to the repository. Download and extract the source ZIP or run the following commands.

```shell
git clone https://github.com/BlueCatsong/research-plot-atlas.git
cd research-plot-atlas
```

**Browse offline.** Open `Research_Plot_Atlas_v4/打开图册.html` in a recent desktop browser. Keep the adjacent `previews` folder in place. Search for a chart ID, choose an example, switch between Python and MATLAB, and download a standalone script or a CSV. The line editor supports local CSV input, markers, annotations and two magnified intervals.

**Python.** From the repository root, use a Python 3.12 environment and run the commands below.

```shell
python -m pip install -r Research_Plot_Atlas_v4/requirements.txt
python Research_Plot_Atlas_v4/run_chart.py --list radar
python Research_Plot_Atlas_v4/run_chart.py I01 --case 2 --palette balance -o outputs/response.pdf
python Research_Plot_Atlas_v4/run_chart.py I05 --case 4 --palette duo --ordered -o outputs/signals.svg
```

**MATLAB.** In MATLAB R2024a, change into the repository root. The first call opens an editable figure, the second launches the browser.

```matlab
addpath(fullfile(pwd, 'Research_Plot_Atlas_v4'))
f = plot_atlas('D12', 6, 'fusion');
plot_atlas
```

MATLAB templates can run independently of Python. The Git checkout recreates editable figures from code when the optional FIG files are absent.

## What to download

- **Git checkout** includes the full script library, plotting recipes, browser sources, compact previews, demo CSVs, tests and the paper plotting assistant.
- **[Full offline package](https://github.com/BlueCatsong/research-plot-atlas/releases/tag/v4.0.0)** contains 5,782 files including original PNGs, 1,041 editable FIGs, 1,041 individual PDFs, the 51-page selector and a portable single-file HTML atlas.
- **[MATLAB package](https://github.com/BlueCatsong/research-plot-atlas/releases/tag/v4.0.0)** contains 3,418 files for MATLAB users. Extract either package to an empty folder. Verify ZIPs against [SHA256SUMS.txt](docs/SHA256SUMS.txt) with `python tools/verify_download.py --deep <file.zip>`.

## Bring your own data

Install `requirements.txt` at the repository root for extra import and export dependencies. The assistant supports CSV, TSV, Excel and MAT input. For a disposable test, run `python tests/paper_demo.py`. To exercise both renderers, use `python tests/paper_demo.py --engine both` with MATLAB on PATH.

The assistant can map 120 chart types directly. The other 148 require study-specific adaptations. Review column names, units, missing values, sampling assumptions and group definitions. A05 uses a two-sided 95% Student's t confidence interval for the mean. C19 displays the sample standard deviation. Radar charts expect aligned scores on a common 0–1 scale with higher values preferred.

The workflow uses `plan` to preview input mapping, `draw` to create versioned outputs, and `check --live` to verify the selected values against the original file. Keep study data, figures, derived snapshots and embedded-data scripts outside the template repository. See the [workflow guide](docs/paper-plot.md) and [example requests](论文绘图示例).

## Reproduce and maintain

```shell
python -m pip install -r requirements.txt
python -X utf8 -m unittest discover -s tests -v
python tests/render_atlas.py --mode quick
```

[Chart catalog](Research_Plot_Atlas_v4/Scientific_Plot_Catalog_v4.csv) · [Case index](Research_Plot_Atlas_v4/Scientific_Plot_Examples_v4.csv) · [Palette reference](Research_Plot_Atlas_v4/Research_Plot_Palettes_v4.pdf) · [Development guide](CONTRIBUTING.md) · [Method references](Research_Plot_Atlas_v4/sources.csv)

All examples are synthetic and unsuitable as evidence for a research claim. Check the final output at the intended print size against your journal's current requirements. This is a private repository. No public redistribution license is granted.
