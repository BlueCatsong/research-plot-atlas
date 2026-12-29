"""Generate browsable GitHub pages for each category, including direct data links."""
from __future__ import annotations

import csv
from collections import defaultdict
from html import escape
from pathlib import Path

from .assistant_ui import DIRECT
from .v4.edition import OUT, PICKS, ROOT

PAGES = ROOT / "docs" / "gallery"
LIB = "../../" + OUT.name
HINTS = {
    "A": ("Comparisons and ranking", "按组比较表现、展示变化或解释排名。", "A07"),
    "B": ("Time series and trajectories", "展示趋势、响应、轨迹和周期。", "B05"),
    "C": ("Distributions and inference", "同时展示样本、分布形态和推断结果。", "C06"),
    "D": ("Correlation and multivariate data", "比较多个指标，识别变量关联。", "D12"),
    "E": ("Model evaluation", "评估分类器、预测误差与泛化。", "E20"),
    "F": ("Engineering and signals", "分析频域特征、控制响应或机械信号。", "F06"),
    "G": ("Composition and networks", "说明份额、来源去向与节点关系。", "G01"),
    "H": ("Advanced layouts", "用复合布局展示局部结构。", "H01"),
    "I": ("Multiple series and zooms", "一图展示多路信号、峰值、时窗及放大区。", "I01"),
    "J": ("Estimates and intervals", "解释效应大小、不确定性与配对关系。", "J28"),
    "K": ("Panels and diagnostics", "把主结果、误差、剖面和诊断并排呈现。", "K23"),
}


def rows(name: str) -> list[dict]:
    with (OUT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def entry(row: dict, cases: list[dict]) -> str:
    index, key = row["index"], row["chart_id"]
    shot = cases[PICKS.get(key, 1) - 1]
    img = f'{LIB}/{shot["python_preview"]}'
    alt = f"{index} · {escape(row['chart_cn'])} · {escape(shot['scenario_cn'])}"
    sources = [
        f"[MATLAB]({LIB}/{row['matlab_code']})",
        f"[Python]({LIB}/{row['standalone_code']})",
        f"[MATLAB 预览]({LIB}/{shot['matlab_preview']})",
    ]
    data = " · ".join(f'[{int(c["scenario"]):02}]({LIB}/{c["data"]})' for c in cases)
    mode = "可直接映射" if index in DIRECT else "需定制"
    return (
        f'<a name="{index.lower()}"></a>\n\n'
        f"### {index}　{row['chart_cn']}\n\n"
        f"{row['chart_en']} · `{key}` · {mode}\n\n"
        f"| [<img src=\"{img}\" alt=\"{alt}\" width=\"460\">]({img}) "
        f"| {escape(row['application'])}<br><br>**实例 {int(shot['scenario']):02}**　"
        f"{escape(shot['scenario_cn'])}<br>{escape(shot['data_note'])} |\n"
        f"| :--- | :--- |\n"
        f"| {' · '.join(sources)} | CSV　{data} |\n\n"
    )


def pages() -> dict[str, str]:
    grouped, samples = defaultdict(list), defaultdict(list)
    for row in sorted(rows("Scientific_Plot_Catalog_v4.csv"), key=lambda r: r["index"]):
        grouped[row["category"]].append(row)
    for row in rows("Scientific_Plot_Examples_v4.csv"):
        samples[row["chart_id"]].append(row)
    result = {}
    home = (
        "# 选图目录 · Gallery\n\n"
        "[项目首页](../../README.md) · [使用自己的数据](../paper-plot.md) · [完整包](../releases.md)\n\n"
        "按要说明的问题选类别。每张图都链接到脚本、两种预览和所有对应 CSV。"
        "编号按图型固定，实例号从 01 开始。这里的图和数值均为合成演示。\n\n"
        "| 类别 | 适合回答的问题 | 模板 | 实例 | 直接映射 | 代表图 |\n"
        "| :--- | :--- | ---: | ---: | ---: | :--- |\n"
    )
    for letter, charts in grouped.items():
        name = charts[0]["category_cn"]
        en, hint, pick = HINTS[letter]
        count = sum(len(samples[c["chart_id"]]) for c in charts)
        direct = sum(c["index"] in DIRECT for c in charts)
        home += (
            f"| [{letter} · {name}]({letter}.md) | {hint} | {len(charts)} | {count} "
            f"| {direct} | [{pick}]({letter}.md#{pick.lower()}) |\n"
        )
        title = (
            f"# {letter} · {name}\n\n"
            f"**{en}**　{len(charts)} 种图形 · {count} 个实例\n\n"
            "[全部类别](README.md) · [数据映射](../paper-plot.md) · [项目首页](../../README.md)\n\n"
            f"{hint} 下方展示 Python 实绘示例。点缩略图查看原尺寸，点 MATLAB 预览核对另一种实现。"
            "所有数据为合成演示。直接映射仍需确认列名、单位与统计假设。\n\n"
        )
        title += " · ".join(f"[{c['index']}](#{c['index'].lower()})" for c in charts) + "\n\n"
        result[f"{letter}.md"] = title + "".join(
            entry(c, samples[c["chart_id"]]) for c in charts
        ) + "[回到选图目录](README.md)\n"
    result["README.md"] = (
        home + f"| **合计** | | **{len(samples)}** | **{sum(map(len, samples.values()))}** "
        f"| **{len(DIRECT)}** | |\n\n"
        "直接映射表示助手已有字段校验和作图规则。专业图仍提供独立脚本与示例输入，"
        "换用论文数据前需核查模型设定、单位、阈值和图例。\n\n"
        "[![比较图与雷达图实例](../assets/atlas.png)](A.md)\n"
    )
    return result


if __name__ == "__main__":
    PAGES.mkdir(parents=True, exist_ok=True)
    for name, text in pages().items():
        (PAGES / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"Updated {len(HINTS)} category pages and index.")
