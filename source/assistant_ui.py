"""Build the local, non-uploading Codex prompt picker from the verified catalog."""

import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper-plot/scripts"))
from paper_plot import Library
from recommend import RULES
from comparison import EXTRA, SCORES, REPS, TWO, CONDITIONS, role
sys.path.insert(0, str(ROOT))
from source.v4.edition import PICKS, CHARTS
from rules import DIRECT, LINES, REPEATED, GROUPS, DISTRIBUTION, RELATION, CORR, CLASSIFICATION, PAIRED


def instructions(idx, mode):
    if idx in EXTRA:
        return role(idx)
    if idx=="B12":return "首列为严格递增横轴，其余列为同一工况的重复轨迹，至少三次。色带表示各时刻的中央 50%、80%、95% 样本范围。"
    if idx=="B15":return "第一列是严格递增的时间，第二列是一路观测，至少 16 行。按 15 个样本的居中窗口计算。"
    if idx=="D19":return "第一、二列为横纵测量值，注明各自单位，至少 20 行。按横轴升序分为十个等频箱。"
    if idx=="A05":return "每列一个方法，每行一次独立观测。注明测量单位，误差棒为均值的双侧 95% t 区间。"
    general = {
        "line": "选一个严格递增的横轴，其他列放同一单位的信号。写清各路名称和单位。",
        "repeats": "第一列是横坐标，之后按组排放重复实验的原始测量列。每组重复次数相同，至少两次。写明组名和每组的重复次数。",
        "group": "每列放一组同单位的观测，每行是一次测量。给出组名、测量量和单位。",
        "pair": "两列分别放两种条件的结果，每行必须对应同一个样本。变化量按第二列减第一列计算。",
        "dist": "每列放一组测量样本，说明组名和测量单位。概率、频数或密度由数据计算。",
        "relation": "同一行放一对横纵坐标，说明两个变量的列名和单位。",
        "corr": "每行是同一次观测，每列是一个数值变量。图中计算 Pearson 相关系数。",
        "score": "一列放 0 和 1 表示的真值，1 为阳性。每个模型另占一列，填入越大越偏向阳性的评分。",
        "custom": "助手会核对研究条件后定制模板。下面是所选实例的输入说明。",
    }
    extra = {
        "I01": "指定左右两个窗口的横轴范围。",
        "B05": "指定一个局部放大区间。",
        "I03": "指定两个下方放大区间。",
        "I08": "说明真实阈值和用于判断越限的第一路信号。",
        "I06": "第一路信号作为对照基准。",
        "K01": "将参考信号放在其他响应之前，误差按各响应减参考值计算。",
        "I10": "保留缺测位置，缺测段会断开。",
        "I14": "说明要高亮的通道。",
        "I05": "最多同时展示 12 路。",
        "B07": "选一路阶梯信号。",
        "B21": "选择两路信号。",
        "B10": "纵坐标必须大于零。",
        "B11": "两个坐标都必须大于零。",
        "I19": "纵坐标必须大于零。",
        "C20": "仅用于两组独立样本的双侧 Welch 检验。",
        "C15": "选一列样本。",
        "C16": "选两列样本。",
        "C22": "选两列样本。",
        "D01": "如需分组，另提供分组列和真实组名。",
        "E11": "评分必须是 0 到 1 的预测概率。",
    }
    return general[mode] + extra.get(idx, "")


def build():
    lib = Library()
    palette = [
        dict(id=p["id"], name=p["cn"], colors=[v for k, v in p.items() if k.startswith("color_") and v])
        for p in lib.palettes.values()
    ]
    charts = []
    for r in sorted(lib.charts, key=lambda z: z["index"]):
        idx = r["index"]
        mode = next(
            (
                k
                for k, g in (
                    ("line", LINES),
                    ("repeats", REPEATED),
                    ("group", GROUPS),
                    ("dist", DISTRIBUTION),
                    ("relation", RELATION),
                    ("corr", CORR),
                    ("score", CLASSIFICATION),
                    ("pair", PAIRED),
                )
                if idx in g
            ),
            "custom",
        )
        if idx in SCORES:mode="radar"
        elif idx in TWO:mode="before"
        elif idx in CONDITIONS:mode="conditions"
        elif idx in REPS:mode="group"
        elif idx in {"E03","E13"}:mode="score"
        elif idx=="D14":mode="pair"
        elif idx in {"A23","J28"}:mode="matched"
        elif idx in EXTRA:mode="comparison"
        cases = [
            dict(name=c["name"], palette=c["palette"], note=c["note"]) for c in lib.by_case[r["chart_id"]]
        ]
        charts.append(
            dict(
                id=idx,
                pick=PICKS.get(r["chart_id"],1),
                key=r["chart_id"],
                en=r["chart_en"],
                title=r["chart_cn"],
                cat=r["category_cn"],
                application=r["application"],
                search=" ".join([r["chart_en"], r["tags"], r["examples"], CHARTS[r["chart_id"]].get("alias","")]),
                cases=cases,
                mode=mode,
                role=instructions(idx, mode),
                direct=idx in DIRECT,
            )
        )
    dataset = json.dumps(
        {"charts": charts, "palettes": palette, "rules": RULES}, ensure_ascii=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    assert html.count("@@LIBRARY@@") == 1
    (ROOT / "论文绘图助手.html").write_text(
        html.replace("@@LIBRARY@@", dataset), encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    build()
