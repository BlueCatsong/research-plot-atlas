"""Structural checks for the Atlas v4 templates with reviewed mappings."""

from __future__ import annotations

import math
import re
import numpy as np
from sources import require
import comparison

LINES = set(
    "B01 B02 B03 B05 B06 B07 B10 B11 B12 B15 B21 I01 I02 I03 I04 I05 I06 I07 I08 I10 I14 I15 I19 I29 K01".split()
)
REPEATED = {"B04", "I16", "I17", "I18"}
GROUPS = set("A01 A05 A18 C01 C03 C04 C05 C06 C08 C17 C19 C20 J05 J21".split())
DISTRIBUTION = set("C09 C10 C11 C15 C16 C18 C22 J06 J22".split())
PAIRED = {"C12", "J01", "J10"}
RELATION = set("D01 D02 D04 D05 D17 D18 D19 E15 E16 H08 H10 J23 K05".split())
CORR = {"D08", "D10", "D11"}
CLASSIFICATION = {"E01", "E02", "E11", "E14", "E20", "E21"}
DIRECT = comparison.EXTRA | LINES | REPEATED | GROUPS | DISTRIBUTION | PAIRED | RELATION | CORR | CLASSIFICATION
ZOOMS = {"B05", "I01", "I03", "I19", "I29", "K01", "H10", "E20"}

ROLES = [
    (LINES, "首列为严格递增横轴，其余列为同单位信号。明确 xlabel、ylabel。I06 和 K01 首路信号为基准。"),
    (
        REPEATED,
        "首列为严格递增横轴，之后是连续的等长重复测量列块。提供 reps、group_labels、xlabel、ylabel。",
    ),
    (GROUPS, "每列为一组同单位观测，每行为一次观测。ylabel 是测量量及单位，xlabel 可省略。"),
    (DISTRIBUTION, "每列是一组观测。xlabel 为水平轴测量量及单位，纵轴由统计定义生成。"),
    (PAIRED, "两列按行一一配对，以第二列减第一列。ylabel 为实际测量量及单位。"),
    (RELATION, "仅选横轴、纵轴两列，分别指定 xlabel、ylabel。D01 和 H10 使用无分组散点。"),
    (CORR, "每行为一次共同观测，每列为一个数值变量，使用 Pearson 相关系数。"),
    (CLASSIFICATION, "首列为 0/1 真值，1 为阳性。其余各列为分数，分数越大越偏向阳性。E11 须为概率。"),
]


def role(index):
    if index in comparison.EXTRA:
        return comparison.role(index)
    if index == "B12":
        return "首列为严格递增横轴，后续至少三列是同一组的重复轨迹。按时刻展示中位数及中央 50%、80%、95% 样本范围。"
    if index=="B15":
        return "第一列严格递增，第二列为同单位观测，至少 16 行。按 15 个样本的居中窗口计算。"
    if index=="C17":
        return "每列为一个独立样本组。用 ylabel 指定原始测量量及单位，模板画在横轴上。"
    if index=="D19":
        return "按顺序选横纵两列，至少 20 行。按横轴排序后等频分为十箱，报告每箱均值 95% t 区间与四分位距。"
    if index=="A05":
        return "每列一个方法，每行一次独立观测。误差棒为均值的双侧 95% t 区间。务必注明量纲。"
    for items, text in ROLES:
        if index in items:
            return text
    return "需要按本例字段与计算前提定制脚本，先准备数据和模板副本。"


def finite(v):
    return type(v) in (float, int) and math.isfinite(v)


def display(value, field, empty=False):
    require(
        isinstance(value, str) and (empty or value.strip()) and all(c.isprintable() for c in value),
        f"{field} 应为可显示的单行文字",
    )
    return value


def check_names(names, size, key):
    require(isinstance(names, list) and len(names) == size, f"{key} 需含 {size} 项，顺序与数据对应")
    for n in names:
        display(n, key)
    require(len({n.strip() for n in names}) == len(names), f"{key} 有重名，请明确区分")
    return names


def options_for(job, idx, data, review):
    o = job.get("options", {})
    require(isinstance(o, dict), "options 必须是对象")
    o = dict(o)
    keys = {
        "font",
        "size",
        "width",
        "fontsize",
        "marks",
        "markers",
        "styles",
        "grid",
        "fill",
        "ordered",
        "zoom",
        "zoom2",
        "focus",
        "threshold",
    }
    for field, allowed in comparison.OPTIONS_FOR.items():
        if idx in allowed or review:
            keys.add(field)
    require(not set(o) - keys, f"未知选项 {sorted(set(o)-keys)}")
    if "font" in o:
        display(o["font"], "font")
    for key in ("width", "size", "fontsize"):
        if key in o:
            require(finite(o[key]) and o[key] > 0, f"{key} 应为正数")
    if "marks" in o:
        require(type(o["marks"]) is int and o["marks"] >= 0, "marks 需为非负整数")
    if "markers" in o:
        require(
            isinstance(o["markers"], str) and re.fullmatch(r"[os^dv<>phx*+]+", o["markers"]),
            "markers 例 os^dv<>phx*+，各字符代表一种点标记",
        )
    if "styles" in o:
        require(
            isinstance(o["styles"], list)
            and o["styles"]
            and all(t in ("-", "--", "-.", ":") for t in o["styles"]),
            "线型可用 - -- -. :",
        )
    for key in ("grid", "ordered", "fill"):
        if key in o:
            require(type(o[key]) is bool, f"{key} 应为布尔值")
    if "focus" in o or idx == "I14":
        require(review or idx == "I14", "focus 只适用于 I14")
        require(
            type(o.get("focus")) is int and 1 <= o["focus"] < data.shape[1],
            "focus 需明确指定第几路信号，第一路为 1",
        )
    if ("threshold" in o or idx == "I08") and idx != "E03":
        require(review or idx == "I08", "threshold 只适用于 I08")
        require(finite(o.get("threshold")), "越限图需要实际阈值 options.threshold，按第一路信号判断")
    for key in ("zoom", "zoom2"):
        if key not in o:
            continue
        require(review or idx in ZOOMS, "所选模板没有可配置放大窗")
        if key == "zoom2":
            require(review or idx in {"I01", "I03"}, "只有双窗模板使用 zoom2")
        w = o[key]
        require(
            isinstance(w, list)
            and len(w) in {2, 4}
            and all(finite(v) for v in w)
            and w[0] < w[1]
            and (len(w) == 2 or w[2] < w[3]),
            f"{key} 需为 [左,右] 或 [左,右,下,上]",
        )
        if idx in {"H10", "E20"}:
            require(len(w) == 4, f"{idx} 需要四个窗口边界")
        if idx == "E20":
            require(min(w) >= 0 and max(w) <= 1, "ROC 放大范围应在 0 到 1 之间")
        if idx == "H10":
            x, y = data.T[:2]
            require(((x >= w[0]) & (x <= w[1]) & (y >= w[2]) & (y <= w[3])).any(), "散点放大窗内没有点")
    return o


def windows(idx, data, o, warnings):
    if idx not in ZOOMS or idx in {"E20", "H10"}:
        return
    x, y = data[:, 0], data[:, 1:]
    ranges = [(0.245, 0.395)]
    if idx in {"I01", "I03"}:
        ranges.append((0.66, 0.801))
    if idx == "I19":
        ranges = [(0.78, 0.99)]
    if idx == "I29":
        ranges = [(0.691, 0.765)]
    for j, span in enumerate(ranges):
        name = "zoom2" if j else "zoom"
        if name not in o:
            if idx == "K01":
                center = x[np.argmax(np.abs(y[:, 1:] - y[:, [0]]).max(1))]
                half = np.ptp(x) * 0.065
                w = [max(x[0], center - half), min(x[-1], center + half)]
            else:
                w = (x[0] + np.ptp(x) * np.array(span)).tolist()
            o[name] = [float(v) for v in w]
            warnings.append(f"{name} 使用图册的自动窗口 {o[name]}，请核对研究关注区间")
        w = o[name]
        require(x[0] <= w[0] < w[1] <= x[-1], f"{name} 超出横坐标范围 [{x[0]}, {x[-1]}]")
        region = y[(x >= w[0]) & (x <= w[1])]
        require(len(region) >= 2, f"{name} 内需要至少两个采样点，请明确调整区间")
        if len(w) == 4:
            require((region.max() >= w[2]) and (region.min() <= w[3]), f"{name} 的纵轴范围没有覆盖信号")
            if idx == "I19":
                require(w[2] > 0, "对数放大窗下限必须为正")
            if region.max() > w[3] or region.min() < w[2]:
                warnings.append(f"{name} 指定纵轴范围仅显示该段的部分信号")


def check_data(idx, data, job, options, warnings, *, structure_only=False):
    """Use the same numeric constraints for previews. A plot always needs the full job."""
    n, m = data.shape
    require(n > 0 and m > 0, "无有效数值")
    if idx == "I10":
        require(np.isfinite(data[:, 0]).all(), "缺测图也需要完整的横轴")
        valid = np.isfinite(data[:, 1:])
        require((valid[:-1] & valid[1:]).any(axis=0).all(), "各缺测序列至少需要两个相邻有效点")
    elif not np.isfinite(data).all():
        i, j = np.argwhere(~np.isfinite(data))[0]
        raise ValueError(f"第 {i+1} 个数据行的第 {j+1} 个选中字段缺值。未补值或删行，时序可选 I10")
    if idx in comparison.EXTRA:
        comparison.validate(idx,data,options,warnings,check_names,finite,structure_only=structure_only)
    if idx == "A05":
        warnings.append("均值双侧 95% t 区间，要求组内为独立重复观测。检查独立性和分布假设")
    if idx in LINES | REPEATED:
        require(
            n >= 2 and m >= 2 and (np.diff(data[:, 0]) > 0).all(),
            "时序需要至少两行，首列必须严格递增。未排序、去重或合并时间点",
        )
        if idx in LINES - {"B12"}:
            require(m <= 13, "超过 12 路信号，请分面或定制模板")
        if idx in {"I06", "I07", "I14", "K01"}:
            require(m >= 3, "该图至少需要两路信号")
        if idx == "B12":
            # The fan shows three quantile bands and one median, regardless of trial count.
            require(m >= 4, "扇形带至少需要同一组的三条重复轨迹")
            warnings.append(f"按各时刻的 {m-1} 次重复取经验分位数。请核对同一工况与采样时刻，带宽不表示均值置信区间")
        if idx == "I15":
            require(m in (3, 5, 7, 9), "I15 要求 2、4、6 或 8 路信号，其他路数需调整面板")
        if idx in {"B10", "B11", "I19"}:
            require(
                (data[:, 1:] > 0).all() and (idx != "B11" or (data[:, 0] > 0).all()), "对数轴数据必须为正"
            )
        if idx == "B06":
            require((data[:, 1:] >= 0).all(), "堆叠面积图需要非负数据")
        if idx == "B15":
            require(n>=16 and m==2,"B15 需递增横轴和一路观测，至少 16 行")
            warnings.append("只使用完整的 15 个样本窗口。阴影为样本标准差，不是均值区间")
        if idx == "B07":
            require(m == 2, "B07 仅绘制一路阶梯信号")
        if idx == "B21":
            require(m == 3, "B21 只比较两路曲线")
        if idx == "K01":
            require(np.ptp(data[:, 2:] - data[:, [1]]) > 0, "跟踪残差完全相等，需定制残差图")
        if idx == "I08" and structure_only and "threshold" not in options:
            warnings.append("需指定第一路信号的越限阈值 options.threshold")
        elif idx == "I08" and not np.any(data[:, 1] > options["threshold"]):
            warnings.append("第一路信号没有超过指定阈值，图中只显示阈值线")
        if idx in REPEATED:
            reps = job.get("reps")
            if structure_only and reps is None:
                require(m >= 3, "横轴之后至少需要两列重复观测")
                warnings.append("确认独立重复次数 reps、连续列块和 group_labels 后才能计算")
                return
            require(
                type(reps) is int and reps >= 2 and not (m - 1) % reps,
                "reps 应是每组真实重复次数，至少 2 且各组完整",
            )
            groups = (m - 1) // reps
            require(groups <= 12, "多于 12 组，请分面绘制")
            check_names(job.get("group_labels"), groups, "group_labels")
            if idx == "I16":
                for name in ("markers", "styles"):
                    if name in options:
                        require(len(options[name]) >= groups, f"I16 至少需要 {groups} 个 {name}")
            if idx in {"B04", "I17"}:
                warnings.append("均值的 95% t 置信区间按独立重复计算，仅描述各横坐标处的逐点不确定性")
        if structure_only:
            if idx in ZOOMS:
                warnings.append("请核对放大范围，窗口内至少需要两个样本")
            if idx == "I14":
                warnings.append("需要指定高亮的信号序号 options.focus")
        else:
            windows(idx, data, options, warnings)
    if idx in GROUPS | DISTRIBUTION | PAIRED:
        require(
            (n >= 2 or idx == "A01") and 1 <= m <= 12, "每组至少两行，最多 12 组。仅 A01 可用单行汇总值"
        )
        if idx in {"C04", "C05", "C06", "C09", "C10", "C15", "C16", "C22", "J21", "J22"}:
            require((np.ptp(data, axis=0) > 0).all(), "直方或密度图需要每列含不同数值")
        if idx == "C15":
            require(m == 1, "C15 需要一列样本")
        if idx == "C16" or idx == "C22":
            require(m == 2, "此模板需要两列样本")
        if idx == "C20":
            require(m == 2 and (np.std(data, axis=0) > 0).all(), "Welch 双侧检验需两组各有变异的独立样本")
            warnings.append("Welch 双侧检验适用于两组独立样本。配对数据需改用配对设计")
        if idx in PAIRED:
            require(m == 2 and np.ptp(data[:, 1] - data[:, 0]) > 0, "需两列按行配对的值且差值有变异")
            warnings.append("逐行配对，第二列减第一列。配对身份需在数据来源处确认")
    if idx in CORR:
        require(
            2 <= m <= 12 and n >= 3 and (np.ptp(data, axis=0) > 0).all(),
            "相关图需 2–12 个非常量变量和至少 3 个共同观测",
        )
    if idx in RELATION:
        require(m == 2 and n >= 2, "此图需要两列配对坐标")
        if idx not in {"D01"}:
            require(n >= 4 and (np.ptp(data, axis=0) > 0).all(), "拟合或密度图需至少四行，且两列均有变化")
        if idx=="D19":
            require(n>=20,"十个等频箱各至少需要两个样本")
            warnings.append("按横轴升序稳定排序后等频分为十组，重复横坐标可能分到相邻组。t 区间要求独立观测")
        if idx in {"D02","E16"}:
            warnings.append("带截距的一元最小二乘拟合。核实线性、独立性及方差假设，D02 阴影为均值的逐点 95% 区间")
        if idx in {"D04", "D17", "H08", "K05"}:
            x, y = data.T
            fitted = np.polyval(np.polyfit(x, y, 1), x)
            require(
                not np.allclose(fitted, y, rtol=1e-13, atol=1e-14), "完全共线数据不适用当前密度或诊断图"
            )
            if idx == "K05":
                lev = 1 / n + (x - np.mean(x)) ** 2 / np.sum((x - x.mean()) ** 2)
                require(lev.max() < 1 - 1e-12, "杠杆值为 1，影响统计量无定义")
    if idx in CLASSIFICATION:
        require(
            2 <= m <= 13 and set(data[:, 0]) == {0.0, 1.0},
            "首列必须同时包含 0 与 1，之后为 1–12 列阳性评分",
        )
        require(
            all(np.unique(s).size > 2 for s in data[:, 1:].T),
            "疑似使用类别标签，需提供连续评分。离散得分请单独核实",
        )
        if idx == "E11":
            require(((data[:, 1:] >= 0) & (data[:, 1:] <= 1)).all(), "校准图需要 0–1 的预测概率")
        warnings.append("以 1 为阳性，按评分越大越倾向阳性处理。未训练或重估模型")


def color_series(idx, ncols):
    if idx == "B12":
        return 1
    if idx in LINES | CLASSIFICATION:
        return ncols - 1
    return ncols if idx in GROUPS else 0


def default_palette(idx, example, ncols):
    return "duo" if color_series(idx, ncols) > 8 else example["palette"]


def configure(job, idx, example, data, mapping, palette_ids, review):
    require(review or idx in DIRECT, f"{idx} 需用 prepare 生成可定制副本，并按研究条件核实计算与标签")
    name = display(job.get("figure"), "figure")
    require(
        re.fullmatch(r"[\w-]{1,72}", name) and not re.fullmatch(r"(?i:aux|prn|con|nul|com\d|lpt\d)", name),
        "figure 请用简短的图号，如 Fig04 或 图4b，允许字母、汉字、数字、下划线和连字符",
    )
    require(
        job.get("engine", "matlab") in ("matlab", "python", "both"), "engine 可用 matlab、python 或 both"
    )
    if not review and idx not in REPEATED:
        require(not {"reps", "group_labels"}.intersection(job), "重复次数和重复组名仅用于重复测量图")
    labels = check_names(job.get("labels", [m["name"] for m in mapping]), len(mapping), "labels")
    x = display(job.get("xlabel", ""), "xlabel", True)
    y = display(job.get("ylabel", ""), "ylabel", True)
    if not review:
        if idx in LINES | REPEATED | RELATION | DISTRIBUTION:
            require(x.strip(), "请按实际变量设置 xlabel，单位未知时不要沿用示例单位")
        if idx in {"A02","A16","J13","F15","J16","E04"}:
            require(x.strip(), "请注明实际工况、效应或响应变化及单位 xlabel")
        if idx in LINES | REPEATED | RELATION | GROUPS | PAIRED | comparison.REQUIRED_UNITS:
            require(y.strip(), "请按实际变量设置 ylabel，单位未知时不要沿用示例单位")
        if idx in {"E04","J16"}:
            require(not y, "此图的纵轴由统计定义生成，无需指定 ylabel")
        if idx in DISTRIBUTION | CORR | CLASSIFICATION | {"E13"}:
            require(
                not y and (not x or idx in DISTRIBUTION), "此图的统计坐标由定义生成，改写需用 prepare 核实"
            )
        if idx in PAIRED or idx in {"J21", "A18"}:
            require(not x, "该模板的类别轴由 labels 提供，请省略 xlabel")
    title = display(job.get("title", ""), "title", True)
    require(type(job.get("demo", False)) is bool, "demo 应为布尔值")
    if job.get("demo", False):
        title = ("[DEMO] " + title).strip()
    dpi = job.get("dpi", 450)
    require(type(dpi) is int and 96 <= dpi <= 1200, "dpi 应为 96 到 1200 的整数")
    if "width_mm" in job:
        require(finite(job["width_mm"]) and job["width_mm"] > 6, "width_mm 需为大于 6 的目标 PDF 总宽度")
    o = options_for(job, idx, data, review)
    warnings = []
    if not review:
        check_data(idx, data, job, o, warnings)
    else:
        warnings.append("此为待定制副本，未执行绘图。需审核数据角色、统计前提、单位、范围和固定文字")
    if not review:
        if idx in comparison.SCORES:
            x=x or "Metric"
            y=y or "Score"
        if idx=="A22":
            y=y or "Response share (%)"
    series = color_series(idx, data.shape[1])
    pal = job.get("palette", default_palette(idx, example, data.shape[1]))
    require(isinstance(pal, str) and pal in palette_ids, f"未知色卡 {pal!r}，可用 {list(palette_ids)}")
    if series > int(palette_ids[pal]["count"]):
        warnings.append(f"系列数超过色卡 {pal} 的色位数，颜色会循环，可用 duo 组合")
    if any(any(ord(ch) > 255 for ch in t) for t in labels + [title, x, y] + job.get("group_labels", []) + [str(v) for k in ("groups","names") for v in (o.get(k) or [])]):
        o.setdefault("font", "Microsoft YaHei")
    return {
        "figure": name,
        "template": idx,
        "case": job.get("case", 1),
        "palette": pal,
        "labels": labels,
        "xlabel": x,
        "ylabel": y,
        "title": title,
        "dpi": dpi,
        "options": o,
        "shape": list(data.shape),
        "reps": job.get("reps", 0),
        "group_labels": job.get("group_labels", []),
        "requires_review": review,
    }, warnings
