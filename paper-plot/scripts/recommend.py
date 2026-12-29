"""Offline intent matching and read-only compatibility checks for the atlas."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np

from comparison import SCORES, TWO
from rules import DIRECT, LINES, ZOOMS, check_data, default_palette, role
from sources import Table, read_table, require

RULES = json.loads(Path(__file__).with_name("goals.json").read_text(encoding="utf-8"))
GOALS = [(g, [re.compile(p) for p in g["all"]]) for g in RULES["goals"]]
CUES = [(re.compile(item["when"]), item["examples"]) for item in RULES["cases"]]
CODE = re.compile(r"(?<![a-z0-9])([a-k]\d{2})(?![a-z0-9])")
NAMED_CASE = re.compile(r"(?<![a-z0-9])([a-k]\d{2})\s*/\s*(\d+)")
CASE = re.compile(r"(?:[a-k]\d{2}\s*/\s*|(?<![a-z])case\s*#?\s*)(\d+)|第\s*(\d+)\s*(?:例|个实例)")
CONTEXT = re.compile("|".join(RULES["context"]))
NO_DRAW = re.compile(RULES["no_draw"])
NEGATION = re.compile(RULES["negation"])
SCORE_GUARD = re.compile(RULES["score_guard"])
DISTINCT = [(re.compile(item["when"]), item["chart"]) for item in RULES["distinct"]]
BEFORE = re.compile(r"前后|前测|校准前|优化前|改进前|before.{0,15}after|pre[- /]post")
PAIRS = {"J01", "C12", "J10"}
PAIR_HINT = "两列是否为同一批对象的前后观测？只有逐行配对才能解释个体变化。"
ERROR_HINT = "误差棒表示样本标准差、标准误，还是均值的置信区间？"
SCORE_HINT = "先核对共同基准和评分方向。原始耗时、误差与准确率不能直接叠成雷达图。"


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).lower().strip()).translate(
        str.maketrans("–—−", "---")
    )


def specified_case(text):
    matches = {int(a or b) for a, b in CASE.findall(text)}
    if not matches:
        return None
    require(len(matches) == 1, "一次只能指定一个实例编号")
    return matches.pop()


def requested_cases(lib, text, keys, method, case):
    """Keep A07/4 and D12/6 distinct. Never apply one case to unrelated charts."""
    text = CONTEXT.sub(" ", text)
    if method == "id" and len(keys) > 1:
        require(
            case is None and specified_case(NAMED_CASE.sub(" ", text)) is None,
            "多个图号须分别指定实例编号，例如 A07/4 和 D12/6",
        )
        choices = {}
        for code, raw in NAMED_CASE.findall(text):
            idx, value = code.upper(), int(raw)
            require(idx not in choices or choices[idx] == value, f"{idx} 指定了不同实例，请分次查看")
            lib.get(idx, value)
            choices[idx] = value
        return choices
    requested = specified_case(text)
    require(case is None or requested in (None, case), "指定了两个不同的实例编号")
    given = case if case is not None else requested
    if given is None:
        return {}
    require(bool(keys), "指定实例前需先说明图型")
    lib.get(keys[0], given)
    return {keys[0]: given}


def prefer_case(lib, idx, text, shape=None, given=None):
    row, _ = lib.get(idx)
    examples = lib.by_case[row["chart_id"]]
    if given is not None:
        lib.get(idx, given)
        return given
    default = RULES["defaults"].get(idx, 1)
    # Example selection changes the visual reference only, never the research dataset.
    preferred = [name for rule, names in CUES if rule.search(text) for name in names]

    def score(i):
        ex = examples[i - 1]
        return (
            normalize(ex["name"]) in text,
            -abs(ex["cols"] - shape[1]) if shape else 0,
            len(preferred) - preferred.index(ex["name"]) if ex["name"] in preferred else 0,
            i == default,
            -i,
        )

    return max(range(1, len(examples) + 1), key=score)


def catalog_match(lib, text):
    """Favor exact terms over loose keywords. Do not infer statistical design here."""
    matches = []
    for row in lib.charts:
        idx = row["index"]
        exact = [normalize(row[k]) for k in ("chart_cn", "chart_en", "chart_id")]
        if text in exact:
            return [idx], "指定图名", "name"
        terms = [*exact[:2], *(normalize(t) for t in row["tags"].split("/"))]
        if "_" in row["chart_id"]:
            terms.append(row["chart_id"])
        length = max((len(t) for t in terms if len(t) >= 2 and t in text), default=0)
        if length:
            matches.append((-length, idx))
    return [idx for _, idx in sorted(matches)[:8]], "目录关键词匹配", "catalog"


def match(lib, text, shape=None, names=()):
    """Keep file-handling instructions separate from plot choices and observations."""
    keys, why, method, questions = match_goal(
        lib, NO_DRAW.sub(" ", CONTEXT.sub(" ", text)).strip(), shape, names
    )
    if SCORES.intersection(keys) and SCORE_GUARD.search(text):
        return [], None, "clarify", [SCORE_HINT, "请明确每个指标的方向和换算规则，或将原始值按单位分面。"]
    return keys, why, method, questions


def match_goal(lib, text, shape, names):
    """Return ranked IDs, the intended comparison, matching method and open questions."""
    if NEGATION.search(text):
        return (
            [],
            None,
            "clarify",
            ["含排除条件，请只输入要表达的正向目标。助手可结合原请求剔除不适用的模板。"],
        )
    codes = list(dict.fromkeys(t.upper() for t in CODE.findall(text)))
    if codes:
        for idx in codes:
            lib.get(idx)
        return codes, "指定图号", "id", []
    fallback = catalog_match(lib, text)
    if fallback[2] == "name":
        return (*fallback, [])
    if re.search(r"(?<![a-z])roc(?![a-z])", text) and re.search(r"(?<![a-z])pr(?![a-z])", text):
        return (
            ["E01", "E02"],
            "分别比较 ROC 和 PR",
            "clarify",
            [
                "ROC 衡量不同阈值下的真阳性率与假阳性率，PR 更直接展示稀少正类的精确率和召回率。请核实正类和评分。"
            ],
        )
    distinct = [idx for pattern, idx in DISTINCT if pattern.search(text)]
    if len(distinct) > 1:
        return (
            distinct,
            "比较不同图型",
            "clarify",
            ["请求中出现了多种图型。请分别核实输入和用途，再为每张图选择模板。"],
        )
    hits = [g for g, patterns in GOALS if all(p.search(text) for p in patterns)]
    if hits:
        top = hits[0]
        keys, why, method = top["charts"].copy(), top["why"], "intent"
    else:
        keys, why, method = fallback
    questions = []
    if re.search(r"误差棒|误差线|error bars?", text) and not re.search(
        r"标准差|标准误|置信|(?<![a-z])(?:sd|se|ci)(?![a-z])|standard (error|deviation)|confidence", text
    ):
        keys = (
            ["I16", "I17"] if re.search(r"折线|曲线|时序|time series|lines?", text) else ["A05", "C19", "J27"]
        )
        why, method = "误差棒的统计定义尚未指定", "clarify"
        questions.append(ERROR_HINT)
    if keys and keys[0] == "J27" and len(keys) == 1:
        questions.append("J27 同时显示极差、标准差、标准误和置信区间。只绘制标准误时需核对布局。")
        method = "clarify"
    if shape:
        n, m = shape
        if not keys and names:
            first = normalize(names[0])
            if re.match(r"^(时间|时刻|time|timestamp|t)(?:$|[^a-z])", first) and m >= 2:
                keys, why, method = ["I05", "B01"], "首列可能是时间轴", "headers"
                questions.append("横轴是否为采样时间，其余列是否同步且同单位？")
            elif (
                m == 2
                and re.search("before|前测|处理前|校准前", first)
                and re.search("after|后测|处理后|校准后", normalize(names[1]))
            ):
                keys, why, method = ["J10", "C12", "J01"], "列名提示两次测量", "headers"
                questions.append(PAIR_HINT)
        if keys and keys[0] in TWO and n > 2 and m == 2 and BEFORE.search(text):
            keys, why, method = ["J10", "C12", "J01"], "两列记录多行前后观测", "headers"
            questions.append(PAIR_HINT)
        if keys and keys[0] == "D12" and n > 4:
            keys = list(dict.fromkeys(["A20", *keys, "D13"]))
            why = "方案较多，优先用数值矩阵避免雷达轮廓遮挡"
            method = "layout"
    if not keys:
        questions.append("想比较什么量？请说明每行、每列代表什么，以及要观察的变化或关系。")
    if keys and keys[0] in SCORES:
        questions.append(SCORE_HINT)
    if keys and keys[0] in PAIRS and PAIR_HINT not in questions:
        questions.append(PAIR_HINT)
    if keys and keys[0] in TWO and shape is None:
        questions.append("是两行方法汇总值，还是每位对象各有两列前后观测？后者请看 J10 或 C12。")
    if keys and keys[0] == "I15":
        questions.append("I15 单图可放 2、4、6 或 8 路。更多通道可分成多张图或定制面板。I05 为同轴叠加。")
    return keys, why, method, questions


def probe(source, spec):
    """Inspect numerical columns conservatively. Never use inferred columns for drawing."""
    table = read_table(source, spec, listing=True)
    if not isinstance(table, Table):
        return None, table
    columns = spec.get("columns")
    omitted = []
    if columns is None:
        info = table.describe()
        columns = list(range(1, len(table.names) + 1))
        first = info["columns"][0]
        if (
            len(columns) > 1
            and first["other"] == len(table.values)
            and all(isinstance(v, str) for v in table.values[:, 0])
        ):
            omitted = [first["name"]]
            columns = columns[1:]
    data, mapping = table.take(columns)
    names = [field["name"] for field in mapping]
    return data, {
        "shape": list(data.shape),
        "columns": names,
        "positions": [field["position"] for field in mapping],
        "excluded_text_label": omitted,
        "missing_per_column": np.isnan(data).sum(axis=0).tolist(),
        **{k: v for k, v in table.info.items() if k in ("sheet", "header_row", "mat_variable")},
    }


def recommend(lib, request, *, source=None, spec=None, limit=3, case=None, direct=False):
    """Report examples and constraints. No plot, input mutations, network or saved job."""
    text = normalize(request)
    require(0 < len(text) <= 2000, "请给出 1–2000 字的图意，或指定图号")
    require(1 <= limit <= 8, "limit 应为 1–8")
    data = profile = None
    if source is not None:
        data, profile = probe(source, spec or {})
    shape = None if data is None else data.shape
    keys, why, method, questions = match(lib, text, shape, (profile or {}).get("columns", []))
    if (
        data is not None
        and keys
        and keys[0] in LINES
        and method not in {"id", "name"}
        and np.isnan(data[:, 1:]).any()
        and "I10" not in keys
    ):
        keys.append("I10")
        questions.append("存在缺测。I10 保留断点，不能同时替代原请求中的其他标注。")
    if profile and profile.get("action"):
        questions.insert(0, profile["action"])
    if profile and profile.get("excluded_text_label"):
        questions.append("只在选型时跳过首列文字标签。出图需明确选择数值列并核实标签对应关系。")
    choices = {} if not keys and method == "clarify" else requested_cases(lib, text, keys, method, case)
    result = {
        "mode": "recommend_only",
        "matched_by": method,
        "intent": why if keys else None,
        "input": profile,
        "recommendations": [],
        "excluded": [],
        "questions": questions,
        "previews": "图册合成数据示例，仅作选型参考。未生成研究图。",
    }
    for idx in keys:
        if len(result["recommendations"]) >= limit:
            break
        if direct and idx not in DIRECT:
            result["excluded"].append({"template": idx, "reason": "需要按研究条件定制"})
            continue
        notes = []
        if data is not None and idx in DIRECT:
            try:
                check_data(idx, data, {}, {}, notes, structure_only=True)
            except ValueError as exc:
                result["excluded"].append({"template": idx, "reason": str(exc)})
                continue
        sample = prefer_case(lib, idx, CONTEXT.sub(" ", text), shape, choices.get(idx))
        row, example = lib.get(idx, sample)
        shown = lib.show(idx, sample)
        palette = default_palette(idx, example, shape[1]) if shape else example["palette"]
        if idx not in DIRECT:
            fit = "custom"
        elif data is not None:
            fit = "structure_checked"
        else:
            fit = "unverified"
        reason = row["application"]
        if shape and idx in DIRECT:
            reason += f"。已检查 {shape[0]} 行 × {shape[1]} 列的数值结构"
        if idx == "I10" and data is not None and not np.isnan(data).any():
            notes.append("未发现显式缺测。若采样时刻不连续，需单独核实时间缺口。")
        result["recommendations"].append(
            {
                "template": idx,
                "case": sample,
                "example": example["name"],
                "chart_cn": row["chart_cn"],
                "chart_en": row["chart_en"],
                "reason": reason,
                "direct": idx in DIRECT,
                "fit": fit,
                "input": role(idx) if idx in DIRECT else example["note"],
                "checks": notes,
                "palette": palette,
                "paths": shown["paths"],
                "gallery": f"docs/gallery/{idx[0]}.md#{idx.lower()}",
            }
        )
    if not result["recommendations"] and result["excluded"]:
        questions.append("当前条件没有可直接套用的候选。请核对选列、单位和输入结构，或按研究条件定制。")
    elif result["recommendations"] and result["recommendations"][0]["template"] != keys[0]:
        questions.append(f"原首选 {keys[0]} 未通过筛选。以下为备选方案，核实是否仍满足原图意后再绘制。")
    return result


def resolve_goal(lib, goal, job, data, mapping):
    """A complete job may use a clear goal instead of an ID. Never render a fallback."""
    require(isinstance(goal, str) and 0 < len(goal.strip()) <= 2000, "goal 应为简短的绘图目的")
    text = normalize(goal)
    require(not NO_DRAW.search(text), "请求只选型或暂不出图，请使用 recommend")
    keys, why, method, _ = match(lib, text, data.shape, [item["name"] for item in mapping])
    require(
        keys and method in {"id", "name", "intent"} and not (method == "id" and len(keys) != 1),
        "图意不足以唯一决定模板，请先用 recommend 核实并在任务中指定 template",
    )
    idx = keys[0]
    require(idx in DIRECT, f"{idx} 需要定制，请明确指定 template 后用 prepare 核实")
    options = job.get("options", {})
    require(isinstance(options, dict), "options 必须是对象")
    if idx in ZOOMS - {"K01"}:
        windows = {"zoom", "zoom2"} if idx in {"I01", "I03"} else {"zoom"}
        require(windows.issubset(options), "自动选图需要按实际数据指定放大范围，不能沿用示例窗口")
    text = CONTEXT.sub(" ", text)
    given = specified_case(text)
    require("case" not in job or given in (None, job["case"]), "goal 与 case 指定了不同实例")
    chosen = prefer_case(lib, idx, text, data.shape, job.get("case", given))
    return idx, chosen, {"method": method, "intent": why, "template": idx, "case": chosen}
