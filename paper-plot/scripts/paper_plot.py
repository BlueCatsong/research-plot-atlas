"""Paper Plot | recommend examples, inspect data and draw into a versioned paper folder."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
from runpy import run_path
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from exporters import matlab_code, python_code
from rules import DIRECT, configure, role
from sources import Table, read_table, require, sha256

ROOT = Path(__file__).resolve().parents[2]
ATLAS = ROOT / "Research_Plot_Atlas_v4"
FIELDS = set(
    "figure template goal case engine source sheet header_row mat_variable delimiter encoding columns labels xlabel ylabel title palette dpi width_mm options reps group_labels demo".split()
)
CREDIT = """Research Plot Atlas · BlueCatsong

发表或公开展示时，请在图注、致谢或参考文献中注明来源。可直接使用下面的文字。
本图使用 BlueCatsong 的 Research Plot Atlas 绘制。
https://github.com/BlueCatsong/research-plot-atlas

Please include the following credit in a caption, acknowledgment or reference.
This figure was created with Research Plot Atlas by BlueCatsong.
https://github.com/BlueCatsong/research-plot-atlas

限非商业科研、教学和个人学习。禁止商用和未经许可分发代码。
Noncommercial research, teaching and study only. No unauthorized code redistribution.
https://github.com/BlueCatsong/research-plot-atlas/blob/main/LICENSE
"""


def no_repeat(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, f"JSON 中重复指定 {k!r}")
        result[k] = v
    return result


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=no_repeat)


def save(path, obj):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def rows(name):
    with (ATLAS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class Library:
    def __init__(self):
        self.charts = rows("Scientific_Plot_Catalog_v4.csv")
        self._case_paths = None
        self.by_name = {r[k].casefold(): r for r in self.charts for k in ("index", "chart_id", "chart_cn")}
        self.by_case = load(ATLAS / "data_dictionary.json")
        self.palettes = {r["id"]: r for r in rows("palettes.csv")}

    def get(self, name, case=1):
        require(
            isinstance(name, str) and name.strip().casefold() in self.by_name,
            f"未识别模板 {name!r}，请先 search 再指定图号或英文 ID",
        )
        r = self.by_name[name.strip().casefold()]
        examples = self.by_case[r["chart_id"]]
        require(type(case) is int and 1 <= case <= len(examples), f"case 可选 1–{len(examples)}")
        return r, examples[case - 1]

    def show(self, name, case):
        r, example = self.get(name, case)
        if self._case_paths is None:
            self._case_paths = {
                (s["index"], int(s["scenario"])): s for s in rows("Scientific_Plot_Examples_v4.csv")
            }
        selected = self._case_paths[r["index"], case]
        return {
            **{k: r[k] for k in ("index", "chart_id", "chart_cn", "application", "example_count")},
            "direct": r["index"] in DIRECT,
            "input": role(r["index"]),
            "examples": [v["name"] for v in self.by_case[r["chart_id"]]],
            "demo_only": example,
            "paths": {
                k: str(ATLAS / selected[k])
                for k in ("matlab_code", "standalone_code", "matlab_preview", "python_preview")
            },
        }

    def search(self, text, limit, direct):
        words = text.casefold().split()
        found = []
        for r in self.charts:
            if direct and r["index"] not in DIRECT:
                continue
            target = " ".join(
                r[k]
                for k in (
                    "chart_cn",
                    "chart_id",
                    "chart_en",
                    "application",
                    "category_cn",
                    "tags",
                    "index",
                    "examples",
                )
            ).casefold()
            if all(w in target for w in words):
                score = sum(
                    (
                        8
                        if w in {r["index"].casefold(), r["chart_id"].casefold(), r["chart_cn"]}
                        else 4 if w in r["chart_cn"] else 2 if w in r["chart_en"].casefold() else 1
                    )
                    for w in words
                )
                found.append((-score, r["index"], r))
        return {
            "matches": len(found),
            "charts": [
                {
                    **{k: r[k] for k in ("index", "chart_cn", "chart_id", "application")},
                    "direct": r["index"] in DIRECT,
                }
                for _, _, r in sorted(found)[:limit]
            ],
        }


def under(path, base):
    return path.resolve().is_relative_to(base.resolve())


def source_of(project, job):
    name = job.get("source")
    require(isinstance(name, str) and name.strip(), "没有指定 source。论文图不会回退到内置演示数据")
    path = (project / name).resolve()
    require(path.is_file(), f"输入文件不存在 {path}")
    require(
        job.get("demo") is True
        or not any(under(path, p) for p in [*(a / "data" for a in ROOT.glob("Research_Plot_Atlas_v*")), ROOT / "论文绘图示例" / "data"]),
        "图册样本只能用于明确标为 demo 的演示",
    )
    return path


def plan(lib, job, project, review=False):
    project = Path(project).resolve()
    require(isinstance(job, dict), "每项绘图配置应为一个 JSON 对象")
    require(not set(job) - FIELDS, f"未识别的配置项 {sorted(set(job)-FIELDS)}")
    require(project.is_dir(), f"项目目录不存在 {project}")
    require("goal" in job or "template" in job, "请给出 goal 绘图目的或 template 图号")
    path = source_of(project, job)
    digest = sha256(path)
    table = read_table(path, job)
    data, mapping = table.take(job.get("columns"))
    require(sha256(path) == digest, "读取期间源文件发生变化，请使用稳定版本")
    selection = None
    if "template" not in job:
        from recommend import resolve_goal

        idx, sample, selection = resolve_goal(lib, job["goal"], job, data, mapping)
        job = {**job, "template": idx, "case": sample}
    row, example = lib.get(job["template"], job.get("case", 1))
    idx = row["index"]
    cfg, notes = configure(job, idx, example, data, mapping, lib.palettes, review)
    for m, l in zip(mapping, cfg["labels"]):
        m["label"] = l
    engine = job.get("engine", "matlab")
    engines = ["matlab", "python"] if engine == "both" else [engine]
    info = {
        "figure": cfg["figure"],
        "template": idx,
        "chart_id": row["chart_id"],
        "chart_cn": row["chart_cn"],
        "case": cfg["case"],
        "palette": cfg["palette"],
        "engines": engines,
        "dpi": cfg["dpi"],
        "demo": job.get("demo", False),
        "source": str(path.relative_to(project) if under(path, project) else path),
        "source_sha256": digest,
        "source_format": {k: v for k, v in table.info.items() if k not in ("sheets", "variables")},
        "first_data_row": table.first,
        "columns": mapping,
        "shape": list(data.shape),
        "missing_per_column": np.isnan(data).sum(0).tolist(),
        "input_contract": role(idx),
        "notes": notes,
        "review_required": review,
        "template_sha256": {},
    }
    codes = {}
    if selection:
        info["selection"] = selection
    for lang in engines:
        matlab = lang == "matlab"
        template = ATLAS / row["matlab_code" if matlab else "standalone_code"]
        info["template_sha256"][lang] = sha256(template)
        codes["render_plot.m" if matlab else "render_plot.py"] = (matlab_code if matlab else python_code)(
            template.read_text(encoding="utf-8-sig"), idx
        )
    return cfg, data, info, codes


def allocate(project, name):
    base = project / "figures" / name
    require(
        under(base, project)
        and not any(
            under(base, p)
            for p in [*ROOT.glob("Research_Plot_Atlas_v*"), ROOT / "发布", ROOT / "发布_v4", ROOT / "paper-plot"]
        ),
        "请在当前论文项目内新建独立的 figures 目录，不能改写图册、助手或发布包",
    )
    base.mkdir(parents=True, exist_ok=True)
    for i in range(1, 100000):
        out = base / f"v{i:03d}"
        try:
            out.mkdir()
        except FileExistsError:
            continue
        return out
    raise ValueError("版本号已用完，请另取图号")


def stage(project, job, prepared):
    cfg, data, info, codes = prepared
    out = allocate(project, cfg["figure"])
    # Freeze inferred choices so a later rule change cannot silently alter a reused job.
    if "selection" in info:
        job = {**job, "template": cfg["template"], "case": cfg["case"]}
    save(out / "job.json", job)
    with (out / "CREDIT.txt").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(CREDIT)
    save(out / "figure.json", cfg)
    save(out / "provenance.json", info)
    header = ",".join(f"C{j+1:02d}" for j in range(data.shape[1]))
    np.savetxt(
        out / "data.csv", data, fmt="%.17g", delimiter=",", header=header, comments="", encoding="utf8"
    )
    back = np.loadtxt(out / "data.csv", delimiter=",", skiprows=1, ndmin=2, comments=None)
    require(np.array_equal(back, data, equal_nan=True), "数据快照回读与源数据不一致")
    for name, script in codes.items():
        with (out / name).open("x", encoding="utf-8", newline="\n") as f:
            f.write(script)
    return out


def run_engine(lang, out):
    if lang == "matlab":
        exe = shutil.which("matlab")
        require(exe, "找不到 MATLAB，请检查本机安装位置。绘图副本已保留")
        command = [
            exe,
            "-noFigureWindows",
            "-sd",
            str(out),
            "-batch",
            "ppfig=render_plot(true);close(ppfig);",
        ]
    else:
        command = [sys.executable, "-I", "-X", "utf8", str(out / "render_plot.py")]
    ret = subprocess.run(command, cwd=out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    msg = ret.stdout
    try:
        log = msg.decode("utf8")
    except UnicodeDecodeError:
        log = msg.decode("gb18030", errors="replace")
    if ret.returncode or any(t in log.lower() for t in ("warning", "error", "警告", "错误")):
        (out / (lang + ".log")).write_text(log, encoding="utf8")
    require(ret.returncode == 0, f"{lang} 出图失败，保留 {out}\n{log[-1800:]}")
    return log


def inspect_exports(folder, engine, job, scale):
    from PIL import Image
    from pypdf import PdfReader

    base = folder / engine
    png = base / "figure.png"
    pdf = base / "figure.pdf"
    with Image.open(png) as im:
        w, h = im.size
        dpi = im.info.get("dpi")
        im.thumbnail((256, 256))
        extremes = im.convert("L").getextrema()
        require(min(w, h) > 100 and extremes[1] - extremes[0] > 48, f"{png} 过小或空白")
    require(dpi and abs(dpi[0] - job.get("dpi", 450)) < 2, f"{png} 的 DPI 与要求不符")
    if engine == "matlab":
        fig = base / "figure.fig"
        require(fig.is_file() and fig.stat().st_size > 1000, "MATLAB FIG 缺失或异常")
    pages = PdfReader(pdf).pages
    require(len(pages) == 1 and pages[0].get_contents() is not None, "PDF 内容为空或多页")
    result = {"png_px": [w, h], "png_dpi": round(dpi[0], 2), "pdf_pages": len(pages)}
    if "width_mm" in job:
        width = job["width_mm"]
        target = base / "figure_print.pdf"
        if scale:
            scale_chart = run_path(str(ATLAS / "paper_size.py"))["scale_chart"]
            scale_chart(pdf, target, mm=width, pad_mm=3)
        sized = PdfReader(target).pages
        mm = float(sized[0].mediabox.width) * 25.4 / 72
        require(len(sized) == 1 and abs(mm - width) < 0.01, "定宽 PDF 页宽校验失败")
        result["print_width_mm"] = round(mm, 3)
    return result


def check_input(folder, project, job, info):
    src = source_of(project, job)
    require(sha256(src) == info["source_sha256"], "输入文件版本已变化，请重新出图到新版本")
    data, _ = read_table(src, job).take(job["columns"])
    require(
        np.array_equal(
            data, np.loadtxt(folder / "data.csv", delimiter=",", skiprows=1, ndmin=2), equal_nan=True
        ),
        "原始选列和快照不一致，请在脚本中保留数据变换过程",
    )


def finish(folder, project, scale=True):
    job = load(folder / "job.json")
    info = load(folder / "provenance.json")
    require(not load(folder / "figure.json")["requires_review"], "此模板尚未完成定制核对")
    require(not (folder / "checks.json").exists(), "此版本已有验收记录，请在新版本中修改")
    check_input(folder, project, job, info)
    report = {
        "recorded_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "source_preserved": True,
        "exports": {},
    }
    for lang in info["engines"]:
        report["exports"][lang] = inspect_exports(
            folder, lang, job, scale and not (folder / lang / "figure_print.pdf").exists()
        )
    report["sha256"] = {
        str(p.relative_to(folder).as_posix()): sha256(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
        and (p.suffix.lower() in {".json", ".png", ".csv", ".py", ".m", ".fig", ".pdf"} or p.name == "CREDIT.txt")
        and p.name != "checks.json"
    }
    save(folder / "checks.json", report)
    return report["exports"]


def check(folder, project, live):
    info = load(folder / "provenance.json")
    report = load(folder / "checks.json")
    job = load(folder / "job.json")
    for name, digest in report["sha256"].items():
        path = folder / name
        require(under(path, folder) and path.is_file() and sha256(path) == digest, f"{name} 已变更或缺失")
    for engine in info["engines"]:
        inspect_exports(folder, engine, job, False)
    if live:
        check_input(folder, project, job, info)
    return {
        "verified_files": len(report["sha256"]),
        "rechecked_live_source": live,
        "exports": report["exports"],
    }


def emit(data):
    print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def add_input_options(parser):
    for k in ("sheet", "delimiter", "encoding"):
        parser.add_argument("--" + k, default=argparse.SUPPRESS)
    parser.add_argument("--mat-variable", nargs="+", default=argparse.SUPPRESS)
    parser.add_argument("--header-row", type=int, default=argparse.SUPPRESS)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command", required=True)
    q = cmds.add_parser("search", help="按图号、关键词、英文 ID 检索")
    q.add_argument("query", nargs="?", default="")
    q.add_argument("--limit", type=int, default=12)
    q.add_argument("--direct", action="store_true")
    q = cmds.add_parser("recommend", help="按自然语言图意和可选数据推荐图号与预览，只读")
    q.add_argument("request", help="研究目的、模板名或图号")
    q.add_argument("--limit", type=int, default=3)
    q.add_argument("--case", type=int)
    q.add_argument("--direct", action="store_true", help="仅列出支持直接映射的模板")
    q.add_argument("--project", type=Path, default=Path.cwd())
    q.add_argument("--source", type=Path, help="相对论文根目录或绝对路径")
    fields = q.add_mutually_exclusive_group()
    fields.add_argument("--columns", nargs="+", help="按源表中的列名顺序选取")
    fields.add_argument("--positions", nargs="+", type=int, help="按从 1 开始的列号选取")
    add_input_options(q)
    q = cmds.add_parser("show", help="查看模板、实例、原脚本和预览路径")
    q.add_argument("template")
    q.add_argument("--case", type=int, default=1)
    cmds.add_parser("palettes", help="查看配色名和色卡")
    q = cmds.add_parser("inspect", help="只读查看字段、缺测和工作表")
    q.add_argument("source", type=Path)
    add_input_options(q)
    for name, desc in [
        ("plan", "只校验，不写出文件"),
        ("prepare", "生成需按实际情况定制的副本，不渲染"),
        ("draw", "校验、绘图、验证导出并记录来源"),
        ("check", "核对已出图文件和可选的原始数据"),
        ("finalize", "核对定制副本的快照和导出，生成文件校验表"),
    ]:
        q = cmds.add_parser(name, help=desc)
        q.add_argument("path", type=Path, help="配置 JSON 路径，check 和 finalize 接受版本目录")
        q.add_argument("--project", type=Path, default=Path.cwd(), help="论文根目录，默认取当前工作目录")
        if name == "check":
            q.add_argument("--live", action="store_true")
    args = p.parse_args()
    cmd = args.command
    if cmd == "inspect":
        tab = read_table(args.source, vars(args), True)
        emit(tab.describe() if isinstance(tab, Table) else tab)
        return
    if cmd == "check":
        emit(check(args.path.resolve(), args.project.resolve(), args.live))
        return
    if cmd == "finalize":
        path = args.path.resolve()
        project = args.project.resolve()
        require(
            under(path, project / "figures") and under(path, project),
            "仅处理当前论文 figures 目录下的定制副本",
        )
        require(load(path / "provenance.json")["review_required"], "该命令用于 prepare 生成的定制版")
        emit(finish(path, project))
        return
    lib = Library()
    if cmd == "recommend":
        from recommend import recommend

        spec = {k: v for k, v in vars(args).items()
                if k in {"sheet", "delimiter", "encoding", "mat_variable", "header_row"}}
        if args.columns or args.positions:
            spec["columns"] = args.columns or args.positions
        require(args.source is not None or not spec, "请同时指定 --source")
        source = (args.project / args.source).resolve() if args.source else None
        emit(recommend(lib, args.request, source=source, spec=spec, limit=args.limit,
                       case=args.case, direct=args.direct))
    elif cmd == "search":
        emit(lib.search(args.query, args.limit, args.direct))
    elif cmd == "show":
        emit(lib.show(args.template, args.case))
    elif cmd == "palettes":
        emit(
            [
                {
                    "id": p["id"],
                    "name": p["cn"],
                    "colors": [v for k, v in p.items() if k.startswith("color_") and v],
                    "order": p["series_order"],
                }
                for p in lib.palettes.values()
            ]
        )
    else:
        project = args.project.resolve()
        jobs = load(args.path)
        if isinstance(jobs, dict):
            jobs = [jobs]
        require(isinstance(jobs, list) and jobs, "需提供一个配置对象或非空配置列表")
        for job in jobs:
            prepared = plan(lib, job, project, review=cmd == "prepare")
            cfg, _, info, _codes = prepared
            if cmd == "plan":
                emit({"settings": cfg, "input": info})
                continue
            out = stage(project, job, prepared)
            emit({"folder": str(out), "template": cfg["template"], "case": cfg["case"],
                  "credit": str(out / "CREDIT.txt"), "notes": info["notes"], "review_required": cmd == "prepare"})
            if cmd == "draw":
                for engine in info["engines"]:
                    run_engine(engine, out)
                    if (out / (engine + ".log")).exists():
                        print("请核对渲染日志", out / (engine + ".log"), file=sys.stderr)
                emit(finish(out, project))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"绘图未完成 | {exc}", file=sys.stderr)
        sys.exit(1)
