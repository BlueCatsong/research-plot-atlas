"""Behavioral tests for prompt routing, numeric checks and the portable skill."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "paper-plot" / "scripts" / "paper_plot.py"
sys.path.insert(0, str(SCRIPT.parent))
sys.path.insert(0, str(ROOT))
from paper_plot import ATLAS, DIRECT, Library, load, plan, rows, stage
from recommend import RULES, recommend
from tools.install_paper_plot import install

EXAMPLES = ROOT / "论文绘图示例"


def ids(result):
    return [item["template"] for item in result["recommendations"]]


class Recommendations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = Library()

    def test_all_example_numbers_resolve_to_both_actual_images(self):
        for row in rows("Scientific_Plot_Examples_v4.csv"):
            idx = row["index"]
            no = int(row["scenario"])
            with self.subTest(chart=idx, case=no):
                r = recommend(self.lib, f"{idx.lower()}/{no}")
                self.assertEqual(ids(r), [idx])
                match = r["recommendations"][0]
                self.assertEqual(match["case"], no)
                for key, path in match["paths"].items():
                    self.assertEqual(Path(path), ATLAS / row[key])
                    self.assertTrue(Path(path).is_file())

    def test_dictionary_and_offline_page_are_in_sync(self):
        html = (ROOT / "论文绘图助手.html").read_text(encoding="utf-8")
        page = json.loads(
            re.search(r'<script id="catalog" type="application/json">(.*?)</script>', html, re.S)[1]
        )
        self.assertEqual(page["rules"], RULES)
        self.assertEqual(len(page["charts"]), 268)
        for idx, case in RULES["defaults"].items():
            self.lib.get(idx, case)
        routed = set()
        for g in RULES["goals"]:
            self.assertTrue(g["why"] and g["all"])
            self.assertEqual(len(set(g["charts"])), len(g["charts"]))
            for idx in g["charts"]:
                self.lib.get(idx)
                routed.add(idx)
        self.assertLessEqual(DIRECT, routed)

    def test_precise_catalog_names_in_both_languages(self):
        for row in self.lib.charts:
            for col in ("chart_cn", "chart_en", "chart_id"):
                with self.subTest(query=row[col]):
                    self.assertEqual(ids(recommend(self.lib, row[col])), [row["index"]])

    def test_complete_readme_and_prompt_examples(self):
        def examples(path):
            text = (ROOT / path).read_text(encoding="utf-8")
            return re.findall(r"```text\n(.*?)\n```", text, re.S)

        for path in ("README.md", "README.en.md"):
            queries = [q for q in examples(path) if q.startswith("$plot-atlas")]
            self.assertEqual(len(queries), 2)
            for query, wanted in zip(queries, ["A07", "I01"]):
                self.assertEqual(ids(recommend(self.lib, query))[0], wanted)
        expected = ["C06", "A07", "I01", "I01", "I05", "D12", "A05", "E20", None, "A15", "I01", "D12"]
        queries = examples("docs/prompts.md")
        self.assertEqual(len(queries), len(expected))
        for query, wanted in zip(queries, expected):
            if wanted is None:  # A revision must use the stored job, not a new selection.
                continue
            with self.subTest(query=query):
                self.assertEqual(ids(recommend(self.lib, query))[0], wanted)

    def test_alternative_is_not_automatically_drawn(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wide.csv"
            names = ["Time", *(f"S{i:02d}" for i in range(1, 13))]
            np.savetxt(
                path, np.arange(130).reshape(10, 13), header=",".join(names), comments="", delimiter=","
            )
            goal = "12 路传感器，分面显示"
            result = recommend(self.lib, goal, source=path)
            self.assertEqual(ids(result), ["I05"])
            self.assertEqual(result["excluded"][0]["template"], "I15")
            self.assertTrue(any("备选" in note for note in result["questions"]))
            job = dict(
                figure="Fig11",
                goal=goal,
                columns=names,
                source=path.name,
                xlabel="Time (s)",
                ylabel="Speed (m/s)",
                engine="python",
            )
            with self.assertRaisesRegex(ValueError, "I15"):
                plan(self.lib, job, Path(tmp))
            self.assertFalse((Path(tmp) / "figures").exists())

    def test_bilingual_prompts_and_precise_cases(self):
        examples = [
            ("比较四路同步载荷，保留全程曲线并放大两处峰值", "I01", 2),
            ("Zoom into two peaks of the reference and three sensor traces", "I01", 2),
            ("magnify both peaks in four load signals", "I01", 2),
            ("对比参考载荷和传感器，放大 33–49 ms 和 101–119 ms", "I01", 2),
            ("放大 33–49 ms 细节", "B05", 1),
            ("12 路传感器，同一时间轴，点标记错位", "I05", 4),
            ("比较八个模型校准前后的准确率，保留每个模型的读数", "A07", 4),
            ("三个模型六项同向得分，用雷达图并排显示精确读数", "D12", 4),
            ("Plot ROC curves at low false positive rates", "E20", 1),
            ("两组雷达显示逐项差值", "D29", 6),
            ("compare 8 models across 6 normalized metrics", "A20", 4),
            ("四组数据的分布，保留每个样本", "C06", 3),
            ("同一批患者治疗前后测量", "J10", 1),
            ("标准差", "C19", 1),
            ("独立重复试验的均值和 95% 置信区间", "A05", 4),
            ("给我看 D12 的第 6 例，突出第 2 个指标", "D12", 6),
            ("不要修改原表，分组箱线图保留每个样本", "C03", 1),
            ("检查有无缺测，先给我看两处峰值放大图", "I01", 2),
            ("半小提琴图对比这四组分布", "C05", 1),
            ("各工况的概率山脊图", "C09", 1),
            ("add a rug plot by group", "C17", 1),
            ("画双对数坐标下的四条曲线", "B11", 1),
            ("两路曲线的差值填充", "B21", 1),
        ]
        for query, idx, case in examples:
            with self.subTest(query=query):
                first = recommend(self.lib, query)["recommendations"][0]
                self.assertEqual((first["template"], first["case"]), (idx, case))
                self.assertTrue(first["reason"] and first["input"])
                self.assertEqual(first["fit"], "unverified")

    def test_goal_does_not_imply_permission_to_draw(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data sample.csv"
            path.write_text("测量前,测量后\n7,9\n3,6\n1,5\n4,3\n", encoding="utf-8")
            old = path.read_bytes()
            proc = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    str(SCRIPT),
                    "recommend",
                    "比较前后变化",
                    "--source",
                    path.name,
                    "--positions",
                    "1",
                    "2",
                    "--limit",
                    "2",
                ],
                cwd=tmp,
                encoding="utf-8",
                capture_output=True,
                check=True,
            )
            result = json.loads(proc.stdout)
            self.assertEqual(ids(result), ["J10", "C12"])
            self.assertTrue(result["questions"])
            self.assertEqual(path.read_bytes(), old)
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_explicit_case_and_unknown_requests(self):
        for query in (
            "随便画一张",
            "只要好看",
            "不要雷达图",
            "未同向的原始值画雷达",
            "不要绘制雷达图，给我看其他方案",
            "D12，原始指标越小越好",
            "Don't draw a radar chart",
            "D12 on mixed units",
        ):
            r = recommend(self.lib, query)
            self.assertFalse(ids(r))
            self.assertTrue(r["questions"])
        for query in ("A99", "D12/9", "D12/0", "A07/2 D12/9", "A07/4 A07/3", "A07 D12 第 2 例"):
            with self.assertRaises(ValueError):
                recommend(self.lib, query)
        with self.assertRaises(ValueError):
            recommend(self.lib, "I01/2", case=4)
        self.assertEqual(ids(recommend(self.lib, "请比较 A07 与 D12")), ["A07", "D12"])
        chosen = recommend(self.lib, "A07/2 与 D12/3")["recommendations"]
        self.assertEqual([(item["template"], item["case"]) for item in chosen], [("A07", 2), ("D12", 3)])
        self.assertTrue(recommend(self.lib, "比较算法，需要误差棒")["questions"])
        self.assertEqual(recommend(self.lib, "PR or ROC?")["matched_by"], "clarify")
        self.assertEqual(recommend(self.lib, "雨云图和雷达图")["matched_by"], "clarify")

    def test_research_data_contracts_filter_incompatible_templates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.tsv"
            path.write_text("时间\t载荷A\t载荷B\n0\t1\t3\n1\t\t2\n2\t5\t4\n3\t6\t3\n", encoding="utf-8")
            r = recommend(self.lib, "多路传感器折线", source=path)
            self.assertEqual(ids(r), ["I10"])
            self.assertIn("I05", [m["template"] for m in r["excluded"]])
            self.assertEqual(r["input"]["missing_per_column"], [0, 1, 0])
            self.assertFalse(ids(recommend(self.lib, "I05", source=path)))
            path.write_text("Time\tY\n2\t0\n1\t1\n1\t2\n", encoding="utf-8")
            self.assertFalse(ids(recommend(self.lib, "多源折线", source=path)))
            path.write_text("truth\tscore\n0\t0\n1\t1\n0\t0\n", encoding="utf-8")
            self.assertFalse(ids(recommend(self.lib, "ROC", source=path)))
            path.write_text("ACC\tSpeed\tEnergy\n90\t0.8\t2\n92\t0.5\t1\n", encoding="utf-8")
            self.assertFalse(ids(recommend(self.lib, "多指标雷达", source=path)))

    def test_partial_structure_is_not_approval_of_a_research_job(self):
        job = load(EXAMPLES / "图7.json")
        result = recommend(self.lib, "雷达图", source=EXAMPLES / job["source"])
        self.assertEqual(result["input"]["shape"], [3, 6])
        self.assertEqual(result["input"]["excluded_text_label"], ["方案"])
        self.assertEqual(result["recommendations"][0]["fit"], "structure_checked")
        with self.assertRaisesRegex(ValueError, "options.names"):
            plan(self.lib, {**job, "options": {}}, EXAMPLES)
        self.assertEqual(recommend(self.lib, "多工况频谱")["recommendations"][0]["fit"], "custom")
        self.assertFalse(ids(recommend(self.lib, "F13", direct=True)))

    def test_pointwise_bands_are_not_individual_channels(self):
        table = ATLAS / "data/fan_chart/01.csv"
        columns = ["Time"] + [f"G1_R{i}" for i in range(1, 41)]
        goal = "同一工况重复轨迹的中央 50%、80%、95% 样本范围"
        proposal = recommend(self.lib, goal, source=table)["recommendations"][0]
        self.assertEqual(proposal["template"], "B12")
        self.assertTrue(any("40 次重复" in note for note in proposal["checks"]))
        job = dict(
            figure="Fig09",
            goal=goal,
            source=str(table),
            columns=columns,
            demo=True,
            engine="python",
            xlabel="Time (s)",
            ylabel="Response (a.u.)",
        )
        cfg, raw, *_ = plan(self.lib, job, EXAMPLES)
        self.assertEqual(cfg["palette"], proposal["palette"])
        self.assertEqual(raw.shape[1], 41)
        with self.assertRaisesRegex(ValueError, "三条重复"):
            plan(self.lib, {**job, "columns": columns[:3]}, EXAMPLES)
        with self.assertRaisesRegex(ValueError, "12 路信号"):
            plan(self.lib, {**job, "goal": "多路信号按线型区分"}, EXAMPLES)

    def test_direct_template_inputs_with_demo_columns_selected(self):
        # Several charts share a table. Select only the fields defined by that chart.
        checked = set()
        for row in rows("Scientific_Plot_Examples_v4.csv"):
            idx = row["index"]
            if idx not in DIRECT:
                continue
            case = int(row["scenario"])
            path = ATLAS / "data" / row["chart_id"] / f"{case:02d}.csv"
            spec = {}
            if idx in {"C16", "C20", "D01", "D04", "D05", "D17", "D18", "D19", "H10"}:
                spec["columns"] = [1, 2]
            elif idx == "E13":
                spec["columns"] = ["Truth", "Fusion"]
            with self.subTest(idx=idx, case=case):
                result = recommend(self.lib, f"{idx}/{case}", source=path, spec=spec)
                self.assertEqual(ids(result), [idx], result["excluded"])
                self.assertEqual(result["recommendations"][0]["fit"], "structure_checked")
                checked.add(idx)
        self.assertEqual(checked, DIRECT)

    def test_source_reader_is_shared_with_inspect(self):
        from scipy.io import savemat
        from openpyxl import Workbook

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "table.xlsx"
            book = Workbook()
            sheet = book.create_sheet("样品")
            sheet.append(["units", "mm"])
            sheet.append(["time", "a", "b", "formula"])
            for i in range(10):
                sheet.append([i, 3 + i, i**2, "=1+1"])
            book.save(src)
            book.close()
            self.assertIn("sheets", recommend(self.lib, "多源折线", source=src)["input"])
            spec = dict(sheet="样品", header_row=2)
            with self.assertRaisesRegex(ValueError, "公式"):
                recommend(self.lib, "多源折线", source=src, spec=spec)
            spec["columns"] = ["time", "b", "a"]
            r = recommend(self.lib, "多源折线", source=src, spec=spec)
            self.assertEqual(r["input"]["positions"], [1, 3, 2])
            self.assertEqual(r["recommendations"][0]["fit"], "structure_checked")
            mat = src.with_suffix(".mat")
            savemat(mat, {"signal": np.arange(60).reshape(20, 3), "ignore": np.ones((2, 2))})
            self.assertIn("variables", recommend(self.lib, "多源折线", source=mat)["input"])
            r = recommend(self.lib, "多源折线", source=mat, spec={"mat_variable": ["signal"]})
            self.assertEqual(r["input"]["shape"], [20, 3])

    def test_goal_plan_and_frozen_job(self):
        job = load(EXAMPLES / "按图意选图.json")
        self.assertNotIn("template", job)
        cfg, data, info, scripts = plan(self.lib, job, EXAMPLES)
        self.assertEqual((cfg["template"], cfg["case"]), ("I01", 2))
        self.assertEqual(info["selection"]["template"], cfg["template"])
        self.assertEqual(cfg["options"]["zoom"], [2.5, 3.9])
        self.assertEqual(data.shape, (241, 5))
        with tempfile.TemporaryDirectory() as tmp:
            local = {**job, "source": str((EXAMPLES / job["source"]).resolve())}
            folder = stage(Path(tmp), local, plan(self.lib, local, Path(tmp)))
            saved = load(folder / "job.json")
            self.assertEqual(saved["template"], "I01")
            self.assertEqual(saved["case"], 2)
            self.assertIn("BlueCatsong", (folder / "CREDIT.txt").read_text(encoding="utf-8"))
            np.testing.assert_equal(data, plan(self.lib, saved, Path(tmp))[1])
        self.assertIn("render_plot.py", scripts)

    def test_automatic_selection_fails_closed(self):
        job = load(EXAMPLES / "按图意选图.json")
        for changes in [
            {"goal": "给我画个好看的图"},
            {"goal": "ROC or PR"},
            {"goal": "I01 I05"},
            {"goal": "指定 F13"},
            {"goal": "不要用 I01"},
            {"options": {}},
            {"goal": "误差棒"},
            {"demo": False},
            {"columns": ["Time", "错列"]},
            {"goal": "放大两处峰值，只推荐"},
            {"goal": "I01. Do not create files."},
            {"goal": "雷达图还是雨云图？"},
            {"goal": "故障片段局部放大", "options": {}},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                plan(self.lib, {**job, **changes}, EXAMPLES)
        override = {**job, "template": "I05", "case": 2, "options": {}}
        self.assertEqual(plan(self.lib, override, EXAMPLES)[0]["template"], "I05")

    def test_skill_paths_and_safe_installation(self):
        entry = ROOT / ".agents" / "skills" / "plot-atlas"
        body = (entry / "SKILL.md").read_text(encoding="utf-8")
        for url in re.findall(r"\]\(([^)]+)\)", body):
            self.assertTrue((entry / url).is_file())
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "Paper Skills"
            install(dest, name="plot-atlas", dry_run=True)
            self.assertFalse(dest.exists())
            install(dest, name="plot-atlas")
            skill = dest / "plot-atlas" / "SKILL.md"
            saved = skill.read_bytes()
            self.assertIn(SCRIPT.as_posix().replace("'", "''"), saved.decode())
            self.assertIn("name: plot-atlas\n", saved.decode())
            with self.assertRaises(FileExistsError):
                install(dest, name="plot-atlas")
            self.assertEqual(skill.read_bytes(), saved)
            with self.assertRaises(ValueError):
                install(dest, name="../outside")


if __name__ == "__main__":
    unittest.main()
