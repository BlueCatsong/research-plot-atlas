"""Check catalog integrity, embedded examples, offline payloads, links and safe usage."""
from __future__ import annotations

import ast
import base64
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from urllib.parse import unquote

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ATLAS = ROOT / "Research_Plot_Atlas_v4"
sys.path.insert(0, str(ROOT / "paper-plot" / "scripts"))
sys.path.insert(0, str(ROOT))
from paper_plot import Library, allocate, load, plan
from exporters import matlab_code, python_code
from rules import DIRECT
from sources import read_table
from source.gallery import PAGES, pages
from tools.install_paper_plot import install


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def rows(path: str) -> list[dict]:
    with (ATLAS / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class Catalog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.charts = rows("Scientific_Plot_Catalog_v4.csv")
        cls.cases = rows("Scientific_Plot_Examples_v4.csv")
        cls.dictionary = json.loads(read(ATLAS / "data_dictionary.json"))

    def test_catalog(self):
        ids = {r["index"] for r in self.charts}
        self.assertEqual(len(self.charts), 268)
        self.assertEqual(len(ids), 268)
        self.assertEqual(len(self.cases), 1041)
        self.assertEqual({row["category"] for row in self.charts}, set("ABCDEFGHIJK"))
        self.assertEqual(set(self.dictionary), {row["chart_id"] for row in self.charts})
        self.assertEqual(len(DIRECT), 120)
        self.assertFalse(DIRECT - ids)
        self.assertEqual(len(rows("palette_RGB.csv")), 102)
        palettes = {p["id"] for p in rows("palettes.csv")}
        self.assertEqual(len(palettes), 15)
        self.assertIn("duo", palettes)
        matlab = rows("MATLAB_Index.csv")
        self.assertEqual(len(matlab), len(self.cases))
        expected = {(c["chart_id"], str(i + 1)) for c in self.charts for i in range(int(c["example_count"]))}
        self.assertEqual(len(expected), 1041)
        self.assertEqual({(c["chart_id"], c["scenario"]) for c in self.cases}, expected)
        digests = set()
        for row, native in zip(self.cases, matlab):
            self.assertTrue(all(row[k] == v for k, v in native.items()))
            self.assertIn(row["palette"], palettes)
            key, idx = row["chart_id"], int(row["scenario"]) - 1
            meta = self.dictionary[key][idx]
            data = (ATLAS / row["data"]).read_bytes()
            digests.add(hashlib.sha256(data).digest())
            header, *records = csv.reader(io.StringIO(data.decode("utf-8-sig")))
            self.assertEqual(header, meta["h"])
            self.assertEqual(len(records), int(row["rows"]))
            self.assertEqual(len(header), int(row["columns"]))
            self.assertTrue(all(len(line) == len(header) for line in records), row["data"])
            for engine in ("matlab", "python"):
                with Image.open(ATLAS / row[f"{engine}_preview"]) as preview:
                    self.assertEqual(preview.format, "PNG")
                    self.assertGreater(min(preview.size), 100)
                    preview.verify()
        self.assertEqual(len(digests), 987)

    def test_embedded_data_and_scripts(self):
        html = read(ATLAS / "打开图册.html")
        packed = dict(re.findall(r'id="file_([a-z0-9_]+)">([a-zA-Z0-9+/=]+)</script>', html))
        self.assertEqual(set(packed), set(self.dictionary))
        count = 0
        for chart in self.charts:
            key = chart["chart_id"]
            with self.subTest(key=key):
                bundle = json.loads(gzip.decompress(base64.b64decode(packed[key], validate=True)))
                py = read(ATLAS / chart["standalone_code"])
                mat = read(ATLAS / chart["matlab_code"])
                self.assertEqual(bundle["python"], py)
                self.assertEqual(bundle["matlab"], mat)
                tree = ast.parse(py)
                samples = next(ast.literal_eval(node.value) for node in tree.body
                               if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                               and node.targets[0].id == "SAMPLES")
                self.assertEqual(samples, bundle["csv"])
                self.assertEqual(len(samples), int(chart["example_count"]))
                matrices = re.findall(r"(?ms)^        D=\[\n(.*?)^        \];", mat)
                self.assertEqual(len(matrices), len(samples))
                for i, (example, matrix) in enumerate(zip(samples, matrices), 1):
                    actual = read(ATLAS / "data" / key / f"{i:02}.csv")
                    self.assertEqual(example, actual)
                    expected = [s.replace(",", " ") + ";" for s in actual.strip().splitlines()[1:]]
                    self.assertEqual([s.strip() for s in matrix.splitlines()], expected)
                    count += 1
        self.assertEqual(count, 1041)

    def test_picker(self):
        html = read(ROOT / "论文绘图助手.html")
        raw = re.search(r'<script id="catalog" type="application/json">(.*?)</script>', html, re.S)
        catalog = json.loads(raw[1])["charts"]
        self.assertEqual(len(catalog), len(self.charts))
        self.assertEqual(sum(len(c["cases"]) for c in catalog), len(self.cases))
        self.assertEqual({c["id"] for c in catalog if c["direct"]}, DIRECT)
        for link in re.findall(r'<a [^>]*href="([^"]+)"', html):
            if not link.startswith(("#", "https://")):
                self.assertTrue((ROOT / link).is_file(), link)

    def test_review_adapters_for_every_chart(self):
        for row in self.charts:
            for file, convert in (("matlab_code", matlab_code), ("standalone_code", python_code)):
                with self.subTest(chart=row["index"], lang=file):
                    code = convert(read(ATLAS / row[file]), row["index"])
                    for token in ("data.csv", "figure.json", "requires_review"):
                        self.assertIn(token, code)
                    if file == "standalone_code":
                        compile(code, row[file], "exec")

    def test_gallery_matches_source(self):
        for name, content in pages().items():
            self.assertEqual(read(PAGES / name), content, name)

    def test_local_markdown_links(self):
        docs = [*ROOT.glob("*.md"), *ATLAS.glob("*.md"), *(ROOT / "docs").rglob("*.md"),
                ROOT / "paper-plot" / "SKILL.md"]
        for doc in docs:
            text = re.sub(r"```.*?```", "", read(doc), flags=re.S)
            links = re.findall(r'\]\(([^)\n]+)\)|<img [^>]*src="([^"]+)"', text)
            for md, img in links:
                url = unquote(md or img)
                if url.startswith(("https://", "http://", "mailto:")):
                    continue
                path, _, fragment = url.partition("#")
                target = (doc.parent / path).resolve() if path else doc
                self.assertTrue(target.is_relative_to(ROOT) and target.exists(), (doc.name, url))
                if fragment and target.parent == PAGES:
                    self.assertIn(f'name="{fragment}"', read(target), (doc.name, url))


class PaperPlot(unittest.TestCase):
    def setUp(self):
        self.lib = Library()
        self.project = ROOT / "论文绘图示例"

    def test_valid_demo_inputs(self):
        for number, shape in [(6, (2, 8)), (7, (3, 6))]:
            job = load(self.project / f"图{number}.json")
            cfg, data, info, _ = plan(self.lib, job, self.project)
            self.assertEqual(data.shape, shape)
            self.assertTrue(info["demo"])
            self.assertTrue(cfg["title"].startswith("[DEMO]"))
            self.assertFalse(cfg["requires_review"])

    def test_print_width_and_content(self):
        from pypdf import PdfReader
        from Research_Plot_Atlas_v4.paper_size import scale_chart

        src = ROOT / "docs/examples/Fig07-python.pdf"
        old = src.read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            for mm, padding in ((88.9, 0), (182, 3)):
                result = Path(tmp) / f"width-{mm}.pdf"
                width, height = scale_chart(src, result, mm, padding)
                self.assertAlmostEqual(width, mm, places=3)
                page = PdfReader(result).pages[0]
                self.assertAlmostEqual(float(page.mediabox.width) * 25.4 / 72, mm, places=3)
                self.assertGreater(height, 0)
                self.assertIn("Precision", page.extract_text())
                with self.assertRaises(FileExistsError):
                    scale_chart(src, result, mm, padding)
        self.assertEqual(src.read_bytes(), old)

    def test_unsafe_demo_use_is_rejected(self):
        job = load(self.project / "图6.json")
        with self.assertRaises(ValueError):
            plan(self.lib, {**job, "demo": False}, self.project)
        with self.assertRaises(ValueError):
            plan(self.lib, {**job, "columns": ["模型甲", "模型甲"]}, self.project)
        with self.assertRaises(ValueError):
            self.lib.get("D12", case=7)

    def test_radar_requires_oriented_scores(self):
        job = load(self.project / "图7.json")
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "scores.csv"
            copy.write_text(read(self.project / job["source"]).replace("0.65", "65"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "0–1"):
                plan(self.lib, {**job, "source": copy.name}, Path(folder))

    def test_versioning_without_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder).resolve()
            first = allocate(project, "Fig01")
            (first / "marker").write_text("v1", encoding="utf-8")
            second = allocate(project, "Fig01")
            self.assertEqual((first.name, second.name), ("v001", "v002"))
            self.assertEqual(read(first / "marker"), "v1")
            with self.assertRaises(ValueError):
                allocate(project, "../../outside")

    def test_published_workbook_example(self):
        from openpyxl import Workbook

        spec = re.search(r"```json\n(.*?)\n```", read(ROOT / "docs/paper-plot.md"), re.S)
        job = json.loads(spec[1])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / job["source"]
            path.parent.mkdir()
            book = Workbook()
            sheet = book.create_sheet(job["sheet"])
            sheet.append(job["columns"] + ["备注", "公式"])
            t = np.linspace(0, 150, 151)
            expected = np.column_stack([t, np.sin(t / 8), np.sin(t / 8.2), np.cos(t / 9)])
            for row in expected:
                sheet.append(row.tolist() + ["synthetic", "=1+2"])
            book.save(path)
            book.close()
            values = plan(self.lib, job, folder)[1]
            np.testing.assert_allclose(values, expected, atol=1e-14)
            with self.assertRaisesRegex(ValueError, "公式"):
                read_table(path, job).take(["公式"])
            self.assertFalse((folder / "figures").exists())

    def test_mat_and_tsv_inputs(self):
        from scipy.io import savemat

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "values.mat"
            matrix = np.arange(24, dtype=float).reshape(8, 3)
            savemat(path, {"samples": matrix})
            data, names = read_table(path, {"mat_variable": "samples"}).take(["C3", "C1"])
            np.testing.assert_array_equal(data, matrix[:, [2, 0]])
            self.assertEqual([n["position"] for n in names], [3, 1])
            tsv = path.with_suffix(".tsv")
            tsv.write_text("时间\t响应\n0\t8\n1\t9\n", encoding="utf-8")
            values, _ = read_table(tsv, {}).take(["时间", "响应"])
            np.testing.assert_array_equal(values, [[0, 8], [1, 9]])

    def test_local_entry_is_opt_in(self):
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder) / "test skills"
            install(home, dry_run=True)
            self.assertFalse(home.exists())
            install(home)
            entry = home / "paper-plot" / "SKILL.md"
            original = entry.read_bytes()
            self.assertIn(ROOT.as_posix(), read(entry))
            with self.assertRaises(FileExistsError):
                install(home)
            self.assertEqual(original, entry.read_bytes())


if __name__ == "__main__":
    unittest.main()
