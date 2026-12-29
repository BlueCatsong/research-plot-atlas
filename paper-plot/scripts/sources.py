"""Read-only numeric selection. Cell contents and column names are data, never code."""

from __future__ import annotations

import csv
import hashlib
import math
import numbers
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Formula:
    """No evaluation and no silent use of potentially stale caches."""


def number(value):
    if isinstance(value, Formula):
        raise ValueError("含公式，请先在表格软件中核对并另存计算后的纯数值副本")
    if value is None:
        return np.nan
    if isinstance(value, str):
        value = value.strip()
        if value.lower() in {"", "na", "n/a", "nan"}:
            return np.nan
    elif not isinstance(value, (numbers.Real, bool, np.bool_)):
        raise ValueError("不是实数，日期等需要明确转换规则")
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("含非数值内容，请核实表头、单位行、小数点或缺失值编码") from None
    if math.isinf(v):
        raise ValueError("有无穷值")
    if math.isfinite(v) and abs(v) >= 2**53 and isinstance(value, (int, np.integer, str)):
        if not isinstance(value, str) or value.lstrip("+-").isdigit():
            raise ValueError("整数超出双精度的连续精确范围，请明确原点和转换方法")
    return v


@dataclass
class Table:
    names: list
    values: np.ndarray
    info: dict
    first: int

    def describe(self):
        columns = []
        for k, name in enumerate(self.names):
            stat = {"position": k + 1, "name": name, "numeric": 0, "missing": 0, "formula": 0, "other": 0}
            for x in self.values[:, k]:
                if isinstance(x, Formula):
                    stat["formula"] += 1
                else:
                    try:
                        stat["missing" if np.isnan(number(x)) else "numeric"] += 1
                    except ValueError:
                        stat["other"] += 1
            columns.append(stat)
        return {**self.info, "rows": len(self.values), "columns": columns}

    def take(self, columns):
        require(isinstance(columns, list) and columns, "columns 需要按绘图顺序给出列名或从 1 开始的列号")
        pos = []
        for col in columns:
            if type(col) is int:
                require(1 <= col <= len(self.names), f"列号 {col} 超出范围")
                idx = col - 1
            else:
                require(isinstance(col, str) and col.strip(), "列名应为非空字符串或使用列号")
                hits = [i for i, h in enumerate(self.names) if h == col]
                require(hits, f"找不到列 {col!r}，请用 inspect 核对")
                require(len(hits) == 1, f"同名列 {col!r} 不唯一，请用从 1 开始的列号区分")
                idx = hits[0]
            require(idx not in pos, f"同一列选择了两次 {col!r}")
            pos.append(idx)
        data = np.empty((len(self.values), len(pos)), dtype=np.float64)
        for j, k in enumerate(pos):
            for i, v in enumerate(self.values[:, k]):
                try:
                    data[i, j] = number(v)
                except ValueError as exc:
                    raise ValueError(f"第 {self.first+i} 行第 {k+1} 列 {self.names[k]!r} {exc}") from exc
        return data, [{"position": k + 1, "name": self.names[k]} for k in pos]


def records(rows, header, info):
    require(type(header) is int and header > 0, "header_row 需为从 1 开始的表头行号")
    for _ in range(header - 1):
        next(rows, None)
    top = next(rows, None)
    require(top is not None and len(top), "找不到表头，请指定 header_row")
    require(not any(isinstance(h, Formula) for h in top), "表头有公式，请先提供纯数值及文字表头副本")
    names = [str(x).strip() if x is not None else "" for x in top]
    require(any(names), "空表头，请指定正确的 header_row")
    data = []
    for line, row in enumerate(rows, header + 1):
        if len(row) > len(names) and any(x not in (None, "") for x in row[len(names) :]):
            raise ValueError(f"第 {line} 行的字段数超过表头，请核对分隔符或表头行号")
        data.append(list(row[: len(names)]) + [None] * max(0, len(names) - len(row)))
    # Ignore empty formatting beyond the table, preserve gaps inside the table.
    while data and all(x in (None, "") for x in data[-1]):
        data.pop()
    require(data, "表头之后没有数据行")
    return Table(names, np.asarray(data, dtype=object), {**info, "header_row": header}, header + 1)


def spreadsheet(path, sheet, header, listing):
    import openpyxl

    book = openpyxl.load_workbook(path, read_only=True, data_only=False, keep_links=False)
    try:
        choices = [page.title for page in book.worksheets]
        if sheet is None and len(choices) != 1:
            if listing:
                return {"sheets": choices, "action": "请指定 --sheet 工作表名"}
            raise ValueError(f"请指定工作表 sheet，可选 {choices}")
        if sheet is None:
            sheet = choices[0]
        require(sheet in choices, f"工作表 {sheet!r} 不存在，可选 {choices}")
        ws = book[sheet]
        # Some producers save a wrong dimension or format a full blank column.
        ws.reset_dimensions()

        def rows():
            for row in ws.iter_rows():
                yield [Formula() if c.data_type == "f" else c.value for c in row]

        return records(rows(), header, {"sheet": sheet, "sheets": choices})
    finally:
        book.close()


def matfile(path, variable, listing):
    from scipy.io import loadmat, whosmat

    numeric = {"double", "single", "logical"} | {
        prefix + str(n) for prefix in ("int", "uint") for n in (8, 16, 32, 64)
    }
    h5 = None
    try:
        try:
            meta = whosmat(path, appendmat=False)
        except (NotImplementedError, ValueError):
            import h5py

            require(h5py.is_hdf5(path), "无法读取 MAT 文件，需数值矩阵或等长向量")
            h5 = h5py.File(path, "r")
            meta = []
            for name in h5.keys():
                if name.startswith("#") or not isinstance(h5.get(name, getlink=True), h5py.HardLink):
                    continue
                ds = h5[name]
                if not isinstance(ds, h5py.Dataset) or ds.is_virtual or ds.external:
                    continue
                kind = ds.attrs.get("MATLAB_class", b"").decode("ascii", "replace")
                meta.append((name, tuple(reversed(ds.shape)), kind))
        info = {"variables": [{"name": n, "shape": list(s), "type": t} for n, s, t in meta]}
        valid = {n: s for n, s, t in meta if t in numeric and len(s) in (1, 2) and min(s) > 0}
        if variable is not None:
            names = [variable] if isinstance(variable, str) else variable
            require(
                isinstance(names, list) and names and all(isinstance(n, str) and n in valid for n in names),
                f"mat_variable 需指定数值矩阵或等长向量，可选 {list(valid)}",
            )
        else:
            names = list(valid)
        if not names or (
            len(names) > 1
            and (any(min(valid[n]) > 1 for n in names) or len({math.prod(valid[n]) for n in names}) > 1)
        ):
            if listing and variable is None:
                return {**info, "action": "请用 --mat-variable 指定矩阵或多个等长向量"}
            raise ValueError("MAT 含不同尺寸的变量或缺少可用实数数组，请指定 mat_variable")
        require(len(set(names)) == len(names), "MAT 变量重复")
        if h5 is None:
            raw = loadmat(path, variable_names=names, appendmat=False)
        else:
            raw = {n: np.asarray(h5[n]).T for n in names}
        arrays = [np.asarray(raw[n]) for n in names]
        require(
            all(v.dtype.kind in "buif" for v in arrays),
            "仅接受实数数值数组，复数或嵌套结构需先明确提取规则",
        )
        if len(names) == 1 and min(arrays[0].shape) > 1:
            data = arrays[0]
            headers = [f"C{j+1}" for j in range(data.shape[1])]
        else:
            data = np.column_stack([a.ravel() for a in arrays])
            headers = names
        return Table(headers, data, {**info, "mat_variable": names}, 1)
    finally:
        if h5 is not None:
            h5.close()


def read_table(path, spec, listing=False):
    path = Path(path)
    require(path.is_file(), f"缺少输入文件 {path}")
    ext = path.suffix.lower()
    header = spec.get("header_row", 1)
    sep = spec.get("delimiter")
    if ext != ".mat":
        require("mat_variable" not in spec, "非 MAT 输入不能指定 mat_variable")
    if ext not in {".xlsx", ".xlsm"}:
        require("sheet" not in spec, "非 Excel 输入不能指定 sheet")
    if ext in {".csv", ".tsv", ".txt"}:
        if sep is None:
            sep = "\t" if ext == ".tsv" else ","
        require(sep in {",", "\t", ";", "|"}, "仅支持逗号、分号、竖线或制表符作为分隔符")
        enc = spec.get("encoding", "utf-8-sig")
        require(enc in {"utf-8", "utf-8-sig", "utf-16", "gbk", "gb18030"}, "请指定支持的文本编码")
        with path.open("r", encoding=enc, newline="") as stream:
            return records(
                csv.reader(stream, delimiter=sep, strict=True), header, {"encoding": enc, "delimiter": sep}
            )
    require("encoding" not in spec and "delimiter" not in spec, "非文本输入无需设置编码或分隔符")
    if ext in {".xlsx", ".xlsm"}:
        return spreadsheet(path, spec.get("sheet"), header, listing)
    if ext == ".mat":
        require("header_row" not in spec, "MAT 无需指定 header_row")
        return matfile(path, spec.get("mat_variable"), listing)
    raise ValueError("可读取 .csv / .tsv / .txt / .xlsx / .xlsm / .mat。其他格式需先在副本中转换。")
