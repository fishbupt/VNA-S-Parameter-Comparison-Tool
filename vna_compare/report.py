"""Streaming exports using exactly the computed arrays and GUI summaries."""

import csv
import math
import re
from pathlib import Path

from .analysis import ALIGN, METRICS, PARAMS, STATS

SOURCE = [
    "校准状态",
    "测试项目",
    "基准",
    "测试",
    "参数",
    "对齐",
    "容差 Hz",
    "起始 Hz",
    "终止 Hz",
    "相位门限 dB",
    "基准已确认",
    "排除频率 Hz",
    "排除容差 Hz",
    "排除比较点数",
]


def records(rows, opt, detail, confirmed=frozenset()):
    if detail:
        yield (
            SOURCE
            + ["频率 Hz", "插值点", "测试-基准频差 Hz", "基准 Re", "基准 Im", "测试 Re", "测试 Im"]
            + list(METRICS[:3])
        )
    else:
        yield (
            SOURCE
            + ["基准点", "测试点", "比较点", "插值点", "歧义点", "最大配对频差 Hz"]
            + [f"{m} {s}" for m in METRICS[:3] for s in STATS]
        )
    for row in rows:
        d = row.diff
        for p, param in enumerate(PARAMS):
            prefix = [
                row.state,
                row.group,
                row.base,
                row.name,
                param,
                ALIGN[opt.mode],
                opt.tol,
                opt.start,
                opt.stop,
                opt.floor,
                "是" if (row.state, row.group) in confirmed else "否",
                ", ".join(map(str, d.exclusions.hz)),
                d.exclusions.tolerance if d.exclusions.hz else None,
                d.removed,
            ]
            if detail:
                for i, f in enumerate(d.f):
                    r, t = d.ref[i, p], d.test[i, p]
                    yield prefix + [
                        f,
                        int(d.interpolated[i]),
                        None if d.interpolated[i] else d.offset[i],
                        r.real,
                        r.imag,
                        t.real,
                        t.imag,
                        d.mag[i, p],
                        d.angle[i, p],
                        d.vector[i, p],
                    ]
            else:
                yield (
                    prefix
                    + [
                        d.nref,
                        d.ntest,
                        len(d.f),
                        int(d.interpolated.sum()),
                        d.ambiguous,
                        max(abs(d.offset), default=0),
                    ]
                    + [x for metric in row.stats[p] for x in metric]
                )


def clean(value):
    if (
        isinstance(value, str)
        and value.lstrip().startswith(("=", "+", "-", "@"))
        and not re.fullmatch(r"[+-]?[0-9.]+(?:dBm?|GHz|MHz|kHz|Hz)?", value, re.IGNORECASE)
    ):
        return "'" + value
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save(path, rows, opt, detail=False, confirmed=frozenset()):
    path = Path(path)
    lines = ([clean(v) for v in line] for line in records(rows, opt, detail, confirmed))
    if path.suffix.lower() == ".xlsx":
        from openpyxl import Workbook

        book = Workbook(write_only=True)
        header = next(lines)
        for i, line in enumerate(lines):
            if i % 1000000 == 0:
                sheet = book.create_sheet()
                sheet.freeze_panes = "F2"
                sheet.append(header)
            sheet.append(line)
        book.save(path)
    else:
        with path.open("w", encoding="utf-8-sig", newline="") as fp:
            csv.writer(fp).writerows(lines)
