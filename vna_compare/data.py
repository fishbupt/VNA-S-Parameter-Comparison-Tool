"""Directory discovery, calibration groups and batch evaluation."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .analysis import Difference, Trace, compare, statistics
from .exclusions import Exclusions

BEFORE, AFTER, BOTH = "校准前", "校准后", "校准前后对比"
DEFAULTS = {
    "adc filter": "Auto",
    "if attenuator": "30dB",
    "if filter": "Wide",
    "if bw shape": "Standard",
    "if gain": "Auto",
    "ifbw": "100k",
    "receiver attenuator": "0dB",
    "source attenuator": "0dB",
    "sweep time": "Auto",
    "power": "-5dBm",
    "扫频点数（插值）": "1001",
    "步进扫模拟扫切换": "Auto",
}


def number(name):
    m = re.fullmatch(r"x?([+-]?\d+(?:\.\d+)?)\s*([kmg]?)(?:hz|dbm?)?", name.lower())
    if m:
        return float(m[1]) * {"": 1, "k": 1e3, "m": 1e6, "g": 1e9}[m[2]]


def ordering(name):
    n = number(name)
    return (n is None, n or 0, name.lower())


def read_s2p(path):
    from skrf import Network

    net = Network()
    net.read_touchstone(str(path))
    # Explicitly select [output, input]. Touchstone file order differs from C flatten.
    return Trace(net.f.copy(), net.s[:, [0, 1, 0, 1], [0, 0, 1, 1]].copy(), net.z0.copy())


def load(root):
    root = Path(root)
    data, errors = {}, []
    for state in (AFTER, BEFORE):
        folder = root / state
        if not folder.is_dir():
            continue
        for sub in sorted(folder.iterdir()):
            if not sub.is_dir():
                continue
            records = {}
            for file in sorted(sub.iterdir(), key=lambda p: ordering(p.stem)):
                if file.suffix.lower() != ".s2p":
                    continue
                try:
                    if file.stem in records:
                        raise ValueError("配置名称重复")
                    records[file.stem] = read_s2p(file)
                except Exception as exc:  # noqa: BLE001 - isolate malformed Touchstone files
                    errors.append(f"{file.relative_to(root)} · {exc}")
            if records:
                data[state, sub.name] = records
    if not data:
        raise ValueError(
            "未找到有效 S2P。请选择包含 校准后 或 校准前 的根目录。\n" + "\n".join(errors[:4])
        )
    return data, errors


def calibration_default(group, names):
    """Return an existing calibration file name, never an arbitrary substitute."""
    aliases = {
        "发射功率": "power",
        "步进扫／模拟扫切换": "步进扫模拟扫切换",
        "步进扫/模拟扫切换": "步进扫模拟扫切换",
    }
    key = aliases.get(group, group).casefold()
    preferred = DEFAULTS.get(key)
    if preferred is None:
        return None
    exact = next((n for n in names if n.casefold() == preferred.casefold()), None)
    if exact:
        return exact
    # Accept alternate unit spacing, e.g. "30 dB" and "100 kHz".
    aliases = {preferred.casefold()}
    if key == "ifbw":
        aliases.update(("100khz", "100000hz"))
    if key == "sweep time":
        aliases.add("auto时间")
    return next((n for n in names if "".join(n.split()).casefold() in aliases), None)


def suggest(group, names):
    return calibration_default(group, names) or next(iter(names))


def states(mode):
    return (BEFORE, AFTER) if mode == BOTH else (mode,)


@dataclass
class Row:
    state: str
    group: str
    base: str
    name: str
    diff: Difference
    stats: list


def evaluate(data, bases, opt, exclusions=None):
    rows, errors = [], []
    for (state, group), records in data.items():
        base = bases[state, group]
        rule = (exclusions or {}).get(group, Exclusions())
        for name, test in records.items():
            if name == base:
                continue
            try:
                d = compare(records[base], test, opt, rule)
                if not len(d.f):
                    errors.append(
                        f"{state}/{group}/{name} · 无可比较频点（排除 {d.removed}，歧义 {d.ambiguous}）"
                    )
                rows.append(Row(state, group, base, name, d, statistics(d)))
            except ValueError as exc:
                errors.append(f"{state}/{group}/{name} · {exc}")
    return rows, errors


def worst(rows, p, m, index):
    usable = [r for r in rows if np.isfinite(r.stats[p][m][index])]
    return max(usable, key=lambda r: abs(r.stats[p][m][index]), default=None)
