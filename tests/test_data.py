import csv

import numpy as np
import pytest
from openpyxl import load_workbook

from vna_compare.analysis import Options
from vna_compare.data import (
    AFTER,
    BEFORE,
    calibration_default,
    evaluate,
    load,
    ordering,
    read_s2p,
    suggest,
)
from vna_compare.demo import generate
from vna_compare.report import save


@pytest.mark.parametrize(
    "fmt,text",
    [
        ("MA", "1 0 2 90 3 180 4 -90"),
        ("RI", "1 0 0 2 -3 0 0 -4"),
        ("DB", "0 0 6.020599913 90 9.542425094 180 12.041199827 -90"),
    ],
)
def test_asymmetric_ports(tmp_path, fmt, text):
    f = tmp_path / "不同方向.s2p"
    f.write_text(f"# GHz S {fmt} R 50\n1 {text}\n", encoding="utf-8")
    t = read_s2p(f)
    assert t.f[0] == 1e9
    np.testing.assert_allclose(t.s[0], [1, 2j, -3, -4j], atol=1e-8)


def test_demo_and_exports(tmp_path):
    generate(tmp_path, points=21)
    with pytest.raises(ValueError):
        generate(tmp_path)
    (tmp_path / AFTER / "IFBW" / "bad.s2p").write_text("broken")
    data, errors = load(tmp_path)
    assert len(errors) == 1 and "bad.s2p" in errors[0]
    assert len(data) == 23 and sum(map(len, data.values())) == 124
    assert "0" in data[BEFORE, "IF Gain"] and "0" not in data[AFTER, "IF Gain"]
    assert (BEFORE, "扫频点数（插值）") not in data
    assert sorted(["10M", "1M", "10k", "1k"], key=ordering) == ["1k", "10k", "1M", "10M"]
    assert sorted(["-5dBm", "0dBm", "-15dBm"], key=ordering) == ["-15dBm", "-5dBm", "0dBm"]
    bases = {key: suggest(key[1], files) for key, files in data.items()}
    opt = Options()
    rows, errors = evaluate(data, bases, opt)
    assert len(rows) == 101 and not errors
    r = next(r for r in rows if r.state == AFTER and r.group == "IFBW" and r.name == "5M")
    assert r.base == "100k"
    wave = 3 * (1 + 0.5 * np.sin(30 * r.diff.f / 67e9))
    np.testing.assert_allclose(r.diff.mag[:, 1], 0.01 * wave, atol=1e-9)
    np.testing.assert_allclose(r.diff.angle[:, 1], 0.2 * wave, atol=1e-9)
    path = tmp_path / "stats.csv"
    save(path, [r], opt)
    with path.open(encoding="utf-8-sig") as fp:
        output = list(csv.DictReader(fp))
    assert len(output) == 4 and output[1]["参数"] == "S21"
    assert float(output[1]["幅度差 (dB) RMS"]) == r.stats[1][0][0]
    path = tmp_path / "values.xlsx"
    save(path, [r], opt, detail=True)
    book = load_workbook(path, read_only=True)
    output = list(book.active.values)
    assert len(output) == 4 * 21 + 1
    assert output[22][-2] == pytest.approx(r.diff.angle[0, 1])
    book.close()


def test_calibration_defaults():
    expected = {
        "power": "-5dBm",
        "Source Attenuator": "0dB",
        "Receiver Attenuator": "0dB",
        "IFBW": "100k",
        "IF BW Shape": "Standard",
        "IF Attenuator": "30dB",
        "IF Filter": "Wide",
        "IF Gain": "Auto",
        "ADC Filter": "Auto",
        "扫频点数（插值）": "1001",
        "Sweep Time": "Auto",
        "步进扫模拟扫切换": "Auto",
    }
    for group, name in expected.items():
        assert calibration_default(group, ["other", name]) == name
    assert calibration_default("IFBW", ["1M"]) is None
    assert calibration_default("IFBW", ["100 kHz"]) == "100 kHz"
    assert calibration_default("IF Attenuator", ["30 dB"]) == "30 dB"


def test_reference_gate_export_and_global_stats(tmp_path):
    from vna_compare.analysis import Trace
    from vna_compare.data import worst

    f = np.array([1e9, 2e9])
    z = np.full((2, 2), 50.0)
    ref = Trace(f, np.array([[0.001, 1, 1, 0], [1, 1, 1, 0]], complex), z)
    a = Trace(f, np.ones((2, 4), complex), z)
    b = Trace(f, np.array([[0.001, 1, 1, 1], [0.1, 1, 1, 1]], complex), z)
    key = AFTER, "IFBW"
    opt = Options(reference_floor=-40)
    rows, errors = evaluate({key: {"ref": ref, "a": a, "b": b}}, {key: "ref"}, opt)
    assert not errors
    assert worst(rows, 0, 0, 1).name == "b"
    assert worst(rows, 3, 0, 1) is None
    save(tmp_path / "summary.csv", rows, opt)
    with (tmp_path / "summary.csv").open(encoding="utf-8-sig") as fp:
        table = list(csv.DictReader(fp))
    assert [r["比较点"] for r in table[:4]] == ["1", "2", "2", "0"]
    assert table[0]["基准过滤点数"] == "1" and table[3]["幅度差 (dB) RMS"] == ""
    save(tmp_path / "detail.xlsx", rows, opt, detail=True)
    book = load_workbook(tmp_path / "detail.xlsx", read_only=True)
    values = book.active.values
    headers = next(values)
    output = [dict(zip(headers, v)) for v in values]
    assert len(output) == 10
    assert all(r["基准幅度门限 dB"] == -40 for r in output)
    assert all(r["频率 Hz"] == 2e9 for r in output if r["参数"] == "S11")
    assert not any(r["参数"] == "S22" for r in output)
    book.close()
