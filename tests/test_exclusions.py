import csv

import numpy as np
import pytest

from vna_compare.analysis import Options, Trace, compare, statistics
from vna_compare.data import AFTER, BEFORE, evaluate
from vna_compare.exclusions import Exclusions
from vna_compare.report import save


def sample(f, values):
    return Trace(
        np.array(f, dtype=float),
        np.tile(np.asarray(values, complex)[:, None], (1, 4)),
        np.full((len(f), 2), 50.0),
    )


def test_input_units_tolerance_and_round_trip():
    rule = Exclusions.parse("1 GHz，1000 MHz； 2.45\n 10kHz、 10 Hz  1e6Hz")
    assert rule.hz == (10, 10000, 1e6, 1e9, 2.45e9)
    assert Exclusions.parse(rule.text()) == rule
    np.testing.assert_array_equal(
        rule.mask(np.array([9.98, 9.995, 10, 10.005, 10.02])), [0, 1, 1, 1, 0]
    )
    assert not Exclusions.parse("").hz
    for value in ["1GHz 3x", "NaN", "-1GHz", "3.4.5", "1e999 Hz"]:
        with pytest.raises(ValueError):
            Exclusions.parse(value)


def test_drop_either_native_sample_and_break_phase():
    ref = sample([1, 2, 3], [1, 1, 1])
    test = sample([1, 2.01, 3], np.array([1, 100, 2]) * np.exp(1j * np.deg2rad([179, 180, -179])))
    d = compare(ref, test, Options(tol=0.02), Exclusions((2.01,), 0))
    np.testing.assert_equal(d.f, [1, 3])
    np.testing.assert_allclose(d.values(1, 4), [179, -179])
    assert d.removed == 1 and d.breaks.tolist() == [1]
    for p in statistics(d):
        assert p[0][1] == pytest.approx(6.0206, abs=0.0001)
        assert p[0][6] == 3e-9
        assert all(m[-1] == 2 for m in p)
    assert abs(test.s[1, 0]) == 100


@pytest.mark.parametrize("mode", [1, 2])
def test_rejected_samples_are_not_interpolation_anchors(mode):
    source = sample([0, 1, 2, 3, 4], [30, 1, 100, 3, 4])
    dest = sample([0, 0.5, 1, 1.5, 2, 2.5, 3], [1] * 7)
    ref, test = (dest, source) if mode == 1 else (source, dest)
    d = compare(ref, test, Options(mode=mode), Exclusions((0, 2)))
    np.testing.assert_equal(d.f, [1, 1.5, 2.5, 3])
    np.testing.assert_allclose((d.test if mode == 1 else d.ref)[:, 0], d.f)
    assert d.removed == 3
    assert d.interpolated.sum() == 2


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_all_removed(mode):
    x = sample([1, 2], [1, 2])
    d = compare(x, x, Options(mode=mode), Exclusions((1, 2)))
    assert d.removed == 2 and not len(d.f)
    assert statistics(d)[0][0][-1] == 0


def test_group_scope_and_exports(tmp_path):
    x = sample([1, 2, 3], [1, 1, 1])
    y = sample([1, 2, 3], [1, 10, 1])
    data = {
        (state, group): {"ref": x, "test": y}
        for state in [AFTER, BEFORE]
        for group in ["IFBW", "power"]
    }
    opt = Options()
    rows, errors = evaluate(data, dict.fromkeys(data, "ref"), opt, {"IFBW": Exclusions((2,))})
    assert not errors
    for row in rows:
        assert row.stats[1][0][1] == (0 if row.group == "IFBW" else 20)
    for detail in (False, True):
        filename = tmp_path / "filtered.csv"
        save(filename, rows, opt, detail)
        with filename.open(encoding="utf-8-sig") as file:
            out = list(csv.DictReader(file))
        filtered = [x for x in out if x["测试项目"] == "IFBW"]
        assert all(x["排除比较点数"] == "1" and x["排除频率 Hz"] == "2.0" for x in filtered)
        if detail:
            assert len(out) == 40 and all(float(x["频率 Hz"]) != 2 for x in filtered)
        else:
            assert all(x["比较点"] == "2" for x in filtered)
