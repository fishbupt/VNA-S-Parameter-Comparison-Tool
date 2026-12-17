import numpy as np
import pytest

from vna_compare.analysis import Options, Trace, compare, statistics, summarize, unwrap


def trace(f, values=1.0, z=50):
    f = np.asarray(f, dtype=float)
    s = np.broadcast_to(np.asarray(values, dtype=complex), f.shape)
    return Trace(f, np.tile(s[:, None], (1, 4)), np.full((len(f), 2), complex(z)))


def test_phase_crossing_and_db():
    r = trace([1, 2, 3], np.exp(1j * np.deg2rad([179, -178, 0])))
    t = trace([1, 2, 3], [2, 0.5, 1] * np.exp(1j * np.deg2rad([-179, 179, 180])))
    d = compare(r, t)
    np.testing.assert_allclose(d.mag[:, 1], [6.020599913, -6.020599913, 0], atol=1e-8)
    np.testing.assert_allclose(d.angle[:, 0], [2, -3, 180])
    np.testing.assert_allclose(d.vector, abs(t.s - r.s))
    assert statistics(d)[0][1][6] == 3e-9


def test_phase_mask_does_not_change_vector_or_mag():
    r = trace([1, 2, 3, 4], [0.1, 0.0001, 0.1, 0])
    t = trace([1, 2, 3, 4], [0.1, 0.1, 0.0001, 0.2])
    d = compare(r, t, Options(floor=-60))
    assert [s[-1] for s in statistics(d)[0]] == [3, 1, 4]
    assert np.isnan(d.angle[3, 0])
    assert d.vector[3, 0] == 0.2
    assert np.isneginf(d.values(1, 3)[0])
    np.testing.assert_allclose(
        unwrap(np.array([179.0, -179.0, np.nan, -179.0, 179.0])), [179, 181, np.nan, -179, -181]
    )


def test_statistics():
    s = summarize(np.array([1e9, 2e9, 3e9]), np.array([-3.0, np.nan, 1.0]))
    np.testing.assert_allclose(s, [np.sqrt(5), 3, 2.9, -1, 2, 4, 1, 2])
    s = summarize(np.arange(2), np.array([179.0, -179.0]), True)
    assert abs(s[3]) == pytest.approx(180)
    assert s[4] == pytest.approx(1, abs=0.001)
    assert s[5] == pytest.approx(2)
    assert np.isnan(summarize(np.arange(2), np.array([0.0, 180.0]), True)[3])


@pytest.mark.parametrize("n,expected", [(101, 101), (1001, 201), (10000, 2), (20000, 2)])
def test_common_points(n, expected):
    ref = trace(np.linspace(1e7, 67e9, 201))
    test = trace(np.linspace(1e7, 67e9, n))
    assert len(compare(ref, test).f) == expected


def test_matching_ambiguous_and_offset():
    d = compare(trace([1, 2, 2.1, 3, 4]), trace([1.01, 2.05, 3, 4, 4.01]), Options(tol=0.06))
    np.testing.assert_allclose(d.f, [1, 3])
    np.testing.assert_allclose(d.offset, [0.01, 0])
    assert d.ambiguous == 3
    d = compare(trace([1]), trace([2]))
    assert statistics(d)[1][0][-1] == 0


def test_interp_direction_no_extrapolation():
    a = trace([0, 1, 2, 3, 4], [0, 1, 2, 3, 4])
    b = trace([1, 3], [1j, 3j])
    d = compare(a, b, Options(mode=1))
    np.testing.assert_equal(d.f, [1, 2, 3])
    np.testing.assert_equal(d.interpolated, [False, True, False])
    np.testing.assert_allclose(d.angle, 90)
    d = compare(b, a, Options(mode=2, start=2, stop=3))
    np.testing.assert_equal(d.f, [2, 3])
    np.testing.assert_allclose(d.angle, -90)
    np.testing.assert_allclose(d.ref[:, 0], [2j, 3j])


def test_input_guard():
    with pytest.raises(ValueError, match="阻抗"):
        compare(trace([1]), trace([1], z=75))
    with pytest.raises(ValueError, match="递增"):
        trace([1, 1])


def test_reference_threshold_is_per_parameter_and_inclusive():
    ref = trace([1, 2, 3], [0.001, 0.01, 0.1])
    ref.s[:, 1] = 1
    test = trace([1, 2, 3], [1, 0.0001, 0.1j])
    d = compare(ref, test, Options(reference_floor=-40))
    np.testing.assert_array_equal(d.included[:, 0], [False, True, True])
    assert d.count(1) == 3
    for metric in range(5):
        assert np.isnan(d.values(0, metric)[0])
    # The test falls to -80 dB, but the reference is exactly -40 dB.
    assert d.mag[1, 0] == pytest.approx(-40)
    assert d.angle[1, 0] == 0
    assert d.vector[1, 0] == pytest.approx(0.0099)
    stats = statistics(d)
    assert [m[-1] for m in stats[0]] == [2, 2, 2]
    assert stats[0][0][1] == pytest.approx(40)
    assert stats[0][0][6] == 2e-9
    assert stats[0][1][1] == pytest.approx(90)
    assert stats[1][0][1] == pytest.approx(80)
    d = compare(ref, test, Options(reference_floor=-40, floor=-60))
    assert [m[-1] for m in statistics(d)[0]] == [2, 1, 2]


def test_gate_uses_aligned_reference_and_preserves_gaps():
    ref = trace([1, 3], [1, -1])
    test = trace([1, 2, 3], np.exp(1j * np.deg2rad([179, 0, 1])))
    d = compare(ref, test, Options(mode=2, reference_floor=-40))
    assert d.count(0) == 2 and d.interpolation_count(0) == 0
    np.testing.assert_allclose(d.values(0, 4), [179, np.nan, -179])
    other = compare(test, ref, Options(mode=1, reference_floor=-40))
    assert other.count(0) == 3 and other.interpolation_count(0) == 1
    assert other.vector[1, 0] == pytest.approx(1)
    assert np.isnan(other.angle[1, 0])


def test_all_below_gate_is_empty_not_zero():
    low = trace([1, 2], [0, 1e-5])
    d = compare(low, trace([1, 2]), Options(reference_floor=-40))
    assert d.count(0) == 0
    for metric in statistics(d)[0]:
        assert np.isnan(metric[0]) and metric[-1] == 0
    assert compare(low, trace([1, 2])).count(0) == 2
