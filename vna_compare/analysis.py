"""Frequency alignment, signed differences and summaries. Columns follow S2P order."""

from dataclasses import dataclass

import numpy as np

PARAMS = ("S11", "S21", "S12", "S22")
ALIGN = ("公共频点", "插值到基准频率", "插值到测试频率")
METRICS = ("幅度差 (dB)", "相位差 (°)", "|ΔS|", "|ΔS| (dB)", "解缠相位差 (°)")
RAW = ("幅度 (dB)", "相位 (°)", "解缠相位 (°)", "实部", "虚部")
STATS = ("RMS", "Max Abs", "P95", "Mean", "Std", "P-P", "最差频率 (GHz)", "有效点")


@dataclass(frozen=True)
class Trace:
    f: np.ndarray
    s: np.ndarray
    z: np.ndarray

    def __post_init__(self):
        if not self.f.size or not np.all(np.isfinite(self.f)) or np.any(np.diff(self.f) <= 0):
            raise ValueError("频率必须有限、非空且严格递增（不支持重复频点或倒序分段）")
        if self.s.shape != (len(self.f), 4) or self.z.shape != (len(self.f), 2):
            raise ValueError("需要双端口 S 参数")
        if not np.isfinite(self.z).all():
            raise ValueError("参考阻抗无效")


@dataclass(frozen=True)
class Options:
    mode: int = 0
    tol: float = 0.01  # Hz
    start: float = 0
    stop: float = np.inf
    floor: float | None = None  # optional two-sided phase-only threshold
    reference_floor: float | None = None  # dB, per S parameter


def db(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 20 * np.log10(np.abs(x))


def phase(x):
    degrees = np.angle(x, deg=True)
    return np.where(np.isfinite(x) & (x != 0), np.where(degrees == -180, 180, degrees), np.nan)


def unwrap(y):
    """Do not join phase across a masked or missing point."""
    out = y.copy()
    edges = np.diff(np.r_[False, np.isfinite(y), False].astype(int))
    for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        out[a:b] = np.unwrap(y[a:b], period=360)
    return out


def raw(x, mode):
    if mode == 0:
        return db(x)
    if mode == 1:
        return phase(x)
    if mode == 2:
        return unwrap(phase(x))
    return x.real if mode == 3 else x.imag


def interpolate(trace, target):
    def sample(matrix):
        return np.column_stack([np.interp(target, trace.f, col) for col in matrix.T])

    return sample(trace.s), sample(trace.z)


def unique_matches(a, b, tol):
    """Require exactly one candidate in each direction. Never reuse a point."""

    def bounds(x, y):
        return y.searchsorted(x - tol), y.searchsorted(x + tol, side="right")

    lo, hi = bounds(a, b)
    left, right = bounds(b, a)
    one = np.flatnonzero(hi - lo == 1)
    j = lo[one]
    ok = right[j] - left[j] == 1
    return one[ok], j[ok], int((hi > lo).sum() - ok.sum())


@dataclass
class Difference:
    f: np.ndarray
    ref: np.ndarray
    test: np.ndarray
    mag: np.ndarray
    angle: np.ndarray
    vector: np.ndarray
    interpolated: np.ndarray
    offset: np.ndarray
    ambiguous: int
    nref: int
    ntest: int
    included: np.ndarray  # (points, 4), reference gate on the aligned comparison grid

    def count(self, p):
        return int(self.included[:, p].sum())

    def interpolation_count(self, p):
        return int((self.interpolated & self.included[:, p]).sum())

    def max_offset(self, p):
        return np.max(abs(self.offset[self.included[:, p]]), initial=0)

    def values(self, p, metric):
        if metric == 3:
            return db(self.vector[:, p])
        if metric == 4:
            return unwrap(self.angle[:, p])
        return (self.mag, self.angle, self.vector)[metric][:, p]

    def coverage(self, p):
        count = self.count(p)
        return (
            f"{PARAMS[p]} 比较 {count}/{len(self.f)} 点 · 基准过滤 {len(self.f) - count} 点 · "
            f"基准/测试 {self.nref}/{self.ntest} · 插值 {self.interpolation_count(p)} · "
            f"歧义 {self.ambiguous} · 实测配对最大频差 {self.max_offset(p):.4g} Hz"
        )


def compare(ref, test, opt=Options()):
    if opt.start > opt.stop or opt.tol < 0 or opt.mode not in range(3):
        raise ValueError("请检查频率范围和匹配容差")
    a, b = ref.f, test.f

    def inside(f):
        return (f >= opt.start) & (f <= opt.stop)

    ia, ib = np.flatnonzero(inside(a)), np.flatnonzero(inside(b))
    ambiguous = 0
    if opt.mode == 0:
        i, j, ambiguous = unique_matches(a[ia], b[ib], opt.tol)
        i, j = ia[i], ib[j]
        f, offset = a[i], b[j] - a[i]
        r, t, zr, zt = ref.s[i], test.s[j], ref.z[i], test.z[j]
        interp = np.zeros(len(f), dtype=bool)
    else:
        dest, source = (ref, test) if opt.mode == 1 else (test, ref)
        keep = inside(dest.f) & (dest.f >= source.f[0]) & (dest.f <= source.f[-1])
        f = dest.f[keep]
        interp = ~np.isin(f, source.f)
        offset = np.zeros(len(f))
        s, z = interpolate(source, f)
        r, t, zr, zt = dest.s[keep], s, dest.z[keep], z
        if opt.mode == 2:
            r, t, zr, zt = t, r, zt, zr
    if not np.allclose(zr, zt, atol=1e-6, rtol=1e-9):
        raise ValueError("参考阻抗不一致，请先统一阻抗")
    with np.errstate(invalid="ignore", over="ignore"):
        ref_db, test_db = db(r), db(t)
        included = np.ones(r.shape, dtype=bool)
        if opt.reference_floor is not None:
            if not np.isfinite(opt.reference_floor):
                raise ValueError("基准幅度门限必须是有限值")
            # Use the aligned reference only. Do not discard large drops in the test trace.
            included = np.isfinite(ref_db) & (ref_db >= opt.reference_floor)
        valid = included & np.isfinite(r) & np.isfinite(t)
        nonzero = valid & (r != 0) & (t != 0)
        mag = np.where(nonzero, test_db - ref_db, np.nan)
        mask = nonzero
        if opt.floor is not None:
            mask = mask & (ref_db >= opt.floor) & (test_db >= opt.floor)
        angle = np.where(mask, phase(t * r.conj()), np.nan)
        vector = np.where(valid, abs(t - r), np.nan)
    return Difference(
        f, r, t, mag, angle, vector, interp, offset, ambiguous, len(ia), len(ib), included
    )


def summarize(f, values, circular=False):
    """RMS, peak and percentile are distances from zero, not from the mean."""
    valid = np.isfinite(values)
    x = values[valid]
    if not x.size:
        return (np.nan,) * 7 + (0,)
    if circular:
        z = np.exp(1j * np.deg2rad(x)).mean()
        mean = float(phase(z)) if abs(z) > 1e-14 else np.nan
        std = np.rad2deg(np.sqrt(-2 * np.log(min(1, abs(z))))) if abs(z) > 1e-14 else np.nan
        # The shortest arc containing the points excludes the largest gap.
        angles = np.sort(x)
        span = 360 - np.max(np.diff(angles, append=angles[0] + 360))
    else:
        mean, std, span = x.mean(), x.std(), np.ptp(x)
    peak = np.argmax(abs(x))
    return (
        np.sqrt(np.mean(x * x)),
        abs(x[peak]),
        np.percentile(abs(x), 95),
        mean,
        std,
        span,
        f[valid][peak] / 1e9,
        x.size,
    )


def statistics(diff):
    return [[summarize(diff.f, diff.values(p, m), m == 1) for m in range(3)] for p in range(4)]
