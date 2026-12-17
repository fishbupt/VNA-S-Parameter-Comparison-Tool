"""Linked plots with one marker on the actual sample grid."""

import numpy as np
from matplotlib import font_manager, rcParams
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QInputDialog, QMenu, QMessageBox, QVBoxLayout, QWidget

from .analysis import METRICS, PARAMS, RAW, raw
from .data import BEFORE

COLORS = (
    "#2563EB",
    "#D97706",
    "#059669",
    "#9333EA",
    "#DC3650",
    "#0891B2",
    "#8C564B",
    "#64748B",
    "#C026D3",
    "#4D7C0F",
    "#BE123C",
)


def fonts():
    for family in [
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "SimHei",
        "Arial Unicode MS",
    ]:
        if any(entry.name == family for entry in font_manager.fontManager.ttflist):
            rcParams["font.sans-serif"] = [family, "DejaVu Sans"]
            break
    rcParams.update(
        {
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#CBD5E1",
            "xtick.color": "#52647B",
            "ytick.color": "#52647B",
            "text.color": "#24344A",
            "axes.labelcolor": "#52647B",
            "axes.titlecolor": "#24344A",
        }
    )


def numeric_families():
    """Use families that both Qt and Matplotlib can render."""
    from PyQt6.QtGui import QFontDatabase

    available = {entry.name for entry in font_manager.fontManager.ttflist}
    available.intersection_update(QFontDatabase.families())
    preferred = [
        "Consolas",
        "Cascadia Mono",
        "DejaVu Sans Mono",
        "Liberation Mono",
        "Courier New",
        "Menlo",
        "Noto Sans Mono",
        "Segoe UI",
        "Arial",
        "DejaVu Sans",
    ]
    return [name for name in preferred if name in available] or ["DejaVu Sans Mono"]


def number_ticks(ax, family):
    for axis in (ax.xaxis, ax.yaxis):
        for text in [*axis.get_ticklabels(), axis.get_offset_text()]:
            text.set_fontfamily([family, "sans-serif"])


class Plots(QWidget):
    def __init__(self):
        super().__init__()
        self.numeric_family = numeric_families()[0]
        self.figure = Figure(figsize=(9, 5), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.addAction("全部自动缩放", self.autoscale)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.toolbar)
        self.canvas.mpl_connect("button_press_event", self.press)
        self.canvas.mpl_connect("scroll_event", self.zoom)
        self.canvas.mpl_connect("key_press_event", self.key)
        self.canvas.mpl_connect("pick_event", self.pick)
        self.canvas.mpl_connect("resize_event", lambda _: self.legend())
        self.focus = None
        self.ranges = {}
        self.clear()

    def clear(self):
        self.figure.clear()
        self.toolbar.update()
        self.axes, self.lines, self.proxies, self.marks = [], {}, {}, []
        self.grids = {}
        self.active = None
        self.marker_x = None
        self.canvas.draw_idle()

    def draw(
        self,
        data,
        bases,
        group,
        states,
        names,
        rows,
        page,
        param,
        layout,
        raw_mode,
        metric,
        reference_floor=None,
    ):
        self.clear()
        self.axes = list(self.figure.subplots(2, 2, sharex=True).flat)
        self.labels = {}
        self.zero = set()
        paired = len(states) == 2
        single = page == 1 and layout == 0
        self.default_axis = self.axes[2 if single else param]
        self.marker_axis = self.default_axis
        palette = {n: COLORS[i % len(COLORS)] for i, n in enumerate(names)}
        for i, ax in enumerate(self.axes):
            p = param if single else i
            original = page == 0 or (single and i < 2)
            fmt = i % 2 if single else raw_mode if original else metric
            title = f"{PARAMS[p]}   {(RAW if original else METRICS)[fmt]}"
            ax.set_title(title, loc="left", weight="bold", fontsize=10)
            self.labels[ax] = title
            ax.grid(color="#E7ECF3", lw=0.75)
            ax.set_xlabel("频率 (GHz)")
            ax.tick_params(labelbottom=True)
            ax.ticklabel_format(axis="y", useOffset=False)
            if not original and fmt in (0, 1, 4):
                self.zero.add(ax)
                ax.axhline(0, ls=":", color="#64748B", lw=1)
            curves = []
            if original:
                for state in states:
                    key = state, group
                    if key not in data:
                        continue
                    base = bases[key]
                    for n, trace in data[key].items():
                        if n in names or n == base:
                            curves.append(
                                (state, n, n == base, trace.f, raw(trace.s[:, p], fmt), None)
                            )
            else:
                for r in rows:
                    curves.append(
                        (
                            r.state,
                            r.name,
                            False,
                            r.diff.f,
                            r.diff.values(p, fmt),
                            r.diff.included[:, p],
                        )
                    )
            for state, n, base, f, y, included in curves:
                if not len(f) or (included is not None and not included.any()):
                    continue
                label = (state[-1] + " · " if paired else "") + n + (" (基准)" if base else "")
                color = "#24344A" if base else palette.get(n, COLORS[0])
                if paired and len(names) == 1 and not base:
                    color = COLORS[int(state != BEFORE)]
                style = "--" if paired and state != BEFORE else "-"
                finite = np.isfinite(y)
                count = int(finite.sum())
                # Show isolated survivors of the reference gate even on dense sweeps.
                isolated = finite & ~np.r_[False, finite[:-1]] & ~np.r_[finite[1:], False]
                marks = None if count < 15 else np.flatnonzero(isolated).tolist()
                (line,) = ax.plot(
                    f / 1e9,
                    np.where(np.isfinite(y), y, np.nan),
                    color=color,
                    lw=1.8 if base else 1.1,
                    label=label,
                    marker="o" if count < 15 or marks else None,
                    markevery=marks,
                    linestyle="none" if count <= 2 else style,
                )
                self.lines[line] = (state, n, base)
                self.grids[line] = (
                    line.get_xdata() if included is None else line.get_xdata()[included]
                )
            if not self.traces(ax):
                ax.text(0.5, 0.5, "无可比较数据", transform=ax.transAxes, ha="center")
            self.scale(ax)
            if original and fmt == 0 and reference_floor is not None:
                bottom, top = ax.get_ylim()
                if bottom < reference_floor < top:
                    ax.axhline(reference_floor, color="#92400E", lw=1, ls="--")
                    ax.text(
                        0.99,
                        reference_floor,
                        f"基准门限 {reference_floor:g} dB",
                        transform=ax.get_yaxis_transform(),
                        ha="right",
                        va="bottom",
                        fontsize=8,
                        color="#92400E",
                    )
            if title in self.ranges:
                ax.set_ylim(*self.ranges[title])
        for ax in self.axes:
            number_ticks(ax, self.numeric_family)
        self.focus = None
        self.legend()
        self.canvas.draw_idle()

    def legend(self):
        for old in list(self.figure.legends):
            old.remove()
        self.proxies.clear()
        entries = {key: line for line, key in self.lines.items()}
        if not entries:
            return
        max_width = max(len(line.get_label()) for line in entries.values())
        cols = max(1, int(self.figure.get_figwidth() * 72 / (35 + max_width * 5)))
        legend = self.figure.legend(
            handles=list(entries.values()),
            loc="outside upper center",
            ncols=cols,
            fontsize=8,
            frameon=False,
            handlelength=1.8,
            columnspacing=1.1,
        )
        for handles in (legend.get_lines(), legend.get_texts()):
            for obj, key in zip(handles, entries):
                obj.set_visible(True)
                obj.set_picker(5)
                obj.set_alpha(1 if entries[key].get_visible() else 0.25)
                self.proxies[obj] = key

    def traces(self, ax):
        return [l for l in self.lines if l.axes is ax]

    def scale(self, ax):
        ax.relim(visible_only=True)
        ax.autoscale(enable=True, axis="y")
        if ax in self.zero:
            limit = max(map(abs, ax.get_ylim()))
            ax.set_ylim(-limit, limit)

    def autoscale(self):
        for ax in self.axes:
            self.ranges.pop(self.labels[ax], None)
            self.scale(ax)
            ax.autoscale(enable=True, axis="x")
        self.canvas.draw_idle()

    def pick(self, event):
        if event.artist not in self.proxies:
            return
        key = self.proxies[event.artist]
        visible = event.artist.get_alpha() == 0.25
        for proxy, k in self.proxies.items():
            if k == key:
                proxy.set_alpha(1 if visible else 0.25)
        for line, k in self.lines.items():
            if k == key:
                line.set_visible(visible)
        self.unmark()
        self.canvas.draw_idle()

    def highlight(self, state, name):
        self.unmark()
        self.active = state, name
        self.marker_axis = self.default_axis
        for line, (s, n, base) in self.lines.items():
            hit = (s, n) == self.active
            line.set_alpha(1 if hit or base else 0.15)
            line.set_linewidth(1.9 if hit else 1.5 if base else 1)
            line.set_zorder(4 if hit else 2)
            if hit:
                line.set_visible(True)
        for proxy, k in self.proxies.items():
            if k[:2] == self.active:
                proxy.set_alpha(1)
        self.canvas.draw_idle()

    def grid(self):
        candidates = [l for l in self.traces(self.marker_axis) if l.get_visible()]
        for l in reversed(candidates):
            if self.lines[l][:2] == self.active:
                return self.grids[l]
        if candidates:
            return self.grids[candidates[-1]]
        return np.array([])

    def unmark(self):
        for item in self.marks:
            item.remove()
        self.marks.clear()
        self.marker_x = None

    def mark(self, x):
        self.unmark()
        grid = self.grid()
        if not len(grid):
            return
        self.marker_x = x = grid[np.argmin(abs(grid - x))]
        left, right = self.axes[0].get_xlim()
        if x < left or x > right:
            self.axes[0].set_xlim(x - (right - left) / 2, x + (right - left) / 2)
        for ax in self.axes:
            values = [f"{x:.9g} GHz"]
            self.marks.append(ax.axvline(x, color="#BE123C", lw=0.9, ls="--", zorder=6))
            for l in self.traces(ax):
                if not l.get_visible() or (
                    self.active and self.lines[l][:2] != self.active and not self.lines[l][2]
                ):
                    continue
                f, y = l.get_data()
                if x < f[0] or x > f[-1]:
                    continue
                i = np.argmin(abs(f - x))
                if np.isfinite(y[i]):
                    suffix = "" if f[i] == x else f" @ {f[i]:.9g}"
                    values.append(f"{l.get_label()}   {y[i]:+.6g}{suffix}")
                    self.marks.append(
                        ax.plot(f[i], y[i], "o", ms=5, mec="white", color=l.get_color(), zorder=7)[
                            0
                        ]
                    )
            if len(values) > 7 and not self.active:
                values = values[:6] + [f"另有 {len(values) - 6} 条 · 选中表格行查看"]
            self.marks.append(
                ax.text(
                    0.99,
                    0.97,
                    "\n".join(values),
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=9,
                    fontfamily=[self.numeric_family, "sans-serif"],
                    zorder=8,
                    bbox={"facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.93},
                )
            )
        self.canvas.setFocus()
        self.canvas.draw_idle()

    def key(self, event):
        if event.key == "escape":
            self.unmark()
            self.active = None
            for line, (_, _, base) in self.lines.items():
                line.set_alpha(1)
                line.set_linewidth(1.8 if base else 1.1)
            self.canvas.draw_idle()
        if event.key in ("left", "right") and self.marker_x is not None:
            f = self.grid()
            if len(f):
                i = np.argmin(abs(f - self.marker_x)) + (1 if event.key == "right" else -1)
                self.mark(f[np.clip(i, 0, len(f) - 1)])

    def zoom(self, e):
        if e.inaxes not in self.axes or e.xdata is None:
            return
        ax = e.inaxes
        ax.set_xlim(e.xdata + (np.array(ax.get_xlim()) - e.xdata) * (0.8 if e.step > 0 else 1.25))
        self.canvas.draw_idle()

    def press(self, e):
        ax = e.inaxes
        if ax not in self.axes or self.toolbar.mode:
            return
        if e.dblclick:
            self.focus = None if self.focus is not None else self.axes.index(ax)
            gs = self.figure.add_gridspec(2, 2)
            for i, a in enumerate(self.axes):
                a.set_visible(self.focus is None or self.focus == i)
                a.set_in_layout(a.get_visible())
                a.set_subplotspec(
                    gs[i] if self.focus is None else gs[:, :] if self.focus == i else gs[i]
                )
            self.canvas.draw_idle()
        elif e.button == 1 and e.xdata is not None:
            self.marker_axis = ax
            self.mark(e.xdata)
        elif e.button == 3:
            menu = QMenu(self)
            auto = menu.addAction("本图 Y 轴自动缩放")
            manual = menu.addAction("设置 Y 轴范围…")
            action = menu.exec(e.guiEvent.globalPosition().toPoint())
            if action == auto:
                self.ranges.pop(self.labels[ax], None)
                self.scale(ax)
            elif action == manual:
                text, ok = QInputDialog.getText(
                    self, "Y 轴范围", "最小值, 最大值", text=", ".join(map(str, ax.get_ylim()))
                )
                if ok:
                    try:
                        lo, hi = map(float, text.replace("，", ",").split(","))
                        if not np.isfinite([lo, hi]).all() or lo >= hi:
                            raise ValueError
                        self.ranges[self.labels[ax]] = (lo, hi)
                        ax.set_ylim(lo, hi)
                    except ValueError:
                        QMessageBox.warning(self, "范围无效", "请输入两个递增的有限数值。")
            self.canvas.draw_idle()
