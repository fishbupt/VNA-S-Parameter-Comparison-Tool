"""Smoke-test the real widgets without connecting to a VNA or using user settings."""

import os
from time import monotonic, sleep
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication

from vna_compare.data import AFTER, BOTH
from vna_compare.demo import generate
from vna_compare.window import STYLE, Window, fonts


def test_workbench(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(STYLE)
    fonts()
    settings = QSettings(str(tmp_path / "tmp.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr("vna_compare.window.QSettings", lambda *args: settings)
    root = tmp_path / "目录"
    generate(root, points=51)
    w = Window()
    w.show()

    def wait():
        deadline = monotonic() + 30
        while w.task is not None:
            app.processEvents()
            assert monotonic() < deadline
            sleep(0.01)
        app.processEvents()

    w.open_path(root)
    wait()
    assert len(w.rows) == 101
    w.group.setCurrentText("IFBW")
    w.only("10M")
    assert w.stats.rowCount() == 1
    w.jump(0, 4)
    assert w.plots.marker_x == w.visible_rows[0].stats[1][0][6]
    w.plots.key(SimpleNamespace(key="left"))
    w.plots.key(SimpleNamespace(key="escape"))
    assert w.plots.marker_x is None
    ax = w.plots.axes[0]
    press = SimpleNamespace(inaxes=ax, dblclick=True)
    w.plots.press(press)
    w.plots.canvas.draw()
    assert sum(a.get_visible() for a in w.plots.axes) == 1
    w.plots.press(press)
    assert all(a.get_visible() for a in w.plots.axes)
    w.mode.setCurrentText(BOTH)
    assert len(w.visible_rows) == 14
    w.group.setCurrentText("IF Gain")
    assert len(w.visible_rows) == 17
    w.tabs.setCurrentIndex(2)
    assert w.matrix.rowCount() == 23
    w.drill(0, 4)
    assert len(w.visible_rows) == 1
    w.mode.setCurrentText(AFTER)
    w.group.setCurrentText("扫频点数（插值）")
    w.only("10000")
    assert len(w.visible_rows[0].diff.f) == 2
    w.align.setCurrentIndex(1)
    assert not w.export_button.isEnabled()
    w.recalculate()
    wait()
    assert w.visible_rows[0].diff.interpolated.sum() == 199
    w.base.setCurrentText("1001")
    w.change_base()
    wait()
    assert w.visible_rows[0].base == "1001"
    w.tabs.setCurrentIndex(0)
    for index in (1, 2, 3, 4):
        w.raw.setCurrentIndex(index)
    w.close()
    w2 = Window()
    w2.open_path(root)
    wait2 = monotonic() + 30
    while w2.task is not None:
        app.processEvents()
        assert monotonic() < wait2
        sleep(0.01)
    assert w2.bases[AFTER, "扫频点数（插值）"] == "1001"
    w2.close()
