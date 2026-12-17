"""Smoke-test the real widgets without connecting to a VNA or using user settings."""

import os
from time import monotonic, sleep
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtCore import QSettings, QTimer
from PyQt6.QtWidgets import QApplication, QDialogButtonBox, QFileDialog, QInputDialog, QMenu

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
    assert w.opt.reference_floor == -40 and w.opt.floor is None
    assert not hasattr(w, "exclude_button")
    w.group.setCurrentText("IFBW")
    w.only("10M")
    assert w.stats.rowCount() == 1
    w.jump(0, 5)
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
    w.param.setCurrentIndex(0)
    retained = w.visible_rows[0].diff.count(0)
    assert 0 < retained < 51 and len(w.plots.grid()) == retained
    assert w.stats.item(0, 3).text() == str(51 - retained)
    w.plots.mark(30)
    assert abs(w.plots.marker_x - 30) > 2
    # Only the reference S11 falls below -10 dB here. S21 remains available.
    w.ref_floor.setValue(-10)
    assert not w.export_button.isEnabled()
    w.recalculate()
    wait()
    w.param.setCurrentIndex(0)
    assert w.stats.item(0, 2).text() == "0" and w.stats.item(0, 3).text() == "51"
    assert not w.plots.traces(w.plots.axes[2])
    assert w.plots.traces(w.plots.axes[0])
    w.param.setCurrentIndex(1)
    assert w.stats.item(0, 2).text() == "51"
    w.ref_threshold.setChecked(False)
    w.recalculate()
    wait()
    assert w.opt.reference_floor is None and w.visible_rows[0].diff.count(0) == 51
    w.mode.setCurrentText(BOTH)
    assert len(w.visible_rows) == 14
    w.group.setCurrentText("IF Gain")
    assert len(w.visible_rows) == 17
    w.tabs.setCurrentIndex(2)
    assert w.matrix.rowCount() == 23
    assert len(w.confirmed) == 23
    choices = w.selections.copy()
    w.drill(0, 4)
    assert w.selections == choices and w.mode.currentText() == BOTH
    assert w.plots.marker_x is not None
    w.mode.setCurrentText(AFTER)
    w.group.setCurrentText("IFBW")
    w.tabs.setCurrentIndex(2)

    def matrix_index():
        return next(i for i in range(w.matrix.rowCount()) if w.matrix.item(i, 0).text() == "IFBW")

    i = matrix_index()
    assert w.matrix.item(i, 3).text() == "1"
    assert w.matrix.item(i, 5).meta[0].name == "10M"
    assert len(w.trend.figure.axes[0].lines[0].get_xdata()) == 1
    w.only("20k")
    i = matrix_index()
    assert w.matrix.item(i, 5).meta[0].name == "20k"
    assert w.matrix.item(i, 5).font().family() == w.plots.numeric_family
    assert [r.name for r in w.selected_rows() if r.group == "IFBW"] == ["20k"]
    csv_path = tmp_path / "filtered.csv"
    monkeypatch.setattr(QMenu, "exec", lambda menu, pos: menu.actions()[2])
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(csv_path), "CSV"))
    w.export()
    wait()
    exported = [
        line for line in csv_path.read_text(encoding="utf-8-sig").splitlines() if ",IFBW," in line
    ]
    assert len(exported) == 4 and all(",100k,20k," in line for line in exported)
    family = w.font_choices[-1]
    monkeypatch.setattr(QInputDialog, "getItem", lambda *args: (family, True))
    w.choose_font()
    assert w.matrix.item(matrix_index(), 5).font().family() == family
    w.select(False)
    assert w.matrix.rowCount() == 11 and not w.trend.figure.axes[0].lines
    w.group.setCurrentText("IF Filter")
    assert not any(r.group == "IFBW" for r in w.selected_rows())
    w.group.setCurrentText("IFBW")
    w.select(True)
    assert w.matrix.rowCount() == 12 and w.matrix.item(matrix_index(), 3).text() == "7"
    w.tabs.setCurrentIndex(1)
    w.group.setCurrentText("扫频点数（插值）")
    w.only("10000")
    assert len(w.visible_rows[0].diff.f) == 2
    w.align.setCurrentIndex(1)
    assert not w.export_button.isEnabled()
    w.recalculate()
    wait()
    assert w.visible_rows[0].diff.interpolated.sum() == 999
    w.base.setCurrentText("201")
    w.change_base()
    wait()
    assert w.visible_rows[0].base == "201"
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
    assert w2.bases[AFTER, "扫频点数（插值）"] == "201"
    assert w2.plots.numeric_family == family

    def restore():
        dialog = app.activeModalWidget()
        buttons = dialog.findChild(QDialogButtonBox)
        for btn in buttons.buttons():
            if buttons.buttonRole(btn) == QDialogButtonBox.ButtonRole.ResetRole:
                btn.click()
        dialog.accept()

    QTimer.singleShot(0, restore)
    w2.manage()
    while w2.task is not None:
        app.processEvents()
        assert monotonic() < wait2
        sleep(0.01)
    assert w2.bases[AFTER, "扫频点数（插值）"] == "1001"
    w2.close()
