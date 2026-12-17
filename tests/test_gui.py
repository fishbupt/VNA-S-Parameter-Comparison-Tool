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


def test_exclusion_dialog_and_marker(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QPlainTextEdit, QPushButton

    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "tmp.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr("vna_compare.window.QSettings", lambda *args: settings)
    root = tmp_path / "demo"
    generate(root, points=51)
    w = Window()

    def wait():
        deadline = monotonic() + 30
        while w.task is not None:
            app.processEvents()
            assert monotonic() < deadline
            sleep(0.01)
        app.processEvents()

    w.open_path(root)
    wait()
    w.group.setCurrentText("IFBW")
    w.plots.mark(33.505)

    def add():
        dialog = app.activeModalWidget()
        editor = dialog.findChild(QPlainTextEdit)
        editor.setPlainText("10 MHz, 67 GHz")
        for btn in dialog.findChildren(QPushButton):
            if btn.text().startswith("添加 Marker"):
                btn.click()
        apply = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok)
        if apply.isEnabled():
            apply.click()
        else:
            dialog.reject()

    QTimer.singleShot(0, add)
    w.exclude_button.click()
    wait()
    assert len(w.exclusions["IFBW"].hz) == 3
    assert all(r.diff.removed == 3 and len(r.diff.f) == 48 for r in w.visible_rows)
    assert w.stats.item(0, 4).text() == "3"
    assert all(33.505 not in line.get_xdata() for line in w.plots.lines)
    w.plots.mark(33.505)
    assert w.plots.marker_x != 33.505
    w.mode.setCurrentText(BOTH)
    assert all(len(r.diff.f) == 48 for r in w.visible_rows)
    w.group.setCurrentText("IF Gain")
    assert all(len(r.diff.f) == 51 for r in w.visible_rows)
    w.open_path(root)
    wait()
    w.group.setCurrentText("IFBW")
    assert len(w.visible_rows[0].diff.f) == 48

    def clear():
        dialog = app.activeModalWidget()
        dialog.findChild(QPlainTextEdit).clear()
        dialog.accept()

    QTimer.singleShot(0, clear)
    w.exclude_button.click()
    wait()
    assert not w.exclusions and len(w.visible_rows[0].diff.f) == 51
    w.close()
