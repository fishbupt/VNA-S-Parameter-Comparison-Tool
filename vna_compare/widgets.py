import math
import traceback

from PyQt6.QtCore import Qt, QThread
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QHBoxLayout,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)


class Task(QThread):
    error = None

    def __init__(self, job):
        super().__init__()
        self.job = job

    def run(self):
        try:
            self.result = self.job()
        except Exception as e:  # noqa: BLE001 - report worker errors on the UI thread
            self.error = str(e)
            self.detail = traceback.format_exc()


def button(label, callback):
    b = QPushButton(label)
    b.clicked.connect(lambda: callback())
    return b


def combo(values=()):
    c = QComboBox()
    c.addItems(values)
    c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
    return c


def strip(*widgets):
    box = QWidget()
    layout = QHBoxLayout(box)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    for w in widgets:
        if w is None:
            layout.addStretch()
        else:
            layout.addWidget(w)
    return box


class Cell(QTableWidgetItem):
    def __init__(self, value, meta=None):
        self.number = None
        if isinstance(value, str):
            text = value
        else:
            self.number = float(value) if math.isfinite(value) else -math.inf
            text = f"{value:.6g}" if math.isfinite(value) else "—"
        super().__init__(text)
        self.meta = meta
        if self.number is not None:
            self.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    def __lt__(self, other):
        if self.number is not None and other.number is not None:
            return self.number < other.number
        return super().__lt__(other)


class Table(QTableWidget):
    def __init__(self):
        super().__init__()
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(28)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setAlternatingRowColors(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)

    def setup(self, labels, n):
        self.setSortingEnabled(False)
        self.clear()
        self.setRowCount(n)
        self.setColumnCount(len(labels))
        self.setHorizontalHeaderLabels(labels)

    def finish(self, numeric_font, config_columns=()):
        for i in range(self.rowCount()):
            for j in range(self.columnCount()):
                item = self.item(i, j)
                if item.number is not None or j in config_columns:
                    item.setFont(numeric_font)
        self.resizeColumnsToContents()
        self.setSortingEnabled(True)

    def keyPressEvent(self, e):
        if e.matches(QKeySequence.StandardKey.Copy):
            lines = []
            for area in self.selectedRanges():
                for i in range(area.topRow(), area.bottomRow() + 1):
                    lines.append(
                        "\t".join(
                            self.item(i, j).text() if self.item(i, j) else ""
                            for j in range(area.leftColumn(), area.rightColumn() + 1)
                        )
                    )
            QApplication.clipboard().setText("\n".join(lines))
        else:
            super().keyPressEvent(e)


STYLE = """
QMainWindow, QDialog {background:#F3F6FA;}
QWidget {color:#24344A;}
QScrollArea, QGroupBox, QTableWidget, QListWidget, QPlainTextEdit {
    background:white; border:1px solid #DCE3EC; border-radius:5px;
}
QGroupBox {font-weight:bold; margin-top:10px; padding-top:12px;}
QGroupBox::title {subcontrol-origin: margin; left:10px; padding:0 4px;}
QLabel#title {font-size:17px; font-weight:600;}
QLabel#caption {color:#52647B;}
QLabel#hint {color:#92400E;background:#FFF7E6;padding:5px;}
QPushButton,QComboBox,QDoubleSpinBox,QLineEdit {
    background:white; border:1px solid #CBD5E1; border-radius:4px; padding:4px 7px; min-height:19px;
}
QComboBox {padding-right:18px;}
QPushButton:hover, QComboBox:hover {border-color:#2563EB; background:#EFF6FF;}
QPushButton#primary {background:#2563EB; border-color:#2563EB; color:white; padding:5px 15px;}
QPushButton#primary:hover {background:#1D4ED8;}
QPushButton:disabled,QComboBox:disabled,QDoubleSpinBox:disabled {color:#94A3B8;}
QHeaderView::section {background:#EDF3FA;border:none; border-right:1px solid #DCE3EC;padding:6px;}
QTableWidget {gridline-color:#E7ECF3; alternate-background-color:#F8FAFC;}
QAbstractItemView {selection-color:#153463; selection-background-color:#DBEAFE;}
QListWidget::item {padding:4px;}
QSplitter::handle {background:#E1E8F1;}
QTabBar::tab {padding:8px 16px; border-bottom:2px solid #DCE3EC; color:#52647B;}
QTabBar::tab:selected {color:#2563EB; border-bottom:2px solid #2563EB; font-weight:bold;}
QToolBar {background:white; border:none;}
QStatusBar {color:#52647B;}
"""
