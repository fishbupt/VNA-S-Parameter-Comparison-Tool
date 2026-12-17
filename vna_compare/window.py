"""Desktop workbench. Frequency inputs are in GHz, computations in Hz."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import QSettings, Qt, QTimer
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTabBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .analysis import ALIGN, METRICS, PARAMS, RAW, STATS, Options
from .data import (
    AFTER,
    BEFORE,
    BOTH,
    calibration_default,
    evaluate,
    load,
    number,
    ordering,
    states,
    worst,
)
from .exclusions import Exclusions
from .plot import Plots, fonts, number_ticks, numeric_families
from .report import save
from .widgets import STYLE, Cell, Table, Task, button, combo, strip

CHECK = Qt.CheckState.Checked
UNCHECK = Qt.CheckState.Unchecked
BANDS = {
    "全频段": (0, 0),
    "10 MHz – 1 GHz": (0.01, 1),
    "1 – 10 GHz": (1, 10),
    "10 – 26.5 GHz": (10, 26.5),
    "26.5 – 43.5 GHz": (26.5, 43.5),
    "43.5 – 50 GHz": (43.5, 50),
    "50 – 67 GHz": (50, 67),
}


def spin(low, high, value, digits):
    s = QDoubleSpinBox()
    s.setDecimals(digits)
    s.setRange(low, high)
    s.setValue(value)
    s.setKeyboardTracking(False)
    return s


def label(text, style="caption"):
    w = QLabel(text)
    w.setObjectName(style)
    return w


def replace(c, items, prefer=None):
    current = prefer or c.currentText()
    c.blockSignals(True)
    c.clear()
    c.addItems(list(items))
    if c.findText(current) >= 0:
        c.setCurrentText(current)
    c.blockSignals(False)


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VNA · S 参数差异分析")
        self.resize(1440, 940)
        self.settings = QSettings("VNA", "SParameterComparison")
        self.root = None
        self.data = {}
        self.bases = {}
        self.confirmed = set()
        self.selections = {}
        self.exclusions = {}
        self.rows = []
        self.opt = Options()
        self.task = None
        self.visible_rows = []
        self.custom = {}
        self.build()
        self.font_choices = numeric_families()
        family = self.settings.value("numericFamily", self.font_choices[0])
        self.apply_font(family if family in self.font_choices else self.font_choices[0])
        if self.settings.contains("geometry"):
            self.restoreGeometry(self.settings.value("geometry"))
        self.main.setEnabled(False)
        self.refresh_button.setEnabled(False)
        self.edit_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.statusBar().showMessage("打开包含「校准后」或「校准前」的根目录。也可将目录拖入窗口。")
        self.setAcceptDrops(True)

    def build(self):
        body = QWidget()
        self.setCentralWidget(body)
        box = QVBoxLayout(body)
        box.setContentsMargins(12, 8, 12, 6)
        self.path = label("未加载数据")
        opening = button("打开目录", self.choose)
        opening.setObjectName("primary")
        self.refresh_button = button("刷新", lambda: self.open_path(self.root))
        self.edit_button = button("基准管理", self.manage)
        self.export_button = button("导出", self.export)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(102)
        self.log.hide()
        self.log_button = button("日志", lambda: self.log.setVisible(self.log.isHidden()))
        box.addWidget(
            strip(
                label("VNA   S 参数差异分析", "title"),
                self.path,
                None,
                opening,
                self.refresh_button,
                self.edit_button,
                button("数值字体", self.choose_font),
                self.export_button,
                self.log_button,
            )
        )
        self.main = QSplitter()
        self.main.setChildrenCollapsible(False)
        box.addWidget(self.main, 1)
        left = QScrollArea()
        left.setWidgetResizable(True)
        left.setMinimumWidth(255)
        side = QWidget()
        side.setStyleSheet("QWidget#side{background:white;}")
        side.setObjectName("side")
        left.setWidget(side)
        self.main.addWidget(left)
        panel = QVBoxLayout(side)
        self.mode = combo([AFTER, BEFORE, BOTH])
        self.group = combo()
        self.base = combo()
        form = QFormLayout()
        form.addRow("校准状态", self.mode)
        form.addRow("测试项目", self.group)
        form.addRow("基准配置", self.base)
        panel.addLayout(form)
        self.hint = label("基准可在「基准管理」统一确认", "hint")
        self.hint.setWordWrap(True)
        panel.addWidget(self.hint)
        self.files = QListWidget()
        self.files.setMinimumHeight(128)
        self.files.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        panel.addWidget(label("测试配置    /    点数"))
        panel.addWidget(self.files, 1)
        panel.addWidget(
            strip(
                button("全选", lambda: self.select(True)),
                button("清空", lambda: self.select(False)),
                button("反选", lambda: self.select(None)),
            )
        )
        self.exclude_button = button("排除频点…", self.edit_exclusions)
        panel.addWidget(strip(label("频段与匹配"), None, self.exclude_button))
        self.band = combo(BANDS.keys())
        panel.addWidget(strip(self.band, button("另存频段", self.add_band)))
        settings = QFormLayout()
        self.low = spin(0, 1e5, 0, 9)
        self.high = spin(0, 1e5, 0, 9)
        self.high.setSpecialValueText("自动")
        self.align = combo(ALIGN)
        self.tol = spin(0, 1e8, 0.01, 5)
        self.threshold = QCheckBox("相位门限")
        self.floor = spin(-600, 200, -60, 1)
        self.floor.setSuffix(" dB")
        self.floor.setEnabled(False)
        self.threshold.toggled.connect(self.floor.setEnabled)
        settings.addRow("起始 GHz", self.low)
        settings.addRow("终止 GHz", self.high)
        settings.addRow("频率对齐", self.align)
        settings.addRow("容差 Hz", self.tol)
        settings.addRow(self.threshold, self.floor)
        panel.addLayout(settings)
        self.apply = button("应用分析设置", self.recalculate)
        self.apply.setObjectName("primary")
        panel.addWidget(self.apply)
        for w in (self.low, self.high, self.tol, self.floor):
            w.valueChanged.connect(self.dirty)
        self.align.currentIndexChanged.connect(self.dirty)
        self.threshold.toggled.connect(self.dirty)
        self.band.activated.connect(self.set_band)
        self.mode.currentIndexChanged.connect(self.change_mode)
        self.group.currentIndexChanged.connect(self.change_group)
        self.base.activated.connect(self.change_base)
        self.files.itemChanged.connect(self.changed)
        self.files.itemDoubleClicked.connect(lambda i: self.only(i.data(256)))
        self.files.customContextMenuRequested.connect(self.file_menu)

        right = QWidget()
        right.setMinimumWidth(610)
        area = QVBoxLayout(right)
        area.setContentsMargins(6, 0, 0, 0)
        self.main.addWidget(right)
        self.main.setSizes([290, 1100])
        self.main.setStretchFactor(1, 1)
        self.tabs = QTabBar()
        for name in ("S 参数对比", "差异分析", "全局统计"):
            self.tabs.addTab(name)
        self.tabs.setCurrentIndex(1)
        self.param = combo(PARAMS)
        self.param.setCurrentIndex(1)
        self.layout_mode = combo(["单参数 · 幅相", "四个 S 参数"])
        self.metric = combo(METRICS)
        self.raw = combo(RAW)
        self.summary = combo(["RMS", "Max Abs", "P95", "Mean", "Std", "P-P", "全部指标"])
        self.fold = button("收起统计", self.toggle_table)
        area.addWidget(strip(self.tabs, None, self.param, self.layout_mode, self.raw, self.metric))
        self.caption = label("选择测量目录后，在左侧切换项目与配置。")
        self.caption.setWordWrap(True)
        area.addWidget(self.caption)
        self.stack = QStackedWidget()
        area.addWidget(self.stack, 1)
        self.split = QSplitter(Qt.Orientation.Vertical)
        self.plots = Plots()
        self.plots.setMinimumHeight(270)
        self.split.addWidget(self.plots)
        self.stats = Table()
        self.stats.cellClicked.connect(self.highlight)
        self.stats.cellDoubleClicked.connect(self.jump)
        self.split.addWidget(self.stats)
        self.split.setSizes([620, 190])
        self.stack.addWidget(self.split)
        self.global_view = QSplitter(Qt.Orientation.Vertical)
        self.matrix = Table()
        self.matrix.cellDoubleClicked.connect(self.drill)
        self.global_view.addWidget(self.matrix)
        self.trend = FigureCanvasQTAgg(Figure(figsize=(8, 2.8), layout="constrained"))
        self.global_view.addWidget(self.trend)
        self.global_view.setSizes([415, 310])
        self.stack.addWidget(self.global_view)
        self.foot = label("双击子图放大  ·  单击定位  ·  ← → 移动  ·  Esc 清除")
        area.addWidget(strip(self.foot, None, QLabel("统计"), self.summary, self.fold))
        box.addWidget(self.log)
        self.tabs.currentChanged.connect(self.render)
        for c in (self.param, self.layout_mode, self.metric, self.raw):
            c.currentIndexChanged.connect(self.render)
        self.summary.currentIndexChanged.connect(self.update_tables)
        self.render()

    def choose_font(self):
        family, ok = QInputDialog.getItem(
            self,
            "数值字体",
            "表格、坐标、Marker 和输入框",
            self.font_choices,
            self.font_choices.index(self.plots.numeric_family),
            False,
        )
        if ok:
            self.settings.setValue("numericFamily", family)
            self.apply_font(family)

    def apply_font(self, family):
        self.plots.numeric_family = family
        self.numeric_font = QFont(family, 10)
        for widget in (self.low, self.high, self.tol, self.floor, self.base, self.files):
            widget.setFont(self.numeric_font)
        self.render()

    def toggle_table(self):
        self.stats.setVisible(self.stats.isHidden())
        self.fold.setText("展开统计" if self.stats.isHidden() else "收起统计")

    def dragEnterEvent(self, event):
        if not self.task and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        if not self.task:
            self.open_path(Path(event.mimeData().urls()[0].toLocalFile()))

    def choose(self):
        path = QFileDialog.getExistingDirectory(
            self, "打开测试数据根目录", self.settings.value("last", "")
        )
        if path:
            self.open_path(Path(path))

    def start(self, job, done, message):
        if self.task:
            return
        self.statusBar().showMessage(message)
        self.centralWidget().setEnabled(False)
        self.task = Task(job)
        self.done = done
        self.task.finished.connect(self.finish)
        self.task.start()

    def finish(self):
        task, self.task = self.task, None
        self.centralWidget().setEnabled(True)
        task.deleteLater()
        if task.error is not None:
            self.log.appendPlainText(task.detail)
            self.statusBar().showMessage("操作失败，请检查日志。")
            QMessageBox.warning(self, "操作失败", task.error)
            return
        self.done(task.result)

    def open_path(self, path):
        path = Path(path).resolve()
        self.start(
            lambda: load(path), lambda pair: self.loaded(path, *pair), "正在读取 Touchstone 文件…"
        )

    def loaded(self, path, data, errors):
        self.root = path
        self.data = data
        self.load_errors = errors
        self.path.setText(path.name[:28])
        self.path.setToolTip(str(path))
        self.settings.setValue("last", str(path))
        self.pref_key = "folder/" + hashlib.sha256(str(path).encode()).hexdigest()
        try:
            cfg = json.loads(self.settings.value(self.pref_key, "{}"))
        except (TypeError, ValueError):
            cfg = {}
        self.confirmed = set()
        self.bases = {}
        for k, records in data.items():
            value = cfg.get("bases", {}).get("/".join(k))
            if value not in records:
                value = calibration_default(k[1], records)
            if value in records:
                self.confirmed.add(k)
                self.bases[k] = value
            else:
                self.bases[k] = next(iter(records))
        self.selections = cfg.get("selections", {})
        self.custom = cfg.get("bands", {})
        self.exclusions = {}
        for group, stored in cfg.get("exclusions", {}).items():
            try:
                self.exclusions[group] = Exclusions(tuple(stored["hz"]), stored["tolerance"])
            except (TypeError, ValueError, KeyError):
                self.load_errors.append(f"{group} · 已忽略无效的排除频点设置")
        replace(self.band, [*BANDS, *self.custom], "全频段")
        self.low.setValue(0)
        self.high.setValue(0)
        self.rows = []
        self.main.setEnabled(True)
        self.edit_button.setEnabled(True)
        self.refresh_button.setEnabled(True)
        available = [s for s in (AFTER, BEFORE) if any(k[0] == s for k in data)]
        replace(self.mode, available + ([BOTH] if len(available) == 2 else []))
        self.change_mode()
        self.recalculate()

    def persist(self):
        if self.root:
            self.settings.setValue(
                self.pref_key,
                json.dumps(
                    {
                        "bases": {"/".join(k): self.bases[k] for k in self.confirmed},
                        "bands": self.custom,
                        "selections": self.selections,
                        "exclusions": {
                            g: {"hz": rule.hz, "tolerance": rule.tolerance}
                            for g, rule in self.exclusions.items()
                        },
                    },
                    ensure_ascii=False,
                ),
            )

    def closeEvent(self, event):
        if self.task:
            self.statusBar().showMessage("后台任务执行中，完成后可关闭。")
            event.ignore()
            return
        self.persist()
        self.settings.setValue("geometry", self.saveGeometry())
        event.accept()

    def current_states(self):
        return states(self.mode.currentText())

    def change_mode(self):
        groups = sorted({g for s, g in self.data if s in self.current_states()})
        replace(self.group, groups)
        self.change_group()

    def key(self):
        return self.mode.currentText() + "/" + self.group.currentText()

    def change_group(self):
        g = self.group.currentText()
        keys = [(s, g) for s in self.current_states() if (s, g) in self.data]
        if not keys:
            return
        paired = len(self.current_states()) == 2
        k = keys[0]
        self.base.setEnabled(not paired)
        if paired:
            replace(self.base, ["见基准管理"])
        else:
            replace(self.base, self.data[k], self.bases[k])
        note = [
            f"{s}基准 {self.bases[s, g]}" + ("（待确认）" if (s, g) not in self.confirmed else "")
            if (s, g) in self.data
            else f"{s}缺失"
            for s in self.current_states()
        ]
        if paired and len(keys) == 2 and self.bases[keys[0]] != self.bases[keys[1]]:
            note.append("两侧基准配置不同")
        self.hint.setText("\n".join(note))
        self.files.blockSignals(True)
        self.files.clear()
        names = sorted(set().union(*(self.data[key] for key in keys)), key=ordering)
        chosen = self.selections.get(self.key(), names)
        for name in names:
            parts = []
            for s in self.current_states():
                record = self.data.get((s, g), {}).get(name)
                parts.append(str(len(record.f)) if record else "缺失")
            base = all(self.bases[key] == name for key in keys)
            text = name + "    ·    " + "/".join(parts) + ("   基准" if base else "")
            item = QListWidgetItem(text)
            item.setData(256, name)
            if base:
                item.setForeground(QColor("#2563EB"))
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            else:
                item.setCheckState(CHECK if name in chosen else UNCHECK)
            self.files.addItem(item)
        self.files.blockSignals(False)
        self.render()

    def items(self):
        return [
            self.files.item(i)
            for i in range(self.files.count())
            if self.files.item(i).flags() & Qt.ItemFlag.ItemIsUserCheckable
        ]

    def chosen(self):
        return [i.data(256) for i in self.items() if i.checkState() == CHECK]

    def selected_rows(self):
        """Share per-project choices across the matrix, trends and multi-project export."""
        mode = self.mode.currentText()
        active = states(mode)
        selected = []
        for row in self.rows:
            choices = self.selections.get(mode + "/" + row.group)
            if row.state in active and (choices is None or row.name in choices):
                selected.append(row)
        return selected

    def changed(self):
        self.selections[self.key()] = self.chosen()
        self.persist()
        self.render()

    def select(self, flag):
        self.files.blockSignals(True)
        for item in self.items():
            on = item.checkState() != CHECK if flag is None else flag
            item.setCheckState(CHECK if on else UNCHECK)
        self.files.blockSignals(False)
        self.changed()

    def only(self, name):
        if name not in [i.data(256) for i in self.items()]:
            return
        self.files.blockSignals(True)
        for item in self.items():
            item.setCheckState(CHECK if item.data(256) == name else UNCHECK)
        self.files.blockSignals(False)
        self.changed()

    def file_menu(self, pos):
        item = self.files.itemAt(pos)
        if item and self.base.isEnabled():
            menu = QMenu(self)
            base = menu.addAction("设为基准")
            if menu.exec(self.files.viewport().mapToGlobal(pos)) == base:
                self.base.setCurrentText(item.data(256))
                self.change_base()

    def change_base(self):
        k = self.mode.currentText(), self.group.currentText()
        self.bases[k] = self.base.currentText()
        self.confirmed.add(k)
        self.selections.pop(self.key(), None)
        self.selections.pop(BOTH + "/" + k[1], None)
        self.persist()
        self.change_group()
        self.recalculate()

    def manage(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("基准管理")
        dialog.resize(640, 630)
        layout = QVBoxLayout(dialog)
        layout.addWidget(label("请核对校准时的实际配置。确定后将保存表内所有选择。", "hint"))
        grid = QTableWidget(len(self.data), 3)
        grid.setHorizontalHeaderLabels(["测试项目", "状态", "基准配置"])
        grid.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        controls = {}
        for i, (k, records) in enumerate(sorted(self.data.items(), key=lambda x: x[0][::-1])):
            grid.setItem(i, 0, QTableWidgetItem(k[1]))
            grid.setItem(
                i, 1, QTableWidgetItem(k[0] + (" · 待确认" if k not in self.confirmed else ""))
            )
            c = combo(records.keys())
            c.setFont(self.numeric_font)
            c.setCurrentText(self.bases[k])
            controls[k] = c
            grid.setCellWidget(i, 2, c)
            grid.setRowHeight(i, 35)
        grid.resizeColumnsToContents()
        grid.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(grid)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )

        def restore_defaults():
            missing = []
            for (state, group), control in controls.items():
                name = calibration_default(group, self.data[state, group])
                if name is None:
                    missing.append(f"{state} / {group}")
                else:
                    control.setCurrentText(name)
            if missing:
                QMessageBox.information(
                    dialog, "以下项目没有对应的默认文件，保留当前选择", "\n".join(missing)
                )

        buttons.addButton("恢复默认基准", QDialogButtonBox.ButtonRole.ResetRole).clicked.connect(
            restore_defaults
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec():
            for (s, g), control in controls.items():
                if control.currentText() != self.bases[s, g]:
                    self.selections.pop(s + "/" + g, None)
                    self.selections.pop(BOTH + "/" + g, None)
            self.bases = {k: c.currentText() for k, c in controls.items()}
            self.confirmed = set(self.bases)
            self.persist()
            self.change_group()
            self.recalculate()

    def edit_exclusions(self):
        group = self.group.currentText()
        rule = self.exclusions.get(group, Exclusions())
        dialog = QDialog(self)
        dialog.setWindowTitle(f"排除频点 · {group}")
        dialog.resize(490, 375)
        layout = QVBoxLayout(dialog)
        layout.addWidget(label(f"仅用于 {group}，校准前后和四个 S 参数共用。"))
        layout.addWidget(QLabel("输入频率，默认 GHz。可用逗号、空格或换行分隔。"))
        editor = QPlainTextEdit()
        editor.setFont(self.numeric_font)
        editor.setPlaceholderText("例如  100 MHz,  2.45,  26.5 GHz")
        editor.setPlainText(rule.text())
        layout.addWidget(editor)
        marker = self.plots.marker_hz if self.tabs.currentIndex() != 2 else None
        add = button(
            "添加当前 Marker", lambda: editor.appendPlainText(Exclusions((marker,)).text())
        )
        add.setEnabled(marker is not None)
        if marker is not None:
            add.setText(f"添加 Marker  {marker / 1e9:.12g} GHz")
        else:
            add.setToolTip("先在曲线上单击需要排除的实测点")
        layout.addWidget(strip(add, None, button("清空列表", editor.clear)))
        tol = spin(0, 1e8, rule.tolerance, 5)
        tol.setFont(self.numeric_font)
        tol.setSuffix(" Hz")
        layout.addWidget(strip(QLabel("排除容差  ±"), tol, None))
        preview = label("")
        preview.setWordWrap(True)
        layout.addWidget(preview)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setText("应用")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        layout.addWidget(buttons)
        grids = [
            trace.f for (_, g), files in self.data.items() if g == group for trace in files.values()
        ]
        available = np.unique(np.concatenate(grids))

        def show_preview():
            try:
                points = Exclusions.parse(editor.toPlainText(), tol.value())
            except ValueError as exc:
                preview.setText(str(exc))
                ok.setEnabled(False)
                return
            ok.setEnabled(True)
            if not points.hz:
                preview.setText("应用后将恢复本项目的全部频点。")
                return
            count = int(points.mask(available).sum())
            preview.setText(
                f"已指定 {len(points.hz)} 个频率，在本项目原始网格中命中 {count} 个不同频点。"
                "实际排除数以各配置的比较结果为准。"
            )

        editor.textChanged.connect(show_preview)
        tol.valueChanged.connect(show_preview)
        show_preview()
        if dialog.exec() and ok.isEnabled():
            updated = Exclusions.parse(editor.toPlainText(), tol.value())
            if updated == rule:
                return
            if updated.hz:
                self.exclusions[group] = updated
            else:
                self.exclusions.pop(group, None)
            self.persist()
            self.recalculate()

    def dirty(self):
        self.tol.setEnabled(self.align.currentIndex() == 0)
        self.export_button.setEnabled(False)
        self.stack.setEnabled(False)
        self.statusBar().showMessage("分析设置有变更，点击「应用分析设置」刷新图表后可导出。")

    def set_band(self):
        values = {**BANDS, **self.custom}[self.band.currentText()]
        self.low.setValue(values[0])
        self.high.setValue(values[1])
        self.recalculate()

    def add_band(self):
        name, ok = QInputDialog.getText(self, "保存统计频段", "频段名称")
        if ok and name.strip() and name not in BANDS:
            self.custom[name] = (self.low.value(), self.high.value())
            replace(self.band, [*BANDS, *self.custom], name)
            self.persist()
            self.recalculate()

    def recalculate(self):
        opt = Options(
            self.align.currentIndex(),
            self.tol.value(),
            self.low.value() * 1e9,
            self.high.value() * 1e9 or np.inf,
            self.floor.value() if self.threshold.isChecked() else None,
        )
        if opt.start > opt.stop:
            QMessageBox.warning(self, "频段无效", "终止频率不能低于起始频率。")
            return
        self.dirty()
        self.rows = []
        self.stats.setRowCount(0)
        self.matrix.setRowCount(0)
        self.plots.clear()
        data, bases = self.data, dict(self.bases)
        exclusions = self.exclusions.copy()
        self.start(
            lambda: evaluate(data, bases, opt, exclusions),
            lambda result: self.computed(opt, *result),
            "正在计算所有测试项目的幅相差与统计量…",
        )

    def computed(self, opt, rows, errors):
        self.opt, self.rows = opt, rows
        bands = {**BANDS, **self.custom}
        selected = next(
            (n for n, v in bands.items() if tuple(v) == (self.low.value(), self.high.value())), None
        )
        self.band.setCurrentIndex(self.band.findText(selected) if selected else -1)
        self.band.setPlaceholderText("自定义频段")
        errors = self.load_errors + errors
        self.log.setPlainText("\n".join(errors) or "所有文件已加载。")
        self.log_button.setText(f"日志 ({len(errors)})")
        self.stack.setEnabled(True)
        self.export_button.setEnabled(True)
        self.overview = (
            f"共 {sum(map(len, self.data.values()))} 个文件    ·    "
            f"{len(rows)} 组比较    ·    {len(self.data) - len(self.confirmed)} 组基准待确认"
            f"    ·    {len(errors)} 条异常"
        )
        self.render()

    def render(self):
        page = self.tabs.currentIndex()
        self.stack.setCurrentIndex(int(page == 2))
        self.raw.setVisible(page == 0)
        self.metric.setVisible(page == 1 and self.layout_mode.currentIndex() == 1)
        self.layout_mode.setVisible(page == 1)
        self.fold.setVisible(page != 2)
        self.summary.model().item(6).setEnabled(page != 2)
        self.foot.setText(
            "双击矩阵查看对应配置 · 下图为当前项目"
            if page == 2
            else "双击放大 · 单击定位 · ← → 移动 · Esc 清除"
        )
        if not self.data:
            return
        if self.stack.isEnabled() and hasattr(self, "overview"):
            self.statusBar().showMessage(self.overview)
        g = self.group.currentText()
        rule = self.exclusions.get(g, Exclusions())
        self.exclude_button.setText(f"排除频点（{len(rule.hz)}）" if rule.hz else "排除频点…")
        self.exclude_button.setToolTip(rule.text() or "从 Marker 添加或批量输入频率")
        names = self.chosen()
        self.visible_rows = [r for r in self.selected_rows() if r.group == g]
        opt = self.opt
        band = (
            f"{opt.start / 1e9:g} – {opt.stop / 1e9:g} GHz"
            if np.isfinite(opt.stop)
            else ("全频段" if opt.start == 0 else f"≥ {opt.start / 1e9:g} GHz")
        )
        note = f"{ALIGN[opt.mode]} · {band}"
        if rule.hz:
            note += f" · {g} 排除列表 {len(rule.hz)} 个频率"
        if opt.floor is not None:
            note += f" · 相位门限 {opt.floor:g} dB"
        if page == 2:
            total = sum(r.state in self.current_states() for r in self.rows)
            note += f" · 已纳入 {len(self.selected_rows())}/{total} 组比较 · 各项目仅统计勾选配置，颜色越深偏差越大"
        else:
            traces = [t for s in self.current_states() for t in self.data.get((s, g), {}).values()]
            note += f" · 原始 {min(t.f[0] for t in traces) / 1e9:g} – {max(t.f[-1] for t in traces) / 1e9:g} GHz"
            if self.visible_rows:
                sizes = [len(r.diff.f) for r in self.visible_rows]
                note += f" · 比较点 {min(sizes)}" + (
                    f" – {max(sizes)}" if min(sizes) != max(sizes) else ""
                )
                if min(sizes) <= 2:
                    note += " · 注意：含 ≤2 点的结果"
            self.plots.draw(
                self.data,
                self.bases,
                g,
                self.current_states(),
                names,
                self.visible_rows,
                page,
                self.param.currentIndex(),
                self.layout_mode.currentIndex(),
                self.raw.currentIndex(),
                self.metric.currentIndex(),
                rule,
            )
        self.caption.setText(note)
        self.update_tables()

    def update_tables(self):
        if not self.data:
            return
        if self.tabs.currentIndex() == 2:
            self.global_stats()
            return
        p = self.param.currentIndex()
        idx = self.summary.currentIndex()
        columns = [
            (m, j)
            for j in (range(8) if idx == 6 else dict.fromkeys((idx, 1, 6, 7)))
            for m in range(3)
        ]
        counts = ["状态", PARAMS[p] + " 配置", "比较点", "插值点"]
        if self.group.currentText() in self.exclusions:
            counts.append("排除点")
        labels = counts + [f"{METRICS[m]}\n{STATS[j]}" for m, j in columns]
        self.stats.setup(labels, len(self.visible_rows))
        for i, r in enumerate(self.visible_rows):
            info = [r.state, r.name, len(r.diff.f), int(r.diff.interpolated.sum())]
            if r.diff.exclusions.hz:
                info.append(r.diff.removed)
            for j, x in enumerate(info):
                item = Cell(x, (r, None))
                item.setToolTip(r.diff.coverage())
                self.stats.setItem(i, j, item)
            for col, (m, j) in enumerate(columns, len(counts)):
                item = Cell(r.stats[p][m][j], (r, m))
                item.setToolTip(
                    r.diff.coverage() + f"\n{METRICS[m]} · 最差频率 {r.stats[p][m][6]:.10g} GHz"
                )
                self.stats.setItem(i, col, item)
        self.stats.finish(self.numeric_font, (1,))

    def highlight(self, i, j):
        r, _ = self.stats.item(i, j).meta
        self.plots.highlight(r.state, r.name)
        self.statusBar().showMessage(f"{r.state} · {r.name} − {r.base}    {r.diff.coverage()}")

    def jump(self, i, j):
        r, m = self.stats.item(i, j).meta
        self.highlight(i, j)
        if m is not None:
            f = r.stats[self.param.currentIndex()][m][6]
            if np.isfinite(f):
                self.plots.mark(f)

    def global_stats(self):
        idx = self.summary.currentIndex()
        if idx == 6:
            self.summary.blockSignals(True)
            self.summary.setCurrentIndex(0)
            self.summary.blockSignals(False)
            idx = 0
        grouped = {}
        for row in self.selected_rows():
            grouped.setdefault((row.state, row.group), []).append(row)
        keys = sorted(grouped, key=lambda k: k[::-1])
        cols = [(p, m) for m in range(3) for p in range(4)]
        self.matrix.setup(
            ["项目", "状态", "基准", "纳入数"]
            + [f"{PARAMS[p]}\n{('dB', '°', '|ΔS|')[m]}" for p, m in cols],
            len(keys),
        )
        cells = []
        for i, (s, g) in enumerate(keys):
            records = grouped[s, g]
            for j, v in enumerate(
                [
                    g + ("  •" if g in self.exclusions else ""),
                    s,
                    self.bases[s, g] + (" *" if (s, g) not in self.confirmed else ""),
                    len(records),
                ]
            ):
                cell = Cell(v)
                if g in self.exclusions:
                    cell.setToolTip("已设置排除频点\n" + self.exclusions[g].text())
                self.matrix.setItem(i, j, cell)
            for j, (p, m) in enumerate(cols, 4):
                r = worst(records, p, m, idx)
                item = Cell(r.stats[p][m][idx] if r else np.nan, (r, p, m))
                if r:
                    tip = (
                        f"{s} · {g} · {r.name} − {r.base}\n{STATS[idx]} · {METRICS[m]}\n"
                        f"最大偏差频率 {r.stats[p][m][6]:.10g} GHz\n{r.diff.coverage()}"
                    )
                    if len(r.diff.f) <= 2:
                        tip += "\n频点过少，不能代表整个频段"
                        item.setText(item.text() + " ⚠")
                    item.setToolTip(tip)
                    cells.append((item, m))
                self.matrix.setItem(i, j, item)
        for m in range(3):
            group = [item for item, k in cells if k == m]
            scale = max((abs(item.number) for item in group), default=0) or 1
            for item in group:
                val = abs(item.number) / scale
                item.setBackground(QColor(255, int(249 - 113 * val), int(233 - 125 * val)))
        self.matrix.finish(self.numeric_font, (2,))
        self.draw_trend(idx)

    def drill(self, i, j):
        item = self.matrix.item(i, j)
        if not item.meta or not item.meta[0]:
            return
        r, p, m = item.meta
        # Inspect the winning trace without changing checkboxes or calibration mode.
        for box, value in (
            (self.group, r.group),
            (self.param, PARAMS[p]),
            (self.layout_mode, self.layout_mode.itemText(1)),
            (self.metric, METRICS[m]),
        ):
            box.blockSignals(True)
            box.setCurrentText(value)
            box.blockSignals(False)
        self.change_group()
        self.tabs.setCurrentIndex(1)
        self.plots.highlight(r.state, r.name)
        self.plots.mark(r.stats[p][m][6])

    def draw_trend(self, idx):
        fig = self.trend.figure
        fig.clear()
        g = self.group.currentText()
        p = self.param.currentIndex()
        records = self.visible_rows
        names = sorted({r.name for r in records}, key=ordering)
        numeric = all(number(n) is not None for n in names)
        for m, ax in enumerate(fig.subplots(1, 2)):
            ax.set_title(
                f"{g}   /   {PARAMS[p]}   {METRICS[m]}   {STATS[idx]}", loc="left", fontsize=10
            )
            for s in self.current_states():
                vals = {r.name: r.stats[p][m][idx] for r in records if r.state == s}
                if vals:
                    x = [number(n) for n in names] if numeric else np.arange(len(names))
                    ax.plot(
                        x,
                        [vals.get(n, np.nan) for n in names],
                        "o-" if s == BEFORE else "s--",
                        color="#2563EB" if s == BEFORE else "#D97706",
                        label=s,
                        ms=4,
                    )
                    if numeric and g.casefold() == "ifbw" and min(x) > 0:
                        ax.set_xscale("log")
                    ax.set_xticks(x, names, rotation=25)
            if ax.lines:
                ax.legend()
            else:
                ax.text(
                    0.5,
                    0.5,
                    "当前项目未纳入任何比较",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_axis_off()
            ax.grid(color="#E7ECF3")
            number_ticks(ax, self.plots.numeric_family)
        self.trend.draw_idle()

    def export(self):
        menu = QMenu(self)
        current = menu.addAction("当前勾选 · 四参数统计")
        detail = menu.addAction("当前勾选 · 逐点幅相差与复数数据")
        all_stats = menu.addAction("全部项目 · 仅勾选配置统计")
        all_stats.setEnabled(bool(self.selected_rows()))
        plot = menu.addAction("当前曲线图片…")
        current.setEnabled(bool(self.visible_rows))
        detail.setEnabled(any(len(r.diff.f) for r in self.visible_rows))
        choice = menu.exec(self.export_button.mapToGlobal(self.export_button.rect().bottomLeft()))
        if not choice:
            return
        if choice == plot:
            canvas = self.trend if self.tabs.currentIndex() == 2 else self.plots.canvas
            path, _ = QFileDialog.getSaveFileName(self, "保存图片", "curves.png", "PNG (*.png)")
            if path:
                try:
                    canvas.figure.savefig(path, dpi=180)
                except (OSError, ValueError, RuntimeError) as exc:
                    QMessageBox.warning(self, "图片保存失败", str(exc))
            return
        rows = self.selected_rows() if choice == all_stats else self.visible_rows
        path, fmt = QFileDialog.getSaveFileName(
            self,
            "导出数据",
            "differences" if choice == detail else "statistics",
            "CSV (*.csv);;Excel (*.xlsx)",
        )
        if path and rows:
            if Path(path).suffix.lower() not in (".csv", ".xlsx"):
                path += ".csv" if "CSV" in fmt else ".xlsx"
            opt = self.opt
            confirmed = frozenset(self.confirmed)
            is_detail = choice == detail
            self.start(
                lambda: save(path, rows, opt, is_detail, confirmed),
                lambda _: self.statusBar().showMessage(f"已保存 {path}"),
                "正在导出…",
            )


def run():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei" if sys.platform == "win32" else "Noto Sans CJK SC", 10))
    app.setStyleSheet(STYLE)
    fonts()
    window = Window()
    window.show()
    if len(sys.argv) > 1:
        QTimer.singleShot(0, lambda: window.open_path(sys.argv[1]))
    sys.exit(app.exec())
