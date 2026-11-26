import sys
import calendar
from math import ceil
from PyQt6.QtWidgets import QApplication, QWidget, QGridLayout, QLabel, QVBoxLayout, QHBoxLayout
from PyQt6.QtCore import Qt
from datetime import date
from manager import TaskManager
from dash import deadline_heatmap, completed_heatmap

DEADLINE_COLORS = [
    "#26344a",  # 0
    "#ffd166",  # 1
    "#ffb347",  # 2
    "#ff8c42",  # 3
    "#ff5d5d",  # 4
    "#ff477e",  # 5
    "#f72585",  # 6
    "#d61c7a",  # 7
    "#b5179e",  # 8
    "#7209b7",  # 9
    "#560bad",  # 10
]

COMPLETED_COLORS = [
    "#26344a",  # 0
    "#b8f2e6",  # 1
    "#7ae582",  # 2
    "#4cd97b",  # 3
    "#2dd881",  # 4
    "#00c853",  # 5
    "#00bfa5",  # 6
    "#00a896",  # 7
    "#008f8c",  # 8
    "#007f7b",  # 9
    "#006d77",  # 10
]


def make_label(text: str, bold: bool = False) -> QLabel:
    label = QLabel(text)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    if bold:
        label.setStyleSheet("font-weight: bold;")
    return label


def make_legend(colors, labels):
    legend = QHBoxLayout()
    legend.setSpacing(10)
    for color, text in zip(colors, labels):
        swatch = QLabel(" ")
        swatch.setFixedSize(12, 12)
        swatch.setStyleSheet(f"background: {color}; border-radius: 3px;")
        item = QHBoxLayout()
        item.setSpacing(4)
        item.addWidget(swatch)
        item.addWidget(QLabel(text))
        wrapper = QWidget()
        wrapper.setLayout(item)
        legend.addWidget(wrapper)
    legend.addStretch()
    return legend


class HeatmapDeadline(QWidget):
    def __init__(self, tasks, year: int, month: int):
        super().__init__()
        self.setWindowTitle(f"Deadline {month}/{year}")

        counts = deadline_heatmap(tasks, year, month)
        max_count = int(counts.max()) if counts.size else 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        total = int(counts.sum())
        title = make_label(f"{month}/{year}  ·  {total} deadline" + ("s" if total != 1 else ""), bold=True)
        layout.addWidget(title)

        grid = QGridLayout()
        grid.setAlignment(Qt.AlignmentFlag.AlignCenter)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        layout.addLayout(grid)

        # tiêu đề thứ, start: thứ 2
        for col, name in enumerate(["M", "T", "W", "T", "F", "S", "S"]):
            grid.addWidget(make_label(name, bold=True), 0, col)

        for row, week in enumerate(calendar.monthcalendar(year, month), start=1):
            for col, day in enumerate(week):
                if day == 0:
                    continue

                n = int(counts[day - 1])
                level = min(n, 4)
                text_color = "#1e1e2e" if level != 0 else "#cdd6f4"

                cell = make_label(f"{day}\n{n}" if n else str(day))
                cell.setMinimumSize(30, 30)
                cell.setMaximumSize(30, 30)
                today_border = "; border: 2px solid #ffffff" if date.today() == date(year, month, day) else ""
                cell.setStyleSheet(
                    f"background-color: {DEADLINE_COLORS[level]};"
                    f"color: {text_color}; border-radius: 3px;{today_border}"
                    )
                cell.setToolTip(f"{n} deadline")
                grid.addWidget(cell, row, col)
        layout.addLayout(make_legend(DEADLINE_COLORS[:5], ["none", "1", "2", "3", "4+"]))

class HeatmapCompleted(QWidget):
    def __init__(self, tasks, year: int, month: int):
        super().__init__()
        self.setWindowTitle(f"Completed {month}/{year}")

        counts = completed_heatmap(tasks, year, month)
        max_count = int(counts.max()) if counts.size else 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        total = int(counts.sum())
        title = make_label(f"{month}/{year}  ·  {total} completed" + (" tasks" if total != 1 else " task"), bold=True)
        layout.addWidget(title)

        grid = QGridLayout()
        grid.setAlignment(Qt.AlignmentFlag.AlignCenter)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        layout.addLayout(grid)

        for col, name in enumerate(["M", "T", "W", "T", "F", "S", "S"]):
            grid.addWidget(make_label(name, bold=True), 0, col)

        # Mỗi tuần là một hàng, số 0 là ô trống của ngày thuộc tháng khác
        for row, week in enumerate(calendar.monthcalendar(year, month), start=1):
            for col, day in enumerate(week):
                if day == 0:
                    continue

                n = int(counts[day - 1])
                level = min(n, 4)
                text_color = "#1e1e2e" if level != 0 else "#cdd6f4"

                cell = make_label(f"{day}\n{n}" if n else str(day))
                cell.setMinimumSize(30, 30)
                cell.setMaximumSize(30, 30)
                today_border = "; border: 2px solid #ffffff" if date.today() == date(year, month, day) else ""
                cell.setStyleSheet(
                    f"background-color: {COMPLETED_COLORS[level]};"
                    f"color: {text_color}; border-radius: 4px;{today_border}"
                    )
                cell.setToolTip(f"{n} completed")
                grid.addWidget(cell, row, col)
        layout.addLayout(make_legend(COMPLETED_COLORS[:5], ["none", "1", "2", "3", "4+"]))


if __name__ == "__main__":
    app = QApplication(sys.argv)

    m = TaskManager()
    m.load_from_csv("C:/Users/vuong/school/2026-2027/editeh/idea2/csvs/tst.csv")

    view = HeatmapDeadline(m.get_all_task(), 2026, 11)
    view.setFixedSize(200,200)
    view.show()
    sys.exit(app.exec())
