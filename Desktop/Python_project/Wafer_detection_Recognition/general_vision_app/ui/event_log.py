import os
import csv
from datetime import datetime
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QTextEdit, QPushButton
from PySide6.QtCore import Qt


class EventLog(QWidget):
    """Timestamped event log panel with CSV export."""

    def __init__(self, log_dir="data/logs"):
        super().__init__()
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.entries = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        header = QHBoxLayout()
        header.addWidget(QLabel("<b style='color:#7ecbff;'>📋 Event Log</b>"))
        self.export_btn = QPushButton("💾 Export CSV")
        self.export_btn.setFixedWidth(110)
        self.export_btn.setStyleSheet("font-size:11px; padding:4px 8px;")
        self.export_btn.clicked.connect(self.export_csv)
        header.addStretch()
        header.addWidget(self.export_btn)
        layout.addLayout(header)

        self.text = QTextEdit()
        self.text.setReadOnly(True)
        self.text.setMaximumHeight(120)
        self.text.setStyleSheet(
            "background:#0b0b14; color:#00e676; font-family:Consolas; font-size:11px;"
            "border:1px solid #2a2a44; border-radius:4px;"
        )
        layout.addWidget(self.text)

    def log(self, msg: str, level: str = "INFO"):
        ts = datetime.now().strftime("%H:%M:%S")
        color = {"INFO": "#00e676", "ALERT": "#ff5252", "WARN": "#ffa726", "OK": "#66bb6a"}.get(level, "#aaa")
        self.text.append(f"<span style='color:#888;'>[{ts}]</span> "
                         f"<span style='color:{color};'>{msg}</span>")
        self.entries.append((datetime.now().isoformat(), level, msg))
        # Auto-scroll
        sb = self.text.verticalScrollBar()
        sb.setValue(sb.maximum())

    def export_csv(self):
        if not self.entries:
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.log_dir, f"events_{ts}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "level", "message"])
            w.writerows(self.entries)
        self.log(f"Exported {len(self.entries)} events → {path}", "OK")
