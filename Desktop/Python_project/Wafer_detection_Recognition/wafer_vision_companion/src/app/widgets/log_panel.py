from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QTextEdit

class LogPanel(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        
        title = QLabel("Session Event Log")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        
        self.text_area = QTextEdit()
        self.text_area.setReadOnly(True)
        self.text_area.setMaximumHeight(150)
        
        layout.addWidget(title)
        layout.addWidget(self.text_area)
        
        self.setLayout(layout)
        
    def append_log(self, message: str):
        self.text_area.append(message)
        # Auto-scroll to bottom explicitly allowing rapid updates
        sb = self.text_area.verticalScrollBar()
        sb.setValue(sb.maximum())
