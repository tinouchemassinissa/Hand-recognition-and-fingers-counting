from PySide6.QtWidgets import QWidget, QFormLayout, QLabel, QVBoxLayout
from src.models.result_models import SceneResult

class StatusPanel(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        
        title = QLabel("Scene Synopsis")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        
        form = QFormLayout()
        self.det_label = QLabel("Waiting...")
        self.vis_label = QLabel("Waiting...")
        self.geo_label = QLabel("Waiting...")
        
        self.det_label.setStyleSheet("font-weight: bold;") 
        
        self.summary_label = QLabel("Awaiting initialization.")
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet("font-style: italic; color: #555;")
        
        form.addRow("Detection:", self.det_label)
        form.addRow("Visibility:", self.vis_label)
        form.addRow("Geometry:", self.geo_label)
        
        layout.addWidget(title)
        layout.addLayout(form)
        layout.addWidget(QLabel("Summary:"))
        layout.addWidget(self.summary_label)
        layout.addStretch()
        
        self.setLayout(layout)
        
    def update_status(self, scene: SceneResult):
        self.det_label.setText(scene.detection_status)
        self.vis_label.setText(scene.visibility_status)
        self.geo_label.setText(scene.center_status)
        self.summary_label.setText(scene.summary_text)
        
        if scene.abnormal_flag:
            self.summary_label.setStyleSheet("font-style: italic; color: #d32f2f; font-weight: bold;")
        else:
            self.summary_label.setStyleSheet("font-style: italic; color: #388e3c;")
            
        if "No Wafer" in scene.detection_status:
           self.det_label.setStyleSheet("color: #ffa000; font-weight: bold;")
        else:
           self.det_label.setStyleSheet("color: black; font-weight: bold;")
