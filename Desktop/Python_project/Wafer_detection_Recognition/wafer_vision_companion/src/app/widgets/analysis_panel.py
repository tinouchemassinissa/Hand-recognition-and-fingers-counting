from PySide6.QtWidgets import QWidget, QFormLayout, QLabel, QVBoxLayout, QFrame
from src.models.result_models import DetectionResult, ColorResult

class AnalysisPanel(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        
        title = QLabel("Deterministic Analysis")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        
        form = QFormLayout()
        
        self.area_lbl = QLabel("-")
        self.circ_lbl = QLabel("-")
        self.radius_lbl = QLabel("-")
        self.conf_lbl = QLabel("-")
        
        form.addRow("Area (px):", self.area_lbl)
        form.addRow("Circularity:", self.circ_lbl)
        form.addRow("Radius (px):", self.radius_lbl)
        form.addRow("Detector Conf:", self.conf_lbl)
        
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        form.addRow(line)
        
        self.color_lbl = QLabel("-")
        self.color_lbl.setStyleSheet("font-weight: bold;")
        self.brightness_lbl = QLabel("-")
        self.hsv_lbl = QLabel("-")
        self.uniformity_lbl = QLabel("-")
        
        form.addRow("Color Class:", self.color_lbl)
        form.addRow("Brightness:", self.brightness_lbl)
        form.addRow("Mean HSV:", self.hsv_lbl)
        form.addRow("Q-Uniformity:", self.uniformity_lbl)
        
        layout.addWidget(title)
        layout.addLayout(form)
        
        # User explicitly flagged importance of this visual boundary in V1
        disclaimer = QLabel(
            "⚠️ Color & uniformity classification strictly "
            "depends on ambient lighting, exposure, and white balance settings. "
            "Results are deterministic but relative."
        )
        disclaimer.setWordWrap(True)
        disclaimer.setStyleSheet("color: #d84315; font-size: 11px; margin-top: 10px;")
        
        layout.addWidget(disclaimer)
        layout.addStretch()
        
        self.setLayout(layout)
        
    def update_metrics(self, det: DetectionResult, col: ColorResult):
        if not det.wafer_detected:
            self.area_lbl.setText("-")
            self.circ_lbl.setText("-")
            self.radius_lbl.setText("-")
            self.conf_lbl.setText("-")
            self.color_lbl.setText("No target")
            self.brightness_lbl.setText("-")
            self.hsv_lbl.setText("-")
            self.uniformity_lbl.setText("-")
            return
            
        self.area_lbl.setText(f"{det.contour_area:.1f}")
        self.circ_lbl.setText(f"{det.circularity:.3f}")
        self.radius_lbl.setText(f"{det.radius_estimate:.1f}")
        self.conf_lbl.setText(f"{det.confidence_score:.2f}")
        
        self.color_lbl.setText(col.color_label)
        self.brightness_lbl.setText(f"{col.brightness:.1f}")
        self.hsv_lbl.setText(f"({col.mean_h:.0f}, {col.mean_s:.0f}, {col.mean_v:.0f})")
        self.uniformity_lbl.setText(f"{col.quadrant_uniformity:.2f}")
