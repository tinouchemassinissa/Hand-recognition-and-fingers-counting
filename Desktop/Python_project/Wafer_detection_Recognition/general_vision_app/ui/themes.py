DARK_THEME = """
QMainWindow { background: #0e0e18; }
QWidget { font-family:'Segoe UI'; font-size:13px; color:#d4d4dc; }
QFrame#card { background:#181828; border-radius:10px; border:1px solid #2a2a44; padding:10px; }
QLabel { border:none; background:transparent; }
QPushButton { background:#1a5fb4; color:white; padding:8px 14px;
              font-weight:600; border-radius:6px; border:none; }
QPushButton:hover { background:#2876d4; }
QPushButton#danger { background:#c0392b; }
QPushButton#danger:hover { background:#e74c3c; }
QPushButton#record { background:#b71c1c; }
QPushButton#record:hover { background:#e53935; }
QComboBox { background:#222238; color:white; padding:7px;
            border-radius:5px; border:1px solid #3a3a55; }
QComboBox QAbstractItemView { background:#1c1c30; color:white; }
QSpinBox,QDoubleSpinBox { background:#222238; color:white; padding:5px;
            border-radius:4px; border:1px solid #3a3a55; }
QCheckBox { color:#d4d4dc; spacing:6px; }
QSlider::groove:horizontal { background:#333; height:6px; border-radius:3px; }
QSlider::handle:horizontal { background:#1a5fb4; width:14px; margin:-4px 0; border-radius:7px; }
QScrollArea { border:none; background:transparent; }
"""

LIGHT_THEME = """
QMainWindow { background: #f0f0f5; }
QWidget { font-family:'Segoe UI'; font-size:13px; color:#222; }
QFrame#card { background:#ffffff; border-radius:10px; border:1px solid #ccc; padding:10px; }
QLabel { border:none; background:transparent; color:#222; }
QPushButton { background:#1a5fb4; color:white; padding:8px 14px;
              font-weight:600; border-radius:6px; border:none; }
QPushButton:hover { background:#2876d4; }
QPushButton#danger { background:#c0392b; }
QPushButton#record { background:#b71c1c; }
QComboBox { background:#fff; color:#222; padding:7px;
            border-radius:5px; border:1px solid #bbb; }
QComboBox QAbstractItemView { background:#fff; color:#222; }
QSpinBox,QDoubleSpinBox { background:#fff; color:#222; padding:5px;
            border-radius:4px; border:1px solid #bbb; }
QCheckBox { color:#222; spacing:6px; }
QSlider::groove:horizontal { background:#ccc; height:6px; border-radius:3px; }
QSlider::handle:horizontal { background:#1a5fb4; width:14px; margin:-4px 0; border-radius:7px; }
QScrollArea { border:none; background:transparent; }
"""
