"""
Vision Tracker Pro — Ultimate Edition
YOLOv8 + Motion Detection + Face Detection + Object Counting
+ Screenshot/Recording + Event Log + Thumbnails + Theme Toggle + FPS
+ Multi-Camera Grid View + Email Alerts
Zero-thread QTimer architecture.
"""
import sys, cv2, numpy as np, logging, time, winsound, os
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QLabel, QPushButton, QFrame, QSpinBox, QFormLayout,
                               QDoubleSpinBox, QComboBox, QCheckBox, QSlider, QScrollArea,
                               QListWidget, QAbstractItemView, QDialog, QLineEdit, QDialogButtonBox)
from PySide6.QtCore import Qt, Signal, QPoint, QRect, QTimer
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QMouseEvent
from ultralytics import YOLO

from core.recorder import Recorder
from core.face_detector import FaceDetector
from core.counter import ObjectCounter
from core.mailer import EmailAlerter
from ui.event_log import EventLog
from ui.thumbnails import ThumbnailStrip
from ui.themes import DARK_THEME, LIGHT_THEME

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")

PALETTE = [
    (0,255,80),(255,100,0),(0,180,255),(255,0,180),(180,255,0),
    (0,255,255),(255,255,0),(128,0,255),(255,128,0),(0,128,255),
]

# ─── Motion Detector ────────────────────────────────────────────
class MotionDetector:
    def __init__(self):
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=50, detectShadows=False)
        self.sensitivity = 1.0
        self.min_area = 3000
        self.motion_pct = 0.0
        self.alert_active = False
        self.last_alert_time = 0.0
        self.alert_cooldown = 3.0
        self.motion_regions = []

    def process(self, frame):
        # Downscale for performance
        fh, fw = frame.shape[:2]
        scale = 320.0 / fw
        small = cv2.resize(frame, (320, int(fh * scale)))
        
        fg = self.bg_sub.apply(small)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
        fg = cv2.morphologyEx(fg, cv2.MORPH_DILATE, k, iterations=2)
        
        total = fg.shape[0] * fg.shape[1]
        self.motion_pct = (cv2.countNonZero(fg)/max(total,1)) * 100.0
        
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        self.motion_regions = []
        for c in cnts:
            if cv2.contourArea(c) > (self.min_area / self.sensitivity) * (scale*scale):
                x, y, w, h = cv2.boundingRect(c)
                self.motion_regions.append((int(x/scale), int(y/scale), int(w/scale), int(h/scale)))
                
        thr = 2.0 / self.sensitivity
        triggered = self.motion_pct > thr and len(self.motion_regions) > 0
        now = time.time()
        if triggered and (now - self.last_alert_time) > self.alert_cooldown:
            self.alert_active = True; self.last_alert_time = now
        elif not triggered:
            self.alert_active = False
        return self.alert_active

# ─── Manual Tracker ─────────────────────────────────────────────
class ManualTracker:
    def __init__(self):
        self.t = None; self.active = False; self.bbox = None
    def start(self, frame, bbox):
        self.t = self._make()
        if self.t: self.t.init(frame, bbox); self.bbox = bbox; self.active = True
    def update(self, frame):
        if not self.active or not self.t: return False, None
        try:
            ok, b = self.t.update(frame)
            if ok: self.bbox = tuple(map(int, b)); return True, self.bbox
        except: pass
        self.active = False; return False, None
    def reset(self):
        self.t = None; self.active = False; self.bbox = None
    @staticmethod
    def _make():
        for fn in ("TrackerCSRT_create","TrackerKCF_create","TrackerMIL_create"):
            f = getattr(cv2, fn, None)
            if f:
                try: return f()
                except: pass
        if hasattr(cv2,"legacy"):
            for fn in ("TrackerCSRT_create","TrackerMOSSE_create"):
                f = getattr(cv2.legacy, fn, None)
                if f:
                    try: return f()
                    except: pass
        return None

# ─── Analyzer ───────────────────────────────────────────────────
class VisionAnalyzer:
    def __init__(self, focal=600.0, real_w=10.0):
        self.focal = focal; self.real_w = real_w
    def analyze(self, frame, bbox):
        x,y,w,h = [int(v) for v in bbox]
        fh,fw = frame.shape[:2]
        x,y = max(0,min(x,fw-1)), max(0,min(y,fh-1))
        w,h = max(1,min(w,fw-x)), max(1,min(h,fh-y))
        roi = frame[y:y+h,x:x+w]
        if roi.size==0: return {"shape":"—","color":"—","distance":0.0}
        return {"shape":self._shape(roi),"color":self._color(roi),"distance":(self.real_w*self.focal)/max(w,1)}
    def _shape(self, roi):
        g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _,th = cv2.threshold(cv2.GaussianBlur(g,(5,5),0), 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        cnts,_ = cv2.findContours(cv2.Canny(th,30,100), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts: return "Unknown"
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c)<80: return "Unknown"
        p = cv2.arcLength(c,True); v = len(cv2.approxPolyDP(c,0.04*p,True))
        if v==3: return "Triangle"
        if v==4:
            bx,by,bw,bh = cv2.boundingRect(c)
            return "Square" if 0.85<=bw/max(bh,1)<=1.15 else "Rectangle"
        if v>4:
            circ = (4*3.14159*cv2.contourArea(c))/max(p*p,1)
            return "Circle" if circ>0.65 else "Polygon"
        return "Unknown"
    def _color(self, roi):
        rh,rw = roi.shape[:2]; ctr = roi[rh//4:rh*3//4, rw//4:rw*3//4]
        if ctr.size==0: return "Unknown"
        mh,ms,mv = [float(x) for x in cv2.mean(cv2.cvtColor(ctr,cv2.COLOR_BGR2HSV))[:3]]
        if ms<40: return "Black" if mv<50 else ("White" if mv>200 else "Gray")
        if mv<40: return "Black"
        if mh<10 or mh>165: return "Red"
        if mh<22: return "Orange"
        if mh<35: return "Yellow"
        if mh<78: return "Green"
        if mh<130: return "Blue"
        return "Purple"
    def dist(self, pw): return (self.real_w*self.focal)/max(pw,1)

# ─── Drawable Video Label ───────────────────────────────────────
class VideoLabel(QLabel):
    box_drawn = Signal(tuple)
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter); self.setMinimumSize(640,480)
        self.setStyleSheet("background:#0a0a14; border-radius:6px;")
        self._p0=self._p1=QPoint(); self._drag=False
    def mousePressEvent(self,e):
        if e.button()==Qt.LeftButton: self._p0=e.pos(); self._drag=True
    def mouseMoveEvent(self,e):
        if self._drag: self._p1=e.pos(); self.update()
    def mouseReleaseEvent(self,e):
        if e.button()==Qt.LeftButton and self._drag:
            self._p1=e.pos(); self._drag=False; self.update()
            r=QRect(self._p0,self._p1).normalized(); pm=self.pixmap()
            if pm and r.width()>15 and r.height()>15:
                # Map coordinates from widget size to pixmap size
                pw, ph = pm.width(), pm.height()
                ww, wh = self.width(), self.height()
                ox = (ww - pw) // 2
                oy = (wh - ph) // 2
                
                # Scale from Pixmap size to Original Image size
                # Because we use Qt.SmoothTransformation scaled(), pm is already scaled.
                # Actually, self.pixmap() is the scaled version! 
                # So we just map rect directly.
                img_x = r.x() - ox
                img_y = r.y() - oy
                
                # We need to compute the native frame coordinates since the PM might be scaled.
                # But to keep it simple, we let the UI handle scaled boxes if possible, 
                # or just pass raw. Wait, we usually scale the PM to the widget size.
                self.box_drawn.emit((img_x, img_y, r.width(), r.height()))

    def paintEvent(self,e):
        super().paintEvent(e)
        if self._drag:
            p=QPainter(self); p.setPen(QPen(QColor(0,255,100),2,Qt.DashLine))
            p.drawRect(QRect(self._p0,self._p1).normalized())

# ─── Camera Prober ──────────────────────────────────────────────
def probe_cameras(mx=5):
    good=[]
    for i in range(mx):
        for bk in (cv2.CAP_DSHOW, cv2.CAP_ANY):
            try:
                c=cv2.VideoCapture(i,bk)
                if c.isOpened():
                    ok,f=c.read(); c.release()
                    if ok and f is not None and np.mean(f)>1: good.append(i); break
                else: c.release()
            except: pass
    return good

# ─── Email Config Dialog ────────────────────────────────────────
class EmailDialog(QDialog):
    def __init__(self, alerter, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Email Alert Configuration")
        self.alerter = alerter
        self.resize(350, 200)

        layout = QFormLayout(self)
        self.recipient = QLineEdit(alerter.recipient)
        self.sender = QLineEdit(alerter.sender)
        self.sender.setPlaceholderText("your_email@gmail.com")
        self.password = QLineEdit(alerter.password)
        self.password.setPlaceholderText("Gmail App Password")
        self.password.setEchoMode(QLineEdit.Password)

        layout.addRow("Recipient Email:", self.recipient)
        layout.addRow("Sender Email:", self.sender)
        layout.addRow("App Password:", self.password)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addRow(btns)

    def accept(self):
        self.alerter.recipient = self.recipient.text()
        self.alerter.sender = self.sender.text()
        self.alerter.password = self.password.text()
        super().accept()

# ═══════════════════════ MAIN WINDOW ════════════════════════════
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vision Tracker Pro — Ultimate Edition")
        self.resize(1250, 780)
        self.dark_mode = True
        self.setStyleSheet(DARK_THEME)

        self.caps = []
        self.tracker = ManualTracker()
        self.analyzer = VisionAnalyzer()
        self.motion_det = MotionDetector()
        self.face_det = FaceDetector()
        self.counter = ObjectCounter()
        self.recorder = Recorder()
        self.alerter = EmailAlerter()

        self.last_frame = None
        self.yolo_enabled = True
        self.motion_enabled = True
        self.conf_threshold = 0.45
        self.last_detections = []
        self.frame_count = 0
        self.alert_flash = False
        self.alert_flash_count = 0
        self.fps = 0.0
        self.last_tick = time.time()
        self.thumb_cooldown = 0
        
        self.grid_scale = 1.0 # Used to map bounding boxes

        self._build_ui()
        QApplication.processEvents()

        logging.info("Loading YOLOv8n...")
        self.event_log.log("Loading AI model...", "WARN")
        self.yolo = YOLO("yolov8n.pt")
        self.event_log.log("YOLOv8n loaded ✓", "OK")

        cams = probe_cameras()
        self._fill_cam_list(cams)
        if cams:
            self.cam_list.setCurrentRow(0)
            self._apply_cameras()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)

    def _build_ui(self):
        root = QHBoxLayout()
        cw = QWidget(); cw.setLayout(root); self.setCentralWidget(cw)

        # ── LEFT COLUMN ──
        left = QVBoxLayout()
        left.addWidget(QLabel("<span style='font-size:15px;font-weight:bold;color:#7ecbff;'>"
                              "🎬 Live Feed</span> <span style='color:#888;'>"
                              "AI detects objects • Click & drag for manual track</span>"))
        self.video = VideoLabel()
        self.video.box_drawn.connect(self._on_box)
        left.addWidget(self.video, stretch=1)

        bottom = QHBoxLayout()
        self.det_bar = QLabel("Objects: 0")
        self.det_bar.setStyleSheet("color:#aaa; font-size:12px;")
        self.fps_lbl = QLabel("FPS: --")
        self.fps_lbl.setStyleSheet("color:#aaa; font-size:12px;")
        bottom.addWidget(self.det_bar)
        bottom.addStretch()
        bottom.addWidget(self.fps_lbl)
        left.addLayout(bottom)

        left.addWidget(QLabel("<b style='color:#888;font-size:11px;'>Recent Detections:</b>"))
        self.thumbs = ThumbnailStrip(max_items=5)
        left.addWidget(self.thumbs)

        self.event_log = EventLog()
        left.addWidget(self.event_log)
        root.addLayout(left, stretch=3)

        # ── RIGHT COLUMN (scrollable) ──
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        right_w = QWidget()
        right = QVBoxLayout(right_w)
        right.setSpacing(8)
        scroll.setWidget(right_w)

        self.status = QLabel("⏳ Starting...")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color:#ffa726; font-weight:bold; font-size:13px; padding:4px;")
        right.addWidget(self.status)

        # ── AI Detection card ──
        c0 = QFrame(); c0.setObjectName("card"); f0 = QFormLayout(c0)
        f0.addRow(QLabel("<b style='color:#ff9800;font-size:13px;'>🤖 AI Detection</b>"))
        self.chk_yolo = QCheckBox("YOLO Detection"); self.chk_yolo.setChecked(True)
        self.chk_yolo.toggled.connect(lambda v: setattr(self,'yolo_enabled',v))
        f0.addRow(self.chk_yolo)
        self.chk_face = QCheckBox("Face Detection"); self.chk_face.setChecked(False)
        self.chk_face.toggled.connect(lambda v: setattr(self.face_det,'enabled',v))
        f0.addRow(self.chk_face)
        sl = QSlider(Qt.Horizontal); sl.setRange(10,90); sl.setValue(45)
        self.conf_lbl = QLabel("45%")
        sl.valueChanged.connect(lambda v: (setattr(self,'conf_threshold',v/100), self.conf_lbl.setText(f"{v}%")))
        row = QHBoxLayout(); row.addWidget(sl); row.addWidget(self.conf_lbl)
        w = QWidget(); w.setLayout(row)
        f0.addRow("Confidence:", w)
        right.addWidget(c0)

        # ── Motion card ──
        cm = QFrame(); cm.setObjectName("card"); fm = QFormLayout(cm)
        fm.addRow(QLabel("<b style='color:#f44336;font-size:13px;'>🚨 Motion Alert</b>"))
        self.chk_motion = QCheckBox("Enable"); self.chk_motion.setChecked(True)
        self.chk_motion.toggled.connect(lambda v: setattr(self,'motion_enabled',v))
        fm.addRow(self.chk_motion)
        
        self.chk_email = QCheckBox("Email Notifications"); self.chk_email.setChecked(False)
        self.chk_email.toggled.connect(self._toggle_email)
        fm.addRow(self.chk_email)
        
        ss = QSlider(Qt.Horizontal); ss.setRange(1,20); ss.setValue(10)
        self.sens_lbl = QLabel("1.0x")
        ss.valueChanged.connect(lambda v: (setattr(self.motion_det,'sensitivity',v/10), self.sens_lbl.setText(f"{v/10:.1f}x")))
        sr = QHBoxLayout(); sr.addWidget(ss); sr.addWidget(self.sens_lbl)
        sw = QWidget(); sw.setLayout(sr)
        fm.addRow("Sensitivity:", sw)
        self.motion_bar = QLabel("Motion: 0.0%")
        self.motion_bar.setStyleSheet("color:#aaa; font-size:12px;")
        fm.addRow(self.motion_bar)
        right.addWidget(cm)

        # ── Object counter card ──
        cc = QFrame(); cc.setObjectName("card"); fc = QFormLayout(cc)
        fc.addRow(QLabel("<b style='color:#4caf50;font-size:13px;'>📊 Unique Objects</b>"))
        self.counter_lbl = QLabel("No unique detections yet.")
        self.counter_lbl.setWordWrap(True)
        self.counter_lbl.setStyleSheet("font-size:12px;")
        fc.addRow(self.counter_lbl)
        rst_c = QPushButton("Reset Counts")
        rst_c.setStyleSheet("font-size:11px; padding:4px;")
        rst_c.clicked.connect(lambda: (self.counter.reset(), self.counter_lbl.setText("Counts reset.")))
        fc.addRow(rst_c)
        right.addWidget(cc)

        # ── Manual track card ──
        c1 = QFrame(); c1.setObjectName("card"); f1 = QFormLayout(c1)
        f1.addRow(QLabel("<b style='color:#7ecbff;font-size:13px;'>🎯 Manual Track</b>"))
        self.s_shape = QLabel("—"); self.s_color = QLabel("—"); self.s_dist = QLabel("—")
        for l in (self.s_shape,self.s_color,self.s_dist):
            l.setStyleSheet("font-weight:bold; font-size:13px;")
        f1.addRow("Shape:", self.s_shape)
        f1.addRow("Color:", self.s_color)
        f1.addRow("Distance:", self.s_dist)
        right.addWidget(c1)

        # ── Multi-Cam & Settings card ──
        c2 = QFrame(); c2.setObjectName("card"); f2 = QFormLayout(c2)
        f2.addRow(QLabel("<b style='color:#7ecbff;font-size:13px;'>⚙️ Cameras & Settings</b>"))
        
        self.cam_list = QListWidget()
        self.cam_list.setSelectionMode(QAbstractItemView.MultiSelection)
        self.cam_list.setFixedHeight(65)
        self.cam_list.setStyleSheet("background:#222238; color:white; border-radius:4px;")
        f2.addRow("Cameras:", self.cam_list)
        
        apl_btn = QPushButton("Apply Cameras (Grid)")
        apl_btn.setStyleSheet("font-size:11px; padding:4px;")
        apl_btn.clicked.connect(self._apply_cameras)
        f2.addRow("", apl_btn)
        
        self.sp_focal = QSpinBox(); self.sp_focal.setRange(100,3000); self.sp_focal.setValue(600)
        self.sp_focal.valueChanged.connect(lambda: setattr(self.analyzer,'focal',self.sp_focal.value()))
        f2.addRow("Focal (px):", self.sp_focal)
        self.sp_width = QDoubleSpinBox(); self.sp_width.setRange(0.1,500); self.sp_width.setValue(10.0)
        self.sp_width.setSuffix(" cm")
        self.sp_width.valueChanged.connect(lambda: setattr(self.analyzer,'real_w',self.sp_width.value()))
        f2.addRow("Object W:", self.sp_width)
        right.addWidget(c2)

        # ── Action buttons ──
        btn_row = QHBoxLayout()
        self.snap_btn = QPushButton("📸 Screenshot")
        self.snap_btn.clicked.connect(self._screenshot)
        btn_row.addWidget(self.snap_btn)
        self.rec_btn = QPushButton("⏺ Record")
        self.rec_btn.setObjectName("record")
        self.rec_btn.clicked.connect(self._toggle_record)
        btn_row.addWidget(self.rec_btn)
        right.addLayout(btn_row)

        btn_row2 = QHBoxLayout()
        self.theme_btn = QPushButton("🌙 Light Mode")
        self.theme_btn.clicked.connect(self._toggle_theme)
        btn_row2.addWidget(self.theme_btn)
        rst_btn = QPushButton("🔄 Reset Track")
        rst_btn.setObjectName("danger")
        rst_btn.clicked.connect(self._reset)
        btn_row2.addWidget(rst_btn)
        right.addLayout(btn_row2)

        right.addStretch()
        root.addWidget(scroll, stretch=1)

    # ─── Camera ─────────────────────────────────────────────────
    def _fill_cam_list(self, indices):
        self.cam_list.clear()
        if not indices:
            self.cam_list.addItem("No cameras found")
            self.status.setText("❌ No cameras."); self.event_log.log("No cameras found","ALERT")
        else:
            for i in indices: self.cam_list.addItem(f"Camera {i}")

    def _apply_cameras(self):
        selected = [int(item.text().split()[1]) for item in self.cam_list.selectedItems() if "Camera" in item.text()]
        if not selected:
            self.status.setText("⚠️ Select at least one camera!"); return
            
        for cap in self.caps:
            if cap.isOpened(): cap.release()
        self.caps = []
        
        for idx in selected:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened(): cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                self.caps.append(cap)
                self.event_log.log(f"Camera {idx} opened","OK")
            else:
                self.event_log.log(f"Camera {idx} failed","ALERT")
                
        self.tracker.reset()
        if self.caps:
            self.status.setText(f"✅ {len(self.caps)} Camera(s) active")
            self.status.setStyleSheet("color:#66bb6a; font-weight:bold; font-size:13px; padding:4px;")

    def _build_mosaic(self, frames):
        """Tile frames into a single image grid."""
        if len(frames) == 1:
            return frames[0]
        # Resize all frames to 640x480 to keep mosaic manageable
        resized = [cv2.resize(f, (640, 480)) for f in frames]
        if len(frames) == 2:
            return np.hstack(resized)
        if len(frames) == 3:
            # pad 4th
            resized.append(np.zeros((480, 640, 3), dtype=np.uint8))
        top = np.hstack([resized[0], resized[1]])
        bot = np.hstack([resized[2], resized[3]])
        return np.vstack([top, bot])

    # ─── Actions ────────────────────────────────────────────────
    def _toggle_email(self, on):
        if not on:
            self.alerter.enabled = False; return
            
        dlg = EmailDialog(self.alerter, self)
        if dlg.exec():
            self.alerter.enabled = True
            self.event_log.log(f"Email alerts configured for {self.alerter.recipient}", "INFO")
        else:
            self.chk_email.setChecked(False)

    def _screenshot(self):
        if self.last_frame is not None:
            path = self.recorder.screenshot(self.last_frame)
            self.event_log.log(f"Screenshot → {path}", "OK")

    def _toggle_record(self):
        if self.recorder.recording:
            path = self.recorder.stop_recording()
            self.rec_btn.setText("⏺ Record")
            self.rec_btn.setStyleSheet("")
            self.event_log.log(f"Recording saved → {path}", "OK")
        else:
            if self.last_frame is not None:
                self.recorder.start_recording(self.last_frame)
                self.rec_btn.setText("⏹ Stop Rec")
                self.rec_btn.setStyleSheet("background:#e53935; color:white;")
                self.event_log.log("Recording started...", "WARN")

    def _toggle_theme(self):
        self.dark_mode = not self.dark_mode
        QApplication.instance().setStyleSheet(DARK_THEME if self.dark_mode else LIGHT_THEME)
        self.theme_btn.setText("🌙 Light Mode" if self.dark_mode else "☀️ Dark Mode")
        self.event_log.log(f"Theme → {'Dark' if self.dark_mode else 'Light'}", "INFO")

    def _on_box(self, bbox):
        if self.last_frame is not None:
            # Box coords from VideoLabel are scaled to Pixmap size.
            # Convert back to native mosaic frame size:
            pm = self.video.pixmap()
            if not pm: return
            sx = self.last_frame.shape[1] / pm.width()
            sy = self.last_frame.shape[0] / pm.height()
            nbx = (int(bbox[0]*sx), int(bbox[1]*sy), int(bbox[2]*sx), int(bbox[3]*sy))
            
            self.tracker.start(self.last_frame, nbx)
            self.status.setText("🎯 Tracking locked!")
            self.status.setStyleSheet("color:#66bb6a; font-weight:bold; font-size:13px; padding:4px;")
            self.event_log.log("Manual tracking started", "OK")

    def _reset(self):
        self.tracker.reset()
        for l in (self.s_shape,self.s_color,self.s_dist): l.setText("—")
        self.status.setText("🔄 Track cleared."); self.event_log.log("Track reset","INFO")

    # ─── Frame loop ─────────────────────────────────────────────
    def _tick(self):
        if not self.caps: return
        
        frames = []
        for cap in self.caps:
            if cap.isOpened():
                ok, f = cap.read()
                if ok and f is not None: frames.append(f)
        if not frames: return

        frame = self._build_mosaic(frames)

        now = time.time()
        dt = now - self.last_tick
        self.fps = 1.0/dt if dt > 0 else 0
        self.last_tick = now

        self.last_frame = frame.copy()
        vis = frame.copy()
        self.frame_count += 1

        # ── YOLO (Tracking Mode enabled!) ──
        if self.yolo_enabled and self.frame_count % 3 == 0:
            results = self.yolo.track(frame, conf=self.conf_threshold, persist=True, verbose=False)
            self.last_detections = []
            for r in results:
                for box in r.boxes:
                    x1,y1,x2,y2 = [int(v) for v in box.xyxy[0].tolist()]
                    conf = float(box.conf[0]); cls_id = int(box.cls[0])
                    obj_id = int(box.id[0]) if box.id is not None else -1
                    label = self.yolo.names.get(cls_id, f"cls_{cls_id}")
                    self.last_detections.append((x1,y1,x2,y2,conf,label,cls_id,obj_id))
                    
            if self.last_detections:
                self.counter.update(self.last_detections)
                self.thumb_cooldown += 1
                if self.thumb_cooldown % 10 == 0:
                    d = self.last_detections[0]
                    self.thumbs.add_detection(frame, d[:4], d[5])
                summary = self.counter.get_summary()
                top5 = list(summary.items())[:5]
                txt = " | ".join(f"{k}: {v}" for k,v in top5)
                self.counter_lbl.setText(txt if txt else "—")

        # Draw YOLO boxes (Runs every frame using cache)
        for (x1,y1,x2,y2,conf,label,cls_id,obj_id) in self.last_detections:
            col = PALETTE[cls_id % len(PALETTE)]
            cv2.rectangle(vis,(x1,y1),(x2,y2),col,2)
            t = f"{label} #{obj_id} {conf:.0%}" if obj_id != -1 else f"{label} {conf:.0%}"
            (tw,th),_ = cv2.getTextSize(t,cv2.FONT_HERSHEY_SIMPLEX,0.55,1)
            cv2.rectangle(vis,(x1,y1-th-10),(x1+tw+6,y1),col,-1)
            cv2.putText(vis,t,(x1+3,y1-5),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,0),1)
            pw = x2-x1; d = self.analyzer.dist(pw)
            cv2.putText(vis,f"~{d:.0f}cm",(x1,y2+18),cv2.FONT_HERSHEY_SIMPLEX,0.5,col,1)
            
        self.det_bar.setText(f"Active Objects: {len(self.last_detections)}")

        # ── Face detection (Time-sliced to Frame 1) ──
        if self.frame_count % 3 == 1:
            self.face_det.detect(frame)
            
        # Draw Face boxes (Runs every frame using cache)
        for (fx,fy,fw,fh) in self.face_det.faces:
            cv2.rectangle(vis,(fx,fy),(fx+fw,fy+fh),(255,200,0),2)
            cv2.putText(vis,"Face",(fx,fy-5),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,200,0),2)

        # ── Motion (Time-sliced to Frame 2) ──
        if self.motion_enabled:
            if self.frame_count % 3 == 2:
                self.motion_det.process(frame)
                
            self.motion_bar.setText(f"Motion: {self.motion_det.motion_pct:.1f}%")
            
            # Draw Motion boxes (Runs every frame using cache)
            for (mx,my,mw,mh) in self.motion_det.motion_regions:
                cv2.rectangle(vis,(mx,my),(mx+mw,my+mh),(0,0,255),1)
                
            if self.motion_det.alert_active:
                self.alert_flash_count += 1
                if self.alert_flash_count % 6 < 3:
                    cv2.rectangle(vis,(0,0),(vis.shape[1]-1,vis.shape[0]-1),(0,0,255),6)
                    cv2.putText(vis,"!! MOTION ALERT !!",(vis.shape[1]//2-160,40),cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,0,255),3)
                if not self.alert_flash:
                    try: winsound.Beep(1000,200)
                    except: pass
                    self.event_log.log("MOTION DETECTED!","ALERT")
                    
                    if self.alerter.enabled:
                        path = self.recorder.screenshot(vis)
                        self.alerter.send_alert("Vision Tracker - MOTION DETECTED", "Motion was detected on the camera feed. See attached frame.", attachment_path=path)
                        self.event_log.log(f"Email sent to {self.alerter.recipient}", "OK")
                
                self.alert_flash = True
                self.motion_bar.setStyleSheet("color:#f44336; font-weight:bold; font-size:12px;")
            else:
                self.alert_flash = False; self.alert_flash_count = 0
                self.motion_bar.setStyleSheet("color:#aaa; font-size:12px;")

        # ── Manual tracker ──
        if self.tracker.active:
            ok, bbox = self.tracker.update(frame)
            if ok:
                x,y,w,h = bbox
                cv2.rectangle(vis,(x,y),(x+w,y+h),(255,0,255),2)
                L = min(w,h)//4
                for cx,cy in [(x,y),(x+w,y),(x,y+h),(x+w,y+h)]:
                    dx = L if cx==x else -L; dy = L if cy==y else -L
                    cv2.line(vis,(cx,cy),(cx+dx,cy),(255,200,0),3)
                    cv2.line(vis,(cx,cy),(cx,cy+dy),(255,200,0),3)
                m = self.analyzer.analyze(frame, bbox)
                cv2.putText(vis,f"[TRACK] {m['shape']} / {m['color']}",(x,y-8),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,0,255),2)
                self.s_shape.setText(m["shape"]); self.s_color.setText(m["color"]); self.s_dist.setText(f"{m['distance']:.1f} cm")
            else:
                self.event_log.log("Manual tracking lost","WARN"); self.tracker.reset()

        # ── FPS overlay ──
        cv2.putText(vis, f"FPS: {self.fps:.0f}", (vis.shape[1]-120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        # ── Recording ──
        if self.recorder.recording:
            self.recorder.write_frame(vis)
            cv2.circle(vis, (20, 20), 8, (0,0,255), -1)

        # ── Display ──
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        fh,fw,ch = rgb.shape
        qimg = QImage(rgb.data,fw,fh,ch*fw,QImage.Format_RGB888)
        
        # Scaling image into UI natively preserving aspect ratios
        pixmap = QPixmap.fromImage(qimg).scaled(self.video.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation)
        self.video.setPixmap(pixmap)
        self.fps_lbl.setText(f"FPS: {self.fps:.0f}")

    def closeEvent(self, e):
        self.timer.stop()
        if self.recorder.recording: self.recorder.stop_recording()
        for cap in self.caps:
            if cap.isOpened(): cap.release()
        e.accept()

# ─── Entry ──────────────────────────────────────────────────────
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_THEME)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
