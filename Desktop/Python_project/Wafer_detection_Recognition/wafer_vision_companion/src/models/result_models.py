from dataclasses import dataclass, field

@dataclass
class CameraState:
    camera_index: int = 0
    connected: bool = False
    running: bool = False
    error_message: str = ""

@dataclass
class DetectionResult:
    # All fields default to "No Wafer" state safely
    wafer_detected: bool = False
    contour_found: bool = False
    contour_area: float = 0.0
    circularity: float = 0.0
    centroid_x: int = 0
    centroid_y: int = 0
    ellipse_major: float = 0.0
    ellipse_minor: float = 0.0
    radius_estimate: float = 0.0
    mask_coverage: float = 0.0
    touches_boundary: bool = False
    confidence_score: float = 0.0

@dataclass
class GeometryResult:
    frame_center_x: int = 0
    frame_center_y: int = 0
    offset_x: int = 0
    offset_y: int = 0
    offset_distance: float = 0.0
    centered: bool = False
    clipped: bool = False
    size_status: str = "N/A"
    geometry_status: str = "N/A"

@dataclass
class ColorResult:
    mean_r: float = 0.0
    mean_g: float = 0.0
    mean_b: float = 0.0
    mean_h: float = 0.0
    mean_s: float = 0.0
    mean_v: float = 0.0
    brightness: float = 0.0
    color_std: float = 0.0
    quadrant_uniformity: float = 0.0
    color_label: str = "None"

@dataclass
class SceneResult:
    detection_status: str = "No Wafer"
    center_status: str = "N/A"
    visibility_status: str = "N/A"
    abnormal_flag: bool = False
    summary_text: str = ""

@dataclass
class CaptureRecord:
    timestamp: str = ""
    camera_index: int = -1
    raw_image_path: str = ""
    overlay_image_path: str = ""
    detection_result: DetectionResult = field(default_factory=DetectionResult)
    geometry_result: GeometryResult = field(default_factory=GeometryResult)
    color_result: ColorResult = field(default_factory=ColorResult)
    scene_result: SceneResult = field(default_factory=SceneResult)
