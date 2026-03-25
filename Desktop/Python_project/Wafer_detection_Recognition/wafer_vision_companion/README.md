# Wafer Vision Companion

Professional PySide6 desktop application for real-time wafer localization, deterministic geometry and color analysis, and capture logging.

## Capabilities
- **Live Webcam Preview:** Asynchronous multi-threaded camera acquisition utilizing strict PySide6 Signal/Slot structures.
- **Wafer Localization:** Deterministic OpenCV contour finding, edge clipping detection, and automated position scaling.
- **Deterministic Color Analysis:** Accurately masks and tests wafer surfaces for HSV/RGB stability independently of noisy background contamination.
- **Data Persistence:** Robust capture and CSV logging mechanisms bounded to single explicit session lifetimes.
- **AI-Ready Extensibility:** Modular service boundaries decouple classical CV logic from the view layer, enabling immediate drop-in of future ML network topologies.

## Non-Goals
- **Metrology:** This tool offers deterministic relative offsets. It does not replace calibrated factory metrology instruments.
- **Absolute Material Identification:** Color labels depend entirely on local lighting conditions, exposure metrics, and white balance settings.

## Installation
Ensure you have Python 3.9+ installed and active in your environment.
```bash
pip install -r requirements.txt
```

## Launch
Navigate to the root directory and execute:
```bash
python main.py
```

## Main Folder Structure
- `config/app_config.json`: Master configurations, logic bounds, and camera targeting behavior.
- `data/captures/`: Saved high-fidelity images.
- `data/overlays/`: Visual inspection captures with UI data traced.
- `data/logs/`: Session-based `.csv` data outputs.
- `src/`: Core logic split into `app`, `vision`, `camera`, `services`, and `models`.
- `tests/`: Automated `pytest` validators safely guarding explicit model states against exceptions.

## Testing
```bash
pytest tests/
```

## Troubleshooting
- **Camera Freezing on Launch**: Verify connected hardware and check `config/app_config.json` to alter the `default_index` sequentially alongside valid `fallback_indices` integers.
- **Wafer Not Detecting**: Tweak parameterized constraints notably `scoring_weights` and `contour.min_area` limits depending on your lens focal distance inside the configuration payload.

## Roadmap (V2 Upgrades)
1. **AI Detector Pipeline:** Replace current analytical contour physics engine effortlessly with YOLO or MobileNet inference models without touching UI modules.
2. **AI Auto-Classifier:** Route HSV color dictionaries directly into a bounded auto-encoder to detect absolute anomalies instead of arbitrary deterministic color buckets.
3. **Enterprise Connectivity:** Exchange local session CSV appending with direct structured SQL mappings bridging `capture_service.py` to centralized factories.
