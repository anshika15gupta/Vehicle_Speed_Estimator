# Vehicle Speed Estimator

This project is a simple vehicle speed estimator that uses OpenCV to estimate vehicle speed from video frames.

## Features
- Vehicle detection from video file or webcam
- Centroid tracking for speed estimation
- User-defined calibration options
- Optional YOLO-based vehicle detection

## Requirements
- Python 3.10+
- OpenCV
- NumPy

## Setup
1. Create and activate a Python virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. If you want to use YOLO, place the model files in the `models/` folder:
   - `models/yolov4-tiny.cfg`
   - `models/yolov4-tiny.weights`
   - `models/coco.names`

## Run
Run with a video file:
```bash
python src\vehicle_speed_estimator.py --video path\\to\\video.mp4 --fps 30 --meters-per-pixel 0.05
```

If the output looks too zoomed, add display scaling:
```bash
python src\vehicle_speed_estimator.py --video path\\to\\video.mp4 --fps 30 --meters-per-pixel 0.05 --display-scale 0.5
```

For more stable tracking, you can keep object history longer and hold lost objects for a few frames:
```bash
python src\vehicle_speed_estimator.py --video path\\to\\video.mp4 --fps 30 --meters-per-pixel 0.05 --max-history 40 --max-lost 8
```

Run with webcam:
```bash
python src\vehicle_speed_estimator.py --camera 0 --fps 30 --meters-per-pixel 0.05
```

Run with calibration:
```bash
python src\vehicle_speed_estimator.py --video path\\to\\video.mp4 --calibrate --distance-meters 2.0 --fps 30
```

Run with YOLO detection:
```bash
python src\vehicle_speed_estimator.py --video path\\to\\video.mp4 --use-yolo --yolo-config models\\yolov4-tiny.cfg --yolo-weights models\\yolov4-tiny.weights --yolo-classes models\\coco.names --fps 30 --meters-per-pixel 0.05
```

## Calibration
- Set `--fps` to the frame rate of your video.
- Set `--meters-per-pixel` to the real-world meters-per-pixel scale.
  - For example, if 1 meter equals 20 pixels, use `0.05`.
- In `--calibrate` mode, the program shows the first frame and asks you to click two points on a line with a known real-world distance using `--distance-meters`.

## Notes
- Accurate speed estimation requires proper camera angle and scale calibration.
- This demo uses a simple tracking algorithm; for better results, use advanced object detection and tracking models.
