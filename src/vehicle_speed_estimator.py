import argparse
import math
from collections import deque

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Vehicle Speed Estimator")
    parser.add_argument("--video", help="Path to input video file")
    parser.add_argument("--camera", type=int, default=None, help="Webcam index (e.g. 0)")
    parser.add_argument("--fps", type=float, default=30.0, help="Frame rate of the video")
    parser.add_argument("--meters-per-pixel", type=float, default=0.05, help="Real-world meters per pixel scale")
    parser.add_argument("--calibrate", action="store_true", help="Practical calibration with two clicks on a known distance line")
    parser.add_argument("--distance-meters", type=float, default=None, help="Real-world distance between calibration points")
    parser.add_argument("--use-yolo", action="store_true", help="Use YOLO object detection for vehicle tracking")
    parser.add_argument("--yolo-config", default="models/yolov4-tiny.cfg", help="Path to YOLO config file")
    parser.add_argument("--yolo-weights", default="models/yolov4-tiny.weights", help="Path to YOLO weights file")
    parser.add_argument("--yolo-classes", default="models/coco.names", help="Path to YOLO class names file")
    parser.add_argument("--yolo-conf", type=float, default=0.5, help="YOLO confidence threshold")
    parser.add_argument("--yolo-nms-thresh", type=float, default=0.4, help="YOLO non-max suppression threshold")
    parser.add_argument("--display-scale", type=float, default=1.0, help="Display scale factor for the output window")
    parser.add_argument("--max-history", type=int, default=30, help="Maximum number of past centroids stored per object")
    parser.add_argument("--max-lost", type=int, default=5, help="Maximum consecutive frames to keep a lost object")
    parser.add_argument("--min-area", type=int, default=2000, help="Minimum contour area for detection")
    parser.add_argument("--show-mask", action="store_true", help="Show the motion mask")
    return parser.parse_args()


def resize_display(frame, scale):
    if scale == 1.0:
        return frame
    return cv2.resize(frame, (0, 0), fx=scale, fy=scale)


def load_class_names(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


VEHICLE_CLASSES = {"bicycle", "car", "motorbike", "bus", "truck", "train", "motorcycle"}


def load_yolo_model(config_path, weights_path):
    net = cv2.dnn.readNetFromDarknet(config_path, weights_path)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i[0] - 1] for i in net.getUnconnectedOutLayers()]
    return net, output_layers


def detect_vehicles_yolo(frame, net, output_layers, class_names, conf_threshold=0.5, nms_threshold=0.4):
    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(output_layers)

    boxes = []
    confidences = []
    class_ids = []

    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = scores[class_id]
            if confidence < conf_threshold:
                continue
            if class_id >= len(class_names):
                continue
            class_name = class_names[class_id]
            if class_name not in VEHICLE_CLASSES:
                continue

            center_x = int(detection[0] * width)
            center_y = int(detection[1] * height)
            w = int(detection[2] * width)
            h = int(detection[3] * height)
            x = max(0, center_x - w // 2)
            y = max(0, center_y - h // 2)

            boxes.append([x, y, w, h])
            confidences.append(float(confidence))
            class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, nms_threshold)
    centroids = []
    detections = []

    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            cx = x + w // 2
            cy = y + h // 2
            centroids.append((cx, cy))
            detections.append((x, y, w, h, class_names[class_ids[i]], confidences[i]))

    return centroids, detections


def calibrate_scale(frame, distance_meters):
    points = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))

    window_name = "Calibration - click 2 points"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse)

    while len(points) < 2:
        display = frame.copy()
        for pt in points:
            cv2.circle(display, pt, 6, (0, 255, 0), -1)
        if len(points) == 1:
            cv2.putText(display, "Click second point", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        else:
            cv2.putText(display, "Click first point", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow(window_name, display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyWindow(window_name)
    if len(points) != 2:
        return None

    dx = points[0][0] - points[1][0]
    dy = points[0][1] - points[1][1]
    pixel_distance = math.hypot(dx, dy)
    if pixel_distance <= 0:
        return None

    return distance_meters / pixel_distance


class ObjectTracker:
    def __init__(self, max_history=20, max_lost=5):
        self.next_id = 1
        self.objects = {}
        self.history = {}
        self.lost = {}
        self.max_history = max_history
        self.max_lost = max_lost

    def update(self, centroids):
        updated_ids = set()

        for centroid in centroids:
            cx, cy = centroid
            best_id = None
            best_dist = float("inf")
            for obj_id, (ox, oy) in self.objects.items():
                if obj_id in updated_ids:
                    continue
                dist = math.hypot(cx - ox, cy - oy)
                if dist < best_dist and dist < 80:
                    best_dist = dist
                    best_id = obj_id
            if best_id is not None:
                self.objects[best_id] = centroid
                self.history[best_id].append(centroid)
                self.lost[best_id] = 0
                updated_ids.add(best_id)
            else:
                self.objects[self.next_id] = centroid
                self.history[self.next_id] = deque([centroid], maxlen=self.max_history)
                self.lost[self.next_id] = 0
                self.next_id += 1

        for obj_id in list(self.objects.keys()):
            if obj_id not in updated_ids:
                self.lost[obj_id] = self.lost.get(obj_id, 0) + 1
                if self.lost[obj_id] > self.max_lost:
                    self.objects.pop(obj_id, None)
                    self.history.pop(obj_id, None)
                    self.lost.pop(obj_id, None)

        return self.objects, self.history


def calculate_speed(point_list, fps, meters_per_pixel):
    if len(point_list) < 2:
        return 0.0

    dx = point_list[-1][0] - point_list[0][0]
    dy = point_list[-1][1] - point_list[0][1]
    pixel_distance = math.hypot(dx, dy)
    time_seconds = (len(point_list) - 1) / fps
    if time_seconds <= 0:
        return 0.0

    meters = pixel_distance * meters_per_pixel
    speed_mps = meters / time_seconds
    return speed_mps * 3.6


def main():
    args = parse_args()
    if args.video is None and args.camera is None:
        raise SystemExit("Use --video path or --camera index")

    if args.video:
        capture = cv2.VideoCapture(args.video)
    else:
        capture = cv2.VideoCapture(args.camera)

    if not capture.isOpened():
        raise SystemExit("Cannot open video source")

    first_frame = None
    if args.calibrate:
        if args.distance_meters is None or args.distance_meters <= 0:
            raise SystemExit("Use --distance-meters with --calibrate to specify the real-world length")
        grabbed, first_frame = capture.read()
        if not grabbed:
            raise SystemExit("Cannot read frame for calibration")
        scale = calibrate_scale(first_frame, args.distance_meters)
        if scale is None:
            raise SystemExit("Calibration failed. Please run again and click two points.")
        args.meters_per_pixel = scale
        print(f"Calibration completed: {args.meters_per_pixel:.6f} meters/pixel")

    yolo_net = None
    yolo_output_layers = None
    yolo_classes = []
    if args.use_yolo:
        yolo_classes = load_class_names(args.yolo_classes)
        yolo_net, yolo_output_layers = load_yolo_model(args.yolo_config, args.yolo_weights)

    background = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=25, detectShadows=True)
    tracker = ObjectTracker(max_history=args.max_history, max_lost=args.max_lost)

    while True:
        if first_frame is not None:
            frame = first_frame
            first_frame = None
        else:
            grabbed, frame = capture.read()
            if not grabbed:
                break

        centroids = []
        detections = []

        if args.use_yolo:
            centroids, detections = detect_vehicles_yolo(frame, yolo_net, yolo_output_layers, yolo_classes, args.yolo_conf, args.yolo_nms_thresh)
            for x, y, w, h, label, confidence in detections:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 180, 255), 2)
                cv2.putText(frame, f"{label} {confidence:.2f}", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        else:
            frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            fg_mask = background.apply(frame_gray)
            fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)[1]
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < args.min_area:
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                cx = x + w // 2
                cy = y + h // 2
                centroids.append((cx, cy))
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 180, 255), 2)

        objects, history = tracker.update(centroids)

        for obj_id, centroid in objects.items():
            points = list(history[obj_id])
            speed_kmh = calculate_speed(points, args.fps, args.meters_per_pixel)
            label = f"ID {obj_id}: {speed_kmh:.1f} km/h"
            cv2.putText(frame, label, (centroid[0] - 40, centroid[1] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.circle(frame, centroid, 3, (0, 255, 0), -1)
            for i in range(1, len(points)):
                cv2.line(frame, points[i - 1], points[i], (255, 0, 0), 2)

        display_frame = resize_display(frame, args.display_scale)
        cv2.imshow("Vehicle Speed Estimator", display_frame)
        if not args.use_yolo and args.show_mask:
            display_mask = resize_display(fg_mask, args.display_scale)
            cv2.imshow("Motion Mask", display_mask)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
