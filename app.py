# app.py
import threading
import time
import os
import io
import logging
from typing import Optional, Tuple, List, Dict

from flask import Flask, render_template, Response, jsonify, request, url_for, send_from_directory, abort
import cv2
import numpy as np

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# ---------- Configuration ----------
CAM_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MJPEG_BOUNDARY = b'--frame'
RECORDINGS_DIR = os.path.join('static', 'recordings')
DETECT_EVERY_N_FRAMES = 8  # run detector every N frames
# -----------------------------------

# ensure recordings dir
os.makedirs(RECORDINGS_DIR, exist_ok=True)

# ---------- Global state ----------
camera_lock = threading.Lock()
latest_frame = None            # raw BGR numpy array
camera_thread = None
camera_running = False

tracker_lock = threading.Lock()
tracker = None                 # cv2.Tracker instance
tracker_type = "CSRT"         # default
tracking_enabled = False

# Motion detection
bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True)
motion_box: Optional[Tuple[int, int, int, int]] = None

# Detector (MobileNet-SSD) state
models_dir = os.path.join('static', 'models')
prototxt_path = os.path.join(models_dir, 'MobileNetSSD_deploy.prototxt')
model_path = os.path.join(models_dir, 'MobileNetSSD_deploy.caffemodel')
net = None
detector_enabled = False
CLASSES = [
    "background","aeroplane","bicycle","bird","boat","bottle","bus","car","cat","chair",
    "cow","diningtable","dog","horse","motorbike","person","pottedplant","sheep","sofa","train","tvmonitor"
]
COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))

frame_counter = 0
last_detections: List[Dict] = []  # list of dicts: {'class': name, 'box': (x,y,w,h), 'conf': float}
# -----------------------------------


def create_tracker_by_name(name: str):
    name = name.upper()
    # Some OpenCV builds use cv2.TrackerX_create, others have classes under cv2.TrackerX_create
    if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, f"Tracker{name}_create"):
        return getattr(cv2.legacy, f"Tracker{name}_create")()
    if hasattr(cv2, f"Tracker{name}_create"):
        return getattr(cv2, f"Tracker{name}_create")()
    # fallback try-constructors (OpenCV 4.5+ often exposes cv2.TrackerCSRT_create)
    try:
        return getattr(cv2, f"Tracker{name}_create")()
    except Exception:
        raise ValueError(f"Unsupported tracker type: {name}")


def try_load_detector():
    """Attempt to load MobileNet-SSD if files exist."""
    global net, detector_enabled
    if os.path.exists(prototxt_path) and os.path.exists(model_path):
        try:
            net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
            detector_enabled = True
            logging.info("MobileNet-SSD detector loaded.")
        except Exception as e:
            logging.exception("Failed to load detector: %s", e)
            detector_enabled = False
    else:
        logging.warning("Detector model files missing. Detector disabled. Place prototxt and caffemodel in %s", models_dir)
        detector_enabled = False


def camera_loop(camera_index=CAM_INDEX):
    global latest_frame, camera_running
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        logging.error(f"Unable to open camera index {camera_index}")
        camera_running = False
        return

    logging.info("Camera thread started.")
    while camera_running:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        # resize, then mirror the frame for "mirror mode"
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        frame = cv2.flip(frame, 1)  # <-- mirror horizontally

        with camera_lock:
            latest_frame = frame.copy()

        time.sleep(0.01)

    cap.release()
    logging.info("Camera thread stopped.")


def start_camera():
    global camera_thread, camera_running
    if camera_running:
        return
    camera_running = True
    camera_thread = threading.Thread(target=camera_loop, daemon=True)
    camera_thread.start()
    time.sleep(0.2)


def stop_camera():
    global camera_running
    camera_running = False


def run_detector_on_frame(frame):
    """Run detector (if enabled) and return list of detections."""
    if not detector_enabled or net is None:
        return []
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
    net.setInput(blob)
    detections = net.forward()
    results = []
    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        if conf < 0.45:
            continue
        idx = int(detections[0, 0, i, 1])
        if idx >= len(CLASSES):
            continue
        label = CLASSES[idx]
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")
        # clamp
        startX, startY = max(0, startX), max(0, startY)
        endX, endY = min(w - 1, endX), min(h - 1, endY)
        results.append({"class": label, "conf": conf, "box": (startX, startY, endX - startX, endY - startY)})
    return results


def process_frame_and_track():
    """
    Main frame processing:
    - motion detection & tracker update
    - optional detector inference (every N frames)
    - draws tracker box and label if detection present
    """
    global motion_box, tracker, tracking_enabled, bg_subtractor
    global frame_counter, last_detections

    with camera_lock:
        frame = None if latest_frame is None else latest_frame.copy()

    if frame is None:
        blank = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        _, jpeg = cv2.imencode('.jpg', blank)
        return jpeg.tobytes()

    display = frame.copy()

    # run detector occasionally (if enabled)
    frame_counter += 1
    if detector_enabled and frame_counter % DETECT_EVERY_N_FRAMES == 0:
        try:
            last_detections = run_detector_on_frame(frame)
        except Exception as e:
            logging.exception("Detector error: %s", e)
            last_detections = []

    # If we have an active tracker, update it and draw box
    object_label = None
    if tracking_enabled and tracker is not None:
        try:
            ok, bbox = tracker.update(display)
            if ok:
                x, y, w, h = [int(v) for v in bbox]
                # draw tracking rectangle
                cv2.rectangle(display, (x, y), (x + w, y + h), (48, 209, 88), 2)
                # try to match tracker bbox with detection to name object
                object_label = match_tracker_to_detections((x, y, w, h), last_detections)
                label_text = f"{object_label}" if object_label else f"Tracking ({tracker_type})"
                cv2.putText(display, label_text, (x, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (48, 209, 88), 2)
            else:
                cv2.putText(display, "Tracker lost — re-detecting", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 180, 60), 2)
                with tracker_lock:
                    tracker = None
                    tracking_enabled = False
        except Exception as e:
            logging.exception("Error during tracker update: %s", e)
            with tracker_lock:
                tracker = None
                tracking_enabled = False

    # If not tracking, do motion detection to init tracker
    if not tracking_enabled:
        fg_mask = bg_subtractor.apply(frame)
        _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
        clean = cv2.morphologyEx(clean, cv2.MORPH_DILATE, kernel, iterations=2)

        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_area = 0
        best_box = None
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 400:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if area > max_area:
                max_area = area
                best_box = (x, y, w, h)

        if best_box is not None:
            x, y, w, h = best_box
            cv2.rectangle(display, (x, y), (x + w, y + h), (255, 140, 0), 2)
            cv2.putText(display, "Motion detected — initializing tracker", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 140, 0), 2)
            # If detector saw objects overlapping this motion box, prefer that detection bbox
            matched_det = None
            if last_detections:
                matched_det = find_best_detection_for_box((x, y, w, h), last_detections)

            init_box = (x, y, w, h)
            if matched_det:
                init_box = matched_det['box']
                logging.info("Using detection box to init tracker: %s (%s)", init_box, matched_det['class'])
            try:
                with tracker_lock:
                    t = create_tracker_by_name(tracker_type)
                    t.init(frame, init_box)
                    tracker = t
                    tracking_enabled = True
                    motion_box = init_box
            except Exception as e:
                logging.exception("Failed to initialize tracker: %s", e)

    # draw detections (labels) for visual clarity
    for det in last_detections:
        (dx, dy, dw, dh) = det['box']
        cls = det['class']
        conf = det['conf']
        color = tuple(int(c) for c in COLORS[CLASSES.index(cls) % len(COLORS)])
        cv2.rectangle(display, (dx, dy), (dx + dw, dy + dh), color, 2)
        cv2.putText(display, f"{cls} {conf:.2f}", (dx, dy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.putText(display, time.strftime("%Y-%m-%d %H:%M:%S"), (10, FRAME_HEIGHT - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    ret, jpeg = cv2.imencode('.jpg', display)
    if not ret:
        blank = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        _, jpeg = cv2.imencode('.jpg', blank)

    return jpeg.tobytes()


def match_tracker_to_detections(tracker_bbox, detections):
    """Return the class name of the best detection overlapping the tracker bbox, if any."""
    tx, ty, tw, th = tracker_bbox
    tbox = (tx, ty, tx + tw, ty + th)
    best = None
    best_iou = 0.0
    for det in detections:
        dx, dy, dw, dh = det['box']
        dbox = (dx, dy, dx + dw, dy + dh)
        iou = compute_iou(tbox, dbox)
        if iou > best_iou:
            best_iou = iou
            best = det
    if best and best_iou > 0.25:
        return best['class']
    return None


def find_best_detection_for_box(box, detections):
    # box = (x,y,w,h)
    x, y, w, h = box
    tbox = (x, y, x + w, y + h)
    best = None
    best_iou = 0.0
    for det in detections:
        dx, dy, dw, dh = det['box']
        dbox = (dx, dy, dx + dw, dy + dh)
        iou = compute_iou(tbox, dbox)
        if iou > best_iou:
            best_iou = iou
            best = det
    return best if best_iou > 0.1 else None


def compute_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    areaA = max(0, (ax2 - ax1)) * max(0, (ay2 - ay1))
    areaB = max(0, (bx2 - bx1)) * max(0, (by2 - by1))
    union = areaA + areaB - inter
    if union <= 0:
        return 0.0
    return inter / union


def mjpeg_generator():
    while latest_frame is None and camera_running:
        time.sleep(0.05)
    while camera_running:
        frame_bytes = process_frame_and_track()
        yield MJPEG_BOUNDARY + b'\r\n' + b'Content-Type: image/jpeg\r\n' + b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n' + frame_bytes + b'\r\n'
        time.sleep(0.03)


# -------------------- Flask routes --------------------

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html', tracker_type=tracker_type)


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/contact')
def contact():
    return render_template('contact.html')


@app.route('/video_feed')
def video_feed():
    if not camera_running:
        return jsonify({"error": "camera not running"}), 503
    return Response(mjpeg_generator(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ---- Recordings endpoints ----
@app.route('/api/save_frame', methods=['POST'])
def api_save_frame():
    """Save current frame as JPG to recordings dir and return filename."""
    with camera_lock:
        f = None if latest_frame is None else latest_frame.copy()
    if f is None:
        return jsonify({"error": "no frame available"}), 503
    ts = time.strftime("%Y%m%d-%H%M%S")
    fname = f"capture_{ts}.jpg"
    path = os.path.join(RECORDINGS_DIR, fname)
    cv2.imwrite(path, f)
    return jsonify({"status": "saved", "filename": fname, "url": url_for('download_recording', filename=fname)}), 200


@app.route('/recordings', methods=['GET'])
def list_recordings():
    items = []
    for fname in sorted(os.listdir(RECORDINGS_DIR), reverse=True):
        if not fname.lower().endswith(('.png', '.jpg', '.jpeg', '.mp4', '.mov')):
            continue
        items.append({"filename": fname, "url": url_for('download_recording', filename=fname)})
    return jsonify(items)


@app.route('/recordings/download/<path:filename>')
def download_recording(filename):
    # ensure safe path
    if not os.path.exists(os.path.join(RECORDINGS_DIR, filename)):
        abort(404)
    return send_from_directory(RECORDINGS_DIR, filename, as_attachment=True)


@app.route('/recordings/delete/<path:filename>', methods=['DELETE'])
def delete_recording(filename):
    full = os.path.join(RECORDINGS_DIR, filename)
    if not os.path.exists(full):
        return jsonify({"error": "not found"}), 404
    try:
        os.remove(full)
        return jsonify({"status": "deleted", "filename": filename}), 200
    except Exception as e:
        logging.exception("Failed to delete %s: %s", full, e)
        return jsonify({"error": "failed"}), 500


@app.route('/recordings/clear', methods=['POST'])
def clear_recordings():
    try:
        count = 0
        for fname in os.listdir(RECORDINGS_DIR):
            full = os.path.join(RECORDINGS_DIR, fname)
            if os.path.isfile(full):
                os.remove(full)
                count += 1
        return jsonify({"status": "cleared", "removed": count}), 200
    except Exception as e:
        logging.exception("Failed to clear recordings: %s", e)
        return jsonify({"error": "failed"}), 500


# -------------------- API endpoints (start/stop/tracker/status) --------------------

@app.route('/api/start', methods=['POST'])
def api_start():
    start_camera()
    return jsonify({"status": "camera_started"}), 200


@app.route('/api/stop', methods=['POST'])
def api_stop():
    global tracker, tracking_enabled
    stop_camera()
    with tracker_lock:
        tracker = None
        tracking_enabled = False
    return jsonify({"status": "camera_stopped", "tracking": "disabled"}), 200


@app.route('/api/set_tracker', methods=['POST'])
def api_set_tracker():
    global tracker_type, tracker, tracking_enabled
    data = request.get_json(silent=True) or {}
    name = (data.get("tracker") or "").upper()
    if name not in ("KCF", "CSRT"):
        return jsonify({"error": "unsupported tracker type (use KCF or CSRT)"}), 400
    with tracker_lock:
        tracker_type = name
        if tracker is not None and motion_box is not None:
            x, y, w, h = motion_box
            try:
                new_t = create_tracker_by_name(tracker_type)
                with camera_lock:
                    f = None if latest_frame is None else latest_frame.copy()
                if f is not None:
                    new_t.init(f, (x, y, w, h))
                    tracker = new_t
                    tracking_enabled = True
            except Exception as e:
                logging.exception("Failed to switch tracker: %s", e)
    return jsonify({"status": "ok", "tracker": tracker_type}), 200


@app.route('/api/status')
def api_status():
    return jsonify({
        "camera_running": bool(camera_running),
        "tracking_enabled": bool(tracking_enabled),
        "tracker_type": tracker_type
    })


# -------------------- Utility: graceful shutdown --------------------

def cleanup_on_exit():
    logging.info("Cleaning up resources...")
    stop_camera()
    with tracker_lock:
        global tracker, tracking_enabled
        tracker = None
        tracking_enabled = False


# -------------------- Initialize detector if possible --------------------
try_load_detector()

if __name__ == '__main__':
    try:
        start_camera()
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
    except KeyboardInterrupt:
        logging.info("Interrupted by user.")
    finally:
        cleanup_on_exit()
