from ultralytics import YOLO
import cv2
import time
import os
import torch
import psycopg2
import threading
import queue
import uuid
from collections import deque
from getpass import getpass

torch.set_num_threads(4)
print("PyTorch CPU threads:", torch.get_num_threads())
db_queue = queue.Queue(maxsize=100)
db_connected = threading.Event()
db_failed = threading.Event()
DB_SAMPLE_INTERVAL = 2.0
TRACKING_GRACE_SECONDS = 1.5
ZONE_OVERLAP_THRESHOLD = 0.50
PRE_EVENT_SECONDS = 10.0
POST_EVENT_SECONDS = 10.0
VIDEO_OUTPUT_FPS = 5.0
active_db_incidents = {}
def database_worker(password):
    conn = None
    cursor = None
    event_to_incident_id = {}
    try:
        conn = psycopg2.connect(
            host="localhost",
            database="smart_surveillance",
            user="postgres",
            password=password,
            port=5432,
            connect_timeout=5
        )
        cursor = conn.cursor()
        db_connected.set()
        print("PostgreSQL connected successfully!")
        while True:
            event = db_queue.get()
            try:
                if event is None:
                    break
                action = event["action"]
                if action == "start":
                    cursor.execute(
                        """
                        INSERT INTO incidents (
                            camera_name, event_type, status, confidence, snapshot_path
                        )
                        VALUES (%s, %s, 'pending', %s, %s)
                        RETURNING incident_id;
                        """,
                        (event["camera_name"], event["event_type"],
                         event["confidence"], event["snapshot_path"])
                    )
                    incident_id = cursor.fetchone()[0]
                    event_to_incident_id[event["event_key"]] = incident_id
                    print(f"Database incident created: ID {incident_id}")
                    action = "detection"
                if action == "detection":
                    incident_id = event_to_incident_id.get(event["event_key"])
                    if incident_id is not None:
                        cursor.execute(
                            """
                            INSERT INTO detections (
                                incident_id, frame_time, object_class, track_id,
                                confidence, x1, y1, x2, y2
                            )
                            VALUES (%s, NOW(), 'person', %s, %s, %s, %s, %s, %s);
                            """,
                            (incident_id, event["track_id"], event["confidence"],
                             event["x1"], event["y1"], event["x2"], event["y2"])
                        )
                elif action == "end":
                    event_key = event["event_key"]
                    incident_id = event_to_incident_id.get(event_key)
                    if incident_id is not None:
                        cursor.execute(
                            "UPDATE incidents SET end_time = NOW() WHERE incident_id = %s;",
                            (incident_id,)
                        )
                    if not event.get("keep_mapping", False):
                        event_to_incident_id.pop(event_key, None)
                elif action == "clip":
                    event_key = event["event_key"]
                    incident_id = event_to_incident_id.pop(event_key, None)
                    if incident_id is not None:
                        cursor.execute(
                            "UPDATE incidents SET clip_path = %s WHERE incident_id = %s;",
                            (event["clip_path"], incident_id)
                        )
                        print(f"Video evidence linked to incident ID {incident_id}")
                conn.commit()
            except (psycopg2.Error, KeyError, TypeError, ValueError) as error:
                if conn is not None:
                    conn.rollback()
                print("Database event processing failed:", error)
            finally:
                db_queue.task_done()
    except psycopg2.Error as error:
        db_failed.set()
        print("Database connection failed:", error)
    finally:
        db_connected.clear()
        if cursor is not None:
            cursor.close()
        if conn is not None:
            conn.close()
        print("PostgreSQL worker stopped.")
def _detection_event(action, event_key, track_id, confidence, coordinates,
                     camera_name=None, event_type=None, snapshot_path=None):
    return {
        "action": action,
        "event_key": event_key,
        "camera_name": camera_name,
        "event_type": event_type,
        "confidence": float(confidence),
        "snapshot_path": snapshot_path,
        "track_id": int(track_id),
        "x1": float(coordinates[0]),
        "y1": float(coordinates[1]),
        "x2": float(coordinates[2]),
        "y2": float(coordinates[3])
    }
def start_db_incident(key, camera_name, event_type, confidence,
                      snapshot_path, track_id, coordinates, now):
    """Queue one incident plus its first detection observation."""
    if key in active_db_incidents or not db_connected.is_set():
        return
    event_key = str(uuid.uuid4())
    event = _detection_event(
        "start", event_key, track_id, confidence, coordinates,
        camera_name, event_type, snapshot_path
    )
    try:
        db_queue.put_nowait(event)
        active_db_incidents[key] = {
            "event_key": event_key,
            "last_sample": now
        }
    except queue.Full:
        print("Database queue full! Incident not queued.")
def queue_detection_sample(key, confidence, track_id, coordinates, now):
    active = active_db_incidents.get(key)
    if active is None or not db_connected.is_set():
        return
    if now - active["last_sample"] < DB_SAMPLE_INTERVAL:
        return
    event = _detection_event(
        "detection", active["event_key"], track_id, confidence, coordinates
    )
    try:
        db_queue.put_nowait(event)
        active["last_sample"] = now
    except queue.Full:
        print("Database queue full! Detection sample skipped.")
def end_db_incident(key, keep_mapping=False):
    active = active_db_incidents.pop(key, None)
    if active is None or not db_connected.is_set():
        return
    try:
        db_queue.put_nowait({
            "action": "end",
            "event_key": active["event_key"],
            "keep_mapping": keep_mapping
        })
    except queue.Full:
        print("Database queue full! Incident end time was not queued.")
def queue_clip_path(event_key, clip_path):
    if not event_key or not db_connected.is_set():
        return
    try:
        db_queue.put_nowait({
            "action": "clip",
            "event_key": event_key,
            "clip_path": clip_path
        })
    except queue.Full:
        print("Database queue full! Video clip path was not queued.")
def stop_database_worker(db_thread):
    if db_thread.is_alive() and db_connected.is_set():
        try:
            db_queue.put(None, timeout=2)
            db_thread.join(timeout=10)
        except queue.Full:
            print("Database queue is full; worker will stop when possible.")
    elif db_thread.is_alive():
        db_thread.join(timeout=1)
db_password = getpass("PostgreSQL password: ")
db_thread = threading.Thread(
    target=database_worker,
    args=(db_password,),
    daemon=True
)
db_thread.start()
del db_password
print("Loading YOLOv8m model...")
model = YOLO("yolov8m.pt")
print("YOLOv8m model loaded successfully!")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Webcam not detected!")
    stop_database_worker(db_thread)
    raise SystemExit
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
os.makedirs("reports", exist_ok=True)
os.makedirs("evidence", exist_ok=True)
LOITER_SECONDS = 15
ZONE_CONFIG = {
    "ZONE 1 - RESTRICTED": {
        "coords": (0.05, 0.20, 0.32, 0.98),
        "color": (0, 0, 255),
        "type": "intrusion"
    },
    "ZONE 2 - MONITORING": {
        "coords": (0.35, 0.20, 0.62, 0.85),
        "color": (255, 150, 0),
        "type": "monitor"
    },
    "ZONE 3 - LOITERING": {
        "coords": (0.65, 0.20, 0.95, 0.85),
        "color": (0, 255, 255),
        "type": "loitering"
    }
}
zone_timers = {}
zone_last_seen = {}
loiter_alerted = set()
log_path = "reports/multiple_zone_events.txt"
def log_event(message):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(log_path, "a", encoding="utf-8") as file:
            file.write(f"{timestamp} | {message}\n")
    except OSError as error:
        print("Could not write event log:", error)
    print(timestamp, "|", message)
def capture_evidence(frame, zone_name, track_id):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = (
        f"evidence/{zone_name.replace(' ', '_')}_"
        f"ID_{track_id}_{timestamp}.jpg"
    )
    if cv2.imwrite(filename, frame):
        print("Evidence saved:", filename)
        log_event(
            f"{zone_name}: Evidence captured for Person ID {track_id}"
        )
        return filename
    print("Failed to save evidence:", filename)
    return None
pre_event_frames = deque()
video_sessions = {}
def start_video_session(key, clean_frame, now):
    if key in video_sessions:
        return
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    zone_name, track_id = key
    safe_zone = zone_name.replace(" ", "_").replace("-", "")
    filename = f"evidence/{safe_zone}_ID_{track_id}_{timestamp}.mp4"
    height, width = clean_frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(filename, fourcc, VIDEO_OUTPUT_FPS, (width, height))
    if not writer.isOpened():
        print("Could not create video evidence file:", filename)
        writer.release()
        return
    for frame_time, buffered_frame in pre_event_frames:
        if frame_time < now and now - frame_time <= PRE_EVENT_SECONDS:
            writer.write(buffered_frame)
    writer.write(clean_frame)
    db_active = active_db_incidents.get(key)
    video_sessions[key] = {
        "writer": writer,
        "path": filename,
        "event_key": db_active["event_key"] if db_active else None,
        "post_until": None
    }
    print("Video evidence recording started:", filename)
def end_video_session(key, now):
    session = video_sessions.get(key)
    if session is not None and session["post_until"] is None:
        session["post_until"] = now + POST_EVENT_SECONDS
        print(f"Recording 10 seconds after event for {key[0]}, Person {key[1]}.")
def write_video_frame(clean_frame, now):
    for key, session in list(video_sessions.items()):
        session["writer"].write(clean_frame)
        if session["post_until"] is not None and now >= session["post_until"]:
            session["writer"].release()
            clip_path = session["path"]
            queue_clip_path(session["event_key"], clip_path)
            print("Video evidence saved:", clip_path)
            del video_sessions[key]
def finalize_video_sessions():
    for key, session in list(video_sessions.items()):
        session["writer"].release()
        clip_path = session["path"]
        queue_clip_path(session["event_key"], clip_path)
        print("Video evidence saved on shutdown:", clip_path)
        del video_sessions[key]
def draw_alert_banner(frame, alerts):
    if not alerts:
        return
    height, width = frame.shape[:2]
    alert_text = " | ".join(alerts[:3])
    if len(alerts) > 3:
        alert_text += f" | +{len(alerts) - 3} more"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2
    max_text_width = width - 20
    while font_scale > 0.35:
        text_size = cv2.getTextSize(
            alert_text, font, font_scale, thickness
        )[0]
        if text_size[0] <= max_text_width:
            break
        font_scale -= 0.05
    banner_height = 48
    cv2.rectangle(
        frame,
        (0, 0),
        (width, banner_height),
        (0, 0, 220),
        -1
    )
    cv2.putText(
        frame,
        alert_text,
        (10, 32),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )
print("\nMULTIPLE ZONE MONITORING STARTED")
print("Press Q to quit")
try:
    while True:
        frame_start_time = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            print("Camera frame unavailable.")
            break
        height, width = frame.shape[:2]
        current_time = time.time()
        active_alerts = []
        detection_frame = frame.copy()
        pre_event_frames.append((current_time, detection_frame.copy()))
        while pre_event_frames and current_time - pre_event_frames[0][0] > PRE_EVENT_SECONDS:
            pre_event_frames.popleft()
        write_video_frame(detection_frame, current_time)
        zones = {}
        for name, config in ZONE_CONFIG.items():
            rx1, ry1, rx2, ry2 = config["coords"]
            x1 = int(rx1 * width)
            y1 = int(ry1 * height)
            x2 = int(rx2 * width)
            y2 = int(ry2 * height)
            zones[name] = (x1, y1, x2, y2)
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                config["color"],
                2
            )
            cv2.putText(
                frame,
                name,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                config["color"],
                2,
                cv2.LINE_AA
            )
        inference_start = time.perf_counter()
        results = model.track(
            detection_frame,
            persist=True,
            classes=[0],
            tracker="bytetrack.yaml",
            conf=0.5,
            verbose=False,
            device="cpu",
            imgsz=512
        )
        inference_time = time.perf_counter() - inference_start
        current_occupancy = {
            name: set() for name in ZONE_CONFIG
        }
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            if boxes.id is not None:
                ids = boxes.id.int().cpu().tolist()
                coordinates = boxes.xyxy.int().cpu().tolist()
                confidences = boxes.conf.cpu().tolist()
                for track_id, box, confidence in zip(
                    ids, coordinates, confidences
                ):
                    bx1, by1, bx2, by2 = box
                    person_width = max(0, bx2 - bx1)
                    person_height = max(0, by2 - by1)
                    person_area = person_width * person_height
                    center_x = (bx1 + bx2) // 2
                    bottom_y = by2
                    cv2.rectangle(
                        frame,
                        (bx1, by1),
                        (bx2, by2),
                        (0, 255, 0),
                        2
                    )
                    cv2.putText(
                        frame,
                        f"PERSON ID: {track_id}",
                        (bx1, max(20, by1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA
                    )
                    cv2.circle(
                        frame,
                        (center_x, bottom_y),
                        6,
                        (255, 0, 255),
                        -1
                    )
                    for name, (zx1, zy1, zx2, zy2) in zones.items():
                        ix1 = max(bx1, zx1)
                        iy1 = max(by1, zy1)
                        ix2 = min(bx2, zx2)
                        iy2 = min(by2, zy2)
                        intersection_width = max(0, ix2 - ix1)
                        intersection_height = max(0, iy2 - iy1)
                        intersection_area = intersection_width * intersection_height
                        overlap_ratio = (
                            intersection_area / person_area if person_area > 0 else 0.0
                        )
                        inside = overlap_ratio >= ZONE_OVERLAP_THRESHOLD
                        if not inside:
                            continue
                        current_occupancy[name].add(track_id)
                        key = (name, track_id)
                        new_entry = key not in zone_timers
                        if new_entry:
                            zone_timers[key] = current_time
                        zone_last_seen[key] = current_time
                        duration = current_time - zone_timers[key]
                        zone_type = ZONE_CONFIG[name]["type"]
                        if zone_type == "intrusion":
                            status = "INTRUSION ALERT"
                            alert_message = f"INTRUSION ALERT - PERSON ID {track_id}"
                            if alert_message not in active_alerts:
                                active_alerts.append(alert_message)
                            if new_entry:
                                log_event(
                                    f"{name}: Person ID {track_id} entered"
                                )
                                snapshot_path = capture_evidence(
                                    frame, name, track_id
                                )
                                start_db_incident(
                                    key, "Camera_01", "Intrusion", confidence,
                                    snapshot_path, track_id, box, current_time
                                )
                                start_video_session(key, detection_frame, current_time)
                            queue_detection_sample(
                                key, confidence, track_id, box, current_time
                            )
                        elif zone_type == "loitering":
                            if duration >= LOITER_SECONDS:
                                status = "LOITERING ALERT"
                                alert_message = (
                                    f"LOITERING ALERT - PERSON ID {track_id}"
                                )
                                if alert_message not in active_alerts:
                                    active_alerts.append(alert_message)
                                if key not in loiter_alerted:
                                    loiter_alerted.add(key)
                                    snapshot_path = capture_evidence(
                                        frame, name, track_id
                                    )
                                    log_event(
                                        f"{name}: Person ID {track_id} "
                                        "exceeded loitering threshold"
                                    )
                                    start_db_incident(
                                        key, "Camera_01", "Loitering", confidence,
                                        snapshot_path, track_id, box, current_time
                                    )
                                    start_video_session(key, detection_frame, current_time)
                                queue_detection_sample(
                                    key, confidence, track_id, box, current_time
                                )
                            else:
                                status = f"TIME: {duration:.1f}s"
                        else:
                            status = "PERSON MONITORED"
                            if new_entry:
                                log_event(
                                    f"{name}: Person ID {track_id} entered"
                                )
                                snapshot_path = capture_evidence(
                                    frame, name, track_id
                                )
                                start_db_incident(
                                    key, "Camera_01", "Monitoring", confidence,
                                    snapshot_path, track_id, box, current_time
                                )
                            queue_detection_sample(
                                key, confidence, track_id, box, current_time
                            )
                        if zone_type != "monitor":
                            cv2.putText(
                                frame,
                                status,
                                (bx1, min(height - 10, by2 + 22)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                ZONE_CONFIG[name]["color"],
                                2,
                                cv2.LINE_AA
                            )
            else:
                cv2.putText(
                    frame,
                    "Person detected - waiting for tracking ID",
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 165, 255),
                    2,
                    cv2.LINE_AA
                )
        for key in list(zone_timers):
            name, track_id = key
            last_seen = zone_last_seen.get(key, current_time)
            if (
                track_id not in current_occupancy[name]
                and current_time - last_seen > TRACKING_GRACE_SECONDS
            ):
                del zone_timers[key]
                zone_last_seen.pop(key, None)
                loiter_alerted.discard(key)
                if key in video_sessions:
                    end_video_session(key, current_time)
                    end_db_incident(key, keep_mapping=True)
                else:
                    end_db_incident(key)
        draw_alert_banner(frame, active_alerts)
        processing_time = time.perf_counter() - frame_start_time
        fps = 1.0 / processing_time if processing_time > 0 else 0.0
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )
        cv2.putText(
            frame,
            f"YOLO: {inference_time:.3f}s",
            (10, height - 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
            cv2.LINE_AA
        )
        cv2.imshow(
            "Smart Surveillance - Multiple Zone Monitoring",
            frame
        )
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
except KeyboardInterrupt:
    print("\nMonitoring interrupted by user.")
except Exception as error:
    print("Unexpected monitoring error:", error)
    raise
finally:
    cap.release()
    cv2.destroyAllWindows()
    finalize_video_sessions()
    stop_database_worker(db_thread)
    print("\nMultiple zone monitoring stopped.")
    print("Event log:", log_path)
    print("Evidence folder: evidence/")
