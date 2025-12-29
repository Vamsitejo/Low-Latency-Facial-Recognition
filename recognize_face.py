import cv2
import numpy as np
import json
import time
import os
import threading
from insightface.app import FaceAnalysis
from scipy.spatial.distance import cosine

# ================= CONFIG =================
DB_PATH = "faces_db.json"

USE_WEBCAM = False        # 🔁 SWITCH HERE
WEBCAM_INDEX = 0

RTSP_URL = "rtsp://admin:passwordd@ip:port/stream"


# ================= TUNING =================
if USE_WEBCAM:
    FRAME_SKIP = 1
    FACE_MIN_AREA = 1800
    SHARPNESS_THRESHOLD = 120
    RECOGNITION_THRESHOLD = 0.65
else:
    FRAME_SKIP = 5
    FACE_MIN_AREA = 1200
    SHARPNESS_THRESHOLD = 200
    RECOGNITION_THRESHOLD = 0.6

# ================= GLOBALS =================
db_embeddings = {}
db_mtime = 0

# ================= DB AUTO-RELOAD =================
def load_faces_db():
    global db_embeddings, db_mtime
    try:
        mtime = os.path.getmtime(DB_PATH)
        if mtime != db_mtime:
            with open(DB_PATH, "r") as f:
                db = json.load(f)
            db_embeddings = {k: np.array(v) for k, v in db.items()}
            db_mtime = mtime
            print(f"✔ Loaded {len(db_embeddings)} embeddings")
    except Exception as e:
        print("⚠ DB error:", e)

def db_watcher():
    while True:
        load_faces_db()
        time.sleep(2)

threading.Thread(target=db_watcher, daemon=True).start()
load_faces_db()

# ================= FACE MODEL =================
app = FaceAnalysis(name="buffalo_s")
app.prepare(ctx_id=0, det_size=(640, 640))

# ================= RECOGNITION =================
def recognize_face(embedding):
    best, min_dist = None, float("inf")
    for emp, db_emb in db_embeddings.items():
        dist = cosine(embedding, db_emb)
        if dist < min_dist:
            min_dist = dist
            best = emp
    if min_dist < RECOGNITION_THRESHOLD:
        return best, min_dist
    return None, min_dist

# ================= VIDEO CAPTURE =================
if USE_WEBCAM:
    cap = cv2.VideoCapture(WEBCAM_INDEX)
else:
    cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)

cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

cv2.namedWindow("Face Recognition", cv2.WINDOW_NORMAL)

print("🚀 Running on", "Webcam" if USE_WEBCAM else "RTSP")

# ================= MAIN LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    if USE_WEBCAM:
        frame = cv2.flip(frame, 1)  # IMPORTANT

    try:
        faces = app.get(frame)
    except Exception:
        continue

    h, w = frame.shape[:2]

    for face in faces:
        x1, y1, x2, y2 = face.bbox.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        area = (x2 - x1) * (y2 - y1)
        if area < FACE_MIN_AREA:
            continue

        crop = frame[y1:y2, x1:x2]
        sharpness = cv2.Laplacian(crop, cv2.CV_64F).var()
        if sharpness < SHARPNESS_THRESHOLD:
            continue

        emp, dist = recognize_face(face.embedding)

        color = (0, 255, 0) if emp else (0, 0, 255)
        label = f"{emp}" if emp else f"UNKNOWN ({dist:.2f})"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Face Recognition",frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
