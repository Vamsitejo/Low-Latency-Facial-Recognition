import insightface
from insightface.app import FaceAnalysis
import cv2, json, os

app = FaceAnalysis(name="buffalo_s")
app.prepare(ctx_id=0, det_size=(640,640))

img = cv2.imread("input_image.jpg")
faces = app.get(img)

if len(faces) == 0:
    print("No face detected!")
    exit()

face = faces[0]
emb = face.embedding.tolist()

# ------------------- LOAD OR CREATE DATABASE -------------------
db_file = "faces_db.json"

if os.path.exists(db_file):
    with open(db_file, "r") as f:
        db = json.load(f)
else:
    db = {}   # empty database

# ------------------- APPEND NEW FACE -------------------
name = input("Enter the person's name: ")

db[name] = emb   # add or replace this entry

# ------------------- SAVE UPDATED JSON -------------------
with open(db_file, "w") as f:
    json.dump(db, f, indent=4)

print(f"[SUCCESS] Saved embedding for {name}")
