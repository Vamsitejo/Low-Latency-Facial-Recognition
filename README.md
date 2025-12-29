# Low Latency Facial Recognition

A **low-latency facial recognition system** optimized for **real-time attendance marking** using **RTSP-based IP cameras**.

This project is designed to work efficiently with surveillance cameras, minimizing delay while maintaining reliable face recognition accuracy.

---

## 📌 Project Overview

The system performs **real-time face detection and recognition** from an RTSP stream (or webcam) and matches detected faces against a locally stored embedding database.

Key goals:
- ⚡ Low latency for IP camera streams
- 🎯 Accurate recognition using deep face embeddings
- 🔄 Live database reload without restarting the application
- 🧑‍🏫 Suitable for attendance systems

---

## 🧠 How It Works

1. RTSP / webcam stream is captured with minimal buffering
2. Faces are detected using InsightFace
3. Face embeddings are extracted
4. Embeddings are compared with stored database using cosine similarity
5. Recognized faces are labeled in real time
6. Attendance logic can be built on top of recognition output

---

## 📁 Project Structure

```
Low-Latency-Facial-Recognition/
│
├── recognize_face.py      # Real-time face recognition (RTSP / webcam)
├── enroll_face.py         # Enroll a new face into the database
├── faces_db.json          # Face embeddings database (name → embedding)
│
└── README.md              # Project documentation
```

---

## ⚙️ Technologies Used

- Python
- OpenCV
- InsightFace (ArcFace embeddings)
- NumPy
- SciPy (cosine distance)
- RTSP (IP camera streaming)

---

## 📦 Requirements

Install dependencies using:

```bash
pip install opencv-python insightface numpy scipy
```

> ⚠️ A supported ONNX runtime and compatible GPU/CPU drivers are required for InsightFace.

---

## ▶️ How to Use

### 1️⃣ Enroll a New Face

1. Place a clear face image as `input_image.jpg`
2. Run:

```bash
python enroll_face.py
```

3. Enter the person’s name when prompted
4. The embedding will be saved in `faces_db.json`

---

### 2️⃣ Run Face Recognition (Attendance Mode)

```bash
python recognize_face.py
```

- Supports **RTSP IP cameras** and **webcam**
- Switch input source using:

```python
USE_WEBCAM = False  # Set True for webcam
```

---

## ⚡ Low-Latency Optimizations

The system is tuned differently for **RTSP** and **webcam** sources:

- Frame skipping for RTSP streams
- Minimal capture buffer size
- Face area filtering to ignore distant faces
- Sharpness check to skip blurry faces
- Lightweight recognition threshold tuning

These optimizations significantly reduce end-to-end latency.

---

## 🔄 Live Database Reload

- `faces_db.json` is automatically reloaded
- New enrollments take effect **without restarting** the recognition script

This enables dynamic attendance management.

---

## 🖥️ Visual Output

- Green bounding box → Recognized face
- Red bounding box → Unknown face
- Label shows name or similarity score

---

## 🎯 Use Cases

- Classroom attendance systems
- Office employee attendance
- Secure access monitoring
- Smart campus solutions

---

## 🔮 Future Enhancements

- Attendance logging to database (SQL / CSV)
- Timestamp-based presence tracking
- Multi-camera support
- Face spoof detection
- Web dashboard for attendance reports

---

## 📜 License

This project is intended for **educational and research purposes**.

---

## 👤 Author

**Vamsi Tejo**

If you find this project useful, consider ⭐ starring the repository!

