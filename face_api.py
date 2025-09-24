import cv2
import face_recognition
import pickle
import io
import os
import numpy as np
import base64
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse

ENCODINGS_PATH = "encodings.pkl"

# Load database wajah
if os.path.exists(ENCODINGS_PATH):
    with open(ENCODINGS_PATH, "rb") as f:
        known_faces = pickle.load(f)
else:
    known_faces = {}

app = FastAPI()

# Helper untuk response standar
def make_response(success: bool, message: str, data: dict = None):
    return {
        "status": success,
        "message": message,
        "data": data if data else None
    }

# =========
# 1. Endpoint capture wajah
# =========
@app.post("/capture")
async def capture_face(name: str = Form(...), file: UploadFile = File(...)):
    image_data = await file.read()
    npimg = np.frombuffer(image_data, np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb_frame)

    if encodings:
        known_faces[name] = encodings[0]
        with open(ENCODINGS_PATH, "wb") as f:
            pickle.dump(known_faces, f)
        return make_response(True, f"Wajah {name} berhasil disimpan!", {
            "name": name,
            "status": "capture_success"
        })
    else:
        return make_response(False, "Tidak ada wajah terdeteksi.", None)

# =========
# 2. Endpoint validasi (upload file biasa, tanpa input name)
# =========
@app.post("/validate")
async def validate_face(file: UploadFile = File(...)):
    contents = await file.read()
    image = face_recognition.load_image_file(io.BytesIO(contents))
    encodings = face_recognition.face_encodings(image)

    if not encodings:
        return make_response(False, "Tidak ada wajah terdeteksi.", None)

    face_encoding = encodings[0]

    if not known_faces:
        return make_response(False, "Database wajah kosong.", None)

    # bandingkan dengan semua wajah
    matches = face_recognition.compare_faces(list(known_faces.values()), face_encoding)
    face_distances = face_recognition.face_distance(list(known_faces.values()), face_encoding)

    if not any(matches):
        return make_response(False, "Wajah tidak dikenal.", None)

    best_match_index = face_distances.argmin()
    matched_name = list(known_faces.keys())[best_match_index]

    return make_response(True, "Berhasil mencocokan wajah", {
        "name": matched_name,
        "status": "validate_success"
    })
# =========
# 3. Endpoint streaming (base64 frame dari HP/Browser)
# =========
@app.post("/stream")
async def stream_face(frame_base64: str = Form(...)):
    if not known_faces:
        return make_response(False, "Belum ada data wajah.", None)

    try:
        # decode base64 ke image numpy
        img_data = base64.b64decode(frame_base64.split(",")[-1])
        npimg = np.frombuffer(img_data, np.uint8)
        frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_encodings = face_recognition.face_encodings(rgb_frame)

        for face_encoding in face_encodings:
            matches = face_recognition.compare_faces(list(known_faces.values()), face_encoding)
            if True in matches:
                name = list(known_faces.keys())[matches.index(True)]
                return make_response(True, "Berhasil mencocokan wajah", {
                    "name": name,
                    "status": "stream_success"
                })

        # ❌ kalau tidak cocok sama sekali
        return make_response(False, "Wajah tidak dikenal.", None)

    except Exception as e:
        return make_response(False, f"Error: {str(e)}", None)