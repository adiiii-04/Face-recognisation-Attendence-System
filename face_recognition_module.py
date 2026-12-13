"""OpenCV Haar Cascade face detection and LBPH recognition module for FACEATTEND AI."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import threading
from typing import Any

import cv2
import numpy as np

from database import get_connection, get_student_by_id, get_writable_base_dir

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_DIR = os.path.join(BASE_DIR, "dataset")
DEFAULT_MODEL_DIR = os.path.join(BASE_DIR, "trained_model")

FACE_SIZE = (200, 200)
_model_lock = threading.RLock()
_cached_recognizer: Any = None
_cached_model_mtime: float = 0.0

_local_cascade = os.path.join(BASE_DIR, "cascades", "haarcascade_frontalface_default.xml")
_cv2_cascade = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
_cascade_path = _cv2_cascade if os.path.exists(_cv2_cascade) else _local_cascade
_face_cascade = cv2.CascadeClassifier(_cascade_path)
if _face_cascade.empty():
    raise RuntimeError(
        f"Failed to load Haar cascade classifier. Checked {_cv2_cascade} and {_local_cascade}"
    )


def get_dataset_dir() -> str:
    """Return private biometric dataset root directory."""
    override = os.environ.get("FACEATTEND_DATASET_DIR")
    if override:
        path = override
    else:
        runtime_base = get_writable_base_dir()
        path = os.path.join(runtime_base, "dataset") if runtime_base != BASE_DIR else DEFAULT_DATASET_DIR
    os.makedirs(path, exist_ok=True)
    return path


def get_model_path() -> str:
    """Return trained LBPH model file path."""
    override = os.environ.get("FACEATTEND_MODEL_DIR")
    if override:
        model_dir = override
    else:
        runtime_base = get_writable_base_dir()
        model_dir = os.path.join(runtime_base, "trained_model") if runtime_base != BASE_DIR else DEFAULT_MODEL_DIR
    os.makedirs(model_dir, exist_ok=True)
    return os.path.join(model_dir, "lbph_model.yml")


def decode_image_from_base64(image_data: str) -> np.ndarray | None:
    """Decode a base64 image string (with or without data URI prefix) into BGR ndarray."""
    if not image_data or not isinstance(image_data, str):
        return None
    if "," in image_data:
        image_data = image_data.split(",", 1)[1]
    try:
        raw_bytes = base64.b64decode(image_data, validate=True)
    except Exception:
        return None
    if not raw_bytes:
        return None
    np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return frame


def preprocess_face_roi(gray_frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop, resize, and histogram-equalize a detected face region."""
    x, y, w, h = box
    roi = gray_frame[y : y + h, x : x + w]
    resized = cv2.resize(roi, FACE_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(resized)


def detect_faces(frame: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Convert frame to equalized grayscale and detect frontal faces using Haar Cascade."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    faces = _face_cascade.detectMultiScale(
        enhanced,
        scaleFactor=1.15,
        minNeighbors=5,
        minSize=(60, 60),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    boxes: list[tuple[int, int, int, int]] = []
    for (x, y, w, h) in faces:
        boxes.append((int(x), int(y), int(w), int(h)))
    # Sort largest face first.
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return gray, boxes


def validate_single_face(image_data: str) -> dict[str, Any]:
    """Validate that an image frame contains exactly one clear face for registration."""
    frame = decode_image_from_base64(image_data)
    if frame is None:
        return {"valid": False, "message": "Invalid camera image data.", "boxes": []}

    gray, boxes = detect_faces(frame)
    if len(boxes) == 0:
        return {
            "valid": False,
            "message": "No face detected. Position your face clearly inside the frame.",
            "boxes": [],
        }
    if len(boxes) > 1:
        return {
            "valid": False,
            "message": "Multiple faces detected. Ensure only one student is in frame.",
            "boxes": [list(b) for b in boxes],
        }

    x, y, w, h = boxes[0]
    if w < 65 or h < 65:
        return {
            "valid": False,
            "message": "Move slightly closer to the camera for clear capture.",
            "boxes": [list(boxes[0])],
        }

    roi = preprocess_face_roi(gray, boxes[0])
    return {
        "valid": True,
        "message": "Face detected clearly.",
        "boxes": [[x, y, w, h]],
        "roi": roi,
    }


def save_student_faces_and_train(student_id: int, base64_frames: list[str]) -> dict[str, Any]:
    """Validate captured frames, store normalized face ROIs privately, and train LBPH model."""
    if not base64_frames or len(base64_frames) < 3:
        return {
            "success": False,
            "message": "At least 3 clear face captures are required for reliable recognition.",
        }

    rois: list[np.ndarray] = []
    for frame_str in base64_frames:
        result = validate_single_face(frame_str)
        if result["valid"]:
            rois.append(result["roi"])

    if len(rois) < 3:
        return {
            "success": False,
            "message": (
                f"Only {len(rois)} valid single-face frames captured. "
                "Please ensure good lighting and capture at least 3 clear frames."
            ),
        }

    student_dir = os.path.join(get_dataset_dir(), f"student_{student_id}")
    with _model_lock:
        if os.path.exists(student_dir):
            shutil.rmtree(student_dir)
        os.makedirs(student_dir, exist_ok=True)

        hashes: list[str] = []
        for idx, roi in enumerate(rois, start=1):
            filename = f"face_{idx:03d}.jpg"
            filepath = os.path.join(student_dir, filename)
            ok = cv2.imwrite(filepath, roi)
            if not ok:
                raise IOError(f"Failed to write biometric sample {filepath}")
            hashes.append(hashlib.sha256(roi.tobytes()).hexdigest()[:16])

        biometric_meta = json.dumps(
            {
                "algorithm": "OpenCV_LBPH",
                "face_size": list(FACE_SIZE),
                "sample_hashes": hashes,
            }
        )

        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO face_data
                    (student_id, biometric_model_data, dataset_dir, sample_count, model_label, updated_at)
                VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(student_id) DO UPDATE SET
                    biometric_model_data = excluded.biometric_model_data,
                    dataset_dir = excluded.dataset_dir,
                    sample_count = excluded.sample_count,
                    model_label = excluded.model_label,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (student_id, biometric_meta, student_dir, len(rois), student_id),
            )

        trained_info = retrain_lbph_model()

    return {
        "success": True,
        "sample_count": len(rois),
        "trained_students": trained_info["trained_students"],
        "total_samples": trained_info["total_samples"],
        "message": f"Saved {len(rois)} biometric samples and updated recognition model.",
    }


def retrain_lbph_model() -> dict[str, int]:
    """Train or rebuild the OpenCV LBPH recognizer from all stored student face datasets."""
    global _cached_recognizer, _cached_model_mtime

    with _model_lock:
        model_path = get_model_path()
        faces: list[np.ndarray] = []
        labels: list[int] = []
        trained_student_ids: set[int] = set()

        with get_connection() as conn:
            rows = conn.execute(
                """
                SELECT fd.student_id, fd.dataset_dir, fd.model_label
                FROM face_data fd
                INNER JOIN students s ON s.id = fd.student_id
                """
            ).fetchall()

        for row in rows:
            sid = int(row["student_id"])
            label = int(row["model_label"])
            s_dir = row["dataset_dir"]
            if not os.path.isdir(s_dir):
                continue
            for fname in sorted(os.listdir(s_dir)):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                img_path = os.path.join(s_dir, fname)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                if img.shape != FACE_SIZE:
                    img = cv2.resize(img, FACE_SIZE, interpolation=cv2.INTER_AREA)
                faces.append(img)
                labels.append(label)
                trained_student_ids.add(sid)

        if not faces:
            if os.path.exists(model_path):
                os.remove(model_path)
            _cached_recognizer = None
            _cached_model_mtime = 0.0
            return {"trained_students": 0, "total_samples": 0}

        recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=1, neighbors=8, grid_x=8, grid_y=8
        )
        recognizer.train(faces, np.array(labels, dtype=np.int32))

        tmp_path = model_path + ".tmp.yml"
        recognizer.write(tmp_path)
        os.replace(tmp_path, model_path)

        _cached_recognizer = recognizer
        _cached_model_mtime = os.path.getmtime(model_path)

        return {
            "trained_students": len(trained_student_ids),
            "total_samples": len(faces),
        }


def delete_student_biometrics(student_id: int) -> dict[str, int]:
    """Securely remove a student's face dataset directory and retrain the LBPH model."""
    with _model_lock:
        student_dir = os.path.join(get_dataset_dir(), f"student_{student_id}")
        if os.path.exists(student_dir):
            shutil.rmtree(student_dir, ignore_errors=True)
        with get_connection() as conn:
            conn.execute("DELETE FROM face_data WHERE student_id = ?", (student_id,))
        return retrain_lbph_model()


def _get_loaded_recognizer() -> Any:
    """Load and cache the trained LBPH model if present on disk."""
    global _cached_recognizer, _cached_model_mtime
    model_path = get_model_path()
    if not os.path.exists(model_path):
        _cached_recognizer = None
        _cached_model_mtime = 0.0
        return None

    mtime = os.path.getmtime(model_path)
    if _cached_recognizer is None or mtime != _cached_model_mtime:
        recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=1, neighbors=8, grid_x=8, grid_y=8
        )
        recognizer.read(model_path)
        _cached_recognizer = recognizer
        _cached_model_mtime = mtime
    return _cached_recognizer


def recognize_faces_in_frame(
    image_data: str, confidence_threshold: float = 65.0
) -> dict[str, Any]:
    """Detect faces in a frame and predict identities using the trained LBPH model."""
    frame = decode_image_from_base64(image_data)
    if frame is None:
        return {
            "success": False,
            "error": "Invalid frame received from webcam.",
            "faces": [],
        }

    gray, boxes = detect_faces(frame)
    if not boxes:
        return {
            "success": True,
            "face_detected": False,
            "faces": [],
            "message": "No face detected. Please look at the camera.",
        }

    with _model_lock:
        recognizer = _get_loaded_recognizer()
        results: list[dict[str, Any]] = []

        for box in boxes:
            x, y, w, h = box
            if recognizer is None:
                results.append(
                    {
                        "box": [x, y, w, h],
                        "recognized": False,
                        "student": None,
                        "distance": None,
                        "match_score": 0.0,
                        "message": "Student Not Recognized. Please Register First.",
                    }
                )
                continue

            roi = preprocess_face_roi(gray, box)
            label, distance = recognizer.predict(roi)
            distance = float(distance)
            match_score = round(max(0.0, min(100.0, 100.0 - distance)), 1)

            if distance <= confidence_threshold:
                student = get_student_by_id(int(label))
                if student is not None:
                    results.append(
                        {
                            "box": [x, y, w, h],
                            "recognized": True,
                            "student": {
                                "id": student["id"],
                                "name": student["name"],
                                "enrollment_number": student["enrollment_number"],
                                "branch": student["branch"],
                                "semester": student["semester"],
                                "section": student["section"],
                            },
                            "distance": round(distance, 2),
                            "match_score": match_score,
                            "message": "Recognized",
                        }
                    )
                    continue

            results.append(
                {
                    "box": [x, y, w, h],
                    "recognized": False,
                    "student": None,
                    "distance": round(distance, 2),
                    "match_score": match_score,
                    "message": "Student Not Recognized. Please Register First.",
                }
            )

    return {
        "success": True,
        "face_detected": True,
        "model_ready": recognizer is not None,
        "faces": results,
    }
