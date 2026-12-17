
import os

import requests

DETECTION_URL = os.getenv("DETECTION_URL", "http://127.0.0.1:8001/detect")
RECOGNITION_URL = os.getenv("RECOGNITION_URL", "http://127.0.0.1:8002/recognize")

TIMEOUT = 120


def detect_faces(image_bytes: bytes):
    """
    Отправляет изображение в микросервис детекции.
    Возвращает координаты найденных лиц.
    """
    files = {
        "request": ("image.jpg", image_bytes, "image/jpeg")
    }

    response = requests.post(
        DETECTION_URL,
        files=files,
        timeout=TIMEOUT
    )
    response.raise_for_status()

    return response.json()


def recognize_faces(image_bytes: bytes):
    """
    Отправляет изображение в микросервис распознавания.
    Возвращает embedding каждого найденного лица.
    """
    files = {
        "request": ("image.jpg", image_bytes, "image/jpeg")
    }

    response = requests.post(
        RECOGNITION_URL,
        files=files,
        timeout=TIMEOUT
    )
    response.raise_for_status()

    return response.json()
