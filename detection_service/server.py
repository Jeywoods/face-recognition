
import cv2
import litserve as ls
import numpy as np

from fastapi import UploadFile
from insightface.app import FaceAnalysis


class FaceDetectionAPI(ls.LitAPI):

    def setup(self, device):
        print("Загрузка модели Face Detection...")

        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"]
        )

        self.app.prepare(
            ctx_id=-1,
            det_size=(640, 640)
        )

        print("Face Detection готов!")

    def decode_request(self, request: UploadFile):
        image_bytes = request.file.read()

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise ValueError("Некорректное изображение")

        return image

    def predict(self, image):
        faces = self.app.get(image)

        detections = []

        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)

            detections.append({
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "confidence": float(face.det_score),
                "class": "face"
            })

        return {
            "count": len(detections),
            "detections": detections
        }

    def encode_response(self, output):
        return output


if __name__ == "__main__":
    server = ls.LitServer(
        FaceDetectionAPI(),
        accelerator="cpu",
        api_path="/detect",
        max_batch_size=1
    )

    server.run(
        port=8001,
        generate_client_file=False
    )
