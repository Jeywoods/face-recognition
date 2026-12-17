
import cv2
import litserve as ls
import numpy as np

from fastapi import UploadFile
from insightface.app import FaceAnalysis


class FaceRecognitionAPI(ls.LitAPI):

    def setup(self, device):
        print("Загрузка модели Face Recognition...")

        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"]
        )

        self.app.prepare(
            ctx_id=-1,
            det_size=(640, 640)
        )

        print("ArcFace готов к работе!")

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

        results = []

        for face in faces:
            embedding = face.normed_embedding

            results.append({
                "bbox": [
                    int(x) for x in face.bbox.astype(int)
                ],
                "embedding": embedding.astype(float).tolist(),
                "embedding_dimension": len(embedding)
            })

        return {
            "count": len(results),
            "faces": results
        }

    def encode_response(self, output):
        return output


if __name__ == "__main__":
    server = ls.LitServer(
        FaceRecognitionAPI(),
        accelerator="cpu",
        api_path="/recognize",
        max_batch_size=1
    )

    server.run(
        port=8002,
        generate_client_file=False
    )