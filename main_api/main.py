
from contextlib import asynccontextmanager
from main_api.milvus_client import search_embedding
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from main_api.database import get_person_by_milvus_id

from main_api.database import (
    init_database,
    add_person,
    get_person_by_name,
)

from main_api.milvus_client import (
    init_milvus,
    add_embedding,
    delete_embedding,
)

from main_api.services import recognize_faces


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_database()
    init_milvus()
    yield


app = FastAPI(
    title="Face Recognition API",
    description="API для регистрации и распознавания лиц",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {
        "message": "Face Recognition API is running"
    }


@app.post("/api/new_person/")
async def new_person(
    name: str = Form(...),
    file: UploadFile = File(...)
):
    """
    Регистрирует нового человека по фотографии.
    """

    name = name.strip()

    if not name:
        raise HTTPException(
            status_code=400,
            detail="Имя не может быть пустым"
        )

    if get_person_by_name(name):
        raise HTTPException(
            status_code=409,
            detail="Человек с таким именем уже зарегистрирован"
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Получено пустое изображение"
        )

    try:
        result = recognize_faces(image_bytes)
    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=f"Ошибка микросервиса распознавания: {error}"
        )

    if result["count"] == 0:
        raise HTTPException(
            status_code=400,
            detail="На фотографии не найдено лицо"
        )

    if result["count"] > 1:
        raise HTTPException(
            status_code=400,
            detail="Для регистрации на фотографии должно быть ровно одно лицо"
        )

    embedding = result["faces"][0]["embedding"]

    milvus_id = add_embedding(embedding)

    try:
        person_id = add_person(name, milvus_id)
    except Exception as error:
        delete_embedding(milvus_id)

        raise HTTPException(
            status_code=500,
            detail=f"Не удалось сохранить пользователя: {error}"
        )

    return {
        "message": "Человек успешно зарегистрирован",
        "person_id": person_id,
        "name": name,
        "milvus_id": milvus_id,
        "embedding_dimension": len(embedding)
    }

@app.post("/api/get_person/")
async def get_person(
    file: UploadFile = File(...)
):
    """
    Ищет зарегистрированного человека по фотографии.
    """

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Получено пустое изображение"
        )

    try:
        result = recognize_faces(image_bytes)
    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=f"Ошибка микросервиса распознавания: {error}"
        )

    if result["count"] == 0:
        raise HTTPException(
            status_code=404,
            detail="На фотографии не найдено лицо"
        )

    faces = []

    for face in result["faces"]:
        embedding = face["embedding"]

        matches = search_embedding(embedding, limit=1)

        if not matches:
            faces.append({
                "bbox": face["bbox"],
                "name": None,
                "similarity": None,
                "recognized": False
            })
            continue

        match = matches[0]
        milvus_id = int(match["id"])
        similarity = float(match["distance"])

        SIMILARITY_THRESHOLD = 0.45

        person = get_person_by_milvus_id(milvus_id)

        recognized = (
            person is not None
            and similarity >= SIMILARITY_THRESHOLD
        )

        faces.append({
            "bbox": face["bbox"],
            "name": person["name"] if recognized else None,
            "similarity": similarity,
            "recognized": recognized
        })

    return {
        "message": "Поиск завершён",
        "count": len(faces),
        "faces": faces
    }
