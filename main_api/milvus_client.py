
from pymilvus import MilvusClient
from pathlib import Path

MILVUS_PATH = Path("data/milvus.db")

MILVUS_PATH.parent.mkdir(parents=True, exist_ok=True)

client = MilvusClient(
    uri=str(MILVUS_PATH)
)

COLLECTION_NAME = "face_embeddings"
EMBEDDING_DIMENSION = 512



def init_milvus():
    if not client.has_collection(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric_type="COSINE",
            auto_id=True
        )
        print("Коллекция Milvus создана!")
    else:
        print("Коллекция уже существует")

    # Загружаем коллекцию для выполнения поиска
    client.load_collection(
        collection_name=COLLECTION_NAME
    )

    print("Коллекция Milvus загружена и готова к поиску!")



def add_embedding(embedding: list[float]):
    result = client.insert(
        collection_name=COLLECTION_NAME,
        data=[
            {
                "vector": embedding
            }
        ]
    )

    return int(result["ids"][0])


def search_embedding(
    embedding: list[float],
    limit: int = 1
):
    results = client.search(
        collection_name=COLLECTION_NAME,
        data=[embedding],
        limit=limit,
        output_fields=["vector"]
    )

    return results[0]


def delete_embedding(milvus_id: int):
    client.delete(
        collection_name=COLLECTION_NAME,
        ids=[milvus_id]
    )
