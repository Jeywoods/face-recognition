
from milvus_client import (
    init_milvus,
    add_embedding,
    search_embedding
)

import numpy as np

init_milvus()

# Временный тестовый вектор
embedding = np.random.rand(512).astype(float).tolist()

milvus_id = add_embedding(embedding)

print("Добавлен вектор:", milvus_id)

results = search_embedding(embedding)

print("Результат поиска:")
print(results)

print("Milvus Lite успешно работает!")
