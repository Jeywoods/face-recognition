from insightface.app import FaceAnalysis

print("Инициализация InsightFace...")

app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

print("Подготовка моделей...")
app.prepare(
    ctx_id=-1,
    det_size=(640, 640)
)

print("\nМодели успешно загружены!")

for name, model in app.models.items():
    print(f"- {name}: {type(model).__name__}")
