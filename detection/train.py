
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DATA_YAML = BASE_DIR / "data.yaml"

print(DATA_YAML)

# Architecture seule : aucun poids pré-entraîné
model = YOLO("yolo11n.yaml")

model.train(
    data=str(DATA_YAML),
    epochs=10,
    imgsz=640,
    batch=8,
    patience=30,
    name="ACS"
)

print("Entraînement terminé.")
