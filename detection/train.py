
from pathlib import Path
from ultralytics import YOLO
import time

BASE_DIR = Path(__file__).resolve().parent
DATA_YAML = BASE_DIR / "data.yaml"

# Aucun poids pré-entraîné
model = YOLO("yolo11n.yaml")

EPOCHS = (int) (input("Choisissez le nombre d'epoch : ")) # Nombre de fois que l'on veut parcourir les images du dataset

start_time = time.time()

model.train(
    data=str(DATA_YAML),
    epochs=EPOCHS,
    imgsz=640,
    batch=64,
    patience=30,
    name="ACS"
)

end_time = time.time()

total_duration = end_time - start_time

total_minutes = int(total_duration // 60)
total_seconds = total_duration % 60

print("\n================================")
print("ENTRAÎNEMENT TERMINÉ")
print("================================")

print(
    f"Temps total : {total_minutes} min "
    f"{total_seconds:.2f} sec"
)
