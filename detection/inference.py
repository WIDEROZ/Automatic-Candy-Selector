
from pathlib import Path
from ultralytics import YOLO
import cv2

# Dossier du projet
BASE_DIR = Path(__file__).resolve().parent

# Chemin vers les poids du modèle entraîné
MODEL_PATH = BASE_DIR / "best.pt"

image_file = input("Entrez le nom du fichier de l'image :")

# Image à analyser
IMAGE_PATH = BASE_DIR / "image" / image_file

# Vérification des fichiers
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

if not IMAGE_PATH.exists():
    raise FileNotFoundError(f"Image introuvable : {IMAGE_PATH}")

# Chargement du modèle
model = YOLO(str(MODEL_PATH))

# Inférence
results = model.predict(
    source=str(IMAGE_PATH),
    imgsz=640,
    conf=0.25,
    iou=0.45,
    save=True,
    show=False
)

# Affichage des détections
for result in results:
    annotated_image = result.plot()

    # Récupérer la résolution de l'image
    height, width = annotated_image.shape[:2]

    # Taille maximale de la fenêtre
    max_width = 1200
    max_height = 800

    # Calcul du facteur de réduction
    scale = min(max_width / width, max_height / height, 1)

    # Redimensionnement en conservant les proportions
    new_width = int(width * scale)
    new_height = int(height * scale)

    resized_image = cv2.resize(
        annotated_image,
        (new_width, new_height)
    )

    # Affichage
    cv2.imshow("Detection YOLO - Bonbons", resized_image)

    # Afficher pendant 10 secondes
    cv2.waitKey(30000)

    # Fermer la fenêtre
    cv2.destroyAllWindows()

