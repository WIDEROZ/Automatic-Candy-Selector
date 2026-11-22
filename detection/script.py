
import torch
import re
from ultralytics import RTDETR

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CHECKPOINT_PATH = "../classification/modele_bonbons.pth"
MODEL_YAML = "rtdetr-resnet152.yaml"

# --------------------------------------------------
# CHARGER RT-DETR
# --------------------------------------------------

model = RTDETR(MODEL_YAML)

detector = model.model
target = detector.model.state_dict()

# --------------------------------------------------
# CHARGER LES POIDS RESNET152
# --------------------------------------------------

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

source = checkpoint["model_state_dict"]

# Retirer le préfixe backbone.
source = {
    k.replace("backbone.", "", 1): v
    for k, v in source.items()
    if k.startswith("backbone.")
}

# --------------------------------------------------
# CONVERTIR LES NOMS DES PARAMETRES
# --------------------------------------------------

converted = {}
unmapped = []

for target_key in target:

    source_key = None

    # Stem ResNet
    if target_key.startswith("0.layer.0.conv."):
        suffix = target_key.split(".conv.", 1)[1]
        source_key = "conv1." + suffix

    elif target_key.startswith("0.layer.0.bn."):
        suffix = target_key.split(".bn.", 1)[1]
        source_key = "bn1." + suffix

    else:
        # Stages ResNet
        match = re.match(
            r"([1-4])\.layer\.(\d+)\.(.+)",
            target_key
        )

        if match:
            stage, block, remainder = match.groups()

            stage_name = f"layer{stage}.{block}"

            mappings = {
                "cv1.conv.": "conv1.",
                "cv1.bn.": "bn1.",
                "cv2.conv.": "conv2.",
                "cv2.bn.": "bn2.",
                "cv3.conv.": "conv3.",
                "cv3.bn.": "bn3.",
                "shortcut.0.conv.": "downsample.0.",
                "shortcut.0.bn.": "downsample.1.",
            }

            for ultralytics_name, torchvision_name in mappings.items():
                if remainder.startswith(ultralytics_name):
                    suffix = remainder[len(ultralytics_name):]
                    source_key = (
                        stage_name + "." +
                        torchvision_name + suffix
                    )
                    break

    if source_key is not None and source_key in source:
        if source[source_key].shape == target[target_key].shape:
            converted[target_key] = source[source_key]
        else:
            unmapped.append((target_key, "shape mismatch"))
    else:
        unmapped.append((target_key, "not found"))

# --------------------------------------------------
# CHARGER LES POIDS DANS RT-DETR
# --------------------------------------------------

target.update(converted)

detector.model.load_state_dict(target, strict=True)

print("Transfert terminé !")
print("Paramètres transférés :", len(converted))
print("Paramètres non transférés :", len(unmapped))

if unmapped:
    print("\nExemples de paramètres non transférés :")
    for item in unmapped[:20]:
        print(item)

# --------------------------------------------------
# VERIFICATION
# --------------------------------------------------

print("\nArchitecture RT-DETR :")
model.info()

# Sauvegarder le modèle initialisé
torch.save(
    {
        "model": detector.state_dict(),
        "categories": checkpoint["categories"],
        "colors": checkpoint["colors"],
    },
    "rtdetr_resnet152_initialized.pth"
)

print("\nModèle sauvegardé !")
