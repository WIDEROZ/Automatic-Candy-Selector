import torch
import torch.nn as nn
import torch.optim as optim
import time


from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from HierarchicalCandyDataset import HierarchicalCandyDataset
from HierarchicalResNet import HierarchicalResNet




# ==========================================
# 1. Configuration
# ==========================================

BATCH_SIZE = 64       # Nombre d'images que le modèle entraine simultanément
LEARNING_RATE = 0.001 # Pas effectué lors de la décente en gradient
EPOCHS = input("Choisissez le nombre d'epoch : ") # Nombre de fois que l'on veut parcourir les images du dataset


# Utilisation du CPU ou du GPU NVIDIA
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Appareil utilisé :", device)


# ==========================================
# 2. Préparation des images
# ==========================================

train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406], # Moyenne RGB normalisé des images du dataset 
        std=[0.229, 0.224, 0.225]   # Écart-type RGB normalisé des images du dataset
    )
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406], # Moyenne RGB normalisé des images du dataset 
        std=[0.229, 0.224, 0.225]   # Écart-type RGB normalisé des images du dataset
    )
])


# ==========================================
# 3. Chargement du dataset
# ==========================================


train_dataset = HierarchicalDataset(
    "dataset/train",
    transform=train_transform
)

val_dataset = HierarchicalDataset(
    "dataset/val",
    transform=val_transform
)

# Vérification de la cohérence des labels
assert train_dataset.categories == val_dataset.categories
assert train_dataset.colors == val_dataset.colors

num_categories = len(train_dataset.categories)
num_colors = len(train_dataset.colors)

print("Catégories :", train_dataset.categories)
print("Couleurs :", train_dataset.colors)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=4,
    pin_memory=(device.type == "cuda"),
    persistent_workers=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=(device.type == "cuda"),
    persistent_workers=True
)

# ================================================================
# 4. Chargement du modèle et définition des couches de sortie
# ================================================================


# Chargement de ResNet152
model = torch.hub.load(
    "pytorch/vision:v0.10.0",
    "resnet152",
    pretrained=True
)



# Gel des couches pré-entraînées
for param in model.parameters():
    param.requires_grad = False

num_features = model.fc.in_features

# Deux têtes de classification
model.fc = nn.Identity()

model.category_classifier = nn.Linear(
    num_features,
    num_categories
)

model.color_classifier = nn.Linear(
    num_features,
    num_colors
)

# Load model
model = HierarchicalResNet(
    num_categories,
    num_colors
).to(device)



# ==========================================
# 5. Fonction de perte et optimiseur
# ==========================================

criterion_category = nn.CrossEntropyLoss()
criterion_color = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    list(model.category_classifier.parameters()) +
    list(model.color_classifier.parameters()),
    lr=LEARNING_RATE
)

# ==========================================
# 6. Boucle d'entraînement
# ==========================================

print("Starting train...")

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(device.type == "cuda")
)

program_start_time = time.time()

for epoch in range(EPOCHS):
    # Début de l'epoch
    epoch_start_time = time.time()

    model.train()

    # Le backbone reste gelé
    model.backbone.eval()

    running_loss = 0.0

    category_correct = 0
    color_correct = 0
    total = 0

    for images, category_labels, color_labels in train_loader:
        images = images.to(device, non_blocking=True)
        category_labels = category_labels.to(device, non_blocking=True)
        color_labels = color_labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # Mixed Precision (réduction du temp de calcul si device = GPU CUDA)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            category_outputs, color_outputs = model(images)

            loss_category = criterion_category(category_outputs, category_labels)
            loss_color = criterion_color(color_outputs, color_labels)
            loss = loss_category + loss_color 

        # Déscente en gradient
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Accumule l'erreur totale sur l'ensemble des images
        running_loss += loss.item() * images.size(0)

        # Indice de la catégorie prédite
        category_predictions = category_outputs.argmax(dim=1)
        color_predictions = color_outputs.argmax(dim=1)

        # Nombre de catégories correctes
        category_correct += (
            category_predictions == category_labels
        ).sum().item()

        color_correct += (
            color_predictions == color_labels
        ).sum().item()

        # On ajoute le nombre d'images dans une variable
        total += images.size(0)

    train_loss = running_loss / total

    category_accuracy = 100 * category_correct / total
    color_accuracy = 100 * color_correct / total


    # Fin de l'epoch
    epoch_end_time = time.time()

    epoch_duration = epoch_end_time - epoch_start_time

    minutes = int(epoch_duration // 60)
    seconds = epoch_duration % 60

    print(
        f"\nEpoch [{epoch+1}/{EPOCHS}] "
        f"Loss: {train_loss:.4f} "
        f"Category Acc: {category_accuracy:.2f}% "
        f"Color Acc: {color_accuracy:.2f}% "
        f"Time: {minutes} min {seconds:.2f} sec"
    )





# ==========================================
# 7. Sauvegarde du modèle
# ==========================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "categories": train_dataset.categories,
        "colors": train_dataset.colors
    },
    "modele_bonbons.pth"
)


# ==========================================
# 8. Temps total du programme
# ==========================================

program_end_time = time.time()

total_duration = program_end_time - program_start_time

total_minutes = int(total_duration // 60)
total_seconds = total_duration % 60

print("\n================================")
print("ENTRAÎNEMENT TERMINÉ")
print("================================")

print(
    f"Temps total : {total_minutes} min "
    f"{total_seconds:.2f} sec"
)



print("Modèle sauvegardé dans modele_bonbons.pth")
