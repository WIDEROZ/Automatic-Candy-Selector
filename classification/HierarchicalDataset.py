
import os
from PIL import Image
from torch.utils.data import Dataset

class HierarchicalDataset(Dataset):
    """
    Manage easily Hirerarchical datasets
    Attributes :
        - root_dir :   Root directory of the Hierarchical Class
        - transform :  Transformation to apply to each images in the dataset
        - samples :    List containing tuples of 3 : (image_path, category_label, color_label) 
        - categories : List of the category of each candy
    
    Methods : 
        - __len__() : Length of samples
        - __getitem__(id) : 
        
    """

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

        # ---------- Préparation des catégories ---------- #
        self.categories = sorted([
            cat
            for cat in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, cat))
        ])

        self.category_id = {
            category: id
            for id, category in enumerate(self.categories)
        }

        # ---------- Récupération des couleurs ---------- #
        colors = set()

        for category in self.categories:
            category_path = os.path.join(root_dir, category)

            for color in os.listdir(category_path):
                color_path = os.path.join(category_path, color)

                if os.path.isdir(color_path):
                    colors.add(color)

        self.colors = sorted(colors)

        self.color_id = {
            color: id
            for id, color in enumerate(self.colors)
        }


        # ---------- Préparation des images ---------- #
        for category in self.categories:
            category_path = os.path.join(root_dir, category)

            for color in os.listdir(category_path):
                color_path = os.path.join(category_path, color)

                if not os.path.isdir(color_path):
                    continue

                for filename in os.listdir(color_path):
                    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                        image_path = os.path.join(color_path, filename)

                        category_label = self.category_id[category]
                        color_label = self.color_id[color]

                        self.samples.append((
                            image_path,
                            category_label,
                            color_label
                        ))

    def __len__(self):
        """
        Length of samples
        Returns :
            length of samples
        """
        return len(self.samples)

    def __getitem__(self, id):
        """
        get 
        Parameters :
            - id : position of the item in the sample list
        Returns : 
            image, category_label, color_label
        """
        image_path, category_label, color_label = self.samples[id]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, category_label, color_label
