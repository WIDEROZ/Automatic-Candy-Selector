import torch
import torch.nn as nn
from torchvision.models import resnet152

class ResNet152Backbone(nn.Module):
    def __init__(self, checkpoint_path):
        super().__init__()

        self.model = resnet152(weights=None)

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        state_dict = checkpoint["model_state_dict"]

        backbone_state_dict = {
            k.replace("backbone.", "", 1): v
            for k, v in state_dict.items()
            if k.startswith("backbone.")
        }

        # La couche fc n'est pas nécessaire
        backbone_state_dict = {
            k: v for k, v in backbone_state_dict.items()
            if not k.startswith("fc.")
        }

        self.model.load_state_dict(
            backbone_state_dict,
            strict=True
        )

    def forward(self, x):
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)

        x = self.model.layer1(x)
        f1 = self.model.layer2(x)
        f2 = self.model.layer3(f1)
        f3 = self.model.layer4(f2)

        return [f1, f2, f3]