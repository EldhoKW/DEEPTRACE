import torch
import torch.nn as nn
from torchvision import models


class VideoCNN(nn.Module):

    def __init__(self, num_classes=2, pretrained=True):
        super(VideoCNN, self).__init__()

        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        self.cnn = models.resnet18(weights=weights)

        in_features = self.cnn.fc.in_features

        self.cnn.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.cnn(x)


if __name__ == "__main__":

    model = VideoCNN(pretrained=False)

    dummy_input = torch.randn(4, 3, 224, 224)

    output = model(dummy_input)

    print("Video CNN model created successfully!")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)