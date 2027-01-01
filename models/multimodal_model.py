import torch
import torch.nn as nn
from torchvision import models


class MultimodalModel(nn.Module):

    def __init__(self, num_classes=2, pretrained=True):
        super(MultimodalModel, self).__init__()

        # Video feature extractor
        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained else None
        )

        self.video_cnn = models.resnet18(weights=weights)

        self.video_cnn.fc = nn.Identity()
        
        # Audio feature extractor
        self.audio_cnn = nn.Sequential(

            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),

            nn.Flatten()
        )

        # Feature fusion
        self.classifier = nn.Sequential(

            nn.Linear(512 + 128 * 4 * 4, 256),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(256, num_classes)
        )

    def forward(self, video, audio):
        batch_size, num_frames, channels, height, width = video.shape

        video = video.reshape(
            batch_size * num_frames,
            channels,
            height,
            width
        )

        video_features = self.video_cnn(video)

        video_features = video_features.reshape(
            batch_size,
            num_frames,
            -1
        )

        video_features = video_features.mean(dim=1)

        audio_features = self.audio_cnn(audio)

        combined_features = torch.cat(
            (video_features, audio_features),
            dim=1
        )

        output = self.classifier(combined_features)

        return output