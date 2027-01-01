import torch
import torch.nn as nn
from torchvision import models


class MultimodalAttention(nn.Module):

    def __init__(self, num_classes=2, pretrained=True):
        super(MultimodalAttention, self).__init__()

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

        # Project both modalities to the same feature size
        self.video_projection = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU()
        )

        self.audio_projection = nn.Sequential(
            nn.Linear(2048, 256),
            nn.LayerNorm(256),
            nn.ReLU()
        )

        # Learn attention weights for video and audio
        self.attention = nn.Sequential(
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, video, audio):

        batch_size, num_frames, channels, height, width = video.shape

        # Extract video features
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

        # Extract audio features
        audio_features = self.audio_cnn(audio)

        # Project features
        video_features = self.video_projection(video_features)
        audio_features = self.audio_projection(audio_features)

        # Create two modality feature tokens
        features = torch.stack(
            [video_features, audio_features],
            dim=1
        )

        # Calculate attention weights
        attention_scores = self.attention(features)
        attention_weights = torch.softmax(attention_scores, dim=1)

        # Weighted feature fusion
        combined_features = (
            features * attention_weights
        ).sum(dim=1)

        # Classification
        output = self.classifier(combined_features)

        return output