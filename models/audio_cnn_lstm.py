import torch
import torch.nn as nn


class AudioCNNLSTM(nn.Module):

    def __init__(self, num_classes=2):
        super(AudioCNNLSTM, self).__init__()

        self.cnn = nn.Sequential(

            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.lstm = nn.LSTM(
            input_size=128 * 16,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.3,
            bidirectional=True
        )

        self.classifier = nn.Sequential(

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.cnn(x)

        # Convert CNN features into a sequence
        x = x.permute(0, 3, 1, 2)

        batch_size, time_steps, channels, height = x.shape

        x = x.reshape(
            batch_size,
            time_steps,
            channels * height
        )

        x, _ = self.lstm(x)

        # Use the final time step
        x = x[:, -1, :]

        output = self.classifier(x)

        return output


if __name__ == "__main__":

    model = AudioCNNLSTM()

    dummy_input = torch.randn(4, 1, 128, 251)

    output = model(dummy_input)

    print("Audio CNN-LSTM model created successfully!")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)