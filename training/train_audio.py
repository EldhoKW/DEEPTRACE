import sys
from pathlib import Path

# Add project root to Python path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from models.audio_cnn_lstm import AudioCNNLSTM
from preprocessing.audio_preprocessing import preprocess_audio


# Dataset paths
DATASET_DIR = BASE_DIR / "datasets" / "LA"

TRAIN_DIR = DATASET_DIR / "ASVspoof2019_LA_train" / "flac"
DEV_DIR = DATASET_DIR / "ASVspoof2019_LA_dev" / "flac"

PROTOCOL_DIR = DATASET_DIR / "ASVspoof2019_LA_cm_protocols"

TRAIN_PROTOCOL = PROTOCOL_DIR / "ASVspoof2019.LA.cm.train.trn.txt"
DEV_PROTOCOL = PROTOCOL_DIR / "ASVspoof2019.LA.cm.dev.trl.txt"

MODEL_DIR = BASE_DIR / "saved_models"
MODEL_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AudioDataset(Dataset):

    def __init__(self, audio_dir, protocol_file):

        self.audio_dir = audio_dir
        self.samples = []

        if not protocol_file.exists():
            raise FileNotFoundError(protocol_file)

        with open(protocol_file, "r") as file:

            for line in file:

                parts = line.strip().split()

                if len(parts) < 5:
                    continue

                audio_id = parts[1]
                label = parts[-1].lower()

                if label not in ["bonafide", "spoof"]:
                    continue

                audio_path = audio_dir / f"{audio_id}.flac"

                if audio_path.exists():

                    target = 0 if label == "bonafide" else 1

                    self.samples.append((audio_path, target))

        print(f"Loaded {len(self.samples)} audio files.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        audio_path, label = self.samples[index]

        spectrogram = preprocess_audio(audio_path)

        if spectrogram is None:
            spectrogram = torch.zeros(128, 251).numpy()

        spectrogram = torch.tensor(
            spectrogram,
            dtype=torch.float32
        ).unsqueeze(0)

        return spectrogram, torch.tensor(label, dtype=torch.long)


def train():

    print("Starting Audio Deepfake Detection Training")
    print("Device:", DEVICE)

    train_dataset = AudioDataset(TRAIN_DIR, TRAIN_PROTOCOL)
    dev_dataset = AudioDataset(DEV_DIR, DEV_PROTOCOL)

    if len(train_dataset) == 0 or len(dev_dataset) == 0:
        raise RuntimeError("Training or development dataset is empty.")

    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0)

    dev_loader = DataLoader(dev_dataset, batch_size=2, shuffle=False, num_workers=0)

    model = AudioCNNLSTM().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0001
    )

    best_accuracy = 0

    epochs = 5

    for epoch in range(epochs):

        model.train()

        total_loss = 0

        for audio, labels in tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{epochs}"
        ):

            audio = audio.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(audio)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)

        # Validation
        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for audio, labels in dev_loader:

                audio = audio.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(audio)

                predictions = torch.argmax(outputs, dim=1)

                correct += (predictions == labels).sum().item()
                total += labels.size(0)

        accuracy = 100 * correct / total

        print(f"\nEpoch: {epoch + 1}/{epochs}")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Development Accuracy: {accuracy:.2f}%")

        if accuracy > best_accuracy:

            best_accuracy = accuracy

            torch.save(
                model.state_dict(),
                MODEL_DIR / "audio_cnn_lstm.pth"
            )

            print("Best model saved successfully!")

    print("\nAudio training completed!")
    print("Best accuracy:", best_accuracy)


if __name__ == "__main__":
    train()