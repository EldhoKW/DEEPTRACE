import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from models.audio_cnn_lstm import AudioCNNLSTM
from training.train_audio import AudioDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATASET_DIR = BASE_DIR / "datasets" / "LA"
AUDIO_DIR = DATASET_DIR / "ASVspoof2019_LA_dev" / "flac"

PROTOCOL = (
    DATASET_DIR
    / "ASVspoof2019_LA_cm_protocols"
    / "ASVspoof2019.LA.cm.dev.trl.txt"
)

MODEL_PATH = BASE_DIR / "saved_models" / "audio_cnn_lstm.pth"


def evaluate():
    print("Starting Audio Model Evaluation")
    print("Device:", DEVICE)

    dataset = AudioDataset(AUDIO_DIR, PROTOCOL)
   
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    model = AudioCNNLSTM().to(DEVICE)
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE)
    )
    model.eval()

    actual = []
    predicted = []

    with torch.no_grad():
        for audio, labels in loader:
            audio = audio.to(DEVICE)

            outputs = model(audio)
            predictions = torch.argmax(outputs, dim=1)

            actual.extend(labels.numpy())
            predicted.extend(predictions.cpu().numpy())

    print("\n========== AUDIO EVALUATION RESULTS ==========")
    print(f"Accuracy: {accuracy_score(actual, predicted) * 100:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            actual,
            predicted,
            target_names=["REAL", "FAKE"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(actual, predicted))


if __name__ == "__main__":
    evaluate()