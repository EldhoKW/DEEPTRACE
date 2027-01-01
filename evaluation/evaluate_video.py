import json
import cv2
import torch
import sys
import numpy as np

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from models.video_cnn import VideoCNN

DATASET = ROOT / "datasets" / "LAV-DF (1)" / "LAV-DF"
METADATA = DATASET / "metadata.min.json"
MODEL_PATH = ROOT / "saved_models" / "video_cnn.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 8

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


class TestDataset(Dataset):

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]
        video_path = DATASET / record["file"]

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open: {video_path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total <= 0:
            cap.release()
            raise RuntimeError(f"Invalid video: {video_path}")

        indices = np.linspace(
            0, total - 1, min(5, total), dtype=int
        )

        frames = []

        for frame_index in indices:

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            success, frame = cap.read()

            if success:
                frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )
                frame = cv2.resize(frame, (224, 224))
                frames.append(transform(frame))

        cap.release()

        if not frames:
            raise RuntimeError(f"No frames extracted: {video_path}")

        # Repeat frames if fewer than five were extracted
        while len(frames) < 5:
            frames.append(frames[-1])

        label = int(bool(record["modify_video"]))

        return torch.stack(frames), label


def main():

    print("Device:", DEVICE)
    print("Loading test metadata...")

    with open(METADATA, "r", encoding="utf-8") as file:
        records = json.load(file)

    test_records = [
        r for r in records
        if r["split"] == "test"
        and (DATASET / r["file"]).is_file()
    ]

    print("Test videos:", len(test_records))

    test_dataset = TestDataset(test_records)

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Loading trained model...")

    model = VideoCNN(
        num_classes=2,
        pretrained=False
    ).to(DEVICE)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    actual = []
    predicted = []

    print("Evaluating test videos...")

    with torch.no_grad():

        for frames, labels in tqdm(test_loader):

            batch_size = frames.shape[0]

            frames = frames.to(DEVICE)

            # Process five frames per video
            frames = frames.view(
                batch_size * 5, 3, 224, 224
            )

            outputs = model(frames)

            probabilities = torch.softmax(
                outputs, dim=1
            )

            probabilities = probabilities.view(
                batch_size, 5, 2
            )

            average = probabilities.mean(dim=1)

            predictions = average.argmax(dim=1)

            actual.extend(labels.numpy().tolist())
            predicted.extend(predictions.cpu().numpy().tolist())

    print("\n========== VIDEO EVALUATION RESULTS ==========")

    accuracy = accuracy_score(actual, predicted)

    print(f"\nAccuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")

    print(classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["REAL", "FAKE"],
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(actual, predicted, labels=[0, 1]))

    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()