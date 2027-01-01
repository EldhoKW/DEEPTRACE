import json
import cv2
import torch
import sys
import numpy as np

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from models.video_cnn import VideoCNN

DATASET = ROOT / "datasets" / "LAV-DF (1)" / "LAV-DF"
METADATA = DATASET / "metadata.min.json"
MODEL_PATH = ROOT / "saved_models" / "video_cnn.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 2
FRAMES_PER_VIDEO = 5

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


class ValidationDataset(Dataset):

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
            0, total - 1,
            min(FRAMES_PER_VIDEO, total),
            dtype=int
        )

        frames = []

        for frame_index in indices:

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            success, frame = cap.read()

            if success:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (224, 224))
                frames.append(transform(frame))

        cap.release()

        if not frames:
            raise RuntimeError(f"No frames extracted: {video_path}")

        while len(frames) < FRAMES_PER_VIDEO:
            frames.append(frames[-1])

        label = int(bool(record["modify_video"]))

        return torch.stack(frames), label


def main():

    print("Device:", DEVICE)
    print("Loading validation metadata...")

    with open(METADATA, "r", encoding="utf-8") as file:
        records = json.load(file)

    records = [
        r for r in records
        if r["split"] == "dev"
        and (DATASET / r["file"]).is_file()
    ]

    print("Validation videos:", len(records))

    loader = DataLoader(
        ValidationDataset(records),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = VideoCNN(num_classes=2, pretrained=False).to(DEVICE)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    actual = []
    fake_scores = []

    print("Calculating predictions...")

    with torch.no_grad():

        for frames, labels in tqdm(loader):

            batch = frames.shape[0]

            frames = frames.to(DEVICE)

            frames = frames.view(
                batch * FRAMES_PER_VIDEO, 3, 224, 224
            )

            outputs = model(frames)

            probabilities = torch.softmax(outputs, dim=1)

            probabilities = probabilities.view(
                batch, FRAMES_PER_VIDEO, 2
            )

            average = probabilities.mean(dim=1)

            fake_scores.extend(average[:, 1].cpu().numpy())
            actual.extend(labels.numpy())

    actual = np.array(actual)
    fake_scores = np.array(fake_scores)

    print("\n========== THRESHOLD RESULTS ==========")

    best_threshold = 0.50
    best_score = 0

    for threshold in np.arange(0.30, 0.76, 0.05):

        predictions = (fake_scores >= threshold).astype(int)

        accuracy = accuracy_score(actual, predictions)
        balanced = balanced_accuracy_score(actual, predictions)

        print(
            f"Threshold: {threshold:.2f} | "
            f"Accuracy: {accuracy * 100:.2f}% | "
            f"Balanced accuracy: {balanced * 100:.2f}%"
        )

        if balanced > best_score:
            best_score = balanced
            best_threshold = threshold

    print("\nBest threshold:", round(best_threshold, 2))
    print("Best balanced accuracy:", round(best_score * 100, 2), "%")

    output_path = ROOT / "saved_models" / "video_threshold.txt"

    with open(output_path, "w") as file:
        file.write(str(round(best_threshold, 2)))

    print("\nThreshold saved to:", output_path)


if __name__ == "__main__":
    main()