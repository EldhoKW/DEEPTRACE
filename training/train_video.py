import json
import cv2
import torch
import torch.nn as nn
import numpy as np
import random
import sys

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from models.video_cnn import VideoCNN

DATASET = ROOT / "datasets" / "LAV-DF (1)" / "LAV-DF"
METADATA = DATASET / "metadata.min.json"

MODEL_DIR = ROOT / "saved_models"
MODEL_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 2
EPOCHS = 5
FRAMES_PER_VIDEO = 5
MAX_TRAIN = 10000
MAX_DEV = 3000

random.seed(42)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def select_balanced(records, limit):

    real = [r for r in records if not r["modify_video"]]
    fake = [r for r in records if r["modify_video"]]

    random.shuffle(real)
    random.shuffle(fake)

    count = limit // 2

    selected = real[:count] + fake[:count]

    random.shuffle(selected)

    return selected


class LAVDFDataset(Dataset):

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
            0,
            total - 1,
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


def evaluate(model, loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for frames, labels in loader:

            batch = frames.shape[0]

            frames = frames.to(DEVICE)
            labels = labels.to(DEVICE)

            frames = frames.view(
                batch * FRAMES_PER_VIDEO, 3, 224, 224
            )

            outputs = model(frames)

            probabilities = torch.softmax(
                outputs, dim=1
            )

            probabilities = probabilities.view(
                batch, FRAMES_PER_VIDEO, 2
            )

            average = probabilities.mean(dim=1)

            predictions = average.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100 * correct / max(total, 1)


def main():

    print("Device:", DEVICE)

    print("Loading metadata...")

    with open(METADATA, "r", encoding="utf-8") as file:
        records = json.load(file)

    train_records = [
        r for r in records
        if r["split"] == "train"
        and (DATASET / r["file"]).is_file()
    ]

    dev_records = [
        r for r in records
        if r["split"] == "dev"
        and (DATASET / r["file"]).is_file()
    ]

    train_records = select_balanced(train_records, MAX_TRAIN)
    dev_records = select_balanced(dev_records, MAX_DEV)

    print("Training videos:", len(train_records))
    print("Validation videos:", len(dev_records))

    train_loader = DataLoader(
        LAVDFDataset(train_records),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    dev_loader = DataLoader(
        LAVDFDataset(dev_records),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Loading pretrained ResNet18...")

    model = VideoCNN(
        num_classes=2,
        pretrained=True
    ).to(DEVICE)

    criterion = nn.NLLLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.00005
    )

    best_accuracy = 0

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0

        for frames, labels in tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS}"
        ):

            batch = frames.shape[0]

            frames = frames.to(DEVICE)
            labels = labels.to(DEVICE)

            frames = frames.view(
                batch * FRAMES_PER_VIDEO, 3, 224, 224
            )

            optimizer.zero_grad()

            outputs = model(frames)

            probabilities = torch.softmax(
                outputs, dim=1
            )

            probabilities = probabilities.view(
                batch, FRAMES_PER_VIDEO, 2
            )

            average = probabilities.mean(dim=1)

            loss = criterion(
                torch.log(average + 1e-8),
                labels
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        accuracy = evaluate(model, dev_loader)

        print(f"\nEpoch: {epoch + 1}")
        print(f"Training loss: {total_loss / len(train_loader):.4f}")
        print(f"Validation accuracy: {accuracy:.2f}%")

        if accuracy > best_accuracy:

            best_accuracy = accuracy

            torch.save(
                model.state_dict(),
                MODEL_DIR / "video_cnn.pth"
            )

            print("Best model saved!")

    print("\nTraining completed!")
    print("Best validation accuracy:", best_accuracy)


if __name__ == "__main__":
    main()