import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import json
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from models.multimodal_attention import MultimodalAttention
from preprocessing.av_preprocessing import preprocess_av


# ---------------- SETTINGS ----------------

DATASET_DIR = Path("datasets/LAV-DF (1)/LAV-DF")
METADATA_FILE = DATASET_DIR / "metadata.min.json"

MODEL_PATH = Path("saved_models/multimodal_attention.pth")

MAX_TRAIN = 500
MAX_DEV = 100

BATCH_SIZE = 1
EPOCHS = 3
LEARNING_RATE = 0.0001

DEVICE = torch.device("cpu")

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)


# ---------------- DATASET ----------------

class LAVDFDataset(Dataset):

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        item = self.records[index]

        video_path = DATASET_DIR / item["file"]

        data = preprocess_av(str(video_path))

        if data is None:
            raise RuntimeError(
                f"Preprocessing failed: {video_path}"
            )

        video = torch.tensor(
            data["video"], dtype=torch.float32
        ).permute(0, 3, 1, 2)

        mean = torch.tensor(
            [0.485, 0.456, 0.406]
        ).view(1, 3, 1, 1)

        std = torch.tensor(
            [0.229, 0.224, 0.225]
        ).view(1, 3, 1, 1)

        video = (video - mean) / std

        audio = torch.tensor(
            data["audio"], dtype=torch.float32
        ).unsqueeze(0)

        label = int(
            item["modify_video"] or item["modify_audio"]
        )

        return video, audio, label
print("Loading metadata...")

with open(METADATA_FILE, "r") as f:
    metadata = json.load(f)

train_records = [
    item for item in metadata
    if item["split"] == "train"
]

dev_records = [
    item for item in metadata
    if item["split"] == "dev"
]

real_train = [
    item for item in train_records
    if not (item["modify_video"] or item["modify_audio"])
]

fake_train = [
    item for item in train_records
    if item["modify_video"] or item["modify_audio"]
]

real_dev = [
    item for item in dev_records
    if not (item["modify_video"] or item["modify_audio"])
]

fake_dev = [
    item for item in dev_records
    if item["modify_video"] or item["modify_audio"]
]

random.shuffle(real_train)
random.shuffle(fake_train)
random.shuffle(real_dev)
random.shuffle(fake_dev)

train_records = (
    real_train[:MAX_TRAIN // 2]
    + fake_train[:MAX_TRAIN // 2]
)

dev_records = (
    real_dev[:MAX_DEV // 2]
    + fake_dev[:MAX_DEV // 2]
)

random.shuffle(train_records)
random.shuffle(dev_records)

print("Training samples:", len(train_records))
print("Validation samples:", len(dev_records))


# ---------------- DATALOADERS ----------------

train_dataset = LAVDFDataset(train_records)
dev_dataset = LAVDFDataset(dev_records)

train_labels = [
    int(item["modify_video"] or item["modify_audio"])
    for item in train_records
]

class_counts = np.bincount(train_labels)

sample_weights = [
    1.0 / class_counts[label]
    for label in train_labels
]

sampler = WeightedRandomSampler(
    sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0
)

dev_loader = DataLoader(
    dev_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ---------------- MODEL ----------------

print("Loading attention model...")

model = MultimodalAttention(
    pretrained=True
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ---------------- TRAINING ----------------

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    for step, (video, audio, labels) in enumerate(train_loader):

        video = video.to(DEVICE)
        audio = audio.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(video, audio)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        if (step + 1) % 20 == 0:
            print(
                f"Step {step + 1}/{len(train_loader)}, "
                f"Loss: {loss.item():.4f}"
            )

    average_loss = total_loss / len(train_loader)

    print("Average training loss:", round(average_loss, 4))


    # ---------------- VALIDATION ----------------

    model.eval()

    correct = 0
    total = 0

    confusion = np.zeros((2, 2), dtype=int)

    with torch.no_grad():

        for video, audio, labels in dev_loader:

            video = video.to(DEVICE)
            audio = audio.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(video, audio)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            for true, pred in zip(
                labels.cpu().numpy(),
                predictions.cpu().numpy()
            ):
                confusion[true, pred] += 1

    accuracy = 100 * correct / total

    print("\nValidation accuracy:", round(accuracy, 2), "%")

    print("Confusion Matrix [REAL, FAKE]:")
    print(confusion)

    torch.save(
        model.state_dict(),
        MODEL_PATH
    )

    print("Attention model saved:", MODEL_PATH)


print("\nAttention model training completed!")