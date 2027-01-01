import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

sys.path.append(str(Path(__file__).resolve().parent.parent))

from models.multimodal_model import MultimodalModel
from preprocessing.av_preprocessing import preprocess_av


# ---------------- SETTINGS ----------------

DATASET_DIR = Path("datasets/LAV-DF (1)/LAV-DF")
METADATA_FILE = DATASET_DIR / "metadata.min.json"

MODEL_PATH = Path("saved_models/multimodal_model.pth")

MAX_TRAIN = 200
MAX_DEV = 100

BATCH_SIZE = 1
EPOCHS = 1
LEARNING_RATE = 0.0001

DEVICE = torch.device("cpu")

random.seed(42)
torch.manual_seed(42)

# ImageNet normalization
image_transform = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)


# ---------------- DATASET ----------------

class AudioVideoDataset(Dataset):

  def __init__(self, records):
        self.records = records

  def __len__(self):
        return len(self.records)

  def __getitem__(self, index):

   item = self.records[index]

   video_path = DATASET_DIR / item["file"]

   result = preprocess_av(video_path)

   if result is None:
            raise RuntimeError(f"Preprocessing failed: {video_path}")

   frames = result["video"]

        # Select the middle video frame
   frames = torch.from_numpy(frames).permute(0, 3, 1, 2)

   frames = torch.stack([
      image_transform(frame) for frame in frames
])

   audio = torch.from_numpy(result["audio"]).unsqueeze(0)

        # REAL only when neither modality is manipulated
   label = int(
            item["modify_video"] or item["modify_audio"]
        )
   return frames, audio, torch.tensor(label, dtype=torch.long)


# ---------------- LOAD METADATA ----------------

print("Loading dataset metadata...")

with open(METADATA_FILE, "r") as file:
    metadata = json.load(file)

train_records = [
    item for item in metadata
    if item["split"] == "train"
]

dev_records = [
    item for item in metadata
    if item["split"] == "dev"
]
print("\nTraining label combinations:")

for video_flag, audio_flag in [
    (False, False),
    (False, True),
    (True, False),
    (True, True)
]:
    count = sum(
        item["modify_video"] == video_flag
        and item["modify_audio"] == audio_flag
        for item in train_records
    )

    print(
        f"Video modified: {video_flag}, "
        f"Audio modified: {audio_flag} = {count}"
    )
def balanced_sample(records, limit):
    real_records = [
        item for item in records
        if not item["modify_video"] and not item["modify_audio"]
    ]

    fake_groups = {
        (False, True): [],
        (True, False): [],
        (True, True): []
    }

    for item in records:
        key = (item["modify_video"], item["modify_audio"])

        if key in fake_groups:
            fake_groups[key].append(item)

    real_limit = limit // 2
    fake_limit = limit - real_limit

    selected = random.sample(real_records, real_limit)

    base_count = fake_limit // 3
    remainder = fake_limit % 3

    for index, group in enumerate(fake_groups.values()):
        count = base_count + (1 if index < remainder else 0)
        selected.extend(random.sample(group, count))

    random.shuffle(selected)
    return selected


train_records = balanced_sample(train_records, MAX_TRAIN)
dev_records = balanced_sample(dev_records, MAX_DEV)
print("Training REAL:", sum(
    not (item["modify_video"] or item["modify_audio"])
    for item in train_records
))

print("Training FAKE:", sum(
    item["modify_video"] or item["modify_audio"]
    for item in train_records
))

print("Development REAL:", sum(
    not (item["modify_video"] or item["modify_audio"])
    for item in dev_records
))

print("Development FAKE:", sum(
    item["modify_video"] or item["modify_audio"]
    for item in dev_records
))

print("Training videos:", len(train_records))
print("Development videos:", len(dev_records))


# ---------------- DATA LOADERS ----------------

train_dataset = AudioVideoDataset(train_records)
dev_dataset = AudioVideoDataset(dev_records)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

dev_loader = DataLoader(
    dev_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ---------------- MODEL ----------------

print("Creating multimodal model...")

model = MultimodalModel(pretrained=True).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
print("Previous multimodal checkpoint loaded successfully.")

class_weights = torch.tensor(
    [1.0, 1.0],
    dtype=torch.float32,
    device=DEVICE
)

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.Adam([
    {
        "params": model.video_cnn.parameters(),
        "lr": 0.00001
    },
    {
        "params": model.audio_cnn.parameters(),
        "lr": 0.0001
    },
    {
        "params": model.classifier.parameters(),
        "lr": 0.0001
    }
])

# ---------------- TRAINING ----------------

best_accuracy = 0.0

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0
    real_count = 0
    fake_count = 0

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    for batch_index, (video, audio, labels) in enumerate(train_loader):

        video = video.to(DEVICE)
        audio = audio.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(video, audio)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()
        real_count += (labels == 0).sum().item()
        fake_count += (labels == 1).sum().item()

        total_loss += loss.item()

        if (batch_index + 1) % 50 == 0:
            print(
                f"Training: {batch_index + 1}/{len(train_loader)} "
                f"| Loss: {loss.item():.4f}"
            )
    print("\nChecking training predictions...")
    model.eval()

    train_real_probs = []
    train_fake_probs = []

    with torch.no_grad():
        for video, audio, labels in train_loader:
            video = video.to(DEVICE)
            audio = audio.to(DEVICE)

            outputs = model(video, audio)
            probs = torch.softmax(outputs, dim=1)[:, 1]

            for probability, label in zip(probs, labels):
                if label.item() == 0:
                    train_real_probs.append(probability.item())
                else:
                    train_fake_probs.append(probability.item())

        print(
        "Average FAKE probability for REAL training videos:",
        round(sum(train_real_probs) / len(train_real_probs), 4)
    )

    print(
        "Average FAKE probability for FAKE training videos:",
        round(sum(train_fake_probs) / len(train_fake_probs), 4)
    )

    print("REAL probability range:",
          min(train_real_probs), max(train_real_probs))

    print("FAKE probability range:",
          min(train_fake_probs), max(train_fake_probs))

    print("REAL probability standard deviation:",
          np.std(train_real_probs))

    print("FAKE probability standard deviation:",
          np.std(train_fake_probs))
        # Check individual modality accuracy
    print("\nChecking individual modality accuracy...")

    modality_probabilities = {
        "Video only": [],
        "Audio only": [],
        "Combined": []
    }

    dev_labels = []

    with torch.no_grad():
        for video, audio, labels in dev_loader:

            video = video.to(DEVICE)
            audio = audio.to(DEVICE)

            zero_video = torch.zeros_like(video)
            zero_audio = torch.zeros_like(audio)

            outputs = {
                "Video only": model(video, zero_audio),
                "Audio only": model(zero_video, audio),
                "Combined": model(video, audio)
            }

            dev_labels.extend(labels.cpu().tolist())

            for name, logits in outputs.items():
                probabilities = torch.softmax(logits, dim=1)[:, 1]
                modality_probabilities[name].extend(
                    probabilities.cpu().tolist()
                )

    actual = np.array(dev_labels)

    for name, probabilities in modality_probabilities.items():

        predicted = (np.array(probabilities) >= 0.5).astype(int)

        matrix = np.zeros((2, 2), dtype=int)

        for true, pred in zip(actual, predicted):
            matrix[true, pred] += 1

        accuracy = (predicted == actual).mean() * 100

        print(f"\n{name} accuracy: {accuracy:.2f}%")
        print("Confusion matrix [REAL, FAKE]:")
        print(matrix)
    average_loss = total_loss / len(train_loader)
    print("REAL training samples:", real_count)
    print("FAKE training samples:", fake_count)

    # ---------------- VALIDATION ----------------

    model.eval()

    correct = 0
    total = 0

    all_predictions = []
    all_labels = []
    all_fake_probabilities = []
    total = 0

    with torch.no_grad():

        for video, audio, labels in dev_loader:

            video = video.to(DEVICE)
            audio = audio.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(video, audio)
            fake_probs = torch.softmax(outputs, dim=1)[:, 1]
            all_fake_probabilities.extend(fake_probs.cpu().tolist())
            predictions = torch.argmax(outputs, dim=1)
            if total < 5:
             print("Prediction probabilities:", torch.softmax(outputs, dim=1).cpu().numpy())

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

        accuracy = 100 * correct / total

    from sklearn.metrics import confusion_matrix, classification_report
    from sklearn.metrics import balanced_accuracy_score

    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_predictions))

    print("\nClassification Report:")
    print(classification_report(
        all_labels,
        all_predictions,
        target_names=["REAL", "FAKE"]
    ))

    print("\nThreshold Analysis:")

    for threshold in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
        threshold_predictions = [
            1 if p >= threshold else 0
            for p in all_fake_probabilities
        ]

        score = balanced_accuracy_score(
            all_labels,
            threshold_predictions
        )

        print(
            f"Threshold {threshold:.2f}: "
            f"{score * 100:.2f}% balanced accuracy"
        )

    print(f"\nTraining Loss: {average_loss:.4f}")
    print(f"Development Accuracy: {accuracy:.2f}%")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        torch.save(model.state_dict(), MODEL_PATH)
        print("Best multimodal model saved!")
print(f"Best development accuracy: {best_accuracy:.2f}%")