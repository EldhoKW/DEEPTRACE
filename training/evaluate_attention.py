import sys
import json
import random
from pathlib import Path

import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import Dataset, DataLoader

sys.path.append(str(Path(__file__).resolve().parent.parent))

from models.multimodal_attention import MultimodalAttention
from preprocessing.av_preprocessing import preprocess_av


# SETTINGS
ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "datasets/LAV-DF (1)/LAV-DF"
METADATA_PATH = DATASET_DIR / "metadata.min.json"
MODEL_PATH = ROOT / "saved_models/multimodal_attention.pth"

DEVICE = torch.device("cpu")
random.seed(42)


# LOAD VALIDATION DATA
print("Loading metadata...")

with open(METADATA_PATH, "r") as f:
    metadata = json.load(f)

dev_records = [
    item for item in metadata
    if item["split"] == "dev"
]

real_records = [
    item for item in dev_records
    if not item["modify_video"] and not item["modify_audio"]
]

fake_records = [
    item for item in dev_records
    if item["modify_video"] or item["modify_audio"]
]

random.shuffle(real_records)
random.shuffle(fake_records)

records = real_records[:50] + fake_records[:50]
random.shuffle(records)

print("Evaluation samples:", len(records))


# DATASET
class EvaluationDataset(Dataset):

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        item = self.records[index]
        video_path = DATASET_DIR / item["file"]

        data = preprocess_av(str(video_path))

        if data is None:
            raise RuntimeError(f"Preprocessing failed: {video_path}")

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


# LOAD MODEL
print("Loading attention model...")

model = MultimodalAttention(pretrained=False).to(DEVICE)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()


# EVALUATION
dataset = EvaluationDataset(records)

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0
)

y_true = []
y_pred = []

print("\nEvaluating attention model...")

with torch.no_grad():

    for index, (video, audio, label) in enumerate(loader):

        video = video.to(DEVICE)
        audio = audio.to(DEVICE)

        output = model(video, audio)
        prediction = output.argmax(dim=1).item()

        y_true.append(label.item())
        y_pred.append(prediction)

        if (index + 1) % 10 == 0:
            print(f"Processed {index + 1}/{len(dataset)}")


# RESULTS
accuracy = np.mean(np.array(y_true) == np.array(y_pred))

print("\nAttention Model Results")
print("-----------------------")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nConfusion Matrix [REAL, FAKE]:")
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["REAL", "FAKE"],
        zero_division=0
    )
)

print("Evaluation completed!")