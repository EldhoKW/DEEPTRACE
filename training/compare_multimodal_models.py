import sys
import json
import random
from pathlib import Path

import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import Dataset, DataLoader

sys.path.append(str(Path(__file__).resolve().parent.parent))

from models.multimodal_model import MultimodalModel
from models.multimodal_attention import MultimodalAttention
from preprocessing.av_preprocessing import preprocess_av


ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "datasets/LAV-DF (1)/LAV-DF"
METADATA_PATH = DATASET_DIR / "metadata.min.json"

ORIGINAL_PATH = ROOT / "saved_models/multimodal_model.pth"
ATTENTION_PATH = ROOT / "saved_models/multimodal_attention.pth"

DEVICE = torch.device("cpu")


# SAME VALIDATION SAMPLES FOR BOTH MODELS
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

random.seed(42)
random.shuffle(real_records)
random.shuffle(fake_records)

records = real_records[:50] + fake_records[:50]
random.shuffle(records)

print("Comparison samples:", len(records))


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


# LOAD BOTH MODELS
print("\nLoading original model...")

original_model = MultimodalModel(pretrained=False).to(DEVICE)

original_state = torch.load(
    ORIGINAL_PATH,
    map_location=DEVICE,
    weights_only=True
)

original_model.load_state_dict(original_state)
original_model.eval()


print("Loading attention model...")

attention_model = MultimodalAttention(pretrained=False).to(DEVICE)

attention_state = torch.load(
    ATTENTION_PATH,
    map_location=DEVICE,
    weights_only=True
)

attention_model.load_state_dict(attention_state)
attention_model.eval()


# EVALUATION
dataset = EvaluationDataset(records)

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0
)

labels = []
original_predictions = []
attention_predictions = []

print("\nComparing models...")

with torch.no_grad():

    for index, (video, audio, label) in enumerate(loader):

        video = video.to(DEVICE)
        audio = audio.to(DEVICE)

        original_output = original_model(video, audio)
        attention_output = attention_model(video, audio)

        original_predictions.append(
            original_output.argmax(dim=1).item()
        )

        attention_predictions.append(
            attention_output.argmax(dim=1).item()
        )

        labels.append(label.item())

        if (index + 1) % 10 == 0:
            print(f"Processed {index + 1}/100")


# RESULTS
def show_results(name, predictions):

    accuracy = np.mean(
        np.array(labels) == np.array(predictions)
    )

    print(f"\n{name}")
    print("-" * len(name))
    print(f"Accuracy: {accuracy * 100:.2f}%")

    print("\nConfusion Matrix [REAL, FAKE]:")
    print(
        confusion_matrix(
            labels,
            predictions,
            labels=[0, 1]
        )
    )

    print("\nClassification Report:")
    print(
        classification_report(
            labels,
            predictions,
            labels=[0, 1],
            target_names=["REAL", "FAKE"],
            zero_division=0
        )
    )


show_results("Original Multimodal Model", original_predictions)
show_results("Attention-Based Model", attention_predictions)

print("\nComparison completed!")