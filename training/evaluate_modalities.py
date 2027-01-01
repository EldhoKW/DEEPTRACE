import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

sys.path.append(str(Path(__file__).resolve().parent.parent))

from models.multimodal_model import MultimodalModel
from preprocessing.av_preprocessing import preprocess_av


# SETTINGS
DATASET_DIR = Path("datasets/LAV-DF (1)/LAV-DF")
METADATA_FILE = DATASET_DIR / "metadata.min.json"
MODEL_PATH = Path("saved_models/multimodal_model.pth")

MAX_DEV = 100
DEVICE = torch.device("cpu")

random.seed(42)
torch.manual_seed(42)

image_transform = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)


# DATASET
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

        frames = torch.from_numpy(
            result["video"]
        ).permute(0, 3, 1, 2)

        frames = torch.stack([
            image_transform(frame) for frame in frames
        ])

        audio = torch.from_numpy(
            result["audio"]
        ).unsqueeze(0)

        label = int(
            item["modify_video"] or item["modify_audio"]
        )

        return frames, audio, torch.tensor(label, dtype=torch.long)


# LOAD DEVELOPMENT DATA
print("Loading development dataset...")

with open(METADATA_FILE, "r") as file:
    metadata = json.load(file)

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

selected_records = (
    random.sample(real_records, MAX_DEV // 2)
    + random.sample(fake_records, MAX_DEV // 2)
)

random.shuffle(selected_records)

dev_dataset = AudioVideoDataset(selected_records)

dev_loader = DataLoader(
    dev_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0
)

print("Development REAL:", len(real_records))
print("Development FAKE:", len(fake_records))
print("Selected evaluation videos:", len(selected_records))


# LOAD SAVED MODEL
print("\nLoading saved multimodal model...")

model = MultimodalModel(pretrained=False).to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()

print("Saved model loaded successfully.")


# EVALUATE THREE INPUT CONFIGURATIONS
modality_probabilities = {
    "Video only": [],
    "Audio only": [],
    "Combined": []
}

actual_labels = []

print("\nEvaluating videos...")

with torch.no_grad():

    for index, (video, audio, labels) in enumerate(dev_loader):

        video = video.to(DEVICE)
        audio = audio.to(DEVICE)

        zero_video = torch.zeros_like(video)
        zero_audio = torch.zeros_like(audio)

        outputs = {
            "Video only": model(video, zero_audio),
            "Audio only": model(zero_video, audio),
            "Combined": model(video, audio)
        }

        actual_labels.extend(labels.tolist())

        for name, logits in outputs.items():

            probabilities = torch.softmax(logits, dim=1)[:, 1]

            modality_probabilities[name].extend(
                probabilities.cpu().tolist()
            )

        if (index + 1) % 10 == 0:
            print(f"Processed {index + 1}/{len(dev_dataset)} videos")


# RESULTS
actual = np.array(actual_labels)

print("\n========== FINAL RESULTS ==========")

for name, probabilities in modality_probabilities.items():

    predicted = (
        np.array(probabilities) >= 0.5
    ).astype(int)

    matrix = np.zeros((2, 2), dtype=int)

    for true, pred in zip(actual, predicted):
        matrix[true, pred] += 1

    accuracy = (
        predicted == actual
    ).mean() * 100

    print(f"\n{name}")
    print(f"Accuracy: {accuracy:.2f}%")
    print("Confusion Matrix [REAL, FAKE]:")
    print(matrix)

print("\nEvaluation completed successfully!")