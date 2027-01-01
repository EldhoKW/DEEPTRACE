import torch
import random
import numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.metrics import confusion_matrix, classification_report

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from models.video_cnn import VideoCNN
from preprocessing.video_preprocessing import preprocess_video

# Settings
DATASET_DIR = ROOT / "datasets" / "LAV-DF (1)" / "LAV-DF"
METADATA_FILE = DATASET_DIR / "metadata.min.json"
MODEL_PATH = ROOT / "saved_models" / "video_cnn.pth"
THRESHOLD_PATH = ROOT / "saved_models" / "video_threshold.txt"

DEVICE = torch.device("cpu")
random.seed(42)

# Load metadata
import json

with open(METADATA_FILE, "r") as f:
    metadata = json.load(f)

dev_records = [
    item for item in metadata
    if item["split"] == "dev"
]

real_records = [
    item for item in dev_records
    if not item["modify_video"]
]

fake_records = [
    item for item in dev_records
    if item["modify_video"]
]

selected = (
    random.sample(real_records, 50)
    + random.sample(fake_records, 50)
)

random.shuffle(selected)

# Load threshold
with open(THRESHOLD_PATH, "r") as f:
    threshold = float(f.read().strip())

# Load model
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

print("Evaluating standalone video model...")
print("Selected videos:", len(selected))
print("Threshold:", threshold)

with torch.no_grad():

    for index, item in enumerate(selected):

        video_path = DATASET_DIR / item["file"]

        try:
            frames = preprocess_video(str(video_path))

            probabilities = []

            for frame in frames:

                from torchvision import transforms

                transform = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]
                    )
                ])

                image = transform(frame).unsqueeze(0).to(DEVICE)

                output = model(image)

                prob = torch.softmax(output, dim=1)[0, 1].item()

                probabilities.append(prob)

            fake_probability = float(np.mean(probabilities))

            label = int(item["modify_video"])

            actual.append(label)
            predicted.append(fake_probability)
 
        except Exception as error:
            print("Skipped:", item["file"], error)

        if (index + 1) % 10 == 0:
            print(f"Processed {index + 1}/100")

print("\n========== THRESHOLD COMPARISON ==========")

actual = np.array(actual)
probabilities = np.array(predicted)

for test_threshold in [0.40, 0.45, 0.50, 0.55, 0.60]:

    predictions = (
        probabilities >= test_threshold
    ).astype(int)

    matrix = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1]
    )

    accuracy = np.mean(
        actual == predictions
    ) * 100

    print(f"\nThreshold: {test_threshold:.2f}")
    print(f"Accuracy: {accuracy:.2f}%")

    print("Confusion Matrix [REAL, FAKE]:")
    print(matrix)

    print(
        classification_report(
            actual,
            predictions,
            labels=[0, 1],
            target_names=["REAL", "FAKE"],
            zero_division=0
        )
    )

print("\nThreshold comparison completed!")