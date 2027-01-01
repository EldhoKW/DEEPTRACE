import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import transforms

sys.path.append(str(Path(__file__).resolve().parent.parent))

from models.multimodal_model import MultimodalModel
from preprocessing.av_preprocessing import preprocess_av


MODEL_PATH = Path("saved_models/multimodal_model.pth")

DEVICE = torch.device("cpu")

image_transform = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)


def detect_av(video_path):

    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Multimodal model not found.")

    print("Loading multimodal model...")

    model = MultimodalModel(pretrained=False).to(DEVICE)

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    )

    model.eval()

    print("Extracting video and audio...")

    result = preprocess_av(video_path)

    if result is None:
        raise RuntimeError("Could not preprocess this video.")

    frames = result["video"]

    frame = frames[len(frames) // 2]

    frame = torch.from_numpy(frame).permute(2, 0, 1)
    frame = image_transform(frame).unsqueeze(0)

    audio = torch.from_numpy(result["audio"]).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():

        outputs = model(
            frame.to(DEVICE),
            audio.to(DEVICE)
        )

        probabilities = F.softmax(outputs, dim=1)[0]

    real_probability = probabilities[0].item() * 100
    fake_probability = probabilities[1].item() * 100

    prediction = "FAKE" if fake_probability >= 50 else "REAL"

    return {
        "prediction": prediction,
        "real_probability": real_probability,
        "fake_probability": fake_probability
    }


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python detection/detect_av.py <video_path>")
        sys.exit(1)

    result = detect_av(sys.argv[1])

    print("\n========== AUDIO-VIDEO DETECTION ==========")
    print("Prediction:", result["prediction"])
    print(f"Real probability: {result['real_probability']:.2f}%")
    print(f"Fake probability: {result['fake_probability']:.2f}%")
    print("===========================================")