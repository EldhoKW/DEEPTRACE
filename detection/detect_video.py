import torch
import cv2
import sys
from pathlib import Path
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from models.video_cnn import VideoCNN

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = ROOT / "saved_models" / "video_cnn.pth"
THRESHOLD_PATH = ROOT / "saved_models" / "video_threshold.txt"

FRAMES_PER_VIDEO = 5

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def detect_video(video_path):

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained video model not found.")

    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError("Video threshold file not found.")

    with open(THRESHOLD_PATH, "r") as file:
        threshold = float(file.read().strip())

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

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Could not open video.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise ValueError("Video contains no readable frames.")

    indices = [
        int(i * (total_frames - 1) / (FRAMES_PER_VIDEO - 1))
        for i in range(FRAMES_PER_VIDEO)
    ]

    predictions = []

    with torch.no_grad():

        for index in indices:

            cap.set(cv2.CAP_PROP_POS_FRAMES, index)

            success, frame = cap.read()

            if not success:
                continue

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (224, 224))

            image = transform(frame).unsqueeze(0).to(DEVICE)

            output = model(image)

            probabilities = torch.softmax(output, dim=1)

            predictions.append(probabilities[0])

    cap.release()

    if not predictions:
        raise ValueError("Could not extract video frames.")

    average = torch.stack(predictions).mean(dim=0)

    real_probability = average[0].item()
    fake_probability = average[1].item()

    result = "FAKE" if fake_probability >= threshold else "REAL"

    return {
        "prediction": result,
        "real_probability": round(real_probability * 100, 2),
        "fake_probability": round(fake_probability * 100, 2),
        "threshold": threshold
    }


if __name__ == "__main__":

    video = input("Enter video file path: ").strip().strip('"')

    try:
        result = detect_video(video)

        print("\n========== VIDEO FORENSICS RESULTS ==========")
        print("Prediction:", result["prediction"])
        print("Real score:", result["real_probability"], "%")
        print("Fake score:", result["fake_probability"], "%")
        print("Decision threshold:", result["threshold"])
        print("=============================================")

    except Exception as error:
        print("Error:", error)