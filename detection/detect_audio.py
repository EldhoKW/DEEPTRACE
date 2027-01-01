import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import torch

from models.audio_cnn_lstm import AudioCNNLSTM
from preprocessing.audio_preprocessing import preprocess_audio


MODEL_PATH = BASE_DIR / "saved_models" / "audio_cnn_lstm.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def detect_audio(audio_path):

    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    spectrogram = preprocess_audio(audio_path)

    if spectrogram is None:
        raise RuntimeError("Audio preprocessing failed.")

    audio_tensor = torch.tensor(
        spectrogram,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0).to(DEVICE)

    model = AudioCNNLSTM().to(DEVICE)

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE)
    )

    model.eval()

    with torch.no_grad():
        outputs = model(audio_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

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
        print("Usage: python detection/detect_audio.py <audio_file>")
        sys.exit(1)

    result = detect_audio(sys.argv[1])

    print("\n========== AUDIO FORENSICS RESULTS ==========")
    print("Prediction:", result["prediction"])
    print(f"Real score: {result['real_probability']:.2f}%")
    print(f"Fake score: {result['fake_probability']:.2f}%")