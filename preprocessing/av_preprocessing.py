import cv2
import librosa
import numpy as np
import subprocess
import tempfile
from pathlib import Path


SAMPLE_RATE = 16000
IMAGE_SIZE = 224
N_MELS = 128


def extract_video_frames(video_path, frame_limit=20):
    """Extract frames from an MP4 video."""

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Cannot open video: {video_path}")
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return None

    indices = np.linspace(
        0,
        total_frames - 1,
        min(frame_limit, total_frames),
        dtype=int
    )

    frames = []

    for index in indices:

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))

        success, frame = cap.read()

        if not success:
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        frame = cv2.resize(
            frame,
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        frame = frame.astype(np.float32) / 255.0

        frames.append(frame)

    cap.release()

    return np.array(frames, dtype=np.float32) if frames else None


def extract_audio(video_path, duration=10):
    """Extract audio from a video using FFmpeg."""

    with tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    ) as temp_file:

        audio_path = Path(temp_file.name)

    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i", str(video_path),
                "-vn",
                "-ac", "1",
                "-ar", str(SAMPLE_RATE),
                "-t", str(duration),
                str(audio_path)
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        audio, _ = librosa.load(
            audio_path,
            sr=SAMPLE_RATE,
            duration=duration
        )

        target_length = SAMPLE_RATE * duration

        if len(audio) < target_length:
            audio = np.pad(
                audio,
                (0, target_length - len(audio))
            )
        else:
            audio = audio[:target_length]

        return audio

    except Exception as error:
        print(f"Audio extraction error: {error}")
        return None

    finally:
        audio_path.unlink(missing_ok=True)


def extract_mel_spectrogram(audio):
    """Convert audio into a Mel spectrogram."""

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_mels=N_MELS,
        n_fft=1024,
        hop_length=256
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    return ((mel_db + 80) / 80).astype(np.float32)


def preprocess_av(video_path):
    """Preprocess both video and audio."""

    frames = extract_video_frames(video_path)

    if frames is None:
        return None

    audio = extract_audio(video_path)

    if audio is None:
        return None

    spectrogram = extract_mel_spectrogram(audio)

    return {
        "video": frames,
        "audio": spectrogram
    }


if __name__ == "__main__":

    dataset_path = Path("datasets/LAV-DF/train")

    video_files = list(dataset_path.glob("*.mp4"))

    print(f"MP4 videos found: {len(video_files)}")

    if video_files:

        sample = video_files[0]

        print(f"Testing: {sample}")

        result = preprocess_av(sample)

        if result is not None:

            print("Audio-video preprocessing successful!")

            print("Video shape:", result["video"].shape)

            print("Audio shape:", result["audio"].shape)

        else:
            print("Preprocessing failed.")

    else:
        print("No MP4 videos found. Check dataset path.")