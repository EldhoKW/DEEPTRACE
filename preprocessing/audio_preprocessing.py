import librosa
import numpy as np
from pathlib import Path


SAMPLE_RATE = 16000
DURATION = 4
N_MELS = 128


def load_audio(audio_path):
    """
    Load audio and convert it to a standard sample rate.
    """

    try:
        audio, sr = librosa.load(
            audio_path,
            sr=SAMPLE_RATE,
            duration=DURATION
        )

        target_length = SAMPLE_RATE * DURATION

        if len(audio) < target_length:
            audio = np.pad(
                audio,
                (0, target_length - len(audio))
            )
        else:
            audio = audio[:target_length]

        return audio

    except Exception as error:
        print(f"Audio loading error: {error}")
        return None


def extract_mel_spectrogram(audio):
    """
    Extract Mel spectrogram from audio.
    """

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

    mel_db = (mel_db + 80) / 80

    return mel_db.astype(np.float32)


def preprocess_audio(audio_path):
    """
    Complete audio preprocessing pipeline.
    """

    audio = load_audio(audio_path)

    if audio is None:
        return None

    spectrogram = extract_mel_spectrogram(audio)

    return spectrogram


if __name__ == "__main__":

    dataset_path = Path(
        "datasets/LA/ASVspoof2019_LA_train/flac"
    )

    audio_files = list(dataset_path.glob("*.flac"))

    print(f"Total audio files found: {len(audio_files)}")

    if audio_files:

        sample_audio = audio_files[0]

        print(f"Testing audio: {sample_audio}")

        spectrogram = preprocess_audio(sample_audio)

        if spectrogram is not None:

            print("Audio preprocessing successful!")

            print(
                "Spectrogram shape:",
                spectrogram.shape
            )

        else:
            print("Audio preprocessing failed.")

    else:
        print("No FLAC files found. Check dataset path.")