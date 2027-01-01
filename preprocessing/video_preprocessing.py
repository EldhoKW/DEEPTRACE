import cv2
import numpy as np


def extract_frames(video_path, frame_limit=10, image_size=224):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return []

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
        frame = cv2.resize(frame, (image_size, image_size))
        frame = frame.astype(np.float32) / 255.0

        frames.append(frame)

    cap.release()

    return frames


def preprocess_video(video_path):

    frames = extract_frames(video_path)

    if not frames:
        return None

    return np.asarray(frames, dtype=np.float32)


if __name__ == "__main__":

    print("Video preprocessing module loaded successfully!")
    