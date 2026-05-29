from pathlib import Path

import cv2


REAL_VIDEOS = Path("dataset/original_sequences/youtube/c23/videos")
FAKE_VIDEOS = Path("dataset/manipulated_sequences/Deepfakes/c23/videos")

REAL_OUTPUT = Path("real_frames")
FAKE_OUTPUT = Path("fake_frames")


def ensure_output_dir(path: Path) -> None:
    if path.exists() and path.is_file() and path.stat().st_size == 0:
        path.unlink()
    path.mkdir(parents=True, exist_ok=True)


def extract_frames(video_folder: Path, output_folder: Path, max_frames: int = 500) -> int:
    ensure_output_dir(output_folder)
    count = 0

    for video_path in sorted(video_folder.glob("*.mp4")):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Skipping unreadable video: {video_path}")
            continue

        frame_num = 0
        while count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_num % 30 == 0:
                frame = cv2.resize(frame, (224, 224))
                frame_path = output_folder / f"frame_{count:05d}.jpg"
                cv2.imwrite(str(frame_path), frame)
                count += 1

            frame_num += 1

        cap.release()
        if count >= max_frames:
            break

    print(f"{output_folder} completed: {count} frames saved")
    return count


if __name__ == "__main__":
    extract_frames(REAL_VIDEOS, REAL_OUTPUT, 500)
    extract_frames(FAKE_VIDEOS, FAKE_OUTPUT, 500)
