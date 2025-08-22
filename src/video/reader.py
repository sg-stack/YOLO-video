import cv2
from typing import List, Tuple

def sample_frames(video_path: str, sample_rate: int = 30) -> List[Tuple[int, any]]:
    """
    Returns list of (frame_id, frame BGR) sampling every `sample_rate` frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    frames = []
    fid = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fid % sample_rate == 0:
            frames.append((fid, frame))
        fid += 1
    cap.release()
    return frames
