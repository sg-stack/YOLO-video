import sys
import os
from pathlib import Path

# allow "python app/run_single.py ..." from repo root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.video.reader import sample_frames
from src.detection.detector import get_detector
from src.extraction.extractor import cluster_detections, save_best_billboard
from src.report.logger import write_json, info


def process_video(video_path: str, out_dir: str, weights_path: str | None = None, device: str = ""):
    video_path = str(video_path)
    video_name = Path(video_path).stem
    out_dir = str(out_dir)

    info(f"Reading {video_path}")
    frames = sample_frames(video_path, sample_rate=30)

    info("Loading detector")
    detector = get_detector(weights_path=weights_path, device=device)

    info("Detecting...")
    dets = []
    for fid, frame in frames:
        boxes = detector.detect(frame)  # list of (x1,y1,x2,y2,conf)
        for (x1,y1,x2,y2,conf) in boxes:
            dets.append({"frame_id": fid, "box": (x1,y1,x2,y2), "conf": float(conf), "frame": frame})

    if not dets:
        info("No billboard detected.")
        payload = {
            "video": video_name,
            "detected": False,
            "message": "Billboard not detected in this video."
        }
        jp = write_json(out_dir, video_name, payload)
        info(f"Wrote: {jp}")
        return

    info(f"Detections: {len(dets)} — clustering")
    clusters = cluster_detections(dets, iou_thresh=0.35)

    info("Selecting best billboard and saving crop")
    saved = save_best_billboard(clusters, out_dir, video_name)

    coords = None
    if saved:
        # report average coords used
        best = max(clusters, key=lambda c: len(c["boxes"]))
        avg = (sum(b[0] for b in best["boxes"]) / len(best["boxes"]),
               sum(b[1] for b in best["boxes"]) / len(best["boxes"]),
               sum(b[2] for b in best["boxes"]) / len(best["boxes"]),
               sum(b[3] for b in best["boxes"]) / len(best["boxes"]))
        coords = [int(v) for v in avg]

    payload = {
        "video": video_name,
        "detected": saved is not None,
        "billboard_image": saved,
        "avg_coords_xyxy": coords,
        "notes": "YOLO used" if "YOLOBillboardDetector" in str(type(detector)) else "Heuristic detector used"
    }
    jp = write_json(out_dir, video_name, payload)
    info(f"Saved billboard: {saved}" if saved else "Failed to save billboard")
    info(f"Wrote: {jp}")


if __name__ == "__main__":
    if len(sys.argv) < 3 or len(sys.argv) > 5:
        print("Usage: python app/run_single.py <video_path> <out_dir> [weights_path or 'none'] [device]")
        print("Example (custom weights): python app/run_single.py data/videos/ad.mp4 outputs/billboards models/billboard.pt cuda:0")
        print("Example (no weights):     python app/run_single.py data/videos/ad.mp4 outputs/billboards none")
        sys.exit(1)

    video_path = sys.argv[1]
    out_dir = sys.argv[2]
    weights = None if (len(sys.argv) < 4 or sys.argv[3].lower() == "none") else sys.argv[3]
    device = "" if len(sys.argv) < 5 else sys.argv[4]

    process_video(video_path, out_dir, weights_path=weights, device=device)
