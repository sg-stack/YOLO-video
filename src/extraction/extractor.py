import os
import cv2
import numpy as np
from typing import List, Tuple, Dict

def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    xi1, yi1 = max(ax1, bx1), max(ay1, by1)
    xi2, yi2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0

def cluster_detections(dets: List[Dict], iou_thresh: float = 0.3) -> List[Dict]:
    """
    dets: list of dicts {frame_id, box:(x1,y1,x2,y2), conf, frame}
    returns clusters: [{boxes:[...], frames:[...], confs:[...]}]
    """
    clusters = []
    for d in dets:
        placed = False
        for c in clusters:
            if iou(c["boxes"][0], d["box"]) > iou_thresh:
                c["boxes"].append(d["box"])
                c["frames"].append(d["frame"])
                c["confs"].append(d["conf"])
                placed = True
                break
        if not placed:
            clusters.append({"boxes":[d["box"]], "frames":[d["frame"]], "confs":[d["conf"]]})
    return clusters

def save_best_billboard(clusters, out_dir: str, video_name: str) -> str | None:
    if not clusters:
        return None
    # pick cluster with most hits; tie-break by avg conf
    clusters.sort(key=lambda c: (len(c["boxes"]), np.mean(c["confs"])), reverse=True)
    best = clusters[0]
    boxes = np.array(best["boxes"])
    avg = boxes.mean(axis=0).astype(int)
    x1,y1,x2,y2 = [int(v) for v in avg.tolist()]

    frame = best["frames"][len(best["frames"])//2]  # middle sample for clarity
    h, w = frame.shape[:2]
    x1 = max(0, min(x1, w-1)); x2 = max(0, min(x2, w-1))
    y1 = max(0, min(y1, h-1)); y2 = max(0, min(y2, h-1))
    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2].copy()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{video_name}_billboard.jpg")
    cv2.imwrite(out_path, crop)
    return out_path
