import os
import numpy as np
import cv2
from typing import List, Tuple, Optional

# ---- Optional YOLO (Ultralytics) backend ----
_YOLO_AVAILABLE = False
try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except Exception:
    _YOLO_AVAILABLE = False


class YOLOBillboardDetector:
    """
    Wrapper around Ultralytics YOLO.
    - If you have custom billboard weights (trained on a 'billboard' class), set weights_path accordingly.
    - If using general models (yolov8n.pt), we filter with geometry + aspect rules.
    """
    def __init__(self, weights_path: Optional[str] = None, device: str = ""):
        if not _YOLO_AVAILABLE:
            raise RuntimeError("Ultralytics not installed. Install from requirements.txt")

        # If you have custom weights (recommended): put them in models/billboard.pt and pass that path in app/run_*.
        self.model = YOLO(weights_path or "yolov8n.pt")
        self.device = device

    def detect(self, frame_bgr: np.ndarray) -> List[Tuple[int,int,int,int,float]]:
        """
        Returns list of (x1,y1,x2,y2,conf) in pixel coords.
        """
        h, w = frame_bgr.shape[:2]
        res = self.model.predict(frame_bgr, verbose=False, device=self.device)
        boxes = []
        if not res:
            return boxes

        # Take first image’s results
        r = res[0]
        # Each b: [x1,y1,x2,y2,conf,cls]
        for b in r.boxes.data.cpu().numpy().tolist():
            x1, y1, x2, y2, conf, cls = b[:6]
            # Geometry sanity: big-ish rectangle, wide-ish aspect
            bw, bh = max(1, x2-x1), max(1, y2-y1)
            area = bw * bh
            aspect = bw / bh
            if area < 0.01 * w * h:   # ignore tiny regions
                continue
            if aspect < 1.3:          # billboards are usually wider than tall
                continue
            # keep
            boxes.append((int(x1), int(y1), int(x2), int(y2), float(conf)))
        return boxes


class RectHeuristicDetector:
    """
    Fallback detector when YOLO weights aren’t available:
    - Finds large, rectangular, high-contrast regions (common billboard geometry).
    """
    def detect(self, frame_bgr: np.ndarray) -> List[Tuple[int,int,int,int,float]]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5,5), 0)
        edges = cv2.Canny(gray, 50, 150)

        # Close gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9,9))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = gray.shape[:2]
        out = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            area = bw * bh
            if area < 0.02 * w * h:  # skip small
                continue
            aspect = bw / max(1, bh)
            if aspect < 1.3:
                continue
            # Optional rectangularity check
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) < 4:
                continue
            out.append((x, y, x+bw, y+bh, 0.50))  # heuristic conf
        # Sort biggest first
        out.sort(key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True)
        return out


def get_detector(weights_path: Optional[str] = None, device: str = ""):
    """
    Prefer YOLO if available; otherwise fallback to rectangle heuristic.
    """
    if _YOLO_AVAILABLE:
        try:
            return YOLOBillboardDetector(weights_path=weights_path, device=device)
        except Exception:
            pass
    return RectHeuristicDetector()
