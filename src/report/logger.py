import json
import os
from datetime import datetime

def write_json(out_dir: str, video_name: str, payload: dict) -> str:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"{video_name}_billboard.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return p

def info(msg: str):
    print(f"[INFO] {datetime.now().strftime('%H:%M:%S')} - {msg}")
