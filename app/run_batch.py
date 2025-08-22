import sys, glob
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.run_single import process_video

if __name__ == "__main__":
    if len(sys.argv) < 3 or len(sys.argv) > 5:
        print('Usage: python app/run_batch.py "<glob_pattern>" <out_dir> [weights_path or "none"] [device]')
        print('Example: python app/run_batch.py "data/videos/*.mp4" outputs/billboards models/billboard.pt cuda:0')
        sys.exit(1)

    pattern = sys.argv[1]
    out_dir = sys.argv[2]
    weights = None if (len(sys.argv) < 4 or sys.argv[3].lower() == "none") else sys.argv[3]
    device = "" if len(sys.argv) < 5 else sys.argv[4]

    files = glob.glob(pattern)
    if not files:
        print("No videos matched your pattern.")
        sys.exit(0)

    for f in files:
        process_video(f, out_dir, weights_path=weights, device=device)
