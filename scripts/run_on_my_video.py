"""Run the on-demand-depth tracker on ANY video or folder of images (no ground truth needed).

Gives you, in the output folder:
  tracked.mp4    every frame with boxes, IDs, ambiguity score and depth inset
  frames/        a few annotated frames as .jpg, ready for slides
  grid.jpg       those frames side by side (paper-style figure row)

Examples (run from the repo root):
  python scripts/run_on_my_video.py my_walk.mp4 --out my_results
  python scripts/run_on_my_video.py path/to/image_folder --out my_results --threshold 0.8
"""
import argparse, glob, os, sys, shutil, tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from odmot.cli import load_config, _build_detector, _build_depth          # noqa: E402
from odmot.data import SeqInfo                                            # noqa: E402
from odmot.live import run_live                                           # noqa: E402
from odmot.policies import expand_policies                                # noqa: E402
from odmot.tracker import TrackerConfig                                   # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def to_frames(src: str, dst: Path, max_frames: int, every: int, max_width: int) -> tuple[int, float]:
    """Write numbered JPGs (000001.jpg ...) into dst/img1 from a video file or an image folder."""
    img1 = dst / "img1"
    img1.mkdir(parents=True, exist_ok=True)
    n, fps = 0, 30.0

    def save(im):
        nonlocal n
        if max_width and im.shape[1] > max_width:
            im = cv2.resize(im, (max_width, int(im.shape[0] * max_width / im.shape[1])))
        n += 1
        cv2.imwrite(str(img1 / f"{n:06d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])

    if os.path.isdir(src):
        files = sorted(f for f in glob.glob(os.path.join(src, "*")) if f.lower().endswith(IMG_EXT))
        if not files:
            sys.exit(f"No images found in {src}")
        for i, f in enumerate(files):
            if i % every == 0 and n < max_frames:
                im = cv2.imread(f)
                if im is not None:
                    if im.ndim == 2:
                        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
                    save(im)
        fps = 30.0 / every
    else:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            sys.exit(f"Could not open video {src}")
        fps = (cap.get(cv2.CAP_PROP_FPS) or 30.0) / every
        i = 0
        while n < max_frames:
            ok, im = cap.read()
            if not ok:
                break
            if i % every == 0:
                save(im)
            i += 1
        cap.release()
    if n == 0:
        sys.exit("No frames read.")
    return n, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="video file (.mp4/.avi/.mov) or folder of images")
    ap.add_argument("--out", default="my_results")
    ap.add_argument("--threshold", type=float, default=0.8, help="ambiguity threshold (tuned: 0.80-0.85)")
    ap.add_argument("--frames", type=int, default=300, help="max frames to process")
    ap.add_argument("--every", type=int, default=1, help="use every k-th frame")
    ap.add_argument("--max-width", type=int, default=1920)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--snapshots", type=int, default=3, help="frames to save for slides")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if not a.cpu:
        import torch
        if torch.cuda.is_available():
            cfg["detector"]["device"] = "0"
            cfg["depth"]["device"] = "cuda"
        else:
            print("No GPU found - running on CPU (slower).")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="myseq_"))
    n, fps = to_frames(a.source, work, a.frames, a.every, a.max_width)
    h, w = cv2.imread(str(work / "img1" / "000001.jpg")).shape[:2]
    seq = SeqInfo(name="custom", path=work, length=n, width=w, height=h, fps=fps)
    print(f"{n} frames, {w}x{h}, {fps:.1f} fps")

    policy = expand_policies([{"name": "od_margin", "type": "ondemand", "score": "margin",
                               "hold": 0, "threshold": a.threshold}])[0]
    det = _build_detector(cfg)
    dep = _build_depth(cfg)
    video = str(out / "tracked.mp4")
    st = run_live(seq, range(1, n + 1), det, dep, policy,
                  TrackerConfig.from_dict(cfg.get("tracker")), video)

    used = np.asarray(st["used"]).astype(bool)
    print(f"depth on {100 * used.mean():.1f}% of frames; "
          f"mean latency {np.mean(st['total']) * 1e3:.0f} ms")

    # snapshots: prefer frames where depth fired, spread over the clip
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or n
    fired = list(np.flatnonzero(used))
    picks = sorted(set(np.linspace(0, total - 1, a.snapshots).astype(int)))
    if fired:
        picks[len(picks) // 2] = fired[len(fired) // 2]
        picks = sorted(set(picks))
    (out / "frames").mkdir(exist_ok=True)
    tiles = []
    for p in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(p))
        ok, im = cap.read()
        if ok:
            cv2.imwrite(str(out / "frames" / f"frame_{p + 1:05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 93])
            tiles.append(cv2.resize(im, (720, int(im.shape[0] * 720 / im.shape[1]))))
    cap.release()
    if tiles:
        hh = min(t.shape[0] for t in tiles)
        cv2.imwrite(str(out / "grid.jpg"), np.hstack([t[:hh] for t in tiles]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    shutil.rmtree(work, ignore_errors=True)
    print("saved:", video, out / "grid.jpg", out / "frames")


if __name__ == "__main__":
    main()
