"""Render real frames for the presentation: one per benchmark (MOT17, MOT20, DanceTrack).

For each benchmark it saves, in slide_frames/:
  <bench>_raw.jpg      the original frame
  <bench>_tracks.jpg   the same frame with your tracker's boxes and IDs
  <bench>_depth.jpg    the Depth Anything V2 map of that frame (skip with --no-depth)
  tracking_grid.jpg    paper-style figure: one row per benchmark, 3 frames over time

Run from the repo root on Chameleon:
    python scripts/make_slide_frames.py
"""
import argparse, glob, os, sys
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

# benchmark -> (image folder pattern, sequence, frame number, results folder)
DEFAULTS = {
    "MOT17":      ("data/MOT17/train/{seq}/img1", "MOT17-09-FRCNN", 400, "results"),
    "MOT20":      ("data/MOT20/train/{seq}/img1", "MOT20-05", 600, "results/mot20"),
    "DanceTrack": ("data/DanceTrack/val/{seq}/img1", "dancetrack0004", 300, "results/dancetrack"),
}
PREFER = ["od_margin", "ondemand", "no_depth", "always_depth"]   # which tracker output to draw


def find_image(folder, frame):
    for ext in (".jpg", ".png"):
        for width in (6, 8):
            p = os.path.join(folder, f"{frame:0{width}d}{ext}")
            if os.path.exists(p):
                return p
    files = sorted(glob.glob(os.path.join(folder, "*.jpg")))
    if not files:
        return None
    return files[min(frame - 1, len(files) - 1)]


def find_tracks(results_root, seq):
    hits = glob.glob(os.path.join(results_root, "**", "data", f"{seq}.txt"), recursive=True)
    if not hits and seq.startswith("MOT17-"):           # MOT17 results may drop the -FRCNN suffix
        short = "-".join(seq.split("-")[:2])
        hits = glob.glob(os.path.join(results_root, "**", "data", f"{short}*.txt"), recursive=True)
    for key in PREFER:
        for h in sorted(hits):
            if f"{os.sep}{key}" in h:
                return h
    return sorted(hits)[0] if hits else None


def color(i):
    rng = np.random.default_rng(int(i) * 7919)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def draw(img, rows):
    out = img.copy()
    t = max(2, img.shape[0] // 360)
    fs = max(0.6, img.shape[0] / 1100)
    for r in rows:
        tid, x, y, w, h = int(r[1]), *map(int, r[2:6])
        c = color(tid)
        cv2.rectangle(out, (x, y), (x + w, y + h), c, t)
        label = f"ID {tid}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        cv2.rectangle(out, (x, max(0, y - th - 8)), (x + tw + 6, y), c, -1)
        cv2.putText(out, label, (x + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="slide_frames")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mot17-frame", type=int); ap.add_argument("--mot20-frame", type=int)
    ap.add_argument("--dance-frame", type=int)
    ap.add_argument("--dance-seq"); ap.add_argument("--mot20-seq")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cfg = {k: list(v) for k, v in DEFAULTS.items()}
    if a.mot17_frame: cfg["MOT17"][2] = a.mot17_frame
    if a.mot20_frame: cfg["MOT20"][2] = a.mot20_frame
    if a.dance_frame: cfg["DanceTrack"][2] = a.dance_frame
    if a.mot20_seq: cfg["MOT20"][1] = a.mot20_seq
    if a.dance_seq: cfg["DanceTrack"][1] = a.dance_seq

    depth = None
    if not a.no_depth:
        try:
            from odmot.models import DepthAnythingEstimator, normalize_nearness
            dev = a.device
            import torch
            if dev == "cuda" and not torch.cuda.is_available():
                dev = "cpu"
            depth = (DepthAnythingEstimator(device=dev), normalize_nearness)
        except Exception as e:
            print("depth model not loaded, skipping depth maps:", e)

    for bench, (folder, seq, frame, res) in cfg.items():
        img_path = find_image(folder.format(seq=seq), frame)
        if img_path is None:
            print(f"[{bench}] no images found in {folder.format(seq=seq)} - check the path"); continue
        img = cv2.imread(img_path)
        cv2.imwrite(os.path.join(a.out, f"{bench}_raw.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 93])

        trk = find_tracks(res, seq) or find_tracks("results", seq)
        if trk:
            rows = np.loadtxt(trk, delimiter=",", ndmin=2)
            rows = rows[rows[:, 0] == frame]
            cv2.imwrite(os.path.join(a.out, f"{bench}_tracks.jpg"), draw(img, rows),
                        [cv2.IMWRITE_JPEG_QUALITY, 93])
            print(f"[{bench}] {seq} frame {frame}: {len(rows)} tracks from {trk}")
        else:
            print(f"[{bench}] no tracker output found for {seq} under {res}")

        if depth:
            est, norm = depth
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            near = norm(est(rgb))
            near = cv2.resize(near, (img.shape[1], img.shape[0]))
            cmap = cv2.applyColorMap((near * 255).astype(np.uint8), cv2.COLORMAP_PLASMA)
            cv2.imwrite(os.path.join(a.out, f"{bench}_depth.jpg"), cmap, [cv2.IMWRITE_JPEG_QUALITY, 93])

    make_grid(cfg, a.out)
    print("done ->", os.path.abspath(a.out))


def make_grid(cfg, out, n=3, step=40, width=720):
    """Paper-style figure: one row per benchmark, n frames over time, with tracker boxes + IDs."""
    rows_img = []
    for bench, (folder, seq, frame, res) in cfg.items():
        trk = find_tracks(res, seq) or find_tracks("results", seq)
        if trk is None:
            continue
        data = np.loadtxt(trk, delimiter=",", ndmin=2)
        tiles = []
        for k in range(n):
            f = frame + k * step
            p = find_image(folder.format(seq=seq), f)
            if p is None:
                break
            im = draw(cv2.imread(p), data[data[:, 0] == f])
            cv2.putText(im, f"frame {f}", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
            h = int(im.shape[0] * width / im.shape[1])
            tiles.append(cv2.resize(im, (width, h)))
        if len(tiles) < n:
            continue
        h = min(t.shape[0] for t in tiles)
        row = np.hstack([t[:h] for t in tiles])
        label = np.full((h, 300, 3), 255, np.uint8)
        cv2.putText(label, bench, (15, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(label, seq, (15, h // 2 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 80), 2, cv2.LINE_AA)
        rows_img.append(np.hstack([label, row]))
    if rows_img:
        w = max(r.shape[1] for r in rows_img)
        rows_img = [np.pad(r, ((0, 8), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in rows_img]
        cv2.imwrite(os.path.join(out, "tracking_grid.jpg"), np.vstack(rows_img), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("grid ->", os.path.join(out, "tracking_grid.jpg"))


if __name__ == "__main__":
    main()
