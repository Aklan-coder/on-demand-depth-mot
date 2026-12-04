"""Dataset access (MOT17, MOT20, DanceTrack), splits, and TrackEval ground-truth preparation.

All three benchmarks use the MOTChallenge layout:

    MOT17      <root>/train/MOT17-02-FRCNN/{img1/000001.jpg, gt/gt.txt, seqinfo.ini}
               (-FRCNN/-DPM/-SDP hold the same images; we use one copy, never the
               public detections - detections come from our YOLOv8 cache)
    MOT20      <root>/train/MOT20-01/{img1/000001.jpg, gt/gt.txt, seqinfo.ini}
    DanceTrack <root>/train/dancetrack0001/{img1/00000001.jpg, gt/gt.txt, seqinfo.ini}
               <root>/val/dancetrack0004/...      (test/ has no public GT)

A *split* = which subset folder, which sequences, and which frames of each sequence:

    frames: first_half   frames 1 .. floor(L/2)       (MOT17/MOT20: tune here)
            second_half  frames floor(L/2)+1 .. L     (MOT17/MOT20: report here)
            full         all frames                    (DanceTrack: tune on train,
                                                        report on val)

The legacy split names train_half / val_half are kept as aliases of first_half /
second_half (the standard ByteTrack / FairMOT protocol for MOT17 ablations).
"""
from __future__ import annotations

import configparser
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MOT17_TRAIN_SEQS = ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09",
                    "MOT17-10", "MOT17-11", "MOT17-13"]
VARIANTS = ("FRCNN", "SDP", "DPM")
FRAME_MODES = ("first_half", "second_half", "full")
_ALIASES = {"train_half": "first_half", "val_half": "second_half"}
SPLITS = ("train_half", "val_half", "full")   # default split names (MOT17 protocol)


@dataclass
class SeqInfo:
    name: str            # canonical name, e.g. "MOT17-02"
    path: Path           # sequence directory (contains img1/, gt/, seqinfo.ini)
    length: int
    width: int
    height: int
    fps: float
    im_dir: str = "img1"
    im_ext: str = ".jpg"
    im_digits: int = 6       # MOT17/MOT20: 000001.jpg, DanceTrack: 00000001.jpg

    def image_path(self, frame: int) -> Path:
        """Path of a 1-based frame index."""
        return self.path / self.im_dir / f"{frame:0{self.im_digits}d}{self.im_ext}"

    @property
    def gt_path(self) -> Path:
        return self.path / "gt" / "gt.txt"


def find_sequence(mot17_root: str | Path, name: str, subset: str = "train") -> SeqInfo:
    """Locate a sequence by canonical name ("MOT17-02") or full folder name."""
    root = Path(mot17_root)
    candidates = [root / subset / name, root / name]
    for v in VARIANTS:
        candidates += [root / subset / f"{name}-{v}", root / f"{name}-{v}"]
    for c in candidates:
        if (c / "seqinfo.ini").is_file():
            return read_seqinfo(c, canonical=_canonical(name))
    raise FileNotFoundError(
        f"Could not find sequence '{name}' under {root}. Expected e.g. "
        f"{root / subset / (name + '-FRCNN') / 'seqinfo.ini'}")


def _canonical(name: str) -> str:
    for v in VARIANTS:
        if name.endswith("-" + v):
            return name[: -(len(v) + 1)]
    return name


def _image_digits(img_dir: Path, ext: str, default: int = 6) -> int:
    """Zero-padding width of the image file names (6 for MOT, 8 for DanceTrack)."""
    if not img_dir.is_dir():
        return default
    for entry in os.scandir(img_dir):
        stem, e = os.path.splitext(entry.name)
        if e == ext and stem.isdigit():
            return len(stem)
    return default


def read_seqinfo(seq_dir: Path, canonical: str | None = None) -> SeqInfo:
    ini = configparser.ConfigParser()
    ini.read(seq_dir / "seqinfo.ini")
    s = ini["Sequence"]
    im_dir, im_ext = s.get("imDir", "img1"), s.get("imExt", ".jpg")
    return SeqInfo(
        name=canonical or _canonical(s.get("name", seq_dir.name)),
        path=seq_dir,
        length=int(s["seqLength"]),
        width=int(s["imWidth"]),
        height=int(s["imHeight"]),
        fps=float(s.get("frameRate", 30)),
        im_dir=im_dir,
        im_ext=im_ext,
        im_digits=_image_digits(seq_dir / im_dir, im_ext),
    )


def list_sequences(root: str | Path, subset: str = "train") -> list[str]:
    """Canonical names of all sequences with ground truth under <root>/<subset>.

    MOT17's three detector variants of the same video collapse to one name.
    """
    base = Path(root) / subset
    if not base.is_dir():
        raise FileNotFoundError(f"No folder {base}")
    names = {_canonical(d.name) for d in base.iterdir()
             if (d / "seqinfo.ini").is_file() and (d / "gt" / "gt.txt").is_file()}
    return sorted(names)


def frame_range(length: int, mode: str) -> range:
    """1-based frame indices for a frame mode (first_half / second_half / full)."""
    mode = _ALIASES.get(mode, mode)
    half = length // 2
    if mode == "first_half":
        return range(1, half + 1)
    if mode == "second_half":
        return range(half + 1, length + 1)
    if mode == "full":
        return range(1, length + 1)
    raise ValueError(f"Unknown frame mode '{mode}', choose from {FRAME_MODES} "
                     f"(or {tuple(_ALIASES)})")


def load_gt(seq: SeqInfo) -> np.ndarray:
    """Raw gt.txt rows: frame, id, x, y, w, h, consider, class, visibility."""
    return np.loadtxt(seq.gt_path, delimiter=",", ndmin=2)


def prepare_trackeval_gt(seqs: list[SeqInfo], frames: str, out_dir: str | Path) -> Path:
    """Write a TrackEval-compatible GT folder for one split.

    Frames are renumbered so the first frame of the split becomes frame 1; tracker
    outputs written by the runner use the same renumbering. Layout (SKIP_SPLIT_FOL=True):

        out_dir/<seq>/gt/gt.txt
        out_dir/<seq>/seqinfo.ini
    """
    out = Path(out_dir)
    for seq in seqs:
        fr = frame_range(seq.length, frames)
        gt = load_gt(seq)
        keep = (gt[:, 0] >= fr.start) & (gt[:, 0] < fr.stop)
        gt = gt[keep].copy()
        gt[:, 0] -= fr.start - 1
        d = out / seq.name
        (d / "gt").mkdir(parents=True, exist_ok=True)
        fmt = ["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%d", "%d", "%.6f"]
        np.savetxt(d / "gt" / "gt.txt", gt[:, :9], fmt=fmt[: gt.shape[1]], delimiter=",")
        (d / "seqinfo.ini").write_text(
            "[Sequence]\n"
            f"name={seq.name}\nimDir={seq.im_dir}\nframeRate={seq.fps:g}\n"
            f"seqLength={len(fr)}\nimWidth={seq.width}\nimHeight={seq.height}\n"
            f"imExt={seq.im_ext}\n")
    return out
