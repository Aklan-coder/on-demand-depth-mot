"""Command-line entry point:  python -m odmot <command> [options]

  check        verify the dataset layout and write TrackEval ground truth for each split
  estimate     time a few frames of each model on this machine and project caching time
  cache-det    run YOLOv8 on every frame once and cache boxes + timings   (slow, resumable)
  cache-depth  run Depth Anything on every frame once and cache per-box depth (slowest)
  sweep        run all policies on a split from the caches, evaluate with TrackEval,
               write summary tables, confidence intervals and plots         (fast)
  select       pick each on-demand threshold on the tuning split, report it on the
               report split, and draw the threshold-sensitivity plot
  analyze      score-quality analysis: does the ambiguity score predict where depth helps?
  plot         re-draw plots from an existing summary.csv / analysis
  demo         live end-to-end run with real models on a clip; optional annotated video

Datasets (MOT17 / MOT20 / DanceTrack) and splits are defined in the config; see
configs/mot20.yaml and configs/dancetrack.yaml. A config may start with `base: other.yaml`
to inherit everything it does not override.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

import numpy as np

from .data import find_sequence, frame_range, list_sequences, prepare_trackeval_gt
from .models import depth_model_name, detector_name
from .policies import expand_policies
from .tracker import TrackerConfig


# ----------------------------------------------------------------------------- helpers
DEFAULT_SPLITS = {
    "train_half": {"subset": "train", "frames": "first_half"},
    "val_half": {"subset": "train", "frames": "second_half"},
    "full": {"subset": "train", "frames": "full"},
}


REPLACE_KEYS = {"splits", "policies", "sequences"}   # replaced as a whole, never merged


def _merge(base: dict, over: dict, top: bool = True) -> dict:
    out = dict(base)
    for k, v in over.items():
        deep = (isinstance(v, dict) and isinstance(out.get(k), dict)
                and not (top and k in REPLACE_KEYS))
        out[k] = _merge(out[k], v, top=False) if deep else v
    return out


def load_config(path: str) -> dict:
    """YAML config; `base: file.yaml` (relative to this file) is loaded first and
    deep-merged (dicts merge; `splits`, `policies` and `sequences` are replaced)."""
    import yaml
    with open(path) as fh:
        cfg = yaml.safe_load(fh) or {}
    if cfg.get("base"):
        base = load_config(str(Path(path).parent / cfg.pop("base")))
        cfg = _merge(base, cfg)
    return cfg


def dataset(cfg) -> dict:
    """{name, root, benchmark} with backwards compatibility for paths.mot17_root."""
    d = dict(cfg.get("dataset") or {})
    d.setdefault("name", "MOT17")
    d.setdefault("root", cfg.get("paths", {}).get("mot17_root", f"data/{d['name']}"))
    d.setdefault("benchmark", "MOT20" if d["name"].upper() == "MOT20" else "MOT17")
    return d


def splits(cfg) -> dict:
    return cfg.get("splits") or DEFAULT_SPLITS


def split_spec(cfg, split: str) -> dict:
    sp = splits(cfg)
    if split not in sp:
        sys.exit(f"Unknown split '{split}'. This config defines: {', '.join(sp)}")
    s = dict(sp[split])
    s.setdefault("subset", "train")
    s.setdefault("frames", "full")
    return s


def split_seq_names(cfg, split: str) -> list[str]:
    s = split_spec(cfg, split)
    names = s.get("sequences", cfg.get("sequences", "all"))
    if names in (None, "all"):
        names = list_sequences(dataset(cfg)["root"], s["subset"])
    if s.get("max_sequences"):
        names = list(names)[: int(s["max_sequences"])]
    return list(names)


def get_split(cfg, split: str, names=None):
    """(list of SeqInfo, frame mode) for a split; `names` restricts the sequences."""
    s = split_spec(cfg, split)
    root = dataset(cfg)["root"]
    names = names or split_seq_names(cfg, split)
    return [find_sequence(root, n, s["subset"]) for n in names], s["frames"]


def all_seqs(cfg, names=None, split=None):
    """Every sequence used by any split (for caching), or one split's sequences."""
    if split:
        return get_split(cfg, split, names)[0]
    root, seen, out = dataset(cfg)["root"], set(), []
    for sp in splits(cfg):
        subset = split_spec(cfg, sp)["subset"]
        for n in (names or split_seq_names(cfg, sp)):
            if n in seen:
                continue
            try:
                out.append(find_sequence(root, n, subset))
                seen.add(n)
            except FileNotFoundError:
                if names is None:
                    raise
    if names:
        missing = set(names) - seen
        if missing:
            sys.exit(f"Sequences not found in any split: {sorted(missing)}")
    return out


def title(cfg, split):
    return f"{dataset(cfg)['name']} {split}"


def names(cfg):
    d, z = cfg["detector"], cfg["depth"]
    return detector_name(d["weights"], d["imgsz"]), depth_model_name(z["model"], z["input_size"])


def gt_dir(cfg, split):
    return Path(cfg["paths"]["results_dir"]) / split / "_gt"


def ensure_gt(cfg, seqs, split, frames):
    g = gt_dir(cfg, split)
    stamp = g / "_sequences.txt"
    want = "\n".join(s.name for s in seqs)
    if not (stamp.exists() and stamp.read_text() == want
            and all((g / s.name / "gt" / "gt.txt").exists() for s in seqs)):
        prepare_trackeval_gt(seqs, frames, g)
        stamp.write_text(want)
    return g


def model_memory(cfg) -> dict:
    det_n, dep_n = names(cfg)
    cache = Path(cfg["paths"]["cache_dir"])
    out = {}
    for key, p in (("det_mb", cache / "det" / det_n / "meta.json"),
                   ("depth_mb", cache / "depth" / det_n / dep_n / "meta.json")):
        if p.exists():
            out[key] = json.loads(p.read_text()).get("rss_model_mb")
    return out


def select_policies(cfg, only: str | None, policy_file: str | None = None):
    entries = cfg["policies"]
    if policy_file:
        entries = load_config(policy_file)["policies"]
    pols = expand_policies(entries)
    if only:
        pats = [p.strip() for p in only.split(",") if p.strip()]
        pols = [p for p in pols if any(fnmatch.fnmatch(p.name, pat) or p.name == pat
                                       for pat in pats)]
        if not pols:
            sys.exit(f"No policies match --only {only}")
    return pols


# ---------------------------------------------------------------------------- commands
def cmd_check(cfg, args):
    d = dataset(cfg)
    print(f"Dataset {d['name']} at {d['root']} (TrackEval benchmark setting: {d['benchmark']})")
    for split in splits(cfg):
        seqs, frames = get_split(cfg, split, args.seqs)
        sp = split_spec(cfg, split)
        print(f"\n[{split}] subset={sp['subset']} frames={frames} - {len(seqs)} sequences")
        total = 0
        for s in seqs:
            n_img = len(list((s.path / s.im_dir).glob(f"*{s.im_ext}")))
            ok = "OK" if n_img == s.length else f"MISSING IMAGES ({n_img}/{s.length})"
            gt = "gt OK" if s.gt_path.exists() else "NO GT"
            n = len(frame_range(s.length, frames))
            print(f"  {s.name}: {s.length} frames {s.width}x{s.height} @{s.fps:g}fps, "
                  f"{n} in split  {ok}  {gt}")
            total += n
        ensure_gt(cfg, seqs, split, frames)
        print(f"  {total} frames in split; TrackEval GT written to {gt_dir(cfg, split)}")


def _build_detector(cfg):
    from .models import YoloDetector
    d = cfg["detector"]
    return YoloDetector(d["weights"], d["imgsz"], d["conf"], d.get("iou", 0.7), d["device"],
                        d.get("threads", 0))


def _build_depth(cfg):
    from .models import DepthAnythingEstimator
    z = cfg["depth"]
    return DepthAnythingEstimator(z["model"], z["input_size"], z["device"], z.get("threads", 0))


def cmd_estimate(cfg, args):
    import time

    import cv2
    seqs = all_seqs(cfg, args.seqs, args.split)
    s = seqs[0]
    imgs = [cv2.imread(str(s.image_path(f))) for f in range(1, args.frames + 3)]
    total_frames = sum(x.length for x in seqs)
    for label, build, conv in (("YOLOv8", _build_detector, lambda im: im),
                               ("Depth Anything", _build_depth,
                                lambda im: np.ascontiguousarray(im[:, :, ::-1]))):
        m = build(cfg)
        m(conv(imgs[0]))
        m(conv(imgs[1]))      # warm-up
        ts = []
        for im in imgs[2:]:
            t0 = time.perf_counter()
            m(conv(im))
            ts.append(time.perf_counter() - t0)
        t = float(np.median(ts))
        print(f"{label}: {t * 1e3:.0f} ms/frame -> {total_frames} frames ~ "
              f"{t * total_frames / 3600:.1f} h")
        del m


def cmd_cache_det(cfg, args):
    from .cache import _rss_mb, build_detection_cache
    seqs = all_seqs(cfg, args.seqs, args.split)
    base = _rss_mb()          # measured before the model is loaded
    build_detection_cache(_build_detector(cfg), seqs, cfg["paths"]["cache_dir"],
                          rss_baseline=base)


def cmd_cache_depth(cfg, args):
    from .cache import _rss_mb, build_depth_cache, det_cache_path
    det_n, _ = names(cfg)
    seqs = all_seqs(cfg, args.seqs, args.split)
    missing = [s.name for s in seqs
               if not det_cache_path(cfg["paths"]["cache_dir"], det_n, s.name).exists()]
    if missing:
        sys.exit(f"Detection cache missing for {missing}; run `python -m odmot cache-det` first.")
    base = _rss_mb()
    build_depth_cache(_build_depth(cfg), seqs, cfg["paths"]["cache_dir"], det_n,
                      save_maps=cfg["depth"].get("save_maps", False), rss_baseline=base)


def _load_caches(cfg, seqs, need_depth):
    from .cache import SequenceCache
    det_n, dep_n = names(cfg)
    caches = {s.name: SequenceCache(cfg["paths"]["cache_dir"], det_n, dep_n, s) for s in seqs}
    if need_depth:
        missing = [k for k, c in caches.items() if not c.has_depth]
        if missing:
            sys.exit(f"No depth cache for {missing}. Run `python -m odmot cache-depth` first, "
                     "or restrict to depth-free policies with --only no_depth,pseudo_depth")
    return caches


def cmd_sweep(cfg, args):
    from .evaluate import evaluate, evaluate_chunks
    from .plots import plot_tradeoff
    from .report import (build_summary, format_summary, group_summary, per_sequence_table,
                         significance_table)
    from .runner import run_policy
    seqs, frames = get_split(cfg, args.split, args.seqs)
    pols = select_policies(cfg, args.only, args.policies)
    caches = _load_caches(cfg, seqs, any(p.uses_real_depth for p in pols))
    tcfg = TrackerConfig.from_dict(cfg.get("tracker"))
    g = ensure_gt(cfg, seqs, args.split, frames)
    run_dir = Path(cfg["paths"]["results_dir"]) / args.split / args.tag
    mem = model_memory(cfg)
    bench = dataset(cfg)["benchmark"]
    costs = {}
    for i, p in enumerate(pols, 1):
        c = run_policy(seqs, caches, p, tcfg, frames, run_dir, memory=mem)
        costs[p.name] = c
        print(f"[{i}/{len(pols)}] {p.name:<34s} depth on {100 * c['depth_rate']:5.1f}% of "
              f"frames, {c['latency_mean_ms']:7.1f} ms/frame", flush=True)
    print("Evaluating with TrackEval ...", flush=True)
    seq_names = [s.name for s in seqs]
    metrics = evaluate(g, run_dir, list(costs), seq_names, cfg["paths"].get("trackeval"),
                       benchmark=bench)
    ev = cfg.get("evaluation") or {}
    unit_metrics = None
    if ev.get("ci_unit", "sequence") == "chunk":
        k = int(ev.get("chunks", 4))
        print(f"Evaluating {k} chunks per sequence for confidence intervals ...", flush=True)
        unit_metrics = evaluate_chunks(g, run_dir, list(costs), seq_names, k,
                                       cfg["paths"].get("trackeval"), benchmark=bench)
    df = build_summary(costs, metrics)
    grouped = group_summary(df)
    units = per_sequence_table(costs, metrics)
    ci_units = per_sequence_table(costs, metrics, unit_metrics) if unit_metrics else units
    sig = significance_table(grouped, ci_units, int(ev.get("bootstrap", 10000)))
    sig.insert(4, "ci_unit", ev.get("ci_unit", "sequence"))
    df.to_csv(run_dir / "summary.csv", index=False)
    grouped.to_csv(run_dir / "summary_grouped.csv", index=False)
    units.to_csv(run_dir / "per_sequence.csv", index=False)
    sig.to_csv(run_dir / "significance.csv", index=False)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(format_summary(grouped, sig))
    plot_tradeoff(grouped, run_dir, title_suffix=title(cfg, args.split))
    print(f"\nWrote summary.csv, summary_grouped.csv, per_sequence.csv, significance.csv "
          f"and plots in {run_dir}")


def cmd_select(cfg, args):
    """Choose each on-demand design's threshold on the tuning split (never on the report
    split), then report exactly that setting on the report split."""
    import pandas as pd

    from .plots import plot_threshold
    base = Path(cfg["paths"]["results_dir"])
    paths = {k: base / sp / args.tag / "summary_grouped.csv"
             for k, sp in (("tune", args.tune), ("report", args.report))}
    for k, p in paths.items():
        if not p.exists():
            sys.exit(f"Missing {p}: run `sweep --split {getattr(args, k)} --tag {args.tag}` first")
    tune, rep = pd.read_csv(paths["tune"]), pd.read_csv(paths["report"])
    sig_p = base / args.report / args.tag / "significance.csv"
    sig = pd.read_csv(sig_p).set_index("policy") if sig_p.exists() else None
    od = tune[tune["type"] == "ondemand"].copy()
    if not len(od):
        sys.exit("No on-demand policies in the tuning summary")
    # family = policy name without the threshold tag
    od["family"] = od["policy"].str.replace(r"_thr[0-9.]+", "", regex=True)
    rows, selected = [], {}
    for fam, d in od.groupby("family"):
        if d["threshold"].nunique() < 2:
            continue
        best = d.sort_values([args.metric, "depth_rate"], ascending=[False, True]).iloc[0]
        selected[fam] = float(best["threshold"])
        r = rep[rep["policy"] == best["policy"]]
        row = {"family": fam, "threshold": best["threshold"], "policy": best["policy"],
               f"tune_{args.metric}": best[args.metric]}
        if len(r):
            r = r.iloc[0]
            row.update({"report_depth_rate": r["depth_rate"], "report_HOTA": r["HOTA"],
                        "report_IDF1": r["IDF1"], "report_IDSW": r["IDSW"],
                        "report_dHOTA_vs_fixed": r.get("dHOTA_vs_fixed", np.nan)})
            if sig is not None and best["policy"] in sig.index:
                s = sig.loc[best["policy"]]
                for c in ("dHOTA_vs_fixed_lo", "dHOTA_vs_fixed_hi", "HOTA_wins_vs_fixed",
                          "dHOTA_vs_none_lo", "dHOTA_vs_none_hi"):
                    if c in s:
                        row[f"report_{c}"] = s[c]
        rows.append(row)
    out = base / args.report / args.tag
    res = pd.DataFrame(rows)
    res.to_csv(out / "selected_thresholds.csv", index=False)
    (out / "selected_thresholds.json").write_text(json.dumps(selected, indent=2))
    plot_threshold({args.tune: tune, args.report: rep}, out / "threshold_sensitivity.png",
                   selected=selected, title=dataset(cfg)["name"])
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(res.to_string(index=False))
    print(f"\nChosen on {args.tune} by {args.metric}; numbers shown are on {args.report}.")
    print(f"Wrote {out / 'selected_thresholds.csv'} and {out / 'threshold_sensitivity.png'}")


def cmd_analyze(cfg, args):
    from .analysis import analyze_frames, format_analysis
    from .plots import plot_score_analysis
    from .policies import PolicyConfig
    from .runner import run_policy
    seqs, frames = get_split(cfg, args.split, args.seqs)
    caches = _load_caches(cfg, seqs, True)
    tcfg = TrackerConfig.from_dict(cfg.get("tracker"))
    run_dir = Path(cfg["paths"]["results_dir"]) / args.split / "analysis"
    p = PolicyConfig(name="always_depth_logged", type="always")
    run_policy(seqs, caches, p, tcfg, frames, run_dir, log_frames=True)
    res = analyze_frames(run_dir / p.name / "frames.csv", run_dir)
    print(format_analysis(res))
    plot_score_analysis(res, run_dir, title_suffix=title(cfg, args.split))
    print(f"\nWrote {run_dir / 'score_analysis.json'} and plots in {run_dir}")


def cmd_plot(cfg, args):
    import pandas as pd

    from .plots import plot_score_analysis, plot_tradeoff
    base = Path(cfg["paths"]["results_dir"]) / args.split
    s = base / args.tag / "summary_grouped.csv"
    if not s.exists():
        s = base / args.tag / "summary.csv"
    if s.exists():
        plot_tradeoff(pd.read_csv(s), base / args.tag, title_suffix=title(cfg, args.split))
        print(f"Plots written to {base / args.tag}")
    a = base / "analysis" / "score_analysis.json"
    if a.exists():
        plot_score_analysis(json.loads(a.read_text()), base / "analysis",
                            title_suffix=title(cfg, args.split))
        print(f"Plots written to {base / 'analysis'}")


def cmd_demo(cfg, args):
    from .live import run_live
    seq = all_seqs(cfg, [args.seq])[0]
    pols = {p.name: p for p in expand_policies(cfg["policies"])}
    if args.policy not in pols:
        sys.exit(f"Unknown policy {args.policy}. Available: {', '.join(pols)}")
    start = args.start
    frames = range(start, min(start + args.frames, seq.length + 1))
    det = _build_detector(cfg)
    dep = _build_depth(cfg) if pols[args.policy].uses_real_depth else None
    st = run_live(seq, frames, det, dep, pols[args.policy],
                  TrackerConfig.from_dict(cfg.get("tracker")), args.video)
    used = st["used"].astype(bool)
    print(f"{seq.name} frames {frames.start}-{frames.stop - 1}, policy {args.policy}")
    print(f"  depth on {100 * used.mean():.1f}% of frames")
    print(f"  live latency: mean {st['total'].mean() * 1e3:.0f} ms, "
          f"p95 {np.percentile(st['total'], 95) * 1e3:.0f} ms  "
          f"(det {st['det'].mean() * 1e3:.0f} ms, depth when used "
          f"{st['depth'][used].mean() * 1e3 if used.any() else 0:.0f} ms, "
          f"tracker {st['track'].mean() * 1e3:.1f} ms)")
    if args.video:
        print(f"  video: {args.video}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m odmot", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--gpu", action="store_true",
                    help="run both networks on the first CUDA GPU (overrides the config)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, split=False, optional_split=False):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--seqs", nargs="+", default=None, help="subset of sequences")
        if split:
            p.add_argument("--split", default="val_half",
                           help="split name from the config (default val_half)")
            p.add_argument("--tag", default="main", help="results sub-folder name")
        if optional_split:
            p.add_argument("--split", default=None,
                           help="only the sequences of this split (default: all splits)")
        return p

    add("check", cmd_check)
    add("estimate", cmd_estimate, optional_split=True).add_argument("--frames", type=int,
                                                                    default=5)
    add("cache-det", cmd_cache_det, optional_split=True)
    add("cache-depth", cmd_cache_depth, optional_split=True)
    sw = add("sweep", cmd_sweep, split=True)
    sw.add_argument("--only", default=None,
                    help="comma-separated policy names / wildcards, e.g. 'no_depth,od_margin*'")
    sw.add_argument("--policies", default=None,
                    help="YAML file whose `policies:` replace the config's (e.g. ablations)")
    sel = sub.add_parser("select")
    sel.set_defaults(fn=cmd_select)
    sel.add_argument("--tune", default="train_half", help="split to choose thresholds on")
    sel.add_argument("--report", default="val_half", help="split to report on")
    sel.add_argument("--tag", default="main")
    sel.add_argument("--metric", default="HOTA",
                     help="selection metric on the tuning split (HOTA, IDF1, dHOTA_vs_fixed)")
    add("analyze", cmd_analyze, split=True)
    add("plot", cmd_plot, split=True)
    d = add("demo", cmd_demo)
    d.add_argument("--seq", default="MOT17-09")
    d.add_argument("--policy", default="od_margin_thr0.7")
    d.add_argument("--start", type=int, default=1)
    d.add_argument("--frames", type=int, default=150)
    d.add_argument("--video", default=None, help="write an annotated .mp4 here")

    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.gpu:
        cfg["detector"]["device"] = "0"       # ultralytics: GPU index
        cfg["depth"]["device"] = "cuda"
    args.fn(cfg, args)


if __name__ == "__main__":
    main()
