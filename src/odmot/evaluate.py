"""HOTA / IDF1 / AssA / ID-switch evaluation with the official TrackEval code."""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np


def _import_trackeval(extra_path: str | None = None):
    # TrackEval still uses np.float / np.int / np.bool, removed in numpy >= 1.24.
    for name, typ in (("float", float), ("int", int), ("bool", bool)):
        if name not in np.__dict__:
            setattr(np, name, typ)
    try:
        import trackeval
    except ImportError:
        if extra_path and Path(extra_path).is_dir():
            sys.path.insert(0, str(Path(extra_path).resolve()))
            import trackeval
        else:
            raise ImportError(
                "TrackEval not found. Install it with:\n  pip install "
                "https://github.com/JonathonLuiten/TrackEval/archive/refs/heads/master.zip\n"
                "or set paths.trackeval in the config to a cloned TrackEval folder.")
    return trackeval


def evaluate(gt_dir, run_dir, trackers: list[str], seqs: list[str],
             trackeval_path: str | None = None, verbose: bool = False,
             benchmark: str = "MOT17", output_dir=None) -> dict[str, dict]:
    """benchmark: TrackEval benchmark name. "MOT20" adds MOT20's extra distractor class;
    MOT17 and DanceTrack both use the "MOT17" setting (DanceTrack GT is all class 1).

    Return {tracker: {"HOTA":..,"DetA":..,"AssA":..,"IDF1":..,"IDSW":..,"MOTA":..,
    "per_sequence": {seq: {...}}}}. Percent metrics are 0-100."""
    te = _import_trackeval(trackeval_path)
    ecfg = te.Evaluator.get_default_eval_config()
    ecfg.update(USE_PARALLEL=False, PRINT_RESULTS=verbose, PRINT_CONFIG=False,
                TIME_PROGRESS=False, OUTPUT_SUMMARY=True, OUTPUT_DETAILED=False,
                PLOT_CURVES=False, PRINT_ONLY_COMBINED=True, DISPLAY_LESS_PROGRESS=True,
                OUTPUT_EMPTY_CLASSES=False)
    dcfg = te.datasets.MotChallenge2DBox.get_default_dataset_config()
    dcfg.update(GT_FOLDER=str(gt_dir), TRACKERS_FOLDER=str(run_dir),
                OUTPUT_FOLDER=str(output_dir or run_dir),
                TRACKERS_TO_EVAL=list(trackers), SKIP_SPLIT_FOL=True, BENCHMARK=benchmark,
                SPLIT_TO_EVAL="train", SEQ_INFO={s: None for s in seqs}, PRINT_CONFIG=False,
                TRACKER_SUB_FOLDER="data", DO_PREPROC=True)
    mcfg = {"METRICS": ["HOTA", "CLEAR", "Identity"], "THRESHOLD": 0.5, "PRINT_CONFIG": False}
    evaluator = te.Evaluator(ecfg)
    dataset = te.datasets.MotChallenge2DBox(dcfg)
    metrics = [te.metrics.HOTA(mcfg), te.metrics.CLEAR(mcfg), te.metrics.Identity(mcfg)]
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink if not verbose else sys.stdout):
        res, msg = evaluator.evaluate([dataset], metrics)
    out = {}
    for tr in trackers:
        if msg["MotChallenge2DBox"][tr] != "Success":
            raise RuntimeError(f"TrackEval failed for {tr}: {msg['MotChallenge2DBox'][tr]}")
        r_all = res["MotChallenge2DBox"][tr]
        out[tr] = _metrics(r_all["COMBINED_SEQ"]["pedestrian"])
        out[tr]["per_sequence"] = {s: _metrics(r_all[s]["pedestrian"]) for s in seqs}
    return out


def _metrics(r) -> dict:
    return {
        "HOTA": float(np.mean(r["HOTA"]["HOTA"]) * 100),
        "DetA": float(np.mean(r["HOTA"]["DetA"]) * 100),
        "AssA": float(np.mean(r["HOTA"]["AssA"]) * 100),
        "IDF1": float(r["Identity"]["IDF1"] * 100),
        "IDSW": int(r["CLEAR"]["IDSW"]),
        "MOTA": float(r["CLEAR"]["MOTA"] * 100),
        "Frag": int(r["CLEAR"]["Frag"]),
    }


def write_chunks(gt_dir, run_dir, trackers: list[str], seqs: list[str], n_chunks: int,
                 out_dir) -> list[str]:
    """Cut every sequence of a split into `n_chunks` consecutive pieces (GT and tracker
    output alike, frames renumbered from 1) so each piece can be scored on its own.

    Used ONLY to get more evaluation units for confidence intervals on small benchmarks
    (MOT17: 7 sequences, MOT20: 4). The tracker ran on the whole sequence; cutting only
    the scoring means identity errors that span a cut are not counted, identically for
    every policy, so paired differences stay fair. Chunks of one video are correlated,
    so treat chunk-level intervals as somewhat optimistic.
    Returns the chunk names ("<seq>__c<k>").
    """
    import configparser
    gt_dir, run_dir, out = Path(gt_dir), Path(run_dir), Path(out_dir)
    names = []
    for seq in seqs:
        ini = configparser.ConfigParser()
        ini.read(gt_dir / seq / "seqinfo.ini")
        info = dict(ini["Sequence"])
        length = int(info["seqlength"])
        gt = _read_rows(gt_dir / seq / "gt" / "gt.txt")
        edges = np.linspace(0, length, n_chunks + 1).round().astype(int)
        for k in range(n_chunks):
            a, b = edges[k] + 1, edges[k + 1]          # frames a..b (1-based, inclusive)
            if b < a:
                continue
            g = _slice(gt, a, b)
            if len(g) == 0:
                continue
            name = f"{seq}__c{k}"
            d = out / "gt" / name
            (d / "gt").mkdir(parents=True, exist_ok=True)
            _write_rows(d / "gt" / "gt.txt", g)
            info2 = dict(info, name=name, seqlength=str(b - a + 1))
            (d / "seqinfo.ini").write_text(
                "[Sequence]\n" + "".join(f"{key}={v}\n" for key, v in info2.items()))
            for tr in trackers:
                rows = _read_rows(run_dir / tr / "data" / f"{seq}.txt")
                t = out / "trackers" / tr / "data"
                t.mkdir(parents=True, exist_ok=True)
                _write_rows(t / f"{name}.txt", _slice(rows, a, b))
            names.append(name)
    return names


def _read_rows(path: Path) -> np.ndarray:
    if not path.exists() or path.stat().st_size == 0:
        return np.zeros((0, 10))
    return np.loadtxt(path, delimiter=",", ndmin=2)


def _slice(rows: np.ndarray, a: int, b: int) -> np.ndarray:
    if len(rows) == 0:
        return rows
    r = rows[(rows[:, 0] >= a) & (rows[:, 0] <= b)].copy()
    r[:, 0] -= a - 1
    return r


def _write_rows(path: Path, rows: np.ndarray):
    with open(path, "w") as fh:
        for r in rows:
            fh.write(",".join(f"{int(v)}" if float(v).is_integer() else f"{v:.4f}" for v in r)
                     + "\n")


def evaluate_chunks(gt_dir, run_dir, trackers, seqs, n_chunks, trackeval_path=None,
                    benchmark="MOT17") -> dict[str, dict]:
    """{tracker: {chunk: metrics}} - see write_chunks."""
    import shutil
    work = Path(run_dir) / "_chunks"
    shutil.rmtree(work, ignore_errors=True)
    names = write_chunks(gt_dir, run_dir, trackers, seqs, n_chunks, work)
    res = evaluate(work / "gt", work / "trackers", trackers, names, trackeval_path,
                   benchmark=benchmark, output_dir=work / "trackers")
    out = {tr: res[tr]["per_sequence"] for tr in trackers}
    shutil.rmtree(work, ignore_errors=True)
    return out
