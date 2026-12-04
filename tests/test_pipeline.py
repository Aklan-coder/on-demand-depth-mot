"""Tests that run without PyTorch:  python -m pytest tests  (or: python tests/test_pipeline.py)"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from odmot.ambiguity import crowd_score, margin_score, pairwise_iou  # noqa: E402
from odmot.cache import SequenceCache, build_depth_cache, build_detection_cache  # noqa: E402
from odmot.data import find_sequence, frame_range  # noqa: E402
from odmot.models import box_nearness, normalize_nearness, pseudo_nearness  # noqa: E402
from odmot.policies import DepthController, PolicyConfig, expand_policies  # noqa: E402
from odmot.tracker import ByteTracker, TrackerConfig, assign  # noqa: E402


def test_splits():
    assert list(frame_range(10, "train_half")) == [1, 2, 3, 4, 5]
    assert list(frame_range(11, "val_half")) == [6, 7, 8, 9, 10, 11]
    assert len(frame_range(600, "full")) == 600


def test_margin_score():
    # one track, one clear candidate -> not ambiguous
    assert margin_score(np.array([[0.9, 0.0]]), gate=0.2) == 0.0
    # one track, two near-equal valid candidates -> very ambiguous
    assert margin_score(np.array([[0.6, 0.55]]), gate=0.2) > 0.9
    # second candidate below the match gate does not count
    assert margin_score(np.array([[0.6, 0.15]]), gate=0.2) == 0.0
    # two tracks competing for one detection (column direction)
    assert margin_score(np.array([[0.5], [0.45]]), gate=0.2) > 0.85
    assert margin_score(np.zeros((0, 3)), 0.2) == 0.0


def test_crowd_score():
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [100, 100, 110, 110]], float)
    assert abs(crowd_score(b) - pairwise_iou(b[:1], b[1:2])[0, 0]) < 1e-9


def test_assign_respects_unmatched_cost():
    # ByteTrack/lapjv semantics: prefer leaving a bad pair unmatched
    # track A: det1 0.7, det2 0.1; track B: only det2 0.75.
    # Max-cardinality would give A-det1 + B-det2 (1.45); lapjv semantics give
    # A-det2 and leave B and det1 unmatched (0.1 + 2 * 0.4 = 0.9).
    cost = np.array([[0.7, 0.1], [1e6, 0.75]])
    m, ur, uc = assign(cost, unmatched_cost=0.4)
    assert m == [(0, 1)] and ur == [1] and uc == [0]


def test_policies():
    pols = {p.name: p for p in expand_policies([
        {"name": "fixed", "type": "fixed", "every": [2, 5]},
        {"name": "od", "type": "ondemand", "threshold": [0.5], "hold": [0, 2]}])}
    assert set(pols) == {"fixed_N2", "fixed_N5", "od_thr0.5_hold0", "od_thr0.5_hold2"}
    c = DepthController(pols["fixed_N5"])
    used = [c.decide(np.zeros((0, 0)), np.zeros((0, 4)), 0.2).real for _ in range(10)]
    assert used == [True, False, False, False, False] * 2
    c = DepthController(pols["od_thr0.5_hold2"])
    amb, clear = np.array([[0.6, 0.55]]), np.array([[0.9, 0.0]])
    seq = [amb, clear, clear, clear, amb]
    used = [c.decide(s, np.zeros((0, 4)), 0.2).real for s in seq]
    assert used == [True, True, True, False, True]


def _gt_tracks(n_frames=60):
    """Two people walking towards each other and crossing, plus one static person."""
    out = []
    for f in range(1, n_frames + 1):
        out.append((f, 1, 100 + 8 * f, 300, 60, 160))
        out.append((f, 2, 600 - 8 * f, 310, 60, 160))
        out.append((f, 3, 900, 200, 80, 200))
    return np.array(out, float)


def test_bytetrack_perfect_detections():
    """With perfect detections and no crossing ambiguity, IDs must be stable."""
    gt = _gt_tracks()
    tr = ByteTracker(TrackerConfig())
    ctrl = DepthController(PolicyConfig("never", "never"))
    ids_per_gt = {1: set(), 2: set(), 3: set()}
    for f in range(1, 61):
        g = gt[gt[:, 0] == f]
        boxes = np.c_[g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]]
        tracks, _ = tr.update(boxes, np.full(len(g), 0.9), 720, ctrl)
        if f > 1:
            assert len(tracks) == 3
            for tid, tlwh, _ in tracks:
                k = int(np.argmin(np.abs(g[:, 2] - tlwh[0]) + np.abs(g[:, 3] - tlwh[1])))
                ids_per_gt[int(g[k, 1])].add(tid)
    # person 3 never interacts -> exactly one ID
    assert len(ids_per_gt[3]) == 1


def test_depth_breaks_crossing_tie():
    """Two equal-size people overlap; true depth differs. With depth the identities
    are preserved through the crossing at least as well as without depth."""
    def run(policy):
        tr = ByteTracker(TrackerConfig(depth_weight=1.0))
        ctrl = DepthController(policy)
        switches, last = 0, {}
        for f in range(1, 80):
            xa, xb = 200 + 6 * f, 680 - 6 * f
            boxes = np.array([[xa, 300, xa + 70, 470], [xb, 302, xb + 70, 472]], float)
            near = np.array([0.8, 0.3])
            tracks, _ = tr.update(boxes, np.array([0.9, 0.9]), 720, ctrl, lambda: near)
            for tid, tlwh, _ in tracks:
                who = 0 if abs(tlwh[0] - xa) < abs(tlwh[0] - xb) else 1
                if tid in last and last[tid] != who:
                    switches += 1
                last[tid] = who
        return switches
    assert run(PolicyConfig("a", "always")) <= run(PolicyConfig("n", "never"))


def test_zero_margin_means_depth_cannot_change_assignment():
    """Property behind the margin score: if no track or detection has two valid
    candidates (margin == 0), the gated assignment is identical for ANY depth values."""
    tr = ByteTracker(TrackerConfig(depth_weight=1.0))
    rng = np.random.default_rng(0)
    gate, thr = 0.2, 0.8
    checked = 0
    for _ in range(3000):
        n, m = rng.integers(1, 7), rng.integers(1, 7)
        sim = rng.uniform(0, 1, (n, m)) * (rng.uniform(0, 1, (n, m)) < 0.35)
        if margin_score(sim, gate) > 0:
            continue
        checked += 1
        dist = 1 - sim
        no_depth = tr._cost(dist, [], None, None, thr)
        base, _, _ = assign(no_depth, tr._unmatched_cost(thr, None))
        # emulate an arbitrary depth term on gated-valid pairs
        dd = rng.uniform(0, 1, (n, m))
        with_depth = np.where(dist > thr, 1e6, dist + 1.0 * dd)
        dep, _, _ = assign(with_depth, tr._unmatched_cost(thr, "real"))
        assert set(base) == set(dep)
    assert checked > 500


def test_nearness_helpers():
    m = np.tile(np.linspace(0, 10, 100, dtype=np.float32), (50, 1))
    n = normalize_nearness(m)
    assert n.min() >= 0 and n.max() <= 1
    v = box_nearness(n, np.array([[0, 0, 100, 100], [900, 0, 1000, 100]], float), 1000, 500)
    assert v[0] < v[1]
    assert np.allclose(pseudo_nearness(np.array([[0, 0, 1, 360]], float), 720), 0.5)


class _FakeDetector:
    name = "fake_640"

    def __call__(self, bgr):
        return np.array([[10, 10, 50, 120, 0.9], [60, 10, 100, 120, 0.4]], np.float32)


class _FakeDepth:
    name = "fakedepth_518"

    def __call__(self, rgb):
        h, w = rgb.shape[:2]
        return np.tile(np.linspace(0, 1, w, dtype=np.float32), (h, 1))


def test_cache_roundtrip_and_live():
    from make_synthetic import write_sequence
    from odmot.live import run_live
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        write_sequence(d / "MOT17", d / "cache0", "MOT17-02", 1, 20, 3, "x", "y")
        seq = find_sequence(d / "MOT17", "MOT17-02")
        build_detection_cache(_FakeDetector(), [seq], d / "cache", warmup=1)
        build_depth_cache(_FakeDepth(), [seq], d / "cache", "fake_640", warmup=1)
        c = SequenceCache(d / "cache", "fake_640", "fakedepth_518", seq)
        b, s, n = c.frame(5)
        assert b.shape == (2, 4) and c.has_depth and np.all(np.isfinite(n)) and n[0] < n[1]
        assert c.det_time.shape == (20,) and (c.depth_time > 0).all()
        st = run_live(seq, range(1, 21), _FakeDetector(), _FakeDepth(),
                      PolicyConfig("a", "always"), TrackerConfig(), str(d / "demo.mp4"))
        assert st["used"].all() and (d / "demo.mp4").exists()


def test_new_policies_and_expansion():
    ps = expand_policies([
        {"name": "fixed", "type": "fixed", "every": [4], "offset": "all"},
        {"name": "rnd", "type": "random", "rate": 0.25, "seed": [0, 1]},
        {"name": "od", "type": "ondemand", "threshold": 0.7,
         "tracker": {"depth_weight": [0, 2]}},
    ])
    names = [p.name for p in ps]
    assert names == ["fixed_N4_off0", "fixed_N4_off1", "fixed_N4_off2", "fixed_N4_off3",
                     "rnd_s0", "rnd_s1", "od_w0", "od_w2"], names
    assert {p.group for p in ps[:4]} == {"fixed_N4"}
    assert ps[-1].tracker == {"depth_weight": 2}
    # offsets: each fixed schedule fires on a different phase, all at rate 1/4
    for off, p in enumerate(ps[:4]):
        c = DepthController(p)
        fired = [c.decide(np.zeros((0, 0)), np.zeros((0, 4)), 0.2).real for _ in range(8)]
        assert fired == [t % 4 == off for t in range(8)]
    # random: reproducible per seed, roughly the requested rate
    c = DepthController(PolicyConfig(name="r", type="random", rate=0.25, seed=3))
    a = [c.decide(np.zeros((0, 0)), np.zeros((0, 4)), 0.2).real for _ in range(4000)]
    c.reset()
    b = [c.decide(np.zeros((0, 0)), np.zeros((0, 4)), 0.2).real for _ in range(4000)]
    assert a == b and 0.22 < np.mean(a) < 0.28


def test_weight_zero_equals_no_depth_and_oracle_bounds():
    """depth_weight=0 must reproduce plain ByteTrack; the oracle may only use depth where
    it fixes a match, so it is never charged more depth than always-depth."""
    import dataclasses
    from make_synthetic import simulate
    gt, dets = simulate(5, 200, 10)
    tc = TrackerConfig()

    def run(policy, tcfg, use_gt=False):
        tr, ctrl, out, used = ByteTracker(tcfg), DepthController(policy), [], 0
        for f in range(1, 201):
            d = dets[dets[:, 0] == f]
            g = gt[gt[:, 0] == f]
            det_gt = None
            if use_gt:
                gb = np.c_[g[:, 1], g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]]
                from odmot.runner import match_dets_to_gt
                det_gt = match_dets_to_gt(d[:, 1:5], gb)
            tracks, dec = tr.update(d[:, 1:5], d[:, 5], 720, ctrl, lambda d=d: d[:, 6],
                                    det_gt=det_gt)
            used += dec.real
            out.append(sorted((t, *np.round(b, 3)) for t, b, _ in tracks))
        return out, used
    base, _ = run(PolicyConfig(name="n", type="never"), tc)
    w0, used = run(PolicyConfig(name="a", type="always"), dataclasses.replace(tc, depth_weight=0))
    assert base == w0 and used == 200
    _, used_oracle = run(PolicyConfig(name="o", type="oracle"), tc, use_gt=True)
    assert 0 <= used_oracle < 200


def test_rank_transform_and_stats():
    from odmot.analysis import average_precision
    from odmot.report import bootstrap_ci
    from odmot.tracker import _rank01
    r = _rank01(np.array([0.2, np.nan, 0.9, 0.5]))
    assert np.isnan(r[1]) and list(r[[0, 3, 2]]) == [0.0, 0.5, 1.0]
    assert abs(average_precision(np.array([.9, .8, .7, .1]), np.array([1, 0, 1, 0]))
               - (1 + 2 / 3) / 2) < 1e-9
    est, lo, hi = bootstrap_ci(np.array([1.0, 1.0, 1.0]))
    assert est == lo == hi == 1.0
    est, lo, hi = bootstrap_ci(np.array([-1.0, 1.0, -1.0, 1.0]))
    assert lo < 0 < hi


def test_config_inheritance_replaces_splits():
    import yaml
    from odmot.cli import load_config, split_seq_names
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "a.yaml").write_text(yaml.safe_dump({
            "tracker": {"depth_weight": 0.5, "match_thresh": 0.8},
            "splits": {"train_half": {"frames": "first_half"}}, "sequences": ["X"],
            "policies": [{"name": "n", "type": "never"}]}))
        (d / "b.yaml").write_text(yaml.safe_dump({
            "base": "a.yaml", "tracker": {"match_thresh": 0.7},
            "splits": {"val": {"subset": "val", "sequences": ["Y"]}}}))
        cfg = load_config(str(d / "b.yaml"))
        assert cfg["tracker"] == {"depth_weight": 0.5, "match_thresh": 0.7}
        assert list(cfg["splits"]) == ["val"]
        assert split_seq_names(cfg, "val") == ["Y"]


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"{len(fns)} tests passed")
