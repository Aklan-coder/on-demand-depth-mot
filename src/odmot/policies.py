"""Depth policies: decide, once per frame, which depth signal the association may use.

    never      plain ByteTrack, no depth                               (lower bound on cost)
    pseudo     PD-SORT-style pseudo-depth from box bottoms, every frame (free depth cue)
    always     Depth Anything on every frame                           (upper bound on cost)
    fixed      Depth Anything every `every` frames, starting at        (naive budget baseline)
               frame `offset` (sweep offset 0..N-1: schedule noise)
    random     Depth Anything on each frame with probability `rate`    (budget-matched control)
               (sweep `seed` for run-to-run noise)
    ondemand   Depth Anything when ambiguity score >= `threshold`,     (ours)
               then keep it on for `hold` more frames
    oracle     uses depth in matching only on frames where it makes    (optimistic upper bound
               the first association more correct w.r.t. ground truth   on timing; needs GT;
               (tracks observe depth every frame - see tracker.py)      analysis only)

Any policy can also override tracker settings for an ablation, e.g.
    {name: abl_weight, type: ondemand, threshold: 0.7, tracker: {depth_weight: [0, 1, 2]}}

Any real-depth policy can set `fallback: pseudo`, meaning frames without real depth use
pseudo-depth instead of no depth at all (tests whether the two cues are complementary).

The controller sees only information available *before* association in a live system:
the predicted-track vs detection similarity matrix and the detections themselves.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .ambiguity import compute_score

POLICY_TYPES = ("never", "pseudo", "always", "fixed", "random", "ondemand", "oracle")


@dataclass
class Decision:
    real: bool = False      # use Depth Anything on this frame
    pseudo: bool = False    # use pseudo-depth on this frame
    score: float = float("nan")
    score_time: float = 0.0
    oracle: bool = False    # let the tracker decide with ground truth (oracle policy)


@dataclass
class PolicyConfig:
    name: str
    type: str
    every: int = 1
    offset: int = 0                 # fixed: first frame (0-based) that gets depth
    rate: float = 0.1               # random: probability of depth on a frame
    seed: int = 0                   # random: RNG seed
    score: str = "margin"
    threshold: float = 0.5
    hold: int = 0
    fallback: str = "none"          # "none" | "pseudo"
    tracker: dict = field(default_factory=dict)   # per-policy tracker overrides (ablations)
    group: str = ""                 # name without offset/seed tags (for averaging)
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.type not in POLICY_TYPES:
            raise ValueError(f"Policy '{self.name}': unknown type '{self.type}' "
                             f"(choose from {POLICY_TYPES})")
        if self.fallback not in ("none", "pseudo"):
            raise ValueError(f"Policy '{self.name}': fallback must be 'none' or 'pseudo'")
        if not self.group:
            self.group = self.name

    @property
    def uses_real_depth(self) -> bool:
        return self.type in ("always", "fixed", "random", "ondemand", "oracle")

    @property
    def needs_gt(self) -> bool:
        return self.type == "oracle"


class DepthController:
    def __init__(self, cfg: PolicyConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self._t = -1
        self._hold_until = -1
        self._rng = np.random.default_rng(self.cfg.seed)

    def decide(self, sim: np.ndarray, det_boxes: np.ndarray, gate: float) -> Decision:
        """Called once per frame, before the first association step."""
        self._t += 1
        c = self.cfg
        if c.type == "never":
            return Decision()
        if c.type == "pseudo":
            return Decision(pseudo=True)
        if c.type == "always":
            return Decision(real=True)
        if c.type == "fixed":
            n = max(c.every, 1)
            real = self._t % n == c.offset % n
            return Decision(real=real, pseudo=(not real and c.fallback == "pseudo"))
        if c.type == "random":
            real = bool(self._rng.random() < c.rate)
            return Decision(real=real, pseudo=(not real and c.fallback == "pseudo"))
        if c.type == "oracle":
            # the tracker makes the decision itself (it needs both counterfactual matchings)
            return Decision(oracle=True)
        # on-demand: the score computation is part of this policy's cost, so time it
        ts = time.perf_counter()
        s = compute_score(c.score, sim, det_boxes, gate)
        st = time.perf_counter() - ts
        if s >= c.threshold:
            self._hold_until = self._t + c.hold
        real = self._t <= self._hold_until
        return Decision(real=real, pseudo=(not real and c.fallback == "pseudo"),
                        score=s, score_time=st)


SWEEP_TAGS = {"every": "N", "threshold": "thr", "hold": "hold", "rate": "r",
              "offset": "off", "seed": "s"}
NOISE_KEYS = ("offset", "seed")      # averaged over in the report (not a design choice)
TRACKER_TAGS = {"depth_weight": "w", "depth_momentum": "mom", "depth_stale": "stale",
                "depth_transform": "dt", "depth_in_second": "sec"}


def _fmt(v) -> str:
    return f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def expand_policies(entries: list[dict]) -> list[PolicyConfig]:
    """Expand config entries whose sweep keys are lists into one policy per combination.

    Sweep keys: every / threshold / hold / rate / offset / seed, and any key inside a
    `tracker:` override dict.
        {name: fixed, type: fixed, every: [2, 5]}           ->  fixed_N2, fixed_N5
        {name: od, type: ondemand, tracker: {depth_weight: [1, 2]}}  ->  od_w1, od_w2
    offset / seed are "noise" keys: the report averages over them (policy.group is the
    name without them). `offset: all` = every start frame 0..N-1 of each fixed schedule
    (at most `max_offsets`, evenly spaced).
    """
    out: list[PolicyConfig] = []
    for e in entries:
        e = dict(e)
        trk = dict(e.pop("tracker", None) or {})
        sweep = [k for k in SWEEP_TAGS if isinstance(e.get(k), list)]
        tsweep = [k for k in trk if isinstance(trk[k], list)]
        all_offsets = e.get("offset") == "all"
        max_off = int(e.pop("max_offsets", 10))
        if all_offsets:
            e.pop("offset")
        combos = [({}, {})]
        for k in sweep:
            combos = [(dict(c, **{k: v}), t) for c, t in combos for v in e[k]]
        if all_offsets:
            # every start frame of an every-N schedule (evenly spaced, at most max_offsets)
            exp = []
            for c, t in combos:
                n = max(int(c.get("every", e.get("every", 1))), 1)
                k = min(n, max_off)
                offs = sorted({int(round(i * n / k)) for i in range(k)})
                exp += [(dict(c, offset=o), t) for o in offs]
            combos = exp
        for k in tsweep:
            combos = [(c, dict(t, **{k: v})) for c, t in combos for v in trk[k]]
        for c, t in combos:
            d = dict(e, **c)
            design = "".join(f"_{SWEEP_TAGS[k]}{_fmt(v)}" for k, v in c.items()
                             if k not in NOISE_KEYS)
            design += "".join(f"_{TRACKER_TAGS.get(k, k)}{_fmt(v)}" for k, v in t.items())
            noise = "".join(f"_{SWEEP_TAGS[k]}{_fmt(v)}" for k, v in c.items() if k in NOISE_KEYS)
            d["group"] = e["name"] + design
            d["name"] = e["name"] + design + noise
            d["tracker"] = dict(trk, **t)
            known = {k: d.pop(k) for k in list(d) if k in PolicyConfig.__dataclass_fields__}
            out.append(PolicyConfig(**known, extra=d))
    names = [p.name for p in out]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise ValueError(f"Duplicate policy names after expansion: {sorted(dup)}")
    return out
