"""Combine cost and accuracy into tables, with budget-matched comparisons and uncertainty.

The research question is "at the same depth budget, does on-demand beat fixed-rate?".

Tables written by `odmot sweep` (results/<split>/<tag>/):

  summary.csv          one row per policy run (every offset / seed separately)
  summary_grouped.csv  one row per policy *design*: runs that differ only in a noise key
                       (fixed-rate start offset, random seed) are averaged, with their
                       min / max kept, so "schedule noise" is visible next to the effect
  per_sequence.csv     every policy x sequence: depth rate, HOTA, AssA, IDF1, IDSW
  significance.csv     paired bootstrap confidence intervals (see below)

Budget-matched comparison. Fixed-rate designs (plus no-depth at rate 0 and always-depth at
rate 1), averaged over start offsets, trace a curve of accuracy vs. depth rate. For every
design we report how far it sits above or below that curve at its own depth rate:
dHOTA_vs_fixed > 0 means "better than spending the same depth budget on a fixed schedule".

Uncertainty. The same comparison is repeated per evaluation unit (a sequence, or a chunk
of a sequence - see `evaluation.ci_unit` in the config), giving one paired difference per
unit. We resample units with replacement (bootstrap, 10,000 draws) and report the mean
difference with a 95% percentile interval, plus how many units the policy wins. If the
interval contains 0, the data do not show a difference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = ["HOTA", "DetA", "AssA", "IDF1", "IDSW", "MOTA", "Frag"]
COST = ["depth_rate", "latency_mean_ms", "latency_p95_ms", "fps", "tracker_ms",
        "depth_compute_s", "model_memory_mb"]
POLICY = ["policy", "group", "type", "every", "offset", "rate", "seed", "score", "threshold",
          "hold", "fallback", "tracker_overrides"]
DESIGN = ["type", "every", "rate", "score", "threshold", "hold", "fallback",
          "tracker_overrides"]
CI_METRICS = ("HOTA", "AssA", "IDF1", "IDSW")


# ------------------------------------------------------------------------------ tables
def build_summary(costs: dict, metrics: dict) -> pd.DataFrame:
    rows = []
    for name, c in costs.items():
        r = {k: c.get(k) for k in POLICY + COST}
        r["group"] = r["group"] or name
        r["tracker_overrides"] = r["tracker_overrides"] or ""
        r.update({k: metrics[name][k] for k in METRICS})
        rows.append(r)
    df = pd.DataFrame(rows)
    return df.sort_values(["type", "depth_rate"]).reset_index(drop=True)


def group_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Average runs that differ only in offset / seed; keep their spread."""
    num = [c for c in METRICS + COST if c in df]
    agg = df.groupby("group", sort=False)
    out = agg[num].mean()
    first = agg[[c for c in DESIGN if c in df]].first()
    out = first.join(out)
    out["n_runs"] = agg.size()
    for m in ("HOTA", "IDF1", "IDSW"):
        out[f"{m}_min"] = agg[m].min()
        out[f"{m}_max"] = agg[m].max()
    out = out.reset_index().rename(columns={"group": "policy"})
    out = _add_fixed_deltas(out)
    return out.sort_values(["type", "depth_rate"]).reset_index(drop=True)


def reference_mask(df: pd.DataFrame) -> pd.Series:
    """Rows that form the fixed-rate reference curve (no fallback, no ablation overrides)."""
    return (df["type"].isin(["never", "fixed", "always"]) & (df["fallback"] == "none")
            & (df["tracker_overrides"].fillna("") == ""))


def _add_fixed_deltas(df: pd.DataFrame) -> pd.DataFrame:
    ref = df[reference_mask(df)].sort_values("depth_rate")
    if len(ref) >= 2:
        for m in ("HOTA", "IDF1", "AssA", "IDSW"):
            g = ref.groupby("depth_rate")[m].mean()
            df[f"d{m}_vs_fixed"] = df[m] - np.interp(df["depth_rate"], g.index, g.values)
    return df


def per_sequence_table(costs: dict, metrics: dict, unit_metrics: dict | None = None
                       ) -> pd.DataFrame:
    """Long table: one row per policy x evaluation unit.

    unit_metrics: optional {policy: {unit: metrics}} (chunk evaluation); default is the
    per-sequence metrics from the main evaluation. The depth rate of a chunk is taken from
    its sequence.
    """
    rows = []
    for name, c in costs.items():
        units = (unit_metrics or {}).get(name) or metrics[name]["per_sequence"]
        for unit, m in units.items():
            seq = unit.split("__c")[0]
            ps = c.get("per_sequence", {}).get(seq, {})
            rows.append({"policy": name, "group": c.get("group") or name, "type": c["type"],
                         "unit": unit, "sequence": seq,
                         "depth_rate": ps.get("depth_rate", np.nan),
                         **{k: m[k] for k in ("HOTA", "AssA", "IDF1", "IDSW")}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------ significance
def bootstrap_ci(d: np.ndarray, n_boot: int = 10000, seed: int = 0, stat: str = "mean"):
    """Point estimate and 95% percentile interval of mean (or sum) of paired differences."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan, np.nan, np.nan
    f = np.sum if stat == "sum" else np.mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = f(d[idx], axis=1)
    return float(f(d)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def significance_table(grouped: pd.DataFrame, units: pd.DataFrame, n_boot: int = 10000
                       ) -> pd.DataFrame:
    """Paired, per-unit comparison of every design against (a) no depth and (b) the
    fixed-rate curve at the design's own overall depth rate."""
    # one value per (design, unit): mean over offsets / seeds
    u = units.groupby(["group", "unit"])[list(CI_METRICS)].mean()
    designs = grouped.set_index("policy")
    ref = designs[reference_mask(designs.reset_index()).to_numpy()]
    ref = ref.sort_values("depth_rate")
    base = "no_depth" if "no_depth" in designs.index else None
    unit_names = sorted(units["unit"].unique())
    in_ref = set(ref.index)
    rows = []
    for g, row in designs.iterrows():
        if g not in u.index.get_level_values(0):
            continue
        mine = u.loc[g].reindex(unit_names)
        out = {"policy": g, "type": row["type"], "depth_rate": row["depth_rate"],
               "n_units": int(mine["HOTA"].notna().sum())}
        for m in CI_METRICS:
            stat = "sum" if m == "IDSW" else "mean"
            if base is not None and g != base:
                d = (mine[m] - u.loc[base].reindex(unit_names)[m]).to_numpy()
                est, lo, hi = bootstrap_ci(d, n_boot, stat=stat)
                out.update({f"d{m}_vs_none": est, f"d{m}_vs_none_lo": lo,
                            f"d{m}_vs_none_hi": hi})
                better = d < 0 if m == "IDSW" else d > 0
                out[f"{m}_wins_vs_none"] = f"{int(np.sum(better))}/{int(np.isfinite(d).sum())}"
            if len(ref) >= 2 and g not in in_ref:
                # reference value per unit, interpolated on the fixed-rate curve
                rates = ref["depth_rate"].to_numpy()
                ref_u = np.stack([u.loc[r].reindex(unit_names)[m].to_numpy()
                                  for r in ref.index])          # (n_ref, n_units)
                interp = np.array([np.interp(row["depth_rate"], rates, ref_u[:, k])
                                   for k in range(len(unit_names))])
                d = mine[m].to_numpy() - interp
                est, lo, hi = bootstrap_ci(d, n_boot, stat=stat)
                out.update({f"d{m}_vs_fixed": est, f"d{m}_vs_fixed_lo": lo,
                            f"d{m}_vs_fixed_hi": hi})
                better = d < 0 if m == "IDSW" else d > 0
                out[f"{m}_wins_vs_fixed"] = f"{int(np.sum(better))}/{int(np.isfinite(d).sum())}"
        rows.append(out)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ text
def pareto_mask(rate: np.ndarray, acc: np.ndarray) -> np.ndarray:
    """True for points not dominated (lower-or-equal depth rate AND higher-or-equal acc)."""
    keep = np.ones(len(rate), bool)
    for i in range(len(rate)):
        dom = (rate <= rate[i]) & (acc >= acc[i]) & ((rate < rate[i]) | (acc > acc[i]))
        keep[i] = not dom.any()
    return keep


def format_summary(df: pd.DataFrame, sig: pd.DataFrame | None = None) -> str:
    cols = ["policy", "depth_rate", "HOTA", "AssA", "IDF1", "IDSW", "latency_mean_ms",
            "latency_p95_ms"] + [c for c in ("dHOTA_vs_fixed", "dIDF1_vs_fixed") if c in df]
    t = df[cols].copy()
    if "n_runs" in df and (df["n_runs"] > 1).any():
        t["HOTA range"] = np.where(df["n_runs"] > 1,
                                   df["HOTA_min"].map("{:.2f}".format) + "-"
                                   + df["HOTA_max"].map("{:.2f}".format), "")
    if sig is not None and "dHOTA_vs_fixed_lo" in sig:
        s = sig.set_index("policy")
        for key, lab in (("dHOTA_vs_fixed", "vs fixed"), ("dHOTA_vs_none", "vs no depth")):
            if f"{key}_lo" not in s:
                continue
            ci = []
            for p in df["policy"]:
                if p in s.index and np.isfinite(s.at[p, f"{key}_lo"]):
                    ci.append(f"{s.at[p, key]:+.2f} [{s.at[p, f'{key}_lo']:+.2f}, "
                              f"{s.at[p, f'{key}_hi']:+.2f}] "
                              f"{s.at[p, 'HOTA_wins_' + key.split('_', 1)[1]]}")
                else:
                    ci.append("")
            t[f"HOTA {lab} (unit mean [95% CI] wins)"] = ci
    t["depth_rate"] = (100 * t["depth_rate"]).round(1).astype(str) + "%"
    t["pareto"] = np.where(pareto_mask(df["depth_rate"].to_numpy(), df["HOTA"].to_numpy()),
                           "*", "")
    with pd.option_context("display.max_rows", 300, "display.width", 250,
                           "display.float_format", "{:.2f}".format):
        return ("\n" + t.to_string(index=False) +
                "\n\n* = Pareto-optimal (no other policy has both lower depth rate and higher "
                "HOTA).\nd*_vs_fixed = difference to the fixed-rate curve at the same depth rate."
                "\nHOTA range = min-max over fixed-rate start offsets / random seeds."
                "\nHOTA vs ... = mean per-unit difference (unit = sequence or chunk), its 95% "
                "paired-bootstrap interval, and units won.\n  If the interval contains 0, the "
                "data do not show a difference. (The whole-split dHOTA_vs_fixed and the\n  "
                "per-unit mean can differ slightly: HOTA of a split is not the mean of its parts.)")
